"""01 §6、§9、04 §4。直接投影的原组、全局和错组须可区分，保持组均值可比。"""
from dataclasses import replace
from pathlib import Path

import pytest

torch = pytest.importorskip("torch", reason="03 §2：逐列投影的反例需要张量运算")

from experiments.pwm import pilot
from experiments.pwm.bridge_probe import _batch, _check, probe
from experiments.pwm.bridge_review import review
from launcher import device_pool, pwm_training
from model.config import ConfigError, ModelConfig, parse_recipe
from model.errors import ModelError
from model.net import PanelNet, load_weights, save_model
from model.pwm import _FieldProjection
from panel_io.meta import meta_fingerprint
from rsi import pwm_pilot as plans, schema


ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / "recipes"
MODES = ("local", "shared", "magnitude", "magnitude_shared", "rotated")


@pytest.fixture(autouse=True)
def _projection(monkeypatch):
    """04 §4。按原提案核验逐列投影，和新默认计划的实测分开。"""
    monkeypatch.setattr(plans, "proposal", lambda code: plans.projection_proposal(code / "recipes"))


def _recipe(mode):
    old = plans.weekpair_proposal(DIR)
    name = plans.WEEKPAIR_PARENT
    return replace(parse_recipe(old["pair"][name], path=None, tasks=("drop_50",)).model,
                   pwm_field_projection=mode)


def test_group_sum_signed_direction_and_assignment_are_separate():
    """按列独立值进行人工验算。第二组无数值列，第三组为两个反向数值的反例。"""
    ids = (0, 2, 2, 3)
    z = torch.tensor([[[1., 1., -1., 4.], [-1., -1., 1., -4.], [99., -1., -1., 0.]]])
    seen = torch.tensor([[[1.], [1.], [0.]]])
    values = {}
    for mode in MODES:
        m = _FieldProjection(ids, 4, _recipe(mode))
        assert not m(z, seen).count_nonzero()
        with torch.no_grad():
            m.weight[:, 0] = torch.tensor([1., 2., 7., 1.])
        values[mode] = m(z, seen)[0, :, :, 0]
        assert not values[mode][2].count_nonzero()
    expected = torch.tensor([1., 0., -5 / 2**.5, 4.])
    torch.testing.assert_close(values["local"][0], expected)
    torch.testing.assert_close(values["local"][1], -expected)
    torch.testing.assert_close(values["magnitude"][0], torch.tensor([1., 0., 9 / 2**.5, 4.]))
    assert torch.equal(values["magnitude"][0], values["magnitude"][1])
    assert torch.equal(values["rotated"], values["local"].roll(1, dims=1))
    for raw, shared in (("local", "shared"), ("magnitude", "magnitude_shared")):
        want = values[raw].mean(dim=1, keepdim=True).expand_as(values[raw])
        assert torch.equal(values[shared], want)
        assert not torch.equal(values[shared], values[raw])
    with pytest.raises(ModelError, match="数值组"):
        _FieldProjection((0, 0), 2, _recipe("local"))


@pytest.mark.parametrize("mode", MODES)
def test_inject_before_attention_not_after_readout(tmp_path, mode):
    metas, plan = pilot._geometry()
    fingerprint = meta_fingerprint(metas[0])
    torch.manual_seed(17)
    batch = _batch(7, plan)

    def build(config, columns=plan):
        torch.manual_seed(43)
        net = PanelNet(config, fingerprint, plan=columns).eval()
        ref = batch._replace(numeric=net.numeric_columns(batch.numeric))
        net.norm.fit_from_batches([ref])
        net.norm.fit_bins_from_batches([ref])
        return net

    cfg = _recipe(mode)
    original = build(replace(cfg, pwm_field_projection="off"))
    net = build(cfg)
    assert torch.equal(net(batch), original(batch))
    assert net.mix.audit() == dict(original.mix.audit(), version=15, field_projection=mode)
    proj = net.mix.field_projection
    net(batch).sum().backward()
    assert proj.weight.grad.count_nonzero()
    with torch.no_grad():
        proj.weight.normal_(std=.025)
    assert not torch.equal(net(batch), original(batch))
    expected = original.input_stage(batch) + proj(net.normalized(batch), batch.present)
    torch.testing.assert_close(net.input_stage(batch), expected, atol=0, rtol=0)
    other = build(replace(cfg, column_chunks=8, recompute_chunks=True))
    other.load_state_dict(net.state_dict())
    checks = _check(net, other, batch)
    assert checks["prefix_unchanged"] and checks["future_gradient"] == 0 and checks["field_error"] < 1e-5
    assert torch.isfinite(net(batch._replace(present=torch.zeros_like(batch.present)))).all()
    save_model(net, tmp_path)
    # 01 §3：头部约定的三个计数位置不动。重排其余数值输入并重建映射。
    order = [0, 1, 2, *range(plan.n_numeric - 1, 2, -1)]
    rev = replace(plan, numeric=tuple(plan.numeric[i] for i in order),
                  numeric_group_ids=tuple(plan.numeric_group_ids[i] for i in order))
    restored = PanelNet(ModelConfig.from_json(cfg.to_json()), fingerprint, plan=rev).eval()
    load_weights(restored, tmp_path)
    assert torch.equal(net(batch), restored(batch._replace(numeric=batch.numeric[:, :, order])))
    with pytest.raises(ModelError, match="结构"):
        load_weights(build(replace(cfg, pwm_field_projection="shared" if mode == "local" else "local")), tmp_path)


@pytest.mark.parametrize("change", [
    dict(pwm_field_projection="invalid"), dict(pwm_field_projection=True), dict(pwm="block"),
    dict(pwm_state=True), dict(n_layers=2), dict(use_shortcut=True), dict(pwm_grouping="single"),
    dict(pwm_causal=False), dict(pwm_paths="flat"), dict(pwm_window="level", pwm_span=1),
    dict(pwm_window="delta", pwm_span=4), dict(pwm_volume="full"), dict(pwm_pool="fixed"),
    dict(pwm_grid="fixed"), dict(pwm_axis="linked"), dict(pwm_memory="fast"),
    dict(pwm_volume="off", activity="off"), dict(pwm_return="both"), dict(pwm_window="delta", pwm_span=1),
    dict(pwm_readout_mean=True), dict(pwm_bridge_mean=True),
])
def test_reject_uncontrolled_structural_changes(change):
    with pytest.raises(ConfigError):
        replace(_recipe("local"), **change)
    assert "pwm_field_projection" not in _recipe("off").to_json()


def test_proxy_and_launcher_bind_the_same_matrix(monkeypatch):
    parent = plans.WEEKPAIR_PARENT
    plan = pwm_training.proposal(ROOT)
    q = pilot.proposal(DIR, projection=True)
    prev = plans.weekpair_proposal(DIR)
    prefix = "pwm_projection_"
    pair = plan["pair"]
    assert list(pair) == plan["classes"]["order"] == ["joint_E", "joint_J", prefix + "local", parent,
                                                      *(prefix + mode for mode in MODES[1:])]
    assert q["protocol"]["classes"] == plan["classes"] and q["protocol"]["goal"] == plan["goal"]
    assert q["pilot"]["trials"] == 24 and q["pilot"]["test_queries"] == 0
    assert not q["training_authorized"] and not q["promoted"] and not q["registrable"]
    assert device_pool.plan_family(plan) == device_pool.plan_family(prev)
    assert device_pool.workload(plan) != device_pool.workload(prev)
    assert len({schema.digest(a["model"]) for a in pair.values()}) == 8
    for name in ("joint_E", "joint_J", parent):
        assert pair[name] == prev["pair"][name]
    for mode in MODES:
        name = prefix + mode
        assert pair[name]["model"] == dict(pair[parent]["model"], pwm_field_projection=mode)
        assert pair[name]["train"] == pair[parent]["train"]
        assert q["shapes"][name]["parameters"] - q["shapes"][parent]["parameters"] == 346 * 64
        assert q["shapes"][name]["recipe_sha256"] == schema.digest(pair[name])
    with pytest.raises(schema.Blocked):
        probe(DIR, prefix + "local", projection=True, weekpair=True)
    with pytest.raises(schema.Blocked):
        review(ROOT, [], projection=True, refine=True)
    monkeypatch.setattr(plans, "PROJECTION_PARENT", plans.WEEKPAIR_LEVEL)
    with pytest.raises(schema.Blocked):
        plans.proposal(ROOT)


def test_dense_scope_recall_does_not_turn_transfer_into_a_previous_retest():
    from tools import research_memory

    scope = dict(route="pwm-public-v1", dataset="yambda_5b", task="drop_50", train_ends=list(range(11, 20)),
                 evidence_sha256="2"*64, inputs_sha256="3"*64)
    plan = pwm_training.proposal(ROOT, scope=scope)
    prior = plans.for_training_windows(plans.cadence_proposal(DIR), scope)
    assert device_pool.plan_family(plan) == device_pool.plan_family(prior)
    assert device_pool.workload(plan) != device_pool.workload(prior)
    assert plan["goal"]["train_ends"] == scope["train_ends"]
    assert plan["goal"]["primary"] == plans.PROJECTION_MAIN
    for arm in (*plans.BASELINES, plans.PROJECTION_PARENT):
        assert plan["pair"][arm] == prior["pair"][arm]
    brief = research_memory.proposed(ROOT, scope)
    assert brief["proposal"] == schema.digest(plan)
    note = research_memory.window_note(ROOT, scope, brief["proposal"], [])
    spec = dict(design="projection", primary=plans.PROJECTION_MAIN, proposal=brief["proposal"], memory=note)
    links = research_memory.window_links(ROOT / "doc" / "research", spec)
    assert all(h["key"] != "projection" and h["status"] == "transfer" for h in links["hits"])


def test_projection_requires_signed_locality_and_alignment_but_cannot_confirm_the_tree():
    from experiments.pwm.bridge_review import _paired, _projection_decision

    plan = plans.proposal(ROOT)
    rows = {}
    for i, arm in enumerate(plan["classes"]["order"]):
        for seed in plan["goal"]["seeds"]:
            score = .7 if arm == plans.PROJECTION_MAIN else .5 - i*.01
            rows[arm, seed] = dict(val_auc=score, val_ap=score/2)
    pairs = _paired(rows, plan["classes"]["contrasts"], plan["goal"]["seeds"])
    for name in ("val_auc", "val_ap"):
        expected = [a-b for a, b in zip(pairs["location"][name]["per_seed"],
                                        pairs["location_abs"][name]["per_seed"], strict=True)]
        assert pairs["routing_interaction"][name]["per_seed"] == pytest.approx(expected)
    result = _projection_decision(pairs)
    assert result["action"] == "replicate" and not result["retain"]
    assert result["matched_tree"] == "unavailable" and not result["registrable"] and not result["promoted"]
    pairs["capacity"]["val_auc"]["per_seed"][1] = 0
    assert _projection_decision(pairs)["action"] == "keep_control"
    pairs["alignment"]["val_ap"]["per_seed"][0] = 0
    assert _projection_decision(pairs)["action"] == "stop_variant"
    pairs["location"]["val_auc"]["per_seed"][2] = float("nan")
    with pytest.raises(schema.Blocked):
        _projection_decision(pairs)
