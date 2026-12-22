"""04 §4。日位对齐、错位、无日位和幅度开关都必须可核验，不把人工样本当成收益。"""
from dataclasses import replace
from pathlib import Path

import pytest

torch = pytest.importorskip("torch", reason="03 §2：日位注意力需要张量运算")

from experiments.pwm import pilot
from experiments.pwm.bridge_probe import _cadence_batch, _check, probe
from experiments.pwm.bridge_review import _paired, _weekalign_decision, review
from launcher import device_pool, pwm_training
from model.columns import return_indices
from model.config import ConfigError, ModelConfig, parse_recipe
from model.errors import ModelError
from model.net import PanelNet, load_weights, save_model
from model.weekalign import WeekAlign
from panel_io.meta import meta_fingerprint
from rsi import pwm_pilot as plans, schema
from tools import research_memory

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / "recipes"
MAIN, BASE = "pwm_align_same", "pwm_volume_total"
MODES = ("same", "shift", "all", "binary_same", "binary_shift")


@pytest.fixture(autouse=True)
def _weekalign(monkeypatch):
    """04 §4。旧配对仍须按当时绑定的提案检查。"""
    monkeypatch.setattr(plans, "proposal", lambda code: plans.weekalign_proposal(code / "recipes"))


def _series(plan):
    # 只设置每周一天。规律用户与轮流用户每周总量完全相同。
    days = torch.zeros(2, 12, 7)
    days[:, :, 0] = 2.
    for w in range(8):
        # 乙恰好符合错位对照的配对，同日位下不对齐。只做全局重命名不能作为反例。
        days[1, w] = days[1, w].roll(-(w % 6 + 1))
    x = torch.zeros(2, 12, plan.n_numeric)
    x[:, :, list(return_indices(plan))] = days
    return x, torch.ones(2, 12, 1)


@pytest.mark.parametrize("mode", MODES)
def test_only_allowed_pairs_contribute(mode):
    _, plan = pilot._geometry()
    torch.manual_seed(17)
    layer = WeekAlign(plan, 64, mode)
    x, seen = _series(plan)
    feat, links = layer.features(x, seen)
    expected = torch.zeros(28, 56, dtype=torch.bool)
    for i in range(28):
        for j in range(56):
            w, d = divmod(j, 7)
            offset = 1 + w % 6 if mode in ("shift", "binary_shift") else 0
            expected[i, j] = mode == "all" or (d + offset) % 7 == i % 7
    assert torch.equal(links, expected.expand(2, -1, -1))
    assert torch.equal(feat[:, :, 1], (x[:, :, list(return_indices(plan))].reshape(2, 84) > 0).float())
    assert (feat[:, :, 0].count_nonzero() == 0) == mode.startswith("binary")
    assert not layer(x, seen).any()
    torch.nn.init.normal_(layer.output.weight, std=.15)
    raw = layer(x, seen)
    assert (torch.allclose(raw[0], raw[1], atol=1e-6)) == (mode == "all")
    assert (torch.equal(raw, layer(x * 2, seen))) == mode.startswith("binary")
    # 所有周共同循环移位不改变相对相位。给单一用户加噪不能改变另一人。
    shifted = x.clone()
    ids = list(return_indices(plan))
    shifted[:, :, ids] = shifted[:, :, ids].roll(3, dims=-1)
    torch.testing.assert_close(raw, layer(shifted, seen), atol=1e-6, rtol=0)
    shifted[1] = 30
    torch.testing.assert_close(raw[0], layer(shifted, seen)[0], atol=1e-6, rtol=0)


def test_zero_missing_and_physical_week_are_distinct():
    _, plan = pilot._geometry()
    layer = WeekAlign(plan, 64, "same")
    torch.nn.init.constant_(layer.output.bias, .125)
    x, seen = _series(plan)
    assert torch.all(layer(x * 0, seen) == .125)
    for sl in (slice(0, 8), slice(8, 12), slice(None)):
        absent = seen.clone()
        absent[:, sl] = 0
        assert not layer(x, absent).any()
    seen[:, [3, 9]] = 0
    before = layer.features(x, seen)
    x[:, [3, 9]] = float("nan")
    feat, links = layer.features(x, seen)
    assert torch.equal(feat, before[0]) and torch.equal(links, before[1])
    assert not links[:, 7:14].any() and not links[:, :, 21:28].any()
    assert links[0, 14, 35] and feat[0, 35, 2].item() == pytest.approx(6 / 11)
    x.requires_grad_()
    torch.nn.init.normal_(layer.output.weight, std=.1)
    layer(x, seen).square().sum().backward()
    assert torch.isfinite(x.grad).all() and not x.grad[:, [3, 9]].any()
    assert not x.grad[:, :, 0].any() and x.grad.abs().sum() > 0
    with pytest.raises(ModelError):
        layer(x[:, :-1], seen[:, :-1])
    with pytest.raises(ModelError):
        WeekAlign(replace(plan, numeric_group_ids=(0,) * plan.n_numeric), 64, "same")
    with pytest.raises(ModelError):
        WeekAlign(plan, 64, "other")


@pytest.mark.parametrize("mode", MODES)
def test_activated_branch_and_persistent_layout(tmp_path, mode):
    metas, plan = pilot._geometry()
    fp = meta_fingerprint(metas[0])
    recipe = plans.proposal(ROOT)["pair"]["pwm_align_" + mode]
    cfg = parse_recipe(recipe, path=None, tasks=("drop_50",)).model
    torch.manual_seed(17)
    sample = _cadence_batch(16, plan)
    nets = []
    for setting in (cfg, replace(cfg, pwm_align="off")):
        torch.manual_seed(17)
        net = PanelNet(setting, fp, plan=plan).eval()
        net.norm.fit_from_batches([sample])
        net.norm.fit_bins_from_batches([sample])
        nets.append(net)
    net, base = nets
    assert net.mix.audit()["version"] == 16 and net.mix.audit()["weekalign"] == mode
    assert "pwm_align" not in base.cfg.to_json()
    assert torch.equal(net(sample), base(sample))
    net(sample).sum().backward()
    assert net.weekalign.output.weight.grad.abs().sum() > 0
    torch.nn.init.normal_(net.weekalign.output.weight, std=.02)
    assert not torch.equal(net(sample), base(sample))
    other = PanelNet(replace(cfg, column_chunks=8, recompute_chunks=True), fp, plan=plan)
    other.load_state_dict(net.state_dict())
    checks = _check(net, other, sample)
    assert checks["future_gradient"] == 0 and checks["prefix_unchanged"]
    assert checks["aligned_keys"] == (56 if mode == "all" else 8)
    net.eval()
    save_model(net, tmp_path)
    order = [0, 1, 2, *range(plan.n_numeric - 1, 2, -1)]
    moved = replace(plan, numeric=tuple(plan.numeric[i] for i in order),
                    numeric_group_ids=tuple(plan.numeric_group_ids[i] for i in order))
    copy = PanelNet(ModelConfig.from_json(cfg.to_json()), fp, plan=moved).eval()
    load_weights(copy, tmp_path)
    assert torch.equal(net(sample), copy(sample._replace(numeric=sample.numeric[:, :, order])))
    wrong = replace(cfg, pwm_align="shift" if mode == "same" else "same")
    with pytest.raises(ModelError, match="结构"):
        load_weights(PanelNet(wrong, fp, plan=plan), tmp_path)


def test_reject_unmatched_conditions():
    cfg = parse_recipe(plans.weekalign_proposal(DIR)["pair"][MAIN], path=None, tasks=("drop_50",)).model
    for change in (dict(pwm_align=True), dict(pwm_align="other"), dict(pwm_return="days"),
                   dict(pwm_field_projection="rotated"), dict(pwm_volume="full"), dict(use_shortcut=True),
                   dict(pwm_state=True), dict(pwm_causal=False), dict(n_layers=2), dict(pwm_grouping="single"),
                   dict(pwm_pool="fixed"), dict(pwm="block"), dict(activity="off"), dict(pwm_axis="linked")):
        with pytest.raises(ConfigError):
            replace(cfg, **change)
    with pytest.raises(schema.Blocked):
        probe(DIR, MAIN, weekalign=True, cadence=True)
    with pytest.raises(schema.Blocked):
        review(ROOT, [], weekalign=True, projection=True)
    with pytest.raises(schema.Blocked):
        pilot.proposal(DIR, projection=True, weekalign=True)


def test_distinct_plan_and_matching_memory(monkeypatch):
    plan = pwm_training.proposal(ROOT)
    summary = pilot.proposal(DIR, weekalign=True)
    assert summary["protocol"]["goal"]["primary"] == MAIN
    prior = plans.projection_proposal(DIR)
    assert plan == plans.weekalign_proposal(DIR)
    assert plan["classes"]["order"] == ["joint_E", "joint_J", MAIN, BASE,
                                       *("pwm_align_" + m for m in MODES[1:])]
    assert plan["goal"]["primary"] == MAIN
    assert device_pool.plan_family(plan) == device_pool.plan_family(prior)
    assert device_pool.workload(plan) != device_pool.workload(prior)
    for name in ("joint_E", "joint_J", BASE):
        assert plan["pair"][name] == prior["pair"][name]
    for mode in MODES:
        arm = "pwm_align_" + mode
        cfg = plan["pair"][arm]
        assert cfg["model"] == dict(plan["pair"][BASE]["model"], pwm_align=mode)
        assert cfg["train"] == plan["pair"][BASE]["train"]
        assert summary["shapes"][arm]["parameters"] == summary["shapes"][BASE]["parameters"] + 6848
        assert summary["shapes"][arm]["recipe_sha256"] == schema.digest(cfg)
    scope = dict(route="pwm-public-v1", dataset="yambda_5b", task="drop_50", train_ends=list(range(11, 20)),
                 evidence_sha256="2"*64, inputs_sha256="3"*64)
    job = pwm_training.proposal(ROOT, scope=scope)
    brief = research_memory.proposed(ROOT, scope)
    assert brief["proposal"] == schema.digest(job) and job["goal"]["primary"] == MAIN
    note = research_memory.window_note(ROOT, scope, brief["proposal"], [])
    spec = dict(design="weekalign", primary=MAIN, proposal=brief["proposal"], memory=note)
    links = research_memory.window_links(ROOT / "doc" / "research", spec)
    assert links["matches"] > 0 and all(h["status"] == "transfer" for h in links["hits"])
    monkeypatch.setattr(plans, "ALIGN_PARENT", plans.WEEKPAIR_LEVEL)
    with pytest.raises(schema.Blocked):
        plans.proposal(ROOT)


def test_interaction_uses_paired_scores_and_each_predeclared_comparison_is_required():
    p = plans.proposal(ROOT)
    rows = {}
    for i, arm in enumerate(p["classes"]["order"]):
        for j, seed in enumerate(p["goal"]["seeds"]):
            rows[arm, seed] = {"val_auc": .8 if arm == MAIN else .6-i*.01+j*.02,
                               "val_ap": .7 if arm == MAIN else .5-i*.01-j*.01}
    pairs = _paired(rows, p["classes"]["contrasts"], p["goal"]["seeds"])
    assert _weekalign_decision(pairs)["action"] == "replicate"
    for k in ("val_auc", "val_ap"):
        expected = [a-b for a, b in zip(pairs["weekly"][k]["per_seed"], pairs["weekly_binary"][k]["per_seed"])]
        assert pairs["weekalign_interaction"][k]["per_seed"] == pytest.approx(expected)
    for key in ("original", "weekly", "strength", "unrestricted", "capacity", "incumbent"):
        seed = pairs[key]["val_ap"]["per_seed"]
        old, seed[0] = seed[0], 0
        expect = "keep_control" if key in ("capacity", "incumbent") else "stop_variant"
        assert _weekalign_decision(pairs)["action"] == expect
        seed[0] = old
    pairs["weekly"]["val_auc"]["per_seed"].pop()
    with pytest.raises(schema.Blocked):
        _weekalign_decision(pairs)
