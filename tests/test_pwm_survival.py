"""01 §5、04 §4。等待间隔尾部的反例、读出边界、配对计划和历史兼容性。"""
from dataclasses import replace
from pathlib import Path

import pytest

torch = pytest.importorskip("torch", reason="03 §2：等待读出需要张量运算")

from experiments.pwm import pilot
from experiments.pwm.bridge_probe import _cadence_batch, _check, probe
from experiments.pwm.bridge_review import _paired, _paired_decision, review
from launcher import device_pool, pwm_training
from model.activity import Activity
from model.columns import return_indices
from model.config import WAIT_VIEWS, ConfigError, ModelConfig, parse_recipe
from model.errors import ModelError
from model.net import PanelNet, load_weights, save_model
from model.return_days import LOG_SCALE, GapSurvival
from panel_io.meta import meta_fingerprint
from rsi import pwm_pilot as plans, schema
from tools import research_memory

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / "recipes"
MAIN, BASE, CONTROL = "pwm_wait_empirical", "pwm_volume_total", "pwm_wait_geometric"


def _sample():
    _, layout = pilot._geometry()
    x = torch.zeros(9, 12, layout.n_numeric)
    daily = torch.zeros(9, 84)
    daily[0, [75, 76, 77, 81]] = 1  # 间隔 1、1、4，已等两天。
    daily[1, [75, 77, 79, 81]] = 1  # 均值和等待相同。恰好两天的间隔已结束。
    daily[2, [82, 83]] = 1
    daily[3, [81, 82]] = 1
    daily[4, [40, 71, 81]] = 1
    daily[5, [56, 62, 73]] = 1
    daily[6, 80] = 1
    present = torch.ones(9, 12, 1)
    present[4, 8] = 0
    present[5, -1] = 0
    present[8] = 0
    x[:, :, list(return_indices(layout))] = daily.reshape(9, 12, 7).log1p()
    return layout, x, present


def test_same_mean_and_wait_can_have_different_tail():
    plan, x, seen = _sample()
    we, wg = [GapSurvival(plan, mode)(x, seen) for mode in WAIT_VIEWS]
    assert torch.equal(we[:, :3], wg[:, :3])
    assert torch.equal(we[0, :3], we[1, :3])
    torch.testing.assert_close(we[0, :3], torch.tensor([2., 3., 2.]).log1p() / LOG_SCALE)
    torch.testing.assert_close(we[:4, 3], torch.tensor([1/3, 0., 1., 0.]))
    torch.testing.assert_close(wg[:4, 3], torch.tensor([.25, .25, 1., 0.]))
    # 40 与 71 之间有缺周，不能形成间隔。5 号用户的当前等待未知。
    torch.testing.assert_close(we[4, :3], torch.tensor([2., 1., 10.]).log1p() / LOG_SCALE)
    assert not we[5:].any() and not wg[5:].any()
    assert torch.isfinite(we).all() and torch.isfinite(wg).all()


@pytest.mark.parametrize("mode", WAIT_VIEWS)
def test_observation_suffix_and_column_identity(mode):
    plan, x, seen = _sample()
    layer = GapSurvival(plan, mode)
    original = layer(x, seen)
    dirty = torch.where(seen > 0, x, torch.full_like(x, float("nan")))
    assert torch.equal(original, layer(dirty, seen))
    assert torch.equal(original[0:1], layer(x[:1] * 3, seen[:1]))
    order = [0, 1, 2, *range(plan.n_numeric-1, 2, -1)]
    moved = replace(plan, numeric=tuple(plan.numeric[i] for i in order),
                    numeric_group_ids=tuple(plan.numeric_group_ids[i] for i in order))
    assert torch.equal(original, GapSurvival(moved, mode)(x[:, :, order], seen))
    assert not layer(x[:1], torch.zeros_like(seen[:1])).any()
    with pytest.raises(ModelError):
        layer(x[:, :-1], seen[:, :-1])
    with pytest.raises(ModelError):
        GapSurvival(replace(plan, n_periods=11), mode)
    with pytest.raises(ModelError):
        Activity("qualified", 8, 0, view=mode)
    with pytest.raises(ModelError):
        GapSurvival(plan, "automatic")
    a = Activity("qualified", 8, 0, view=mode, plan=plan)
    values = a.features(dirty, seen)
    parent = Activity("qualified", 8, 0, view="total")
    assert torch.equal(values[:, :6], parent.features(x, seen)[:, :6])
    assert torch.equal(values[:, 6:10], original) and not values[:, 10:].any()
    assert torch.isfinite(values).all()


@pytest.mark.parametrize("arm", [MAIN, CONTROL])
def test_fixed_parent_parameters_gradients_future_and_reload(arm, tmp_path):
    metas, layout = pilot._geometry()
    fp = meta_fingerprint(metas[0])
    ab = plans.survival_proposal(DIR)
    cfg = parse_recipe(ab["pair"][arm], path=None, tasks=("drop_50",)).model
    assert cfg.needs_daily_counts
    torch.manual_seed(17)
    sample = _cadence_batch(16, layout)
    nets, rng = [], []
    for setting in (cfg, replace(cfg, pwm_volume="total")):
        torch.manual_seed(17)
        model = PanelNet(setting, fp, plan=layout).eval()
        rng.append(torch.random.get_rng_state())
        model.norm.fit_from_batches([sample])
        model.norm.fit_bins_from_batches([sample])
        nets.append(model)
    net, parent = nets
    assert torch.equal(*rng)
    assert net.mix.audit()["volume"] == cfg.pwm_volume
    assert parent.state_dict().keys() == net.state_dict().keys()
    # 03 §3。学习参数与分箱必须相同，读出语义不同必须在持久化签名上体现。
    prior = parent.state_dict()
    assert [name for name, x in net.state_dict().items() if not torch.equal(x, prior[name])] == ["mix.signature"]
    assert not torch.equal(net(sample), parent(sample))
    chunk = PanelNet(replace(cfg, column_chunks=8, recompute_chunks=True), fp, plan=layout)
    chunk.load_state_dict(net.state_dict())
    checks = _check(net, chunk, sample)
    assert checks["survival_error"] < 1e-6
    assert checks["future_gradient"] == 0 and checks["prefix_unchanged"]
    save_model(net, tmp_path)
    copy = PanelNet(ModelConfig.from_json(cfg.to_json()), fp, plan=layout).eval()
    load_weights(copy, tmp_path)
    assert torch.equal(net(sample), copy(sample))
    with pytest.raises(ModelError, match="结构"):
        load_weights(parent, tmp_path)
    for change in (dict(pwm_causal=False), dict(pwm_state=True), dict(pwm_volume="wait_unknown"),
                   dict(pwm_return="both"), dict(pwm_query="groups"), dict(activity="multi"),
                   dict(pwm_analog="follow"), dict(pwm_field_projection="local"), dict(n_layers=2)):
        with pytest.raises(ConfigError):
            replace(cfg, **change)


def test_evidence_passes_protocol_and_memory_but_cannot_authorize(monkeypatch):
    monkeypatch.setattr(plans, "proposal", lambda code: plans.survival_proposal(code/"recipes"))
    plan = pwm_training.proposal(ROOT)
    old = plans.query_proposal(DIR)
    assert plan == plans.survival_proposal(DIR)
    assert plan["goal"]["primary"] == MAIN
    assert plan["classes"]["order"] == ["joint_E", "joint_J", MAIN, BASE, CONTROL]
    assert device_pool.plan_family(plan) == device_pool.plan_family(old)
    assert device_pool.workload(plan) != device_pool.workload(old)
    spec = pilot.proposal(DIR, survival=True)
    assert spec["pilot"]["trials"] == 15
    for arm in ("joint_E", "joint_J", BASE):
        assert plan["pair"][arm] == old["pair"][arm]
    for arm, mode in zip((MAIN, CONTROL), WAIT_VIEWS, strict=True):
        base, item = plan["pair"][BASE], plan["pair"][arm]
        assert item["train"] == base["train"] and item["model"] == dict(base["model"], pwm_volume=mode)
        assert spec["shapes"][arm]["parameters"] == spec["shapes"][BASE]["parameters"] == 111225
        assert spec["shapes"][arm]["recipe_sha256"] == schema.digest(item)
    scope = dict(route="pwm-public-v1", dataset="yambda_5b", task="drop_50", train_ends=list(range(11, 20)),
                 evidence_sha256="2"*64, inputs_sha256="3"*64)
    brief = research_memory.proposed(ROOT, scope)
    assert brief["proposal"] == schema.digest(pwm_training.proposal(ROOT, scope=scope))
    assert not brief["training_authorized"] and not brief["registrable"]
    note = research_memory.window_note(ROOT, scope, brief["proposal"], [])
    record = dict(design="survival", primary=MAIN, proposal=brief["proposal"], memory=note)
    links = research_memory.window_links(ROOT/"doc"/"research", record)
    assert links["matches"] > 0 and all(h["status"] == "transfer" for h in links["hits"])
    with pytest.raises(schema.Blocked):
        probe(DIR, MAIN, survival=True, query=True)
    with pytest.raises(schema.Blocked):
        review(ROOT, [], survival=True, query=True)
    with pytest.raises(schema.Blocked):
        pilot.proposal(DIR, survival=True, query=True)


@pytest.mark.parametrize("metric", ["val_auc", "val_ap"])
def test_tail_and_parent_both_need_all_seeds(metric):
    plan = plans.survival_proposal(DIR)
    rows = {(arm, seed): {"val_auc": .8 if arm == MAIN else .6-i*.01+j*.02,
                          "val_ap": .7 if arm == MAIN else .5-i*.01-j*.01}
            for i, arm in enumerate(plan["classes"]["order"]) for j, seed in enumerate(plan["goal"]["seeds"])}
    pairs = _paired(rows, plan["classes"]["contrasts"], plan["goal"]["seeds"])
    assert _paired_decision(pairs, ("original", "tail"))["action"] == "replicate"
    for name in ("original", "tail", "incumbent", "capacity"):
        values = pairs[name][metric]["per_seed"]
        old, values[-1] = values[-1], 0.
        expected = "keep_control" if name in ("incumbent", "capacity") else "stop_variant"
        assert _paired_decision(pairs, ("original", "tail"))["action"] == expected
        values[-1] = old
