"""04 §4。人工反例验证回访间隔、遮蔽、配对分析和可重载性，不提供真实收益证据。"""
from dataclasses import replace
from pathlib import Path

import pytest

torch = pytest.importorskip("torch", reason="03 §2：回访读出需要张量运算")

from experiments.pwm import pilot
from experiments.pwm.bridge_probe import _cadence_batch, _check, probe
from experiments.pwm.bridge_review import _cadence_decision, _paired, review
from launcher import device_pool, pwm_training
from model.columns import check_activity, return_indices
from model.config import ConfigError, ModelConfig, parse_recipe
from model.errors import ModelError
from model.net import PanelNet, load_weights, save_model
from model.return_days import LOG_SCALE, ReturnDays
from panel_io.meta import meta_fingerprint
from rsi import pwm_pilot as plans, schema
from tools import research_memory

ROOT = Path(__file__).resolve().parents[1]
MAIN, BASE = plans.CADENCE_MAIN, plans.CADENCE_PARENT
MODES = ("both", "duration", "risk", "days", "bag")


@pytest.fixture(autouse=True)
def _cadence(monkeypatch):
    """04 §4。复算已发布的原回访方案，不转用新投影的候选。"""
    monkeypatch.setattr(plans, "proposal", lambda code: plans.cadence_proposal(code / "recipes"))


def _example():
    _, layout = pilot._geometry()
    daily = torch.zeros(5, 84)
    daily[0, [72, 75, 79, 81]] = torch.tensor([1., 3., 2., 1.])
    daily[1, [54, 71, 82]] = 1
    daily[2, [56, 63, 69]] = 1
    x = torch.zeros(5, 12, layout.n_numeric)
    x[:, :, list(return_indices(layout))] = daily.view(5, 12, 7).log1p()
    mask = torch.ones(5, 12, 1)
    mask[1, 9] = 0
    mask[2, 11] = 0
    mask[4] = 0
    return layout, x, mask


def test_censored_intervals_do_not_cross_an_unobserved_week():
    layout, x, mask = _example()
    layer = ReturnDays(layout, 64, "both")
    query, keys, active, bias = layer.features(x, mask)
    spans, complete, age, known = layer.intervals(active, (mask > .5).expand(-1, -1, 7).reshape(len(x), 84))
    assert age.flatten().tolist() == [2, 1, 0, 0, 0]
    assert known.flatten().tolist() == [True, True, False, False, False]
    assert spans[0, active[0]].tolist() == [0, 3, 4, 2]
    # 正好等于当前空白天数，过去的回访已经发生。对照两侧不能把相等的情形同时计入。
    assert bias[0, active[0]].tolist() == [0, 1, 1, -1]
    assert spans[1, active[1]].tolist() == [0, 0, 11]
    assert complete[2].sum() == 2 and bias[2].count_nonzero() == 0
    assert query[3, 0] == 1 and query[4, 0] == 0
    assert torch.allclose(keys[:, :, -1], spans.log1p() / LOG_SCALE)
    x[0, 11, return_indices(layout)[-1]] = 1
    q, _, _, sign = layer.features(x, mask)
    assert q[0, -1] == 0 and q[0, -2] == 1 and sign[0, -1] == 1


@pytest.mark.parametrize("mode", MODES)
def test_arms_only_change_declared_inputs_and_attention(mode):
    layout, x, mask = _example()
    layer = ReturnDays(layout, 64, mode)
    query, tokens, active, side = layer.features(x, mask)
    a, b, c, d = ReturnDays(layout, 64, "both").features(x, mask)
    assert torch.equal(active, c)
    assert torch.equal(query[:, :6], a[:, :6])
    assert torch.equal(tokens[:, :, :3], b[:, :, :3])
    if mode == "bag":
        assert not query[:, 6:].any() and not tokens[:, :, 3:].any()
    else:
        assert torch.equal(query, a) and torch.equal(tokens[:, :, :6], b[:, :, :6])
    if mode in ("both", "duration"):
        assert torch.equal(tokens, b)
    else:
        assert not tokens[:, :, 6:].any()
    assert torch.equal(side, d if mode in ("both", "risk") else torch.zeros_like(d))
    # 解除零初始化的末层，只改变有效输入之外的单元，非平凡的输出和梯度仍须通过。
    torch.nn.init.normal_(layer.readout[-1].weight, std=.02)
    y = layer(x, mask)
    assert y[:3].abs().sum() > 0 and not y[3:].any()
    x[:, :, 0] += 1e6
    x[mask[:, :, 0] == 0] = float("nan")
    x.requires_grad_()
    out = layer(x, mask)
    assert torch.equal(out, y) and torch.isfinite(out).all()
    out.square().sum().backward()
    assert all(w.grad is not None and torch.isfinite(w.grad).all() for w in layer.parameters())
    assert torch.isfinite(x.grad).all() and x.grad[mask[:, :, 0] == 0].count_nonzero() == 0
    assert x.grad[:, :, 0].count_nonzero() == 0 and x.grad.count_nonzero() > 0


def test_position_and_group_are_independent_of_storage_order():
    layout, x, mask = _example()
    order = tuple(reversed(range(layout.n_numeric)))
    other = replace(layout, numeric=layout.numeric[::-1], numeric_group_ids=layout.numeric_group_ids[::-1])
    layer = ReturnDays(layout, 64, "both")
    permuted = ReturnDays(other, 64, "both")
    for a, b in zip(layer.features(x, mask), permuted.features(x[:, :, order], mask), strict=True):
        assert torch.equal(a, b)
    wrong = replace(layout, numeric_group_ids=(0,) * layout.n_numeric)
    with pytest.raises(ModelError, match="日序列"):
        ReturnDays(wrong, 64, "both")
    with pytest.raises(ModelError):
        layer(x[:, :-1], mask[:, :-1])
    with pytest.raises(ModelError):
        ReturnDays(layout, 64, "other")
    meta = pilot._geometry()[0][0]
    check_activity(meta, "drop_50", "qualified", return_days=True)
    cols = list(meta.columns)
    cols[65] = replace(cols[65], transform="none")
    with pytest.raises(ModelError, match="对数"):
        check_activity(replace(meta, columns=cols), "drop_50", "qualified", return_days=True)


def test_day_order_ablation_is_actually_invariant_within_week():
    layout, x, mask = _example()
    order = list(return_indices(layout))
    permuted = x.clone()
    permuted[:, :, order] = x[:, :, order[::-1]]
    layer = ReturnDays(layout, 64, "bag")
    torch.nn.init.normal_(layer.readout[-1].weight)
    torch.testing.assert_close(layer(x, mask), layer(permuted, mask), atol=1e-6, rtol=1e-5)
    ordered = ReturnDays(layout, 64, "days")
    ordered.load_state_dict(layer.state_dict())
    assert not torch.allclose(ordered(x, mask), ordered(permuted, mask))


def test_scope_budget_family_signature_and_memory():
    p = pwm_training.proposal(ROOT)
    old = plans.rhythm_proposal(ROOT / "recipes")
    preview = pilot.proposal(ROOT / "recipes", cadence=True)
    assert preview["protocol"]["goal"] == p["goal"] and preview["protocol"]["classes"] == p["classes"]
    assert not preview["training_authorized"] and not preview["registrable"]
    assert preview["pilot"]["trials"] == 24 and p["goal"]["primary"] == MAIN
    assert list(p["pair"]) == p["classes"]["order"] == [*plans.BASELINES, MAIN, BASE, *plans.CADENCE_CONTROLS]
    assert device_pool.plan_family(p) == device_pool.plan_family(old)
    assert device_pool.workload(p) != device_pool.workload(old)
    for arm in (*plans.BASELINES, BASE):
        assert p["pair"][arm] == old["pair"][arm]
    for name, mode in zip((MAIN, *plans.CADENCE_CONTROLS), MODES, strict=True):
        item = p["pair"][name]
        assert item["model"] == dict(old["pair"][BASE]["model"], pwm_return=mode)
        assert item["train"] == old["pair"][BASE]["train"]
        assert preview["shapes"][name]["parameters"] == preview["shapes"][BASE]["parameters"] + 7648
        assert preview["shapes"][name]["recipe_sha256"] == schema.digest(item)
    scope = dict(route="pwm-public-v1", dataset="yambda_5b", task="drop_50", train_ends=list(range(11, 20)),
                 evidence_sha256="2"*64, inputs_sha256="3"*64)
    brief = research_memory.proposed(ROOT, scope)
    plan = pwm_training.proposal(ROOT, scope=scope)
    assert brief["proposal"] == schema.digest(plan) and brief["reminders"]
    note = research_memory.window_note(ROOT, scope, brief["proposal"], [])
    spec = dict(design="cadence", primary=MAIN, proposal=brief["proposal"], memory=note)
    links = research_memory.window_links(ROOT / "doc" / "research", spec)
    assert all(hit["key"] != "cadence" for hit in links["hits"])
    for run, args in ((review, [ROOT, []]), (probe, [ROOT / "recipes", MAIN])):
        with pytest.raises(schema.Blocked):
            run(*args, cadence=True, rhythm=True)


def test_zero_initial_residual_reproducible_training_and_reload(tmp_path):
    metas, layout = pilot._geometry()
    fp = meta_fingerprint(metas[0])
    cfg = parse_recipe(plans.proposal(ROOT)["pair"][MAIN], path=None, tasks=("drop_50",)).model
    for change in [dict(pwm_return="unknown"), dict(pwm_volume="full"), dict(activity="off"),
                   dict(pwm_state=True), dict(pwm_causal=False), dict(use_shortcut=True),
                   dict(pwm_window="delta", pwm_span=1)]:
        with pytest.raises(ConfigError):
            replace(cfg, **change)
    sample = _cadence_batch(8, layout)
    nets = []
    for setting in (cfg, replace(cfg, pwm_return="off")):
        torch.manual_seed(43)
        net = PanelNet(setting, fp, plan=layout).eval()
        net.norm.fit_from_batches([sample])
        net.norm.fit_bins_from_batches([sample])
        nets.append(net)
    net, parent = nets
    assert "pwm_return" not in parent.cfg.to_json()
    assert torch.equal(net(sample), parent(sample))
    net(sample).sum().backward()
    assert net.returns.readout[-1].weight.grad.abs().sum() > 0
    torch.nn.init.normal_(net.returns.readout[-1].weight, std=.02)
    assert not torch.equal(net(sample), parent(sample))
    other = PanelNet(replace(cfg, column_chunks=8, recompute_chunks=True), fp, plan=layout)
    other.load_state_dict(net.state_dict())
    checks = _check(net, other, sample)
    assert checks["future_gradient"] == 0 and checks["prefix_unchanged"]
    net.eval()
    save_model(net, tmp_path)
    copy = PanelNet(ModelConfig.from_json(cfg.to_json()), fp, plan=layout).eval()
    load_weights(copy, tmp_path)
    assert torch.equal(net(sample), copy(sample))
    with pytest.raises(ModelError, match="结构"):
        load_weights(PanelNet(replace(cfg, pwm_return="risk"), fp, plan=layout), tmp_path)


def test_paired_gate_interaction_and_rejection_of_a_single_tie():
    p = plans.proposal(ROOT)
    rows = {}
    for i, arm in enumerate(p["classes"]["order"]):
        for s in p["goal"]["seeds"]:
            rows[arm, s] = {"val_auc": .8 if arm == MAIN else .6-i*.01,
                            "val_ap": .7 if arm == MAIN else .5-i*.01}
    pairs = _paired(rows, p["classes"]["contrasts"], p["goal"]["seeds"])
    assert _cadence_decision(pairs)["action"] == "replicate"
    for k in ("val_auc", "val_ap"):
        expected = [a-b for a, b in zip(pairs["side_with"][k]["per_seed"], pairs["side_alone"][k]["per_seed"])]
        assert pairs["cadence_interaction"][k]["per_seed"] == pytest.approx(expected)
    pairs["incumbent"]["val_auc"]["per_seed"][0] = 0
    assert _cadence_decision(pairs)["action"] == "keep_control"
    pairs["side_with"]["val_ap"]["per_seed"][1] = 0
    assert _cadence_decision(pairs)["action"] == "stop_variant"
    pairs["length_with"]["val_ap"]["per_seed"][0] = float("nan")
    with pytest.raises(schema.Blocked):
        _cadence_decision(pairs)
