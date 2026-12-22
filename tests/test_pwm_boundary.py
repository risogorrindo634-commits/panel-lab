"""01 §8、04 §4。减半边界的人工反例与可复核的配对设计。"""
from dataclasses import replace
from pathlib import Path

import pytest

torch = pytest.importorskip("torch", reason="03 §2：历史分布需要张量运算")

from experiments.pwm import pilot
from experiments.pwm.bridge_probe import _boundary_batch, _check, probe
from experiments.pwm.bridge_review import _boundary_decision, _paired, review
from launcher import device_pool, pwm_training
from model.activity import Activity
from model.config import BOUNDARY_VIEWS, ConfigError, ModelConfig, parse_recipe
from model.errors import ModelError
from model.net import PanelNet, load_weights, save_model
from panel_io.meta import meta_fingerprint
from rsi import pwm_pilot as plans, schema
from tools import research_memory


ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / "recipes"
MAIN, BASE = "pwm_boundary_half_step", "pwm_volume_total"


def _features(view, counts, present=None):
    x = torch.tensor(counts, dtype=torch.float32).reshape(-1, 12, 1)
    x = torch.cat((torch.zeros_like(x), torch.zeros_like(x), x.log1p()), dim=2)
    mask = torch.ones_like(x[:, :, :1]) if present is None else present
    return Activity("qualified", 8, 0, view=view).features(x, mask)


def test_same_totals_distinct_history_and_strict_integer_boundary():
    rows = [[1, 1, 1, 17, 17, 1, 1, 1, 10, 10, 10, 10],
            [17, 1, 1, 1, 1, 1, 1, 17, 10, 10, 10, 10]]
    old = _features("total", rows)
    assert torch.allclose(old[0], old[1])
    y = _features("boundary_half_step", rows)
    assert torch.equal(y[:, :6], old[:, :6])
    assert y[:, 11:16].expm1().round().tolist() == [[20, 36, 36, 36, 20], [20, 4, 4, 4, 20]]
    assert y[:, 21:26].tolist() == [[0] * 5, [0, 1, 1, 1, 0]]
    # 相同十次参照，在当前二十次和二十一次两侧取值不同。
    x = _features("boundary_half_step", [[1, 2, 3, 4] * 2 + [5, 5, 5, j] for j in (5, 6)])
    assert x[:, 21:26].tolist() == [[0] * 5, [1] * 5]
    assert not x[0, 16:21].any()
    assert torch.allclose(x[1, 16:21], torch.full((5,), 1/42))


def test_only_history_uses_prior_eight_weeks_and_missing_is_not_zero():
    values = torch.zeros(5, 12, 3)
    values[:, 8:, 2] = torch.tensor(5.).log1p()
    seen = torch.ones(5, 12, 1)
    seen[1, 2] = 0
    seen[2, 9] = 0
    seen[3] = 0
    values[seen[:, :, 0] == 0] = float("nan")
    layer = Activity("qualified", 8, 0, view="boundary_half_step")
    y = layer.features(values, seen)
    assert torch.isfinite(y).all()
    assert y[0, 6:11].tolist() == [1]*5 and y[0, 21:26].tolist() == [1]*5
    assert y[1, 6:11].tolist() == y[1, 21:26].tolist() == [0, 0, 0, 1, 1]
    assert not y[2:4, 6:].any()
    changed = values.nan_to_num(-1000.)
    changed[4, 8:, 2] += 1.
    assert torch.equal(y[:4], layer.features(changed, seen)[:4])
    assert torch.equal(y[4, 6:16], layer.features(changed, seen)[4, 6:16])
    assert not torch.equal(y[4, :6], layer.features(changed, seen)[4, :6])
    layer(values, seen).sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in layer.parameters())


@pytest.mark.parametrize("view", BOUNDARY_VIEWS)
def test_fixed_order_manual_rolling_windows_and_no_access_to_any_other_column(view):
    values = [(i*401) % 107 for i in range(48)]
    rows = [values[i:i+12] for i in range(0, len(values), 12)]
    y = _features(view, rows)
    assert y.shape == (4, 36) and not y[:, 26:].any()
    for r, q in enumerate(rows):
        h = sum(q[-4:])
        for j in range(5):
            v = sum(q[j:j+4])
            ref = v * (2 if "_half_" in view else 1)
            assert y[r, 6+j] == 1 and y[r, 11+j].expm1().round() == v
            assert y[r, 16+j].item() == pytest.approx((h-ref)/(h+ref+1) if view != "boundary_windows" else 0.)
            assert y[r, 21+j].item() == int(view.endswith("_step") and h > ref)
    contaminated = torch.full((4, 12, 8), float("nan"))
    contaminated[:, :, 2] = torch.tensor(rows).float().log1p()
    assert torch.equal(y, Activity("qualified", 8, 0, view=view).features(contaminated, torch.ones(4, 12, 1)))
    with pytest.raises(ModelError):
        Activity("multi", 8, 0, view=view)


def _config(view):
    return parse_recipe(plans.boundary_proposal(DIR)["pair"]["pwm_" + view], path=None, tasks=("drop_50",)).model


@pytest.mark.parametrize("view", BOUNDARY_VIEWS)
def test_unchanged_backbone_chunks_roundtrip_and_readout_gradient(tmp_path, view):
    cfg = _config(view)
    metas, layout = pilot._geometry()
    fp = meta_fingerprint(metas[0])
    torch.manual_seed(17)
    x = _boundary_batch(10, layout)
    net = PanelNet(cfg, fp, plan=layout).eval()
    net.norm.fit_from_batches([x])
    net.norm.fit_bins_from_batches([x])
    other = PanelNet(replace(cfg, column_chunks=8, recompute_chunks=True), fp, plan=layout)
    other.load_state_dict(net.state_dict())
    checked = _check(net, other, x)
    assert checked["boundary_error"] < 1e-5 and checked["future_gradient"] == 0 and checked["prefix_unchanged"]
    parent = PanelNet(replace(cfg, pwm_volume="total"), fp, plan=layout).eval()
    match = parent.load_state_dict({k: v for k, v in net.state_dict().items() if k != "mix.signature"}, strict=False)
    assert match.missing_keys == ["mix.signature"] and not match.unexpected_keys
    assert torch.equal(net.body(net.input_stage(x)), parent.body(parent.input_stage(x)))
    assert not torch.equal(net(x), parent(x))
    save_model(net, tmp_path)
    copy = PanelNet(ModelConfig.from_json(cfg.to_json()), fp, plan=layout).eval()
    load_weights(copy, tmp_path)
    assert torch.equal(net(x), copy(x))
    with pytest.raises(ModelError, match="结构"):
        load_weights(parent, tmp_path)


def test_reject_combined_or_changed_design():
    cfg = _config("boundary_half_step")
    for bad in [dict(pwm_volume="boundary_auto"), dict(activity="off"), dict(pwm_align="all"),
                dict(pwm_window="delta", pwm_span=1), dict(pwm_causal=False), dict(pwm_state=True),
                dict(use_shortcut=True), dict(pwm_return="risk"), dict(pwm_grouping="balanced"),
                dict(pwm_field_projection="local"), dict(n_layers=2), dict(pwm_span=4)]:
        with pytest.raises(ConfigError):
            replace(cfg, **bad)
    with pytest.raises(schema.Blocked):
        probe(DIR, MAIN, boundary=True, rhythm=True)
    with pytest.raises(schema.Blocked):
        review(ROOT, [], boundary=True, projection=True)
    with pytest.raises(schema.Blocked):
        pilot.proposal(DIR, boundary=True, weekalign=True)


def test_plan_review_and_memory_use_the_same_frozen_primary(monkeypatch):
    monkeypatch.setattr(plans, "proposal", lambda code: plans.boundary_proposal(code/"recipes"))
    plan = pwm_training.proposal(ROOT)
    p = pilot.proposal(DIR, boundary=True)
    assert p["protocol"]["goal"]["primary"] == MAIN
    previous = plans.weekalign_proposal(DIR)
    assert plan == plans.boundary_proposal(DIR)
    assert plan["classes"]["order"] == ["joint_E", "joint_J", MAIN, BASE,
                                       *("pwm_" + v for v in BOUNDARY_VIEWS[1:])]
    assert plan["goal"]["primary"] == MAIN
    assert device_pool.plan_family(plan) == device_pool.plan_family(previous)
    assert device_pool.workload(plan) != device_pool.workload(previous)
    for name in ("joint_E", "joint_J", BASE):
        assert plan["pair"][name] == previous["pair"][name]
    for view in BOUNDARY_VIEWS:
        arm = "pwm_" + view
        cfg = plan["pair"][arm]
        assert cfg["model"] == dict(plan["pair"][BASE]["model"], pwm_volume=view)
        assert cfg["train"] == plan["pair"][BASE]["train"]
        assert p["shapes"][arm]["parameters"] == p["shapes"][BASE]["parameters"] == 111225
        assert p["shapes"][arm]["recipe_sha256"] == schema.digest(cfg)
    scope = dict(route="pwm-public-v1", dataset="yambda_5b", task="drop_50", train_ends=list(range(11, 20)),
                 evidence_sha256="2"*64, inputs_sha256="3"*64)
    job = pwm_training.proposal(ROOT, scope=scope)
    brief = research_memory.proposed(ROOT, scope)
    assert brief["proposal"] == schema.digest(job) and job["goal"]["primary"] == MAIN
    note = research_memory.window_note(ROOT, scope, brief["proposal"], [])
    spec = dict(design="boundary", primary=MAIN, proposal=brief["proposal"], memory=note)
    links = research_memory.window_links(ROOT / "doc" / "research", spec)
    assert links["matches"] > 0 and all(h["status"] == "transfer" for h in links["hits"])
    monkeypatch.setattr(plans, "BOUNDARY_PARENT", plans.WEEKPAIR_LEVEL)
    with pytest.raises(schema.Blocked):
        plans.proposal(ROOT)


def test_interaction_and_stop_on_one_paired_tie_only():
    plan = plans.boundary_proposal(DIR)
    rows = {(arm, seed): {"val_auc": .8 if arm == MAIN else .52-i*.01+j*.01,
                          "val_ap": .7 if arm == MAIN else .48-i*.02-j*.01}
            for i, arm in enumerate(plan["classes"]["order"]) for j, seed in enumerate(plan["goal"]["seeds"])}
    pairs = _paired(rows, plan["classes"]["contrasts"], plan["goal"]["seeds"])
    assert _boundary_decision(pairs)["action"] == "replicate"
    for k in ("val_auc", "val_ap"):
        expected = [x-y for x, y in zip(pairs["strict_half"][k]["per_seed"],
                                         pairs["strict_level"][k]["per_seed"], strict=True)]
        assert pairs["boundary_interaction"][k]["per_seed"] == pytest.approx(expected)
    for effect in ("strict_half", "sliding", "original", "position_step", "incumbent", "capacity"):
        values = pairs[effect]["val_ap"]["per_seed"]
        old, values[-1] = values[-1], 0.
        expect = "keep_control" if effect in ("incumbent", "capacity") else "stop_variant"
        assert _boundary_decision(pairs)["action"] == expect
        values[-1] = old
    pairs["strict_half"]["val_auc"]["per_seed"].pop()
    with pytest.raises(schema.Blocked):
        _boundary_decision(pairs)


def test_lone_window_memory_tracks_its_own_recipe(monkeypatch):
    """04 §4。相同末周也要重新检索，不能套用同源多窗配方或采用其他来源的旧对照。"""
    monkeypatch.setattr(plans, "proposal", lambda code: plans.boundary_proposal(code/"recipes"))
    source = ROOT/"doc"/"research"
    scope = dict(route="pwm-public-v1", dataset="vk_lsvd", task="drop_50", train_ends=[20],
                 evidence_sha256="2"*64, inputs_sha256="3"*64)
    proposal = plans.for_training_windows(plans.boundary_proposal(DIR), scope)
    sha = schema.digest(proposal)
    note = research_memory.window_note(ROOT, scope, sha, [], same_window_as="vc")
    spec = dict(design="boundary", primary=MAIN, proposal=sha, memory=note, same_window_as="vc")
    hits = research_memory.window_links(source, spec)["hits"]
    assert note["use"] == [] and hits and all(h["status"] == "transfer" for h in hits)
    assert all(not c["train"]["joint"] for c in proposal["pair"].values())
    for change, key, pairs in [({}, None, []), ({}, "y9", []), ({}, "vc", None), ({}, "vc", [["x", MAIN, BASE]]),
                               ({"train_ends": [19]}, "vc", []), ({"train_ends": [19, 20]}, "vc", []),
                               ({"dataset": "yambda_5b"}, "vc", [])]:
        diff = dict(scope, **change)
        digest = schema.digest(plans.for_training_windows(plans.boundary_proposal(DIR), diff))
        with pytest.raises(ValueError):
            research_memory.window_note(ROOT, diff, digest, pairs, same_window_as=key)
    with pytest.raises(ValueError):
        research_memory.window_links(source, dict(spec, memory=dict(note, use=None)))
    with pytest.raises(ValueError):
        research_memory.window_note(ROOT, scope, "a"*64, [], same_window_as="vc")
