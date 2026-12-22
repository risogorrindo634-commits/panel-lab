"""04 §2、§4。计数与一周表征的受监督交叉对照。重用两个已登记的独立分支。"""
from dataclasses import replace
from pathlib import Path

import pytest

torch = pytest.importorskip("torch", reason="03 §2：需验证两个输入通道的前向与梯度")

from experiments.pwm import pilot
from experiments.pwm.bridge_probe import _batch, _check, probe
from experiments.pwm.bridge_review import _paired, review
from launcher import device_pool
from model.config import ModelConfig, parse_recipe
from model.errors import ModelError
from model.net import PanelNet, load_weights, save_model
from panel_io.meta import meta_fingerprint
from rsi import pwm_pilot as plans, schema


ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / "recipes"
VD, VA, AV = plans.WEEKPAIR_MAIN, plans.WEEKPAIR_LEVEL, plans.WEEKPAIR_PARENT
D, A, N = "pwm_delta1", "pwm_level1", "pwm_mean"


def test_crossed_pair_preserves_old_recipes_and_parameter_differences():
    # 历史提案必须仍可原样复算。当前执行入口单独在活动波动试验中验证。
    plan = plans.weekpair_proposal(DIR)
    q = pilot.proposal(DIR, weekpair=True)
    assert q["protocol"]["goal"] == plan["goal"] and q["protocol"]["classes"] == plan["classes"]
    assert q["pilot"]["trials"] == 24 and q["pilot"]["test_queries"] == 0
    assert not q["training_authorized"] and not q["registrable"] and not q["promoted"]
    pair = plan["pair"]
    assert list(pair) == plan["classes"]["order"] == ["joint_E", "joint_J", VD, AV, N, D, A, VA]
    assert list(pair) == plan["classes"]["main"] + list(plan["classes"]["controls"])
    assert plan["goal"]["primary"] == VD
    for study, replay in ((plans.window_proposal, [N, D, A]), (plans.volume_proposal, [N, AV]),
                          (plans.refine_proposal, [])):
        old = study(DIR)
        assert device_pool.plan_family(plan) == device_pool.plan_family(old)
        assert device_pool.workload(plan) != device_pool.workload(old)
        for k in ["joint_E", "joint_J", *replay]:
            assert pair[k] == old["pair"][k]
    assert all(model["train"] == pair[AV]["train"] for model in pair.values())
    for arm, ref in ((VD, D), (VA, A)):
        assert pair[arm]["model"] == dict(pair[ref]["model"], pwm_volume="total", activity="qualified")
        assert q["shapes"][arm]["recipe_sha256"] == schema.digest(pair[arm])
    sizes = {k: v["parameters"] for k, v in q["shapes"].items()}
    assert sizes[VD] == sizes[VA] and sizes[D] == sizes[A] and sizes[AV] > sizes[N]
    assert sizes[VD] - sizes[AV] == sizes[D] - sizes[N] > 0
    assert len({schema.digest(m["model"]) for m in pair.values()}) == 8


@pytest.mark.parametrize("bad", ["volume", "history", "train", "span", "population"])
def test_no_substitution_in_either_lineage(monkeypatch, bad):
    volume, windows = plans.volume_proposal(DIR), plans.window_proposal(DIR)
    if bad == "volume":
        volume["pair"][AV]["model"]["pwm_volume"] = "profile"
    elif bad == "history":
        windows["pair"][N]["model"]["pwm_state"] = True
    elif bad == "train":
        windows["pair"][D]["train"]["epochs"] += 1
    elif bad == "span":
        windows["pair"][A]["model"]["pwm_span"] = 4
    else:
        volume["goal"]["train_ends"] = [11]
    monkeypatch.setattr(plans, "volume_proposal", lambda _: volume)
    monkeypatch.setattr(plans, "window_proposal", lambda _: windows)
    with pytest.raises(schema.Blocked):
        plans.proposal(ROOT)
    with pytest.raises(schema.Blocked):
        pilot.proposal(DIR, refine=True, contrast=True)
    with pytest.raises(schema.Blocked):
        probe(DIR, VD, weekpair=True, volume=True)
    with pytest.raises(schema.Blocked):
        review(ROOT, [], weekpair=True, windows=True)


def test_interaction_is_paired_before_aggregation():
    q = plans.weekpair_proposal(DIR)
    rows = {}
    values = {VD: 40, D: 7, N: 3, AV: 10, VA: 20, A: 6, "joint_E": 30, "joint_J": 29}
    for i, seed in enumerate(q["goal"]["seeds"]):
        for arm, value in values.items():
            n = value + (i if arm == VD else 0)
            rows[arm, seed] = dict(val_auc=n / 64, val_ap=(60 - n) / 64)
    contrasts = _paired(rows, q["classes"]["contrasts"], q["goal"]["seeds"])
    for key, diffs in (("delta", [26, 27, 28]), ("level", [7, 7, 7]), ("change", [19, 20, 21])):
        diff = contrasts[key + "_interaction"]
        assert diff["val_auc"]["per_seed"] == [v / 64 for v in diffs]
        assert diff["val_ap"]["per_seed"] == [-v / 64 for v in diffs]


@pytest.mark.parametrize("arm,mode", [(VD, "delta"), (VA, "level")])
def test_identity_at_initialization_chunking_and_readout_isolation(tmp_path, arm, mode):
    metas, layout = pilot._geometry()
    pair = plans.weekpair_proposal(DIR)["pair"]
    fingerprint = meta_fingerprint(metas[0])
    torch.manual_seed(29)
    x = _batch(6, layout)

    def build(name):
        cfg = parse_recipe(pair[name], path=None, tasks=("drop_50",)).model
        torch.manual_seed(43)
        net = PanelNet(cfg, fingerprint, plan=layout).eval()
        ref = x._replace(numeric=net.numeric_columns(x.numeric))
        net.norm.fit_from_batches([ref])
        net.norm.fit_bins_from_batches([ref])
        return net

    net, parent = build(arm), build(AV)
    assert torch.equal(net(x), parent(x))
    assert net.mix.audit() == dict(parent.mix.audit(), window=mode, span=1)
    assert net.activity is not None
    net(x).sum().backward()
    assert net.mix.window.weight.grad.count_nonzero() and net.activity.project[0].weight.grad.count_nonzero()
    with torch.no_grad():
        net.mix.window.weight.normal_(std=0.1)
    state = net.body(net.input_stage(x))
    expected = net(x)
    assert torch.isfinite(expected).all() and not torch.equal(expected, parent(x))
    # 01 §9：末端累计读出不会回写到任意一期的状态编码。
    with torch.no_grad():
        net.activity.project[-1].bias.add_(0.25)
    assert torch.equal(state, net.body(net.input_stage(x)))
    assert not torch.equal(expected, net(x))
    other = PanelNet(replace(net.cfg, column_chunks=8, recompute_chunks=True), fingerprint, plan=layout)
    other.load_state_dict(net.state_dict())
    checks = _check(net, other, x)
    assert checks["future_gradient"] == 0 and checks["prefix_unchanged"]
    save_model(net, tmp_path)
    loaded = PanelNet(ModelConfig.from_json(net.cfg.to_json()), fingerprint, plan=layout).eval()
    load_weights(loaded, tmp_path)
    assert torch.equal(net(x), loaded(x))
    with pytest.raises(ModelError, match="结构"):
        load_weights(build(VA if arm == VD else VD), tmp_path)
    with pytest.raises(ModelError, match="结构"):
        load_weights(PanelNet(replace(net.cfg, pwm_volume="profile"), fingerprint, plan=layout), tmp_path)


def test_difference_uses_two_observed_weeks_and_keeps_missing_distinct():
    metas, layout = pilot._geometry()
    pair = plans.weekpair_proposal(DIR)["pair"]
    p = layout.n_periods
    val = torch.zeros(1, p, 1)
    val[:, :4, 0] = torch.tensor([1., 3., 0., -2.])
    seen = torch.ones(1, p, 1)
    seen[:, 1] = 0

    def feature(name, presence):
        cfg = parse_recipe(pair[name], path=None, tasks=("drop_50",)).model
        net = PanelNet(cfg, meta_fingerprint(metas[0]), plan=layout)
        return net.mix.window.features(val, presence)

    d, a = feature(VD, seen), feature(VA, seen)
    mask = (d[..., 2] * d[..., 3]).bool()
    assert torch.equal(d[..., 0], a[..., 0]) and torch.equal(d[..., 2:], a[..., 2:])
    assert torch.equal(d[..., 1][mask], (a[..., 0] - a[..., 1])[mask])
    assert torch.equal(d[..., 1][~mask], a[..., 1][~mask])
    assert d[0, 1, 0, 0] == d[0, 2, 0, 0] == 0 and d[0, 1, 0, 2] != d[0, 2, 0, 2]
    assert not feature(VD, torch.zeros_like(seen)).count_nonzero()
