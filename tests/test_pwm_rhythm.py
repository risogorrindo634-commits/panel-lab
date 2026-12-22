"""04 §2、§4。独立人工样本验证个人基准、波动尺度和训练盲区，不作为业务证据。"""

from dataclasses import replace
from pathlib import Path

import pytest

torch = pytest.importorskip("torch", reason="03 §2：活动变化对照需要张量运算")

from experiments.pwm import pilot
from experiments.pwm.bridge_probe import _batch, _check, probe
from experiments.pwm.bridge_review import _paired, _rhythm_decision, review
from launcher import device_pool, pwm_training
from model.activity import Activity, _rhythm
from model.config import ConfigError, ModelConfig, RHYTHM_VIEWS, parse_recipe
from model.errors import ModelError
from model.net import PanelNet, load_weights, save_model
from panel_io.meta import meta_fingerprint
from rsi import pwm_pilot as plans, schema
from tools import research_memory

ROOT = Path(__file__).resolve().parents[1]
MAIN, BASE = plans.RHYTHM_MAIN, plans.RHYTHM_PARENT
CONTROLS = tuple(plans.RHYTHM_CONTROLS)


@pytest.fixture(autouse=True)
def historical_plan(monkeypatch):
    """在原提案上复核历史对照，不把下一轮的配方或结果带回。"""
    monkeypatch.setattr(plans, "proposal", lambda code: plans.rhythm_proposal(code / "recipes"))


def test_proposal_routes_and_control_family_are_bound():
    plan = pwm_training.proposal(ROOT)
    before = plans.weekpair_proposal(ROOT / "recipes")
    p = pilot.proposal(ROOT / "recipes", rhythm=True)
    assert p["protocol"]["goal"] == plan["goal"]
    assert p["protocol"]["classes"] == plan["classes"]
    assert p["pilot"]["trials"] == 24 and p["pilot"]["test_queries"] == 0
    assert not p["training_authorized"] and not p["registrable"] and not p["promoted"]
    assert not plan["goal"]["promoted"] and plan["goal"]["primary"] == MAIN
    assert list(plan["pair"]) == plan["classes"]["order"] == ["joint_E", "joint_J", MAIN, BASE, *CONTROLS]
    assert device_pool.plan_family(plan) == device_pool.plan_family(before)
    assert device_pool.workload(plan) != device_pool.workload(before)
    for k in (*plans.BASELINES, BASE):
        assert plan["pair"][k] == before["pair"][k]
    sizes = set()
    for name, mode in zip((MAIN, *CONTROLS), RHYTHM_VIEWS, strict=True):
        cfg = plan["pair"][name]
        assert cfg["model"] == dict(plan["pair"][BASE]["model"], pwm_volume=mode)
        assert schema.digest(cfg) == p["shapes"][name]["recipe_sha256"]
        assert cfg["train"] == before["pair"][BASE]["train"]
        sizes.add(p["shapes"][name]["parameters"])
    assert sizes == {p["shapes"][BASE]["parameters"]}
    for run, args in ((review, [ROOT, []]), (probe, [ROOT / "recipes", MAIN])):
        with pytest.raises(schema.Blocked):
            run(*args, weekpair=True, rhythm=True)


def _logs(values):
    return torch.tensor(values, dtype=torch.float32).reshape(-1, 12, 1)


@pytest.mark.parametrize("mode", RHYTHM_VIEWS)
def test_prior_mean_and_scale_use_physical_weeks_only(mode):
    x = _logs([0, 1, 2, 3, 4, 2, 1, 0, 1, 1, 0, 1]).requires_grad_()
    v = torch.ones_like(x)
    diff, scale, keep, observed, zeros = _rhythm(x, v, mode)
    expected = 1 if mode.startswith("lag") else 2.5
    if mode.endswith("_scaled"):
        expected /= 1.5
    assert diff[0, 0].item() == pytest.approx(0 if mode == "context" else expected)
    assert scale[0, 0].exp().item() == pytest.approx(2.25)
    assert keep.all() and observed.tolist() == [[1, 1, 1]]
    assert zeros.tolist() == [[0.25, 0.25, 0.25]]
    if mode != "context":
        grad, = torch.autograd.grad(diff[0, 0], x)
        assert grad[:, 4].abs().sum() > 0 and grad[:, 5:].count_nonzero() == 0
    v[:, 1] = 0
    v[:, 6] = 0
    with_gap = _rhythm(x, v, mode)
    assert with_gap[2][0, 0] == 1 and with_gap[2][0, 2:4].count_nonzero() == 0
    assert with_gap[3][0, 0] == 0.75 and with_gap[4][0, 0].item() == pytest.approx(1/3)
    # 最前面的 0 已出窗，第 2 个位置的有效计数不能穿过空缺向更早的周补位。
    assert with_gap[1][0, 1].exp().item() == pytest.approx(1 + 2/3)
    v[:, :3] = 0
    assert _rhythm(x, v, mode)[2][0, 0] == 0


def test_counterexample_equal_log_mean_and_last_value_different_volatility():
    # 这里直接构造对数输入。两条历史的上一周、本周和前四周对数均值相同，波动不同。
    x = _logs([1, 1, 1, 1, 2, 1, 1, 1, 1, 1, 1, 1,
               0, 1, 2, 1, 2, 1, 1, 1, 1, 1, 1, 1])
    visible = torch.ones_like(x)
    raw = _rhythm(x, visible, "local_plain")[0]
    corrected = _rhythm(x, visible, "local_scaled")[0]
    assert raw[0, 0] == raw[1, 0] == 1
    assert corrected[0, 0] > corrected[1, 0] > 0


@pytest.mark.parametrize("mode", RHYTHM_VIEWS)
def test_hidden_padding_zero_users_and_equal_readout_width(mode):
    layer = Activity("qualified", 16, 0, view=mode).eval()
    baseline = Activity("qualified", 16, 0, view="total").eval()
    x = torch.rand(4, 12, 9)
    v = torch.ones(4, 12, 1)
    x[:2].zero_()
    v[0] = 0
    v[2, 3:5] = 0
    clean = layer.features(x, v)
    assert clean.shape == (4, 36)
    assert torch.equal(clean[:, :6], baseline.features(x, v)[:, :6])
    assert clean[0].count_nonzero() == 0 and clean[1].count_nonzero() > 0
    x[2, 3:5] = float("nan")
    x[3, :, 3:] += 1000
    assert torch.equal(clean, layer.features(x, v))
    y = layer(x, v)
    assert torch.isfinite(y).all()
    y.sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in layer.parameters())


def test_backbone_chunking_weight_reload_and_scope(tmp_path):
    metas, layout = pilot._geometry()
    fp = meta_fingerprint(metas[0])
    plan = plans.proposal(ROOT)
    cfg = parse_recipe(plan["pair"][MAIN], path=None, tasks=("drop_50",)).model
    for bad in [dict(pwm_volume="unknown"), dict(pwm_window="delta", pwm_span=1), dict(activity="off"),
                dict(pwm_state=True), dict(pwm_causal=False), dict(use_shortcut=True)]:
        with pytest.raises(ConfigError):
            replace(cfg, **bad)
    torch.manual_seed(43)
    sample = _batch(6, layout)
    net = PanelNet(cfg, fp, plan=layout).eval()
    net.norm.fit_from_batches([sample])
    net.norm.fit_bins_from_batches([sample])
    other = PanelNet(replace(cfg, column_chunks=8, recompute_chunks=True), fp, plan=layout)
    other.load_state_dict(net.state_dict())
    checks = _check(net, other, sample)
    assert checks["future_gradient"] == 0 and checks["prefix_unchanged"]
    net.eval()
    parent = PanelNet(replace(cfg, pwm_volume="total"), fp, plan=layout).eval()
    # 参数匹配时保留父网络自己的结构签名。整份拷贝会连同被检查的身份一起换掉。
    match = parent.load_state_dict({k: v for k, v in net.state_dict().items()
                                    if k != "mix.signature"}, strict=False)
    assert match.missing_keys == ["mix.signature"] and not match.unexpected_keys
    assert torch.equal(net.body(net.input_stage(sample)), parent.body(parent.input_stage(sample)))
    assert not torch.equal(net(sample), parent(sample))
    save_model(net, tmp_path)
    copy = PanelNet(ModelConfig.from_json(cfg.to_json()), fp, plan=layout).eval()
    load_weights(copy, tmp_path)
    assert torch.equal(net(sample), copy(sample))
    with pytest.raises(ModelError, match="结构"):
        load_weights(parent, tmp_path)


def test_paired_effects_preserve_seeds():
    p = plans.proposal(ROOT)
    scores = {k: i for i, k in enumerate(p["pair"])}
    rows = {}
    for j, seed in enumerate(p["goal"]["seeds"]):
        for k, base in scores.items():
            v = (base + (j if k == MAIN else 0)) / 32
            rows[k, seed] = dict(val_auc=v, val_ap=1-v)
    interaction = _paired(rows, p["classes"]["contrasts"], p["goal"]["seeds"])["rhythm_interaction"]
    assert interaction["val_auc"]["per_seed"] == [(2 - 4 - 5 + 6 + j)/32 for j in range(3)]
    assert interaction["val_ap"]["mean"] == 0


def test_initial_recall_never_invents_a_result_for_a_new_mechanism():
    scope = dict(route="pwm-public-v1", dataset="yambda_5b", task="drop_50", train_ends=list(range(11, 20)),
                 evidence_sha256="2"*64, inputs_sha256="3"*64)
    p = pwm_training.proposal(ROOT, scope=scope)
    brief = research_memory.proposed(ROOT, scope)
    assert brief["proposal"] == schema.digest(p) and brief["reminders"]
    note = research_memory.window_note(ROOT, scope, brief["proposal"], [])
    spec = dict(design="rhythm", primary=MAIN, proposal=brief["proposal"], memory=note)
    hits = research_memory.window_links(ROOT / "doc" / "research", spec)
    assert all(hit["key"] != "rhythm" for hit in hits["hits"])
    assert len(hits["hits"]) == len(brief["reminders"])
    with pytest.raises(ValueError):
        research_memory.window_note(ROOT, scope, brief["proposal"], historical_weekpair=True)
    with pytest.raises(ValueError):
        research_memory.window_note(ROOT, scope, brief["proposal"], [["weekpair", MAIN, BASE]])


def _evidence():
    names = ("original", "innovation", "adaptive", "center", "incumbent", "capacity")
    return {k: {metric: {"per_seed": [0.0001, 0.002, 0.003]} for metric in ("val_auc", "val_ap")}
            for k in names}


@pytest.mark.parametrize("effect", ["original", "adaptive", "innovation", "center", "incumbent", "capacity"])
def test_no_replacing_a_paired_result_by_a_positive_average(effect):
    paired = _evidence()
    allow = _rhythm_decision(paired)
    assert allow["action"] == "replicate" and not allow["registrable"] and allow["test_queries"] == 0
    assert not allow["training_authorized"] and not allow["promoted"]
    for value in (0, -0.00001):
        paired[effect]["val_ap"]["per_seed"][0] = value
        result = _rhythm_decision(paired)
        assert result["signs"][effect] == "mixed"
        if effect in ("incumbent", "capacity"):
            assert result["action"] == "keep_control"
        else:
            assert result["unmet"] == [effect] and result["action"] == "stop_variant"
    for metric in paired[effect].values():
        metric["per_seed"] = [-0.1, -0.05, -0.03]
    assert _rhythm_decision(paired)["signs"][effect] == "negative"
    paired[effect]["val_auc"]["per_seed"].pop()
    with pytest.raises(schema.Blocked):
        _rhythm_decision(paired)
