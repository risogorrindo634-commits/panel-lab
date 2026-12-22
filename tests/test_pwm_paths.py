"""01 §9、04 §4。检验两个历史来源能否独立关闭，跨周等权是否严格因果。"""
from dataclasses import replace
from pathlib import Path

import pytest

torch = pytest.importorskip("torch", reason="03 §2：时间通路需要张量运算")

from experiments.pwm import pilot
from experiments.pwm.bridge_probe import _batch, _check, probe
from experiments.pwm.bridge_review import review
from launcher import device_pool
from model.config import ConfigError, ModelConfig, parse_recipe
from model.errors import ModelError
from model.net import PanelNet, load_weights, save_model
from model.pwm import _Attention
from panel_io.meta import meta_fingerprint
from rsi import pwm_pilot, schema


ROOT = Path(__file__).resolve().parents[1]
MODES = ("flat", "self", "learn_point", "flat_point", "self_point")


def test_uniform_uses_only_visible_prefix_and_ignores_keys():
    torch.manual_seed(43)
    attn = _Attention(ModelConfig(d_model=8, n_heads=2), uniform=True).eval()
    x = torch.randn(4, 9, 8)
    val = torch.randn_like(x, requires_grad=True)
    blocked = torch.triu(torch.ones(9, 9, dtype=torch.bool), diagonal=1)
    score = attn(x, blocked, values=val)
    v = attn.qkv(attn.norm(val))[..., 16:]
    expected = torch.stack([v[:, :i + 1].mean(1) for i in range(9)], dim=1)
    torch.testing.assert_close(score, attn.proj(expected))
    assert torch.equal(attn(-x, blocked, values=val), score)
    score[:, 5].square().sum().backward()
    assert val.grad[:, :6].abs().sum() > 0 and val.grad[:, 6:].count_nonzero() == 0
    assert not attn.qkv.weight.grad[:16].count_nonzero() and attn.qkv.weight.grad[16:].count_nonzero()


def _setup(mode, *, axis="off", volume=False):
    metas, plan = pilot._geometry()
    cfg = pwm_pilot.paths_proposal(ROOT / "recipes")["pair"]["pwm_paths_flat"]
    parsed = parse_recipe(cfg, path=None, tasks=("drop_50",)).model
    torch.manual_seed(29)
    m = replace(parsed, pwm_paths=mode, pwm_axis=axis, activity="qualified" if volume else "off",
                pwm_volume="full" if volume else "off")
    net = PanelNet(m, meta_fingerprint(metas[0]), plan=plan)
    fit = _batch(11, plan)
    fit = fit._replace(numeric=net.numeric_columns(fit.numeric))
    net.norm.fit_from_batches([fit])
    net.norm.fit_bins_from_batches([fit])
    return net.eval(), _batch(7, plan)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("axis,volume", [("off", False), ("off", True), ("linked", True)])
def test_two_time_paths_are_independent(mode, axis, volume, tmp_path):
    m, b = _setup(mode, axis=axis, volume=volume)
    assert m.mix.audit()["paths"] == mode
    other = PanelNet(replace(m.cfg, column_chunks=8, recompute_chunks=True), m.meta_fingerprint, plan=m.plan)
    other.load_state_dict(m.state_dict())
    check = _check(m, other, b)
    assert check["body_history_visible"] == (not mode.startswith("self"))
    assert check["column_history_visible"] == (not mode.endswith("_point"))
    assert check["prefix_unchanged"] and check["future_gradient"] == 0
    altered = b.numeric.clone()
    altered[:, :-1] = 1 - altered[:, :-1]
    alt = b._replace(numeric=altered)
    # 只查本周状态。锚点最终读出仍包含跨周池化，不应把整网说成只看当周。
    same = torch.equal(m.body(m.input_stage(b))[:, -1], m.body(m.input_stage(alt))[:, -1])
    assert same == (mode == "self_point")
    assert not torch.equal(m(b), m(alt))
    save_model(m, tmp_path)
    reload = PanelNet(ModelConfig.from_json(m.cfg.to_json()), m.meta_fingerprint, plan=m.plan).eval()
    load_weights(reload, tmp_path)
    assert torch.equal(m(b), reload(b))
    # 五个模型权重数量和形状完全相同。配方不同时不能借用权重。
    wrong = replace(m.cfg, pwm_paths="flat" if mode != "flat" else "self")
    with pytest.raises(ModelError, match="结构"):
        load_weights(PanelNet(wrong, m.meta_fingerprint, plan=m.plan), tmp_path)


def test_point_only_reuses_current_tap_and_keeps_column_nonlinearity():
    """原因果卷积只允许访问当前位置时，与把每一周独立送入单期卷积等价。"""
    original, b = _setup("off")
    point, _ = _setup("learn_point")
    assert original.n_params == point.n_params
    # 只看逐列时间层，固定初值后把早于当期的位置权重清零，直接走原始多期前向。
    with torch.no_grad():
        for dw in original.enc.temporal.depthwise:
            dw.weight[:, :, :-1].zero_()
    torch.testing.assert_close(original.input_stage(b), point.input_stage(b), atol=1e-6, rtol=1e-6)
    point.input_stage(b).square().sum().backward()
    for dw in point.enc.temporal.depthwise:
        assert not dw.weight.grad[:, :, :-1].count_nonzero()
        assert dw.weight.grad[:, :, -1].count_nonzero()


@pytest.mark.parametrize("kw", [
    dict(pwm_paths="bad"), dict(pwm_paths=False), dict(pwm_state=True), dict(pwm="block"),
    dict(pwm="local"), dict(pwm_causal=False), dict(use_shortcut=True), dict(kernel=1),
    dict(kernel=2), dict(enc_layers=0), dict(pwm_window="level", pwm_span=1),
    dict(pwm_memory="fs"), dict(pwm_match="recent"), dict(pwm_change="field", pwm_lags=1),
    dict(pwm_volume="sorted", activity="qualified"),
])
def test_forbid_other_sources_of_history(kw):
    config = ModelConfig(pwm="factored", pwm_state=False, use_shortcut=False, pwm_paths="flat")
    assert "pwm_paths" not in replace(config, pwm_paths="off").to_json()
    with pytest.raises(ConfigError):
        replace(config, **kw)


def test_paths_binding_and_counterexamples():
    v = pwm_pilot.paths_proposal(ROOT / "recipes")
    q = pilot.proposal(ROOT / "recipes", paths=True)
    old = pwm_pilot.volume_proposal(ROOT / "recipes")
    assert q["protocol"]["classes"] == v["classes"] and q["protocol"]["goal"] == v["goal"]
    assert q["pilot"]["trials"] == 24 and q["pilot"]["test_queries"] == 0
    assert not q["training_authorized"] and not q["registrable"]
    assert device_pool.plan_family(v) == device_pool.plan_family(old)
    assert device_pool.workload(v) != device_pool.workload(old)
    assert device_pool.job_hours(v, 7199) == 48
    pair, base = v["pair"], pwm_pilot.PATHS_PARENT
    names = ["pwm_paths_" + k for k in MODES]
    assert list(pair) == v["classes"]["order"] == ["joint_E", "joint_J", names[0], base, *names[1:]]
    for k in ("joint_E", "joint_J", base):
        assert pair[k] == old["pair"][k]
    assert all(m["train"] == pair[base]["train"] for m in pair.values())
    assert len({schema.digest(m["model"]) for m in pair.values()}) == 8
    for mode, name in zip(MODES, names, strict=True):
        assert pair[name]["model"] == dict(pair[base]["model"], pwm_paths=mode)
        assert q["shapes"][name]["parameters"] == q["shapes"][base]["parameters"]
        assert q["shapes"][name]["recipe_sha256"] == schema.digest(pair[name])
    with pytest.raises(schema.Blocked):
        pilot.proposal(ROOT / "recipes", volume=True, axis=True)
    with pytest.raises(schema.Blocked):
        probe(ROOT / "recipes", names[0], volume=True)
    with pytest.raises(schema.Blocked):
        review(ROOT, [], paths=True, volume=True)
