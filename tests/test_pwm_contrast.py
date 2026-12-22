"""01 §9、04 §4。跨周差分只取可见前缀，控制两段归一化、选周和加减号。"""
from dataclasses import replace
from pathlib import Path

import pytest

torch = pytest.importorskip("torch", reason="03 §2：注意力对照需要张量运算")

from experiments.pwm import pilot
from experiments.pwm.bridge_probe import _batch, _check, probe
from experiments.pwm.bridge_review import review
from launcher import device_pool
from model.config import ConfigError, ModelConfig, parse_recipe
from model.errors import ModelError
from model.net import PanelNet, load_weights, save_model
from model.pwm import _TemporalContrast
from panel_io.meta import meta_fingerprint
from rsi import pwm_pilot, schema


ROOT = Path(__file__).resolve().parents[1]
MODES = ("learn_delta", "learn_mean", "fixed_delta", "fixed_mean", "spaced")


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("periods", [5, 12, 17])
def test_reference_on_nonuniform_logits_and_rectangular_prefix(mode, periods):
    """独立枚举每行的两个集合，含最短合法历史和非十二周输入。"""
    torch.manual_seed(17)
    transform = _TemporalContrast(periods, mode)
    scores = torch.randn(3, 4, periods, periods, requires_grad=True)
    blocked = torch.ones(periods, periods, dtype=torch.bool).triu(1)
    initial = torch.softmax(scores.masked_fill(blocked, float("-inf")), -1)
    w = transform(scores, initial)
    assert torch.isfinite(w).all() and w.triu(1).count_nonzero() == 0
    assert torch.equal(w[:, :2], initial[:, :2]) and torch.equal(w[:, :, :4], initial[:, :, :4])
    expected = torch.zeros_like(w[:, 2:, 4:])
    sign = 1 if mode.endswith("mean") else -1
    for row in range(4, periods):
        a = [0, row // 3, 2 * row // 3, row] if mode == "spaced" else list(range(row - 3, row + 1))
        b = sorted(set(range(row + 1)) - set(a))
        for indices, factor in ((a, 0.5), (b, 0.5 * sign)):
            region = scores[:, 2:, row, indices].detach()
            weights = (torch.full_like(region, 1 / len(indices)) if mode.startswith("fixed")
                       else torch.softmax(region, -1))
            expected[:, :, row - 4, indices] = weights * factor
    torch.testing.assert_close(w[:, 2:, 4:], expected)
    torch.testing.assert_close(w.abs().sum(-1), torch.ones_like(w[..., 0]))
    # 丢弃前的时间算子对常量的响应必须等于 0 或 1。
    value = torch.ones(3, 4, periods, 3)
    result = (w @ value)[:, 2:, 4:]
    torch.testing.assert_close(result, torch.full_like(result, (1 + sign) / 2), atol=1e-6, rtol=0.)
    w[0, 2, 4, 2].backward()
    assert scores.grad[:, :, :, 5:].count_nonzero() == 0
    assert bool(scores.grad.count_nonzero()) == (not mode.startswith("fixed"))


def test_signed_difference_distinguishes_shock_from_stationary_mean():
    """同样的八周均值，一人前高后低，一人不变。只有有符号的比较产生差别。"""
    zero = torch.zeros(2, 4, 8, 8)
    ordinary = torch.softmax(zero.masked_fill(torch.ones(8, 8, dtype=torch.bool).triu(1), -torch.inf), -1)
    x = torch.ones(2, 4, 8, 1)
    x[1, :, :4] = 2.
    x[1, :, 4:] = 0.
    out = {mode: (_TemporalContrast(8, mode)(zero, ordinary) @ x)[:, :, -1, 0] for mode in MODES}
    assert torch.equal(out["learn_mean"], torch.ones(2, 4))
    assert torch.equal(out["learn_delta"], torch.tensor([[1., 1., 0., 0.], [1., 1., -1., -1.]]))


def _net(mode, axis, volume, paths):
    metas, plan = pilot._geometry()
    raw = pwm_pilot.contrast_proposal(ROOT / "recipes")["pair"][pwm_pilot.CONTRAST_MAIN]
    cfg = parse_recipe(raw, path=None, tasks=("drop_50",)).model
    torch.manual_seed(29)
    cfg = replace(cfg, pwm_axis=axis, pwm_contrast=mode, pwm_paths=paths, pwm_volume=volume,
                  activity="qualified" if volume == "full" else "off")
    net = PanelNet(cfg, meta_fingerprint(metas[0]), plan=plan)
    ref = _batch(10, plan)
    ref = ref._replace(numeric=net.numeric_columns(ref.numeric))
    net.norm.fit_from_batches([ref])
    net.norm.fit_bins_from_batches([ref])
    return net.eval(), _batch(7, plan)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("axis,volume,paths", [
    ("off", "off", "off"), ("off", "full", "off"), ("linked", "full", "flat"), ("off", "off", "flat"),
])
def test_extremes_reload_and_temporal_causality(mode, axis, volume, paths, tmp_path):
    net, b = _net(mode, axis, volume, paths)
    assert net.mix.audit()["contrast"] == mode
    first = net.body.blocks[0]
    assert first.field.contrast is None and first.bridge.contrast is not None
    other = PanelNet(replace(net.cfg, column_chunks=8, recompute_chunks=True), net.meta_fingerprint, plan=net.plan)
    other.load_state_dict(net.state_dict())
    checked = _check(net, other, b)
    assert checked["prefix_unchanged"] and checked["future_gradient"] == 0
    assert checked["contrast_error"] < 1e-5 and checked["body_history_visible"]
    silent = b._replace(numeric=torch.zeros_like(b.numeric), present=torch.zeros_like(b.present))
    assert torch.isfinite(net(silent)).all()
    # 前四周沿用原始权重，第五周起必须有实际差异，不能只把新名称写进配方。
    original, _ = _net("off", axis, volume, paths)
    # 两次构造用相同种子。整份复制会把原模型自己的结构签名也覆盖掉。
    assert not torch.equal(original.mix.signature, net.mix.signature)
    for left, right in zip(net.parameters(), original.parameters(), strict=True):
        assert torch.equal(left, right)
    before, after = (n.body(n.input_stage(b)) for n in (original, net))
    assert torch.equal(before[:, :4], after[:, :4]) and not torch.equal(before[:, 4:], after[:, 4:])
    save_model(net, tmp_path)
    fresh = PanelNet(ModelConfig.from_json(net.cfg.to_json()), net.meta_fingerprint, plan=net.plan).eval()
    load_weights(fresh, tmp_path)
    assert torch.equal(net(b), fresh(b))
    with pytest.raises(ModelError, match="结构"):
        load_weights(original, tmp_path)
    other_mode = "learn_mean" if mode != "learn_mean" else "learn_delta"
    with pytest.raises(ModelError, match="结构"):
        load_weights(PanelNet(replace(net.cfg, pwm_contrast=other_mode), net.meta_fingerprint, plan=net.plan), tmp_path)


@pytest.mark.parametrize("kw", [
    dict(n_heads=1), dict(n_heads=3), dict(n_heads=True), dict(pwm="block"), dict(pwm_state=True),
    dict(pwm="local"), dict(pwm_causal=False), dict(pwm_axis="weights"), dict(pwm_paths="self"),
    dict(pwm_volume="profile", activity="qualified"), dict(pwm_contrast=False),
    dict(pwm_contrast="fixed"), dict(use_shortcut=True),
])
def test_incompatible_attention(kw):
    c = ModelConfig(pwm="factored", pwm_contrast="learn_delta", pwm_state=False, use_shortcut=False)
    assert "pwm_contrast" not in replace(c, pwm_contrast="off").to_json()
    with pytest.raises(ConfigError):
        replace(c, **kw)
    with pytest.raises(ModelError, match="五周"):
        _TemporalContrast(4, "learn_mean")


def test_contrast_binding_and_controls():
    v = pwm_pilot.contrast_proposal(ROOT / "recipes")
    q = pilot.proposal(ROOT / "recipes", contrast=True)
    old = pwm_pilot.paths_proposal(ROOT / "recipes")
    assert q["protocol"]["classes"] == v["classes"] and q["protocol"]["goal"] == v["goal"]
    assert q["pilot"]["trials"] == 24 and q["pilot"]["test_queries"] == 0
    assert not q["training_authorized"] and not q["registrable"]
    assert device_pool.plan_family(v) == device_pool.plan_family(old)
    assert device_pool.workload(v) != device_pool.workload(old)
    assert device_pool.job_hours(v, 7199) == 48
    pair, base = v["pair"], pwm_pilot.CONTRAST_PARENT
    names = ["pwm_contrast_" + k for k in MODES]
    assert list(pair) == v["classes"]["order"] == ["joint_E", "joint_J", names[0], base, *names[1:]]
    for k in ("joint_E", "joint_J", base):
        assert pair[k] == old["pair"][k]
    assert all(m["train"] == pair[base]["train"] for m in pair.values())
    assert len({schema.digest(m["model"]) for m in pair.values()}) == 8
    for mode, name in zip(MODES, names, strict=True):
        assert pair[name]["model"] == dict(pair[base]["model"], pwm_contrast=mode)
        assert q["shapes"][name]["parameters"] == q["shapes"][base]["parameters"]
        assert q["shapes"][name]["recipe_sha256"] == schema.digest(pair[name])
        cost = q["shapes"][name]["cost"]
        assert cost["body_macs_per_user"] == q["shapes"][base]["cost"]["body_macs_per_user"]
        assert cost["extra_softmax_cells_per_layer"] == 512 * 4 * 12 ** 2 * (10 if pair[base]["model"].get("pwm_axis") == "linked" else 1)
    with pytest.raises(schema.Blocked):
        pilot.proposal(ROOT / "recipes", volume=True, paths=True)
    with pytest.raises(schema.Blocked):
        probe(ROOT / "recipes", names[0], paths=True)
    with pytest.raises(schema.Blocked):
        review(ROOT, [], contrast=True, paths=True)
