"""01 §9、04 §4。复核两次共享同一块，重算只影响第二次同期注意力。"""
from dataclasses import replace
from pathlib import Path

import pytest

torch = pytest.importorskip("torch", reason="03 §2：二次字段注意力需要张量运算")

from experiments.pwm import pilot
from experiments.pwm.bridge_probe import _batch, _check, probe
from experiments.pwm.bridge_review import review
from launcher import device_pool
from model.config import ConfigError, ModelConfig, parse_recipe
from model.errors import ModelError
from model.net import PanelNet, load_weights, save_model
from model.pwm import PwmBody
from panel_io.meta import meta_fingerprint
from rsi import pwm_pilot, schema


ROOT = Path(__file__).resolve().parents[1]
MODES = ("both", "keys", "values", "neither", "global")


def _net(mode, axis, volume, paths, delta):
    metas, plan = pilot._geometry()
    raw = pwm_pilot.refine_proposal(ROOT / "recipes")["pair"][pwm_pilot.REFINE_MAIN]
    cfg = parse_recipe(raw, path=None, tasks=("drop_50",)).model
    torch.manual_seed(17)
    cfg = replace(cfg, pwm_axis=axis, pwm_contrast=delta, pwm_paths=paths, pwm_volume=volume,
                  activity="qualified" if volume == "full" else "off", pwm_refine=mode)
    net = PanelNet(cfg, meta_fingerprint(metas[0]), plan=plan)
    b = _batch(9, plan)
    ref = b._replace(numeric=net.numeric_columns(b.numeric))
    net.norm.fit_from_batches([ref])
    net.norm.fit_bins_from_batches([ref])
    return net.eval(), _batch(7, plan)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("axis,volume,paths,delta", [
    ("off", "off", "off", "off"), ("off", "full", "off", "off"), ("linked", "full", "flat", "learn_delta"),
    ("off", "off", "flat", "off"), ("off", "off", "off", "learn_delta"),
])
def test_second_pass_formula_depth_gradient_and_reload(mode, axis, volume, paths, delta, tmp_path):
    m, b = _net(mode, axis, volume, paths, delta)
    plain, _ = _net("off", axis, volume, paths, delta)
    assert m.mix.audit()["refine"] == mode
    assert m.n_params == plain.n_params and len(m.body.blocks) == 1
    assert list(m.state_dict()) == list(plain.state_dict())
    assert m.body.cost(512)["body_macs_per_user"] == plain.body.cost(512)["body_macs_per_user"] * 2
    for left, right in zip(m.parameters(), plain.parameters(), strict=True):
        assert torch.equal(left, right)
    layer = m.body.blocks[0]
    torch.manual_seed(43)
    with torch.no_grad():
        m.body.position.normal_(std=0.5)
    calls = []
    hook = layer.register_forward_hook(lambda block, args, out: calls.append((id(block), args[0], out)))
    groups = m.input_stage(b)
    y = m.body(groups)
    hook.remove()
    assert len(calls) == 2 and calls[0][0] == calls[1][0] == id(layer)
    x0, x1 = calls[0][1:]
    assert torch.equal(groups + m.body.position[None, :, None, :], x0)
    assert torch.equal(x1, calls[1][1])
    # 与单独构造的第二次前向比较，明确保留第一次状态的主残差。
    global_update = x0 + (x1 - x0).mean(2, keepdim=True)
    key, value = {"both": (x1, x1), "keys": (x1, x0), "values": (x0, x1),
                  "neither": (x0, x0), "global": (global_update, global_update)}[mode]
    f = layer.field(key.flatten(0, 1), values=value.flatten(0, 1)).reshape_as(x0)
    z = x1 + f
    h = z + (layer._by_group(z, m.body.blocked) if axis == "linked"
             else layer.bridge(z.mean(2), m.body.blocked).unsqueeze(2))
    torch.testing.assert_close(y, m.body.final((h + layer.ff(h)).mean(2)))
    # 两条梯度都不能从第二次使用的输入回到未来。
    q, g = torch.autograd.grad(y[:, 6, 0].sum(), (x1, groups))
    for grad in (q, g):
        assert torch.isfinite(grad).all() and grad[:, 7:].count_nonzero() == 0
        assert grad[:, :6].abs().max() > 0
    other = PanelNet(replace(m.cfg, column_chunks=8, recompute_chunks=True), m.meta_fingerprint, plan=m.plan)
    other.load_state_dict(m.state_dict())
    checks = _check(m, other, b)
    assert checks["refine_error"] < 1e-5 and checks["body_history_visible"]
    assert checks["prefix_unchanged"] and checks["future_gradient"] == 0
    assert torch.isfinite(m(b._replace(numeric=torch.zeros_like(b.numeric), present=torch.zeros_like(b.present)))).all()
    save_model(m, tmp_path)
    reload = PanelNet(ModelConfig.from_json(m.cfg.to_json()), m.meta_fingerprint, plan=m.plan).eval()
    load_weights(reload, tmp_path)
    assert torch.equal(m(b), reload(b))
    with pytest.raises(ModelError, match="结构"):
        load_weights(plain, tmp_path)
    with pytest.raises(ModelError, match="结构"):
        wrong = replace(m.cfg, pwm_refine="both" if mode != "both" else "values")
        load_weights(PanelNet(wrong, m.meta_fingerprint, plan=m.plan), tmp_path)


def test_redistribution_and_translation_of_updates():
    """同周内交换零和改变量。共享均值不响应，按组更新应该有区别。"""
    def attention(mode):
        m, _ = _net(mode, "off", "off", "off", "off")
        return m.body.blocks[0]
    torch.manual_seed(43)
    x = torch.randint(-3, 3, (2, 6, 10, 64)).float()
    shift = torch.zeros_like(x)
    shift[:, :, 0, 3] = 2
    shift[:, :, 1, 3] = -2
    for mode in MODES:
        a = attention(mode)
        base = a._second_field(x, x)
        assert torch.equal(a._second_field(x + shift, x), base) == (mode in ("neither", "global"))
        assert torch.equal(a._second_field(x + shift[:, :, :1], x), base) == (mode == "neither")


@pytest.mark.parametrize("kw", [
    dict(n_layers=2), dict(n_layers=0), dict(pwm="block"), dict(pwm_state=True),
    dict(pwm="local"), dict(pwm_causal=False), dict(pwm_axis="pooled"), dict(pwm_paths="self"),
    dict(pwm_grouping="single"), dict(pwm_contrast="fixed_delta"), dict(pwm_volume="sorted", activity="qualified"),
    dict(pwm_refine=False), dict(pwm_refine="third"), dict(use_shortcut=True),
])
def test_forbid_other_refinements(kw):
    c = ModelConfig(pwm="factored", n_layers=1, pwm_refine="keys", pwm_state=False, use_shortcut=False)
    assert "pwm_refine" not in replace(c, pwm_refine="off").to_json()
    with pytest.raises(ConfigError):
        replace(c, **kw)
    with pytest.raises(ModelError, match="两个"):
        PwmBody(c, 12, 1)


def test_refine_binding_and_controls():
    v = pwm_pilot.refine_proposal(ROOT / "recipes")
    q = pilot.proposal(ROOT / "recipes", refine=True)
    old = pwm_pilot.contrast_proposal(ROOT / "recipes")
    assert q["protocol"]["classes"] == v["classes"] and q["protocol"]["goal"] == v["goal"]
    assert q["pilot"]["trials"] == 24 and q["pilot"]["test_queries"] == 0
    assert not q["training_authorized"] and not q["registrable"]
    assert device_pool.plan_family(v) == device_pool.plan_family(old)
    assert device_pool.workload(v) != device_pool.workload(old)
    assert device_pool.job_hours(v, 7199) == 48
    pair, base = v["pair"], pwm_pilot.REFINE_PARENT
    names = ["pwm_refine_" + k for k in MODES]
    assert list(pair) == v["classes"]["order"] == ["joint_E", "joint_J", names[0], base, *names[1:]]
    for k in ("joint_E", "joint_J", base):
        assert pair[k] == old["pair"][k]
    assert all(m["train"] == pair[base]["train"] for m in pair.values())
    assert len({schema.digest(m["model"]) for m in pair.values()}) == 8
    for mode, name in zip(MODES, names, strict=True):
        assert pair[name]["model"] == dict(pair[base]["model"], pwm_refine=mode)
        assert q["shapes"][name]["parameters"] == q["shapes"][base]["parameters"]
        assert q["shapes"][name]["recipe_sha256"] == schema.digest(pair[name])
        cost = q["shapes"][name]["cost"]
        assert cost["shared_passes"] == 2
        assert cost["body_macs_per_user"] == 2 * q["shapes"][base]["cost"]["body_macs_per_user"]
    with pytest.raises(schema.Blocked):
        pilot.proposal(ROOT / "recipes", contrast=True, paths=True)
    with pytest.raises(schema.Blocked):
        probe(ROOT / "recipes", names[0], contrast=True)
    with pytest.raises(schema.Blocked):
        review(ROOT, [], refine=True, contrast=True)
