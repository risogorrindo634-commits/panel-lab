"""01 §6、§9、§10，04 §4。等权起点、组内选择和分块反例。"""
from dataclasses import replace

import pytest

torch = pytest.importorskip("torch", reason="03 §2：组内加权需要张量运算")

from experiments.pwm.bridge_probe import _check
from model.config import ConfigError, ModelConfig
from model.errors import ModelError
from model.net import load_weights, save_model
from model.pwm import _WithinGroup
from test_pwm import _net, _plan, _states, make_batch


MODES = ("dynamic", "fixed", "dynamic_raw", "fixed_raw", "scale")


@pytest.mark.parametrize("mode", MODES)
def test_pool_weights_are_relative_to_the_whole_group(mode):
    m = _WithinGroup(5, ModelConfig(pwm="factored", pwm_pool=mode))
    x = torch.tensor([[0., 0.], [4., 2.], [7., -1.], [2., 1.], [1., 4.]]).reshape(1, 1, 5, 2)
    ids = torch.tensor([0, 1, 1, 1, 0])
    counts = torch.tensor([2., 3.]).view(1, 1, 2, 1)
    with torch.no_grad():
        m.slope.copy_(torch.tensor([80., -.4, 0., .1, -70.]))
    y = m.partial(x, ids, 2, slice(0, 5))
    z = sum(m.partial(x[:, :, i:i+2], ids[i:i+2], 2, slice(i, i+2)) for i in range(0, 5, 2))
    torch.testing.assert_close(y, z)
    actual = m.reduce(z, counts)
    for i in range(2):
        a = x[0, 0, ids == i]
        level = torch.sqrt((a**2).mean(1)+1e-6)
        k = 1 if mode.startswith("fixed") else 2*level/(1+level)
        w = 1 + .95*torch.tanh(m.slope[ids == i]*k)
        assert (w > 0).all()
        if mode == "scale":
            expected = a.mean(0)*w.mean()
        else:
            denominator = len(a) if mode.endswith("_raw") else w.sum()
            expected = (w @ a)/denominator
        torch.testing.assert_close(actual[0, 0, i], expected)
    assert torch.isfinite(torch.autograd.grad(actual.sum(), m.slope)[0]).all()


def test_relative_selection_and_scale_have_opposite_counterexamples():
    """04 §4：共同缩放不改变归一均值。零均值组不能靠整体缩放恢复方向。"""
    a = torch.tensor([[1., 1.], [1., -1.]]).reshape(1, 2, 2, 1)
    ids = torch.zeros(2, dtype=torch.long)
    result = {}
    for mode in ("fixed", "scale"):
        m = _WithinGroup(2, ModelConfig(pwm="factored", pwm_pool=mode))
        with torch.no_grad():
            m.slope.copy_(torch.tensor([1., 0.]))
        result[mode] = m.reduce(m.partial(a, ids, 1, slice(None)), torch.tensor([2.])).flatten()
    assert result["fixed"][0] == 1 and result["scale"][0] > 1
    assert result["fixed"][1] > 0 and result["scale"][1] == 0


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("grouping", ["semantic", "balanced", "single"])
def test_pooling_is_causal_trainable_and_uses_stable_column_order(tmp_path, mode, grouping):
    plan = _plan(n_numeric=11, n_periods=12)
    cfg = dict(pwm_state=False, pwm_grouping=grouping, pwm_change="field", pwm_lags=3,
               pwm_match="combined", n_bins=8, pwm_grid="sparse", pwm_window="level", pwm_span=4)
    parent = _net(plan, **cfg)
    assert "pwm_pool" not in parent.cfg.to_json()
    cfg.update(pwm_pool=mode)
    net = _net(plan, **cfg)
    assert ModelConfig.from_json(net.cfg.to_json()) == net.cfg
    assert net.n_params == parent.n_params + plan.n_tokens
    batch = make_batch(plan, absent=False)
    torch.testing.assert_close(net(batch), parent(batch), rtol=0, atol=0)
    grad, = torch.autograd.grad(net(batch).sum(), net.mix.pool.slope)
    assert torch.isfinite(grad).all() and grad.count_nonzero()
    with torch.no_grad():
        net.mix.pool.slope.normal_(std=.4)
    assert not torch.equal(net.input_stage(batch), parent.input_stage(batch))
    chunked = _net(plan, **cfg, column_chunks=5, recompute_chunks=True)
    chunked.load_state_dict(net.state_dict())
    assert _check(net, chunked, batch)["future_gradient"] == 0
    changed = {}
    for name in ("numeric", "hist_value", "hist_known", "enum", "present"):
        value = getattr(batch, name).clone()
        value[:, 6:] = 0
        changed[name] = value
    torch.testing.assert_close(_states(net, batch)[:, :6], _states(net, batch._replace(**changed))[:, :6],
                               rtol=0, atol=0)
    assert torch.isfinite(net(batch._replace(present=0*batch.present))).all()
    save_model(net, tmp_path)
    rev = replace(plan, numeric=plan.numeric[::-1], numeric_group_ids=plan.numeric_group_ids[::-1])
    moved = _net(rev, **cfg)
    load_weights(moved, tmp_path)
    torch.testing.assert_close(net(batch), moved(batch._replace(numeric=batch.numeric.flip(2))), atol=0, rtol=0)
    cfg["pwm_pool"] = "fixed" if mode == "dynamic" else "dynamic"
    with pytest.raises(ModelError, match="结构"):
        load_weights(_net(plan, **cfg), tmp_path)


@pytest.mark.parametrize("bad", [dict(pwm_pool="bad"), dict(pwm_pool=None), dict(pwm_pool=True),
                                 dict(pwm_causal=False), dict(pwm="off"), dict(pwm="local"), dict(pwm="block")])
def test_field_weight_rejects_invalid_path(bad):
    with pytest.raises(ConfigError, match="组内加权"):
        _net(**{**dict(pwm_pool="dynamic"), **bad})


def test_pool_proposal_order_and_receipts():
    from pathlib import Path
    from experiments.pwm import pilot
    from experiments.pwm.bridge_probe import probe
    from experiments.pwm.bridge_review import review
    from launcher import device_pool
    from rsi import pwm_pilot, schema

    root = Path(__file__).resolve().parents[1]
    v = pwm_pilot.pool_proposal(root / "recipes")
    q = pilot.proposal(root / "recipes", pool=True)
    old = pwm_pilot.match_proposal(root / "recipes")
    assert q["pilot"]["trials"] == 24 and q["pilot"]["test_queries"] == 0
    assert q["protocol"]["classes"] == v["classes"] and q["protocol"]["goal"] == v["goal"]
    assert not q["training_authorized"] and not q["registrable"]
    assert device_pool.plan_family(v) == device_pool.plan_family(old)
    assert device_pool.workload(v) != device_pool.workload(old)
    assert device_pool.job_hours(v, 7199) == 48
    pair, base = v["pair"], pwm_pilot.POOL_PARENT
    new = ["pwm_dynamic", "pwm_fixed", "pwm_dynamic_raw", "pwm_fixed_raw", "pwm_scale"]
    assert list(pair) == v["classes"]["order"] == ["joint_E", "joint_J", new[0], base, *new[1:]]
    for k in ("joint_E", "joint_J", base):
        assert pair[k] == old["pair"][k]
    assert all(m["train"] == pair[base]["train"] for m in pair.values())
    assert len({schema.digest(m["model"]) for m in pair.values()}) == 8
    for name in new:
        assert pair[name]["model"] == dict(pair[base]["model"], pwm_pool=name[4:])
        assert q["shapes"][name]["parameters"] == q["shapes"][base]["parameters"] + 346
    contrasts = list(v["classes"]["contrasts"].values())
    for left, right in ((0, 1), (2, 3), (0, 2), (1, 3), (0, 4)):
        assert [new[left], new[right]] in contrasts
    with pytest.raises(schema.Blocked):
        probe(root / "recipes", "pwm_dynamic", match=True)
    with pytest.raises(schema.Blocked):
        pilot.proposal(root / "recipes", match=True, memory=True)
    with pytest.raises(schema.Blocked):
        review(root, [], match=True, pool=True)
