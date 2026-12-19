"""01 §6、§9、§10，04 §4。检查历史相似度、周距、空前缀和列顺序的反例。"""
from dataclasses import replace
from math import isclose

import pytest

torch = pytest.importorskip("torch", reason="03 §2：历史周匹配需要张量运算")

from doc.pwm.bridge_probe import _check
from model.config import ConfigError, ModelConfig
from model.errors import ModelError
from model.net import load_weights, save_model
from test_pwm import _net, _plan, _states, make_batch


MODES = ("combined", "similar", "recent", "flat", "opposite")


@pytest.mark.parametrize("mode", MODES)
def test_exact_direction_against_known_week_gap(mode):
    layer = _net(_plan(n_periods=7), pwm_match=mode).mix.match
    x = torch.tensor([[1., 0.], [0., 0.], [-4., 0.], [3., 2.], [0., 1.], [2., 0.], [1., 8.]])
    data = x.reshape(1, 7, 1, 2).requires_grad_()
    present = torch.tensor([1., 1, 1, 0, 1, 1, 1]).view(1, 7, 1)
    w = layer.weights(data, present)
    assert not w.triu().count_nonzero()
    assert not w[:, 3].count_nonzero() and not w[:, :, 3].count_nonzero()
    assert torch.isfinite(w).all()
    torch.testing.assert_close(w.sum(-1), torch.tensor([[0., 1., 1., 0., 1., 1., 1.]]))
    # 第六周与第一周同方向、与第五周正交。周距相差四周。
    expected = dict(combined=2., similar=4., recent=.5, flat=1., opposite=.125)
    assert isclose((w[0, 5, 0]/w[0, 5, 4]).item(), expected[mode], rel_tol=1e-6)
    # 第二周的零向量是有效记录，并且余弦为零。不能当作缺席。
    assert w[0, 5, 1] > 0
    assert not layer.weights(data, 0*present).count_nonzero()
    grad, = torch.autograd.grad(w[0, 5, 4], data)
    assert torch.isfinite(grad).all() and not grad[:, 6].count_nonzero()
    assert bool(grad.count_nonzero()) == (mode in ("combined", "similar", "opposite"))


@pytest.mark.parametrize("mode", MODES)
def test_match_one_user_cannot_influence_another(mode):
    m = _net(_plan(n_periods=6), pwm_match=mode).mix.match
    x = torch.randn(2, 6, 3, 4)
    x[0, 1] = 0
    p = torch.ones(2, 6, 1)
    p[1] = 0
    with torch.no_grad():
        m.projection.normal_()
    actual = m(x, p)
    torch.testing.assert_close(actual[1], x[1], rtol=0, atol=0)
    torch.testing.assert_close(actual[0, 0], x[0, 0], rtol=0, atol=0)
    x[1] = -7.
    p[1] = 1.
    torch.testing.assert_close(m(x, p)[0], actual[0], rtol=0, atol=0)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("grouping", ["semantic", "balanced", "single"])
def test_match_causal_during_training_with_column_reorder(tmp_path, mode, grouping):
    plan = _plan(n_numeric=11, n_periods=12)
    cfg = dict(pwm_state=False, pwm_grouping=grouping, pwm_change="field", pwm_lags=3,
               pwm_memory="fs", n_bins=8, pwm_grid="sparse", pwm_window="level", pwm_span=4)
    parent = _net(plan, **cfg)
    assert "pwm_match" not in parent.cfg.to_json()
    cfg.update(pwm_match=mode)
    net = _net(plan, **cfg)
    assert ModelConfig.from_json(net.cfg.to_json()) == net.cfg
    assert net.n_params == parent.n_params + net.cfg.d_col**2
    batch = make_batch(plan, absent=False)
    torch.testing.assert_close(net(batch), parent(batch), rtol=0, atol=0)
    grad, = torch.autograd.grad(net(batch).sum(), net.mix.match.projection)
    assert torch.isfinite(grad).all() and grad.count_nonzero()
    with torch.no_grad():
        net.mix.match.projection.normal_(std=.2)
        net.mix.memory.out.normal_(std=.2)
    assert not torch.equal(net.input_stage(batch), parent.input_stage(batch))
    chunked = _net(plan, **cfg, column_chunks=4, recompute_chunks=True)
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
    reversed_plan = replace(plan, numeric=plan.numeric[::-1], numeric_group_ids=plan.numeric_group_ids[::-1])
    moved = _net(reversed_plan, **cfg)
    load_weights(moved, tmp_path)
    torch.testing.assert_close(net(batch), moved(batch._replace(numeric=batch.numeric.flip(2))), atol=0, rtol=0)
    cfg["pwm_match"] = "similar" if mode != "similar" else "combined"
    with pytest.raises(ModelError, match="结构"):
        load_weights(_net(plan, **cfg), tmp_path)


@pytest.mark.parametrize("bad", [dict(pwm_match="unknown"), dict(pwm_match=""), dict(pwm_match=True),
                                 dict(pwm_causal=False), dict(pwm="off"), dict(pwm="local"), dict(pwm="block")])
def test_history_match_rejects_invalid_settings(bad):
    with pytest.raises(ConfigError, match="相似周"):
        _net(**{**dict(pwm_match="recent"), **bad})
