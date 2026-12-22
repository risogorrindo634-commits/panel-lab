"""01 §6、§9、§10，04 §4。验证列内方向相反时的幅度抵消、因果和同容量比较。"""
from dataclasses import replace

import pytest

torch = pytest.importorskip("torch", reason="03 §2：列历史需要张量运算")

from experiments.pwm.bridge_probe import _check
from model.config import ConfigError, ModelConfig
from model.errors import ModelError
from model.net import load_weights, save_model
from test_pwm import _net, _plan, _states, make_batch


@pytest.mark.parametrize("lags", [0, 1, 3, 11])
def test_history_reference_is_strictly_earlier_and_attended(lags):
    layer = _net(_plan(n_periods=12), pwm_change="field", pwm_lags=lags).mix.change
    x = torch.arange(12*4, dtype=torch.float32).reshape(1, 12, 1, 4)
    x[:, 1] = 0
    present = torch.tensor([0, 1, 0, 1, 1, 0, 0, 0, 0, 1, 1, 1.]).reshape(1, 12, 1)
    delta = layer.difference(x, present)
    for t in range(12):
        idx = [k for k in range(max(0, t-lags), t) if present[0, k, 0]]
        now = x[:, t]
        wanted = now if not lags else now - x[:, idx].mean(1) if idx else torch.zeros_like(now)
        torch.testing.assert_close(delta[:, t], wanted)
    if lags:
        assert not layer.difference(x, 0*present).count_nonzero()
        torch.testing.assert_close(delta[:, 2], x[:, 2])


def test_opposite_changes_cancel_only_after_grouping():
    """04 §4：相反方向的两列均值不变。去掉幅度系数后，两条路径又应重合。"""
    layer = _net(_plan(n_periods=3), pwm_change="field", pwm_lags=1).mix.change
    x = torch.tensor([[1., 1.], [2., 0.], [1., 1.]]).reshape(1, 3, 2, 1).repeat(1, 1, 1, 4)
    present = torch.ones(1, 3, 1)
    with torch.no_grad():
        layer.weight[:4].copy_(torch.eye(4))
        torch.testing.assert_close(layer(x, present).mean(2, True), layer(x.mean(2, True), present))
        layer.weight[4:].copy_(torch.eye(4))
        early = layer(x, present).mean(2, True)
        late = layer(x.mean(2, True), present)
        torch.testing.assert_close(early[:, 0], late[:, 0])
        torch.testing.assert_close(early[:, 1:] - late[:, 1:], torch.ones_like(early[:, 1:]))


@pytest.mark.parametrize("mode, lags", [("field", 0), ("field", 1), ("field", 3), ("field", 11),
                                         ("group", 1), ("group", 3), ("group", 11)])
@pytest.mark.parametrize("grouping", ["semantic", "balanced", "single"])
def test_change_is_trainable_causal_and_layout_safe(tmp_path, mode, lags, grouping):
    plan = _plan(n_numeric=11, n_periods=12)
    cfg = dict(n_bins=8, pwm_grid="sparse", pwm_grouping=grouping, pwm_state=False,
               pwm_window="level", pwm_span=4)
    parent = _net(plan, **cfg)
    cfg.update(pwm_change=mode, pwm_lags=lags)
    net = _net(plan, **cfg)
    assert net.n_params == parent.n_params + 2*net.cfg.d_col**2
    assert ModelConfig.from_json(net.cfg.to_json()) == net.cfg
    assert not {"pwm_change", "pwm_lags"} & parent.cfg.to_json().keys()
    batch = make_batch(plan, absent=False)
    torch.testing.assert_close(net(batch), parent(batch), rtol=0, atol=0)
    grad, = torch.autograd.grad(net(batch).sum(), net.mix.change.weight)
    assert torch.isfinite(grad).all() and grad.count_nonzero()
    # 零增量本身可以轻易通过因果检查。反例先打开所有系数再污染后半段。
    with torch.no_grad():
        net.mix.change.weight.fill_(.25)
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
    reversed_plan = replace(plan, numeric=plan.numeric[::-1], numeric_group_ids=plan.numeric_group_ids[::-1])
    moved = _net(reversed_plan, **cfg)
    load_weights(moved, tmp_path)
    torch.testing.assert_close(net(batch), moved(batch._replace(numeric=batch.numeric.flip(2))), atol=0, rtol=0)
    for update in ({"pwm_change": "group" if mode == "field" else "field"}, {"pwm_lags": 2}):
        with pytest.raises(ModelError, match="结构"):
            load_weights(_net(plan, **{**cfg, **update}), tmp_path)


@pytest.mark.parametrize("bad", [dict(pwm_change="other"), dict(pwm_change="off"), dict(pwm_lags=True),
                                  dict(pwm_lags=-1), dict(pwm_lags=1.2), dict(pwm_causal=False),
                                  dict(pwm="off"), dict(pwm="local"), dict(pwm="block")])
def test_change_does_not_allow_ambiguous_history(bad):
    with pytest.raises(ConfigError, match="列内变化"):
        _net(**{**dict(pwm_change="field", pwm_lags=3), **bad})


def test_history_too_long():
    with pytest.raises(ModelError, match="回看期数"):
        _net(_plan(n_periods=5), pwm_change="group", pwm_lags=5)


def test_matched_history_plan(monkeypatch):
    from pathlib import Path
    from experiments.pwm import pilot
    from experiments.pwm.bridge_probe import probe
    from experiments.pwm.bridge_review import review
    from launcher import device_pool, pwm_training
    from rsi import pwm_pilot, schema

    root = Path(__file__).resolve().parents[1]
    monkeypatch.setattr(pwm_pilot, "proposal", lambda code: pwm_pilot.history_proposal(code/"recipes"))
    v = pwm_training.proposal(root)
    q = pilot.proposal(root / "recipes", history=True)
    old = pwm_pilot.grid_proposal(root / "recipes")
    assert q["pilot"]["trials"] == 24 and q["pilot"]["test_queries"] == 0
    assert q["protocol"]["classes"] == v["classes"] and q["protocol"]["goal"] == v["goal"]
    assert not q["training_authorized"] and not q["registrable"]
    assert device_pool.plan_family(v) == device_pool.plan_family(old)
    assert device_pool.workload(v) != device_pool.workload(old)
    assert device_pool.job_hours(v, 7199) == 48
    pair, base = v["pair"], pwm_pilot.HISTORY_PARENT
    pairs = v["classes"]["contrasts"]
    assert pairs["before_short"] == ["pwm_field1", "pwm_group1"]
    for name, ref in (("level", "pwm_field0"), ("original", base), ("capacity", "joint_J"), ("incumbent", "joint_E")):
        assert pairs["recent_"+name] == ["pwm_field1", ref]
    new = ["pwm_field11", "pwm_group11", "pwm_field1", "pwm_group1", "pwm_field0"]
    assert list(pair) == v["classes"]["order"] == ["joint_E", "joint_J", new[0], base, *new[1:]]
    for k in ("joint_E", "joint_J", base):
        assert pair[k] == old["pair"][k]
    assert all(m["train"] == pair[base]["train"] for m in pair.values())
    assert len({schema.digest(m["model"]) for m in pair.values()}) == 8
    for name, mode, lags in zip(new, ["field", "group", "field", "group", "field"], [11, 11, 1, 1, 0], strict=True):
        assert pair[name]["model"] == dict(pair[base]["model"], pwm_change=mode, pwm_lags=lags)
        assert q["shapes"][name]["parameters"] == q["shapes"][base]["parameters"] + 128
    with pytest.raises(schema.Blocked):
        probe(root / "recipes", "pwm_group11", grid=True)
    with pytest.raises(schema.Blocked):
        pilot.proposal(root / "recipes", windows=True, grid=True)
    with pytest.raises(schema.Blocked):
        review(root, [], history=True, grid=True)
