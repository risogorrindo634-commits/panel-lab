"""01 §6、§9、§10，04 §4。周距权重、同速容量对照与因果反例。"""
from dataclasses import replace

import pytest

torch = pytest.importorskip("torch", reason="03 §2：双通道检查需要张量运算")

from experiments.pwm.bridge_probe import _check
from model.config import ConfigError, ModelConfig
from model.errors import ModelError
from model.net import load_weights, save_model
from test_pwm import _net, _plan, _states, make_batch


@pytest.mark.parametrize("mode", ["fs", "sf", "ff", "ss", "uu"])
def test_memory_attendance_and_week_distance(mode):
    m = _net(_plan(n_periods=12), pwm_memory=mode).mix.memory
    x = torch.arange(12*4, dtype=torch.float32).reshape(1, 12, 1, 4)
    # 第三周的真实零参与归一化。中间缺席五周，不能将有观测的周压紧重排。
    x[:, 2] = 0
    p = torch.tensor([0, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 1.]).reshape(1, 12, 1)
    for channel, summary in zip(mode, m.summaries(x, p), strict=True):
        for t in range(12):
            idx = [i for i in range(t) if p[0, i, 0]]
            rate = dict(f=1., s=.25, u=0.)[channel]
            weights = [2.**(-rate*(t-i)) for i in idx]
            expected = (sum(w*x[:, i] for w, i in zip(weights, idx))/sum(weights)
                        if idx else torch.zeros_like(x[:, t]))
            torch.testing.assert_close(summary[:, t], expected)
    with torch.no_grad():
        m.out.normal_()
    torch.testing.assert_close(m(x, 0*p), x, atol=0, rtol=0)
    # 前两周没有更早记录，当前输入不算历史。
    torch.testing.assert_close(m(x, p)[:, :2], x[:, :2], atol=0, rtol=0)
    if mode[0] != mode[1]:
        a, b = m.summaries(x, p)
        assert not torch.equal(a[:, 9], b[:, 9])


def test_sparse_long_gap_does_not_erase_the_only_observation():
    m = _net(_plan(n_periods=220), pwm_memory="fs").mix.memory
    x = torch.ones(1, 220, 1, 4)
    p = torch.zeros(1, 220, 1)
    p[:, 0] = 1.
    for y in m.summaries(x, p):
        torch.testing.assert_close(y[:, 1:], x[:, 1:], atol=0, rtol=0)


@pytest.mark.parametrize("mode", ["fs", "sf", "ff", "ss", "uu"])
@pytest.mark.parametrize("grouping", ["semantic", "balanced", "single"])
def test_memory_has_matched_trainable_paths_and_no_future_access(tmp_path, mode, grouping):
    plan = _plan(n_numeric=11, n_periods=12)
    cfg = dict(pwm_state=False, pwm_grouping=grouping, pwm_change="field", pwm_lags=3,
               n_bins=8, pwm_grid="sparse", pwm_window="level", pwm_span=4)
    parent = _net(plan, **cfg)
    assert "pwm_memory" not in parent.cfg.to_json()
    cfg.update(pwm_memory=mode)
    net = _net(plan, **cfg)
    assert ModelConfig.from_json(net.cfg.to_json()) == net.cfg
    assert net.n_params == parent.n_params + 4*net.cfg.d_col**2
    batch = make_batch(plan, absent=False)
    torch.testing.assert_close(net(batch), parent(batch), rtol=0, atol=0)
    m = net.mix.memory
    grad, = torch.autograd.grad(net(batch).sum(), m.out)
    assert all(g.count_nonzero() for g in grad.chunk(2))
    with torch.no_grad():
        m.out.normal_(std=.15)
    da, db = torch.autograd.grad(net(batch).sum(), (m.left, m.right))
    assert not torch.equal(da, db)
    assert all(torch.isfinite(g).all() and g.count_nonzero() for g in (da, db))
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
    cfg["pwm_memory"] = "sf" if mode == "fs" else "fs"
    with pytest.raises(ModelError, match="结构"):
        load_weights(_net(plan, **cfg), tmp_path)


@pytest.mark.parametrize("bad", [dict(pwm_memory="fu"), dict(pwm_memory=""), dict(pwm_memory=True),
                                 dict(pwm_causal=False), dict(pwm="off"), dict(pwm="local"), dict(pwm="block")])
def test_memory_rejects_invalid_paths(bad):
    with pytest.raises(ConfigError, match="双通道记忆"):
        _net(**{**dict(pwm_memory="fs"), **bad})


def test_memory_proposal_order_and_receipts(monkeypatch):
    from pathlib import Path
    from experiments.pwm import pilot
    from experiments.pwm.bridge_probe import probe
    from experiments.pwm.bridge_review import review
    from launcher import device_pool, pwm_training
    from rsi import pwm_pilot, schema

    root = Path(__file__).resolve().parents[1]
    monkeypatch.setattr(pwm_pilot, "proposal", lambda code: pwm_pilot.memory_proposal(code/"recipes"))
    v = pwm_training.proposal(root)
    q = pilot.proposal(root / "recipes", memory=True)
    old = pwm_pilot.history_proposal(root / "recipes")
    assert q["pilot"]["trials"] == 24 and q["pilot"]["test_queries"] == 0
    assert q["protocol"]["classes"] == v["classes"] and q["protocol"]["goal"] == v["goal"]
    assert not q["training_authorized"] and not q["registrable"]
    assert device_pool.plan_family(v) == device_pool.plan_family(old)
    assert device_pool.workload(v) != device_pool.workload(old)
    assert device_pool.job_hours(v, 7199) == 48
    pair, base = v["pair"], pwm_pilot.MEMORY_PARENT
    new = ["pwm_fs", "pwm_sf", "pwm_ff", "pwm_ss", "pwm_uu"]
    assert list(pair) == v["classes"]["order"] == ["joint_E", "joint_J", new[0], base, *new[1:]]
    for k in ("joint_E", "joint_J", base):
        assert pair[k] == old["pair"][k]
    assert all(m["train"] == pair[base]["train"] for m in pair.values())
    assert len({schema.digest(m["model"]) for m in pair.values()}) == 8
    for name in new:
        assert pair[name]["model"] == dict(pair[base]["model"], pwm_memory=name[4:])
        assert q["shapes"][name]["parameters"] == q["shapes"][base]["parameters"] + 256
    contrasts = list(v["classes"]["contrasts"].values())
    for main in new[:2]:
        for ref in new[2:]:
            assert [main, ref] in contrasts
    with pytest.raises(schema.Blocked):
        probe(root / "recipes", "pwm_fs", history=True)
    with pytest.raises(schema.Blocked):
        pilot.proposal(root / "recipes", history=True, windows=True)
    with pytest.raises(schema.Blocked):
        review(root, [], memory=True, history=True)
