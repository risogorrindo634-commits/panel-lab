"""01 §6、§9、§10 和 04 §4。分组历史的等价、隔离、时间配对与反例。"""
from dataclasses import replace
from pathlib import Path

import pytest

torch = pytest.importorskip("torch", reason="03 §2：分组跨周注意力需张量运算")

from experiments.pwm.bridge_probe import _check
from model.config import ConfigError, ModelConfig
from model.errors import ModelError
from model.net import load_weights, save_model
from model.pwm import _Block
from test_pwm import _net, _plan, _states, make_batch


MODES = ("linked", "weights", "values", "shared", "pooled")


def _block(mode):
    cfg = ModelConfig(d_model=8, n_heads=2, dropout=0., pwm="factored", pwm_state=False, pwm_axis=mode)
    torch.manual_seed(29)
    return _Block(cfg).eval()


@pytest.mark.parametrize("mode", MODES)
def test_query_content_and_delivery_have_independent_references(mode):
    m = _block(mode)
    x = torch.randn(3, 7, 5, 8)
    causal = torch.triu(torch.ones(7, 7, dtype=torch.bool), diagonal=1)
    group = x.mean(2)
    # 慢速基准逐组调用原合并投影。一次只保留来源正确的查询、键和值。
    ref = []
    a = m.bridge
    for own in x.unbind(2):
        qk = group if mode in ("shared", "values") else own
        content = group if mode in ("shared", "weights") else own
        q, k, _ = a.qkv(a.norm(qk)).reshape(3, 7, 3, 2, 4).unbind(2)
        v = a.qkv(a.norm(content)).reshape(3, 7, 3, 2, 4)[:, :, 2]
        scores = torch.einsum("bphd,bqhd->bhpq", q, k) / 2
        prob = torch.softmax(scores.masked_fill(causal, float("-inf")), dim=-1)
        ref.append(a.proj(torch.einsum("bhpq,bqhd->bphd", prob, v).reshape(3, 7, 8)))
    expected = torch.stack(ref, dim=2)
    if mode == "pooled":
        expected = expected.mean(dim=2, keepdim=True)
    actual = m._by_group(x, causal)
    torch.testing.assert_close(actual, expected)
    perm = torch.tensor([2, 4, 1, 3, 0])
    shuffled = m._by_group(x[:, :, perm], causal)
    torch.testing.assert_close(shuffled, actual if mode == "pooled" else actual[:, :, perm])
    x[1:] = x[1:].flip(1)
    torch.testing.assert_close(m._by_group(x, causal)[:1], actual[:1], atol=0, rtol=0)


def test_same_weekly_means_hide_which_group_changed():
    """04 §4：单换早期两个组的轨迹不改同期均值。共用消息应不变，定向消息应改变。"""
    m = _block("linked")
    x = torch.randn(1, 6, 2, 8)
    y = x.clone()
    y[:, :-1] = y[:, :-1].flip(2)
    mask = torch.triu(torch.ones(6, 6, dtype=torch.bool), diagonal=1)
    assert torch.equal(x.mean(2), y.mean(2))
    control = _block("shared")
    assert torch.equal(control._by_group(x, mask), control._by_group(y, mask))
    assert not torch.allclose(m._by_group(x, mask)[:, -1], m._by_group(y, mask)[:, -1])
    x.requires_grad_()
    g, = torch.autograd.grad(m._by_group(x, mask)[:, -1, 0].sum(), x)
    assert g[:, :-1, 0].count_nonzero() and not g[:, :, 1].count_nonzero()


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("grouping", ["semantic", "balanced", "single"])
def test_axis_cost_prefix_reorder_and_reload(tmp_path, mode, grouping):
    plan = _plan(n_periods=12, n_numeric=11)
    cfg = dict(pwm_state=False, pwm_grouping=grouping, pwm_pool="fixed", n_bins=8,
               pwm_match="recent", pwm_grid="sparse", pwm_window="level", pwm_span=4)
    original = _net(plan, **cfg)
    assert "pwm_axis" not in original.cfg.to_json()
    cfg.update(pwm_axis=mode)
    net = _net(plan, **cfg)
    assert ModelConfig.from_json(net.cfg.to_json()) == net.cfg
    assert net.n_params == original.n_params
    b, p, t, d = 3, 12, net.body.tokens, net.cfg.d_model
    cost, old = net.body.cost(b), original.body.cost(b)
    assert cost["score_bytes_per_layer"] - old["score_bytes_per_layer"] == 4*b*net.cfg.n_heads*(t-1)*p**2
    assert cost["body_macs_per_user"] - old["body_macs_per_user"] == net.cfg.n_layers*(t-1)*(4*p*d*d+2*d*p*p)
    batch = make_batch(plan, absent=False)
    if mode == "shared" or t == 1:
        torch.testing.assert_close(net(batch), original(batch), atol=1e-6, rtol=1e-5)
    chunk = _net(plan, **cfg, column_chunks=4, recompute_chunks=True)
    chunk.load_state_dict(net.state_dict())
    result = _check(net, chunk, batch)
    assert result["future_gradient"] == 0 and result["body_history_visible"]
    changed = {}
    for k in ("numeric", "enum", "hist_known", "hist_value", "present"):
        changed[k] = getattr(batch, k).clone()
        changed[k][:, 6:] = 0
    torch.testing.assert_close(_states(net, batch)[:, :6], _states(net, batch._replace(**changed))[:, :6],
                               atol=0, rtol=0)
    assert torch.isfinite(net(batch._replace(present=0*batch.present))).all()
    save_model(net, tmp_path)
    rev = replace(plan, numeric=plan.numeric[::-1], numeric_group_ids=plan.numeric_group_ids[::-1])
    moved = _net(rev, **cfg)
    load_weights(moved, tmp_path)
    torch.testing.assert_close(net(batch), moved(batch._replace(numeric=batch.numeric.flip(2))), atol=0, rtol=0)
    with pytest.raises(ModelError, match="结构"):
        load_weights(original, tmp_path)
    cfg["pwm_axis"] = "values" if mode == "linked" else "linked"
    with pytest.raises(ModelError, match="结构"):
        load_weights(_net(plan, **cfg), tmp_path)


@pytest.mark.parametrize("bad", [dict(pwm_axis="bad"), dict(pwm_axis=None), dict(pwm_axis=True),
                                 dict(pwm_state=True), dict(pwm="off"), dict(pwm="block"),
                                 dict(pwm="local"), dict(pwm_causal=False)])
def test_rejects_ambiguous_or_noncausal_axis(bad):
    with pytest.raises(ConfigError, match="分组跨周"):
        _net(**{**dict(pwm_axis="linked", pwm_state=False), **bad})


def test_axis_binding_and_counterexamples():
    from experiments.pwm import pilot
    from experiments.pwm.bridge_probe import probe
    from experiments.pwm.bridge_review import review
    from launcher import device_pool
    from rsi import pwm_pilot, schema

    root = Path(__file__).resolve().parents[1]
    v = pwm_pilot.axis_proposal(root / "recipes")
    q = pilot.proposal(root / "recipes", axis=True)
    old = pwm_pilot.pool_proposal(root / "recipes")
    assert q["pilot"]["trials"] == 24 and q["pilot"]["test_queries"] == 0
    assert q["protocol"]["classes"] == v["classes"] and q["protocol"]["goal"] == v["goal"]
    assert not q["training_authorized"] and not q["registrable"]
    assert device_pool.plan_family(v) == device_pool.plan_family(old)
    assert device_pool.workload(v) != device_pool.workload(old)
    assert device_pool.job_hours(v, 7199) == 48
    pair, base = v["pair"], pwm_pilot.AXIS_PARENT
    names = ["pwm_"+k for k in MODES]
    assert list(pair) == v["classes"]["order"] == ["joint_E", "joint_J", names[0], base, *names[1:]]
    for k in ("joint_E", "joint_J", base):
        assert pair[k] == old["pair"][k]
    assert all(m["train"] == pair[base]["train"] for m in pair.values())
    assert len({schema.digest(m["model"]) for m in pair.values()}) == 8
    for name in names:
        assert pair[name]["model"] == dict(pair[base]["model"], pwm_axis=name[4:])
        assert q["shapes"][name]["parameters"] == q["shapes"][base]["parameters"]
    contrasts = list(v["classes"]["contrasts"].values())
    for i, j in ((0, 2), (1, 3), (0, 1), (2, 3), (0, 3), (0, 4)):
        assert [names[i], names[j]] in contrasts
    with pytest.raises(schema.Blocked):
        probe(root / "recipes", names[0], pool=True)
    with pytest.raises(schema.Blocked):
        pilot.proposal(root / "recipes", match=True, pool=True)
    with pytest.raises(schema.Blocked):
        review(root, [], pool=True, axis=True)
