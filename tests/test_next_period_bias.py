"""03 §3。相对期距在槽位上广播，不能在槽位上对重复索引做散加。"""
import pytest
import torch

from model import next_attention as attn


@pytest.mark.parametrize("periods,slots", [(1, 2), (4, 5), (12, 18), (64, 3)])
@pytest.mark.parametrize("factored", [False, True])
def test_distance_output_and_backward_agree_with_dense_reference(periods, slots, factored):
    """逐槽索引只作 CPU 参照。整数上游梯度排除不同分组顺序造成的舍入差。"""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        layer = attn.BlockAttention()
        with torch.no_grad():
            layer.relative.normal_()
        valid = torch.ones(2, periods, dtype=torch.bool)
        valid[0, ::2] = False
        valid[1] = False
        if factored:
            _, lag = attn.factored_mask(valid, slots)
            actual = layer.period_bias(lag)
        else:
            _, lag = attn.block_mask(valid, slots)
            actual = layer.period_bias(lag[::slots, ::slots], slots)
        reference = layer.relative[:, lag]
        assert torch.equal(actual, reference)
        probe = torch.randint(-8, 8, (*reference.shape, 2)).float()[..., 1]
        expected, = torch.autograd.grad(reference, layer.relative, probe)
        grad, = torch.autograd.grad(actual, layer.relative, probe)
        assert torch.equal(grad, expected) and not grad[:, periods:].count_nonzero()


@pytest.mark.parametrize("style", ["joint", "factored"])
def test_attention_selects_periods_before_expanding_to_fields(monkeypatch, style):
    """禁止在联合图上构造 [头数, T*S, T*S, 64] 的选择表。保留同一组权重和期距。"""
    calls = []
    original = attn.BlockAttention.period_bias

    def audit(self, distance, slots=1):
        calls.append((distance.shape, slots))
        return original(self, distance, slots)

    monkeypatch.setattr(attn.BlockAttention, "period_bias", audit)
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(17)
        model = attn.Backbone(style).eval()
        valid = torch.tensor([[False, True, False, True], [False] * 4])
        result = model(torch.randn(2, 4, 5, attn.D), valid)
    assert calls == ([((4, 4), 5)] if style == "joint" else [((4, 9), 1)]) * 6
    assert result.isfinite().all() and not result[~valid].count_nonzero()


def test_unreferenced_periods_do_not_contaminate_bias():
    """0 乘 NaN 仍是 NaN，不能用这种乘法替代按期距选择。"""
    with torch.random.fork_rng(devices=[]):
        layer = attn.BlockAttention()
        with torch.no_grad():
            layer.relative[:, 1:] = float("nan")
        actual = layer.period_bias(torch.zeros(1, 1, dtype=torch.long), 3)
        assert torch.equal(actual, torch.zeros(attn.HEADS, 3, 3))
        actual.sum().backward()
        assert torch.all(layer.relative.grad[:, 0] == 9) and not layer.relative.grad[:, 1:].count_nonzero()
