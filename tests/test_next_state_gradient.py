"""01 §8、03 §3。最后有效状态的前向、反向与设备验收反例。"""
import json

import pytest
import torch

from experiments.pwm import next_state_probe as probe
from model import catalog
from model.next_attention import QueryReadout, last_valid


@pytest.mark.parametrize("layout", ("packed", "view"))
@pytest.mark.parametrize("periods", (1, 4, 12, 64))
def test_recent_uses_last_physical_period_and_routes_only_its_gradient(layout, periods):
    rng = torch.Generator().manual_seed(17)
    valid = torch.rand(8, periods, generator=rng) > .5
    valid[0] = False
    valid[1] = True
    valid[2] = False
    valid[2, 0] = True
    if periods > 1:
        valid[3, -2:] = torch.tensor([True, False])
    values = torch.randn(8, periods, 3, 16, generator=rng)[:, :, -1]
    values[~valid] = float("nan")
    values[1, -1] = 0
    upstream = torch.randn(8, 32, generator=rng)[:, ::2]
    reference, gradient = probe._expected(values, valid, upstream)
    x = (values if layout == "view" else values.contiguous()).requires_grad_()
    result = last_valid(x, valid)
    actual, = torch.autograd.grad(result, x, upstream)
    assert torch.equal(result, reference) and torch.equal(actual, gradient)
    assert torch.equal(catalog.last(x, valid[..., None], dim=1), result)
    assert result[:2].count_nonzero() == 0
    assert torch.equal(actual[1, -1], upstream[1]) and actual[0].count_nonzero() == 0


def test_saved_query_uses_the_same_shortcut_in_all_tasks():
    """关掉上下文投影后，多任务的捷径梯度只允许到最后有效 STATE 槽。"""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        layer = QueryReadout(2)
        with torch.no_grad():
            layer.out.weight.zero_()
        hidden = torch.randn(3, 4, 5, 256, requires_grad=True)
        valid = torch.tensor([[False, True, False, True], [True, True, False, False], [False]*4])
        output = layer(hidden, valid)
        expected = torch.stack((hidden[0, 3, -1], hidden[1, 1, -1], torch.zeros(256)))
        torch.testing.assert_close(output, layer.final(expected)[:, None].expand_as(output))
        output.sum().backward()
        live = hidden.grad.abs().sum(-1) > 0
        assert live.nonzero().tolist() == [[0, 3, 4], [1, 1, 4]]
        assert torch.isfinite(hidden.grad).all()


def test_probe_refuses_correct_forward_with_a_wrong_derivative(monkeypatch):
    """错误实现用零乘保留计算图。只查输出就会漏检。"""
    valid = torch.tensor([[False, True, False], [False, False, False]])
    x = torch.ones(2, 3, 4, requires_grad=True)
    upstream = torch.ones(2, 4)
    expected = probe._expected(x.detach(), valid, upstream)

    def disconnected(states, flags):
        result = last_valid(states, flags)
        return result.detach() + result * 0

    monkeypatch.setattr(probe, "last_valid", disconnected)
    errors = probe._measure(x, valid, upstream, expected, 2)
    assert errors == dict(forward=0, backward=2)


def test_device_probe_checks_all_cases_and_refuses_fallback(monkeypatch, capsys):
    before = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        assert probe.main(["--device", "cpu", "--repeats", "1"]) == 0
        record = json.loads(capsys.readouterr().out)
        assert record["passed"] and not record["registrable"] and record["labels"] == record["optimizer_steps"] == 0
        assert {(r["pattern"], r["layout"]) for r in record["cases"]} == {
            (p, t) for p in ("dense", "gaps", "varied") for t in ("packed", "view")}
        monkeypatch.setattr(probe, "resolve_device", lambda n: torch.device("cpu"))
        with pytest.raises(RuntimeError, match="03 §4"):
            probe.main(["--device", "npu"])
        for bad in (True, 0, 101):
            with pytest.raises(ValueError, match="03 §3"):
                probe.probe(torch.device("cpu"), bad)
        monkeypatch.setattr(probe, "_measure", lambda *a: dict(forward=0, backward=1))
        assert probe.main(["--device", "cpu", "--repeats", "1"]) == 1
    finally:
        torch.set_num_threads(before)
