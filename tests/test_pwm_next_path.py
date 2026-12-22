"""03 §3、§4.1。只验证合成输入设计和数值反例，不用 CPU 推断设备代价。"""
import pytest

torch = pytest.importorskip("torch", reason="03 §2：人工张量核对依赖 PyTorch")
from experiments.pwm import next_path_probe as probe


def test_paired_path_measurements_use_matching_parameters_and_observations():
    a, left = probe.synthetic("narrow", "joint")
    b, right = probe.synthetic("narrow", "factored")
    assert a.state_dict().keys() == b.state_dict().keys()
    assert all(torch.equal(x, b.state_dict()[k]) for k, x in a.state_dict().items())
    for x, y in zip(left, right, strict=True):
        torch.testing.assert_close(x, y, rtol=0, atol=0, equal_nan=True)
    assert left[0].shape == (32, 12, 72)
    assert probe.verify(a, left) == probe.verify(b, right) > 0


def test_path_rejects_leaked_future_and_cpu(monkeypatch):
    net, batch = probe.synthetic("narrow", "factored")
    saved = net.core.encode

    def disturbed(*args):
        encoded = saved(*args)
        encoded.hidden[1, 0] += encoded.hidden[1, -1]
        return encoded

    monkeypatch.setattr(net.core, "encode", disturbed)
    with pytest.raises(ValueError, match="前缀"):
        probe.verify(net, batch)
    monkeypatch.setattr(probe, "resolve_device", lambda _: torch.device("cpu"))
    with pytest.raises(ValueError, match="独占"):
        probe.probe("narrow", "factored")
    with pytest.raises(ValueError, match="未登记"):
        probe.synthetic("other", "joint")
