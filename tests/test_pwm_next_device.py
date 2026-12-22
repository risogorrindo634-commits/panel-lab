"""03 §3、§4.1。CPU 只复核人工反例，不能借用为昇腾验收。"""
import pytest

torch = pytest.importorskip("torch", reason="03 §2：NEXT 单卡核对需要张量接口")
from experiments.pwm import next_device_probe as testbed


def test_equal_weight_dense_reference_and_future_counterexample():
    torch.manual_seed(17)
    net = testbed.Backbone("factored")
    device = torch.device("cpu")
    with pytest.raises(ValueError, match="关闭随机失活"):
        testbed.equivalence(net, device)
    check = testbed.equivalence(net.eval(), device)
    assert check["output_error"] <= 1e-4 and check["gradient_error"] <= 1e-4
    assert check["prefix_unchanged"] and check["masked_zero"]
    with pytest.raises(ValueError, match="关闭随机失活"):
        testbed.equivalence(testbed.Backbone().eval(), device)


def test_reject_wrong_history_and_device(monkeypatch):
    torch.manual_seed(17)
    device = torch.device("cpu")
    net = testbed.Backbone("factored").eval()
    # 故意把全部历史槽加回去。正确性检查必须拒绝这个稠密实现。
    def wrong_history(model, x, valid):
        # 共用原参数，避免测试因换了权重对象、梯度图断开而提前退出。
        model.attention = "joint"
        try:
            return model(x, valid)
        finally:
            model.attention = "factored"

    monkeypatch.setattr(testbed, "restricted", wrong_history)
    with pytest.raises(ValueError, match="输出或梯度不一致"):
        testbed.equivalence(net, device)
    monkeypatch.setattr(testbed, "resolve_device", lambda n: device)
    with pytest.raises(ValueError, match="单卡"):
        testbed.probe(12, 12)
    with pytest.raises(ValueError, match="短窗或长窗"):
        testbed.probe(64, 12)
