"""03 §3、§4.1。用合成输入测 NEXT 数值编码、注意力和读出的整条路径。

没有标签、预训练目标、优化器或参数更新。不挂载业务数据，不提供训练入口。
"""

from __future__ import annotations

import argparse
import json
from statistics import median
from time import perf_counter

import torch

from experiments.pwm.next_config import Event, Options, Panel, Task, check
from experiments.pwm.next_full import Core, NextFull
from model.loop import resolve_device


# 先固定短序列宽度，再只增大批量。长序列限制批量，避免把短窗能用的批量直接套到联合图。
CASES = dict(narrow=(32, 12, 72, 10), wide=(32, 12, 346, 12),
             batch=(128, 12, 346, 12), long=(4, 64, 700, 24))


def synthetic(case, attention):
    """两种图的随机初始权重、校准样本和独立观测样本相同。组名没有业务含义。"""
    check(case in CASES and attention in ("joint", "factored"), "03 §4：未登记的算子测量组合")
    b, t, f, g = CASES[case]
    panel = Panel(tuple(f"g{i % g}__f{i}" for i in range(f)),
                  (Event("e1", True, 0), Event("e2", True, 0)), (Task("a"), Task("b")))
    torch.manual_seed(17)
    core = Core(panel, Options(attention=attention))
    check(len(core.tokenizer.groups) == g, "04 §2：组数与登记不一致")
    gen = torch.Generator().manual_seed(43)
    calibration = torch.rand(16, t, f, generator=gen)
    core.fit_stats(calibration, torch.ones(16, t))
    net = NextFull(core)
    x = torch.rand(b, t, f, generator=gen)
    x[0] = -101
    x[1].zero_()
    x[2, 1::3, ::2] = float("nan")
    e = torch.randint(0, 2, (b, t, 2), generator=gen).float()
    mask = torch.ones(b, t)
    mask[2, ::3] = 0
    return net, (x, e, mask)


def verify(net, batch):
    """01 §8–10。检查缺席、零值、前缀不受后缀影响和所有启用的反向通道。"""
    x, e, mask = batch
    net.eval()
    with torch.no_grad():
        small = x[:4], e[:4], mask[:4]
        encoded = net.core.encode(*small)
        check(not encoded.valid[0].any().item() and encoded.valid[1].all().item(), "真实零值与缺失混淆")
        split = x.size(1)//2
        after = small[0].clone()
        after[:, split:] = 1-after[:, split:]
        event = small[1].clone()
        event[:, split:] = 1-event[:, split:]
        alt = net.core.encode(after, event, small[2])
        delta = (encoded.hidden - alt.hidden).abs()
        check(delta[:, :split].max().item() <= 1e-6 and delta[:, split:].max().item() > 1e-5,
              "逐期前缀受未来影响或扰动未生效")
        out, rep = net.predict(*small, representations="all")
        check(out.shape == (4, 2) and torch.isfinite(out).all().item()
              and rep[0].abs().max().item() == 0, "预测异常或空用户未清零")
    net.train()
    net.zero_grad(set_to_none=True)
    net(*small).mean().backward()
    # 只对两个任务输出取均值反传，预训练头按设计不能进入计算图。
    gradients = []
    for key, p in net.named_parameters():
        if key.startswith(("core.value_head.", "core.event_head.", "core.cell_head.")):
            check(p.grad is None, "预训练头进入算子测量")
            continue
        check(p.grad is not None, "有效计算路径缺少梯度")
        gradients.append(torch.isfinite(p.grad).all())
    check(torch.stack(gradients).all().item(), "人工输入梯度无效")
    net.zero_grad(set_to_none=True)
    return len(gradients)


def _measure(operation, device, repeats=12):
    """独立计时，不在同一个前向中插入同步点。额外分配量以每次计时前为参照。"""
    times, peak = [], 0
    for i in range(repeats+4):
        torch.npu.synchronize()
        torch.npu.reset_peak_memory_stats(device)
        before = torch.npu.memory_allocated(device)
        start = perf_counter()
        y = operation()
        torch.npu.synchronize()
        elapsed = 1000*(perf_counter()-start)
        allocated = torch.npu.max_memory_allocated(device)-before
        check(y.device == device and torch.isfinite(y).all().item(), "03 §3：输出异常或未留在设备上")
        if i >= 4:
            times.append(elapsed)
            peak = max(peak, allocated)
        del y
    check(peak > 0 and min(times) > 0, "03 §4：计时或峰值无效")
    return dict(median_ms=median(times), extra_bytes=peak)


def probe(case, attention):
    device = resolve_device(1)
    check(device.type == "npu" and torch.npu.device_count() == 1, "03 §4：需要独占单卡，不回退 CPU")
    torch.npu.set_device(0)
    torch.set_num_threads(1)
    net, inputs = synthetic(case, attention)
    net.to(device)
    batch = tuple(x.to(device) for x in inputs)
    gradients = verify(net, batch)
    net.eval()
    with torch.inference_mode():
        tokenize = _measure(lambda: net.core.tokenizer.tokenize(*batch).tokens, device)
        token = net.core.tokenizer.tokenize(*batch)
        backbone = _measure(lambda: net.core.backbone(token.tokens, token.valid), device)
        del token
        forward = _measure(lambda: net(*batch), device)
    net.train()

    # 每次都在清空梯度后记显存基准，避免把上一步保留的梯度当作常驻量。
    def gradient_step():
        y = net(*batch)
        y.mean().backward()
        net.zero_grad(set_to_none=True)
        return y

    both = _measure(gradient_step, device)
    check(not any(p.grad is not None for p in net.parameters()), "03 §4：梯度未清空")
    return dict(synthetic=True, registrable=False, labels=0, optimizer_steps=0, case=case,
                shape=CASES[case], attention=attention, gradients=gradients,
                parameters=sum(p.numel() for p in net.parameters()), warmup=4, repeats=12,
                tokenize=tokenize, backbone=backbone, forward=forward, backward_included=both)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=tuple(CASES), required=True)
    parser.add_argument("--attention", choices=("joint", "factored"), required=True)
    args = parser.parse_args()
    print(json.dumps(probe(args.case, args.attention), allow_nan=False))
