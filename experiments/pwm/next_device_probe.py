"""03 §3、§4.1。在单张独占昇腾上检查 NEXT 两种注意力的数值路径和代价。

只有人工张量，不传入面板、标签、优化器或任务回执。默认不回退 CPU。
"""

import argparse
import json
from statistics import median
from time import perf_counter

import torch

from experiments.pwm.next_attention import Backbone, D, HEADS, block_mask
from experiments.pwm.next_config import check
from model.loop import resolve_device


def restricted(net, tokens, valid):
    """04 §2。用完整分数矩阵按位置屏蔽历史非状态槽，作为分解实现的独立参照。"""
    slots = tokens.size(2)
    visible, lag = block_mask(valid, slots)
    state = torch.arange(tokens.size(1) * slots, device=valid.device) % slots == slots - 1
    visible = visible & ((lag == 0) | state[None, :])
    keep = valid.repeat_interleave(slots, dim=1).unsqueeze(-1)
    x = tokens.flatten(1, 2).masked_fill(~keep, 0)
    for layer in net.layers:
        x = layer(x, visible, lag, keep)
    return net.norm(x).masked_fill(~keep, 0).reshape_as(tokens)


def equivalence(net, device):
    """比较稠密受限版与分解版。含空用户、中间缺席和同一批完全出席的用户。"""
    x = torch.randn(3, 4, 5, D).to(device).requires_grad_()
    weights = torch.randn_like(x)
    valid = torch.tensor([[1, 1, 1, 1], [0, 1, 0, 1], [0, 0, 0, 0]], dtype=torch.bool, device=device)
    check(net.attention == "factored" and not net.training, "04 §2：分解核对须关闭随机失活")
    variables = [x, *net.parameters()]
    ref, actual = restricted(net, x, valid), net(x, valid)
    gradients = [torch.autograd.grad((a * weights).mean(), variables) for a in (ref, actual)]
    error = (ref-actual).abs().max().item()
    gap = torch.stack([(u-v).abs().max() for u, v in zip(*gradients, strict=True)]).max().item()
    check(not actual.detach().cpu()[~valid.cpu()].count_nonzero().item(), "01 §8：空期未清零")
    check(error <= 1e-4 and gap <= 1e-4, "03 §3：输出或梯度不一致")
    with torch.no_grad():
        after = x.detach().clone()
        after[:, 2:] = -after[:, 2:]
        alt = net(after, valid)
    check((actual[:, :2]-alt[:, :2]).abs().max().item() <= 1e-6 and
          (actual[:, 2:]-alt[:, 2:]).abs().max().item() > 1e-5, "01 §8：前缀不一致或扰动无效")
    return dict(output_error=error, gradient_error=gap, prefix_unchanged=True, masked_zero=True)


def probe(periods, slots):
    """同一权重、同一输入，交替测前向与完整反向，含同步，不含优化器、取数和前处理。"""
    check((periods, slots) in ((12, 12), (64, 26)), "03 §4：只核验短窗或长窗样本")
    torch.set_num_threads(1)
    device = resolve_device(1)
    check(device.type == "npu" and torch.npu.device_count() == 1, "03 §4：须独占单卡，不回退 CPU")
    torch.npu.set_device(0)
    torch.manual_seed(17)
    nets = {k: Backbone(k).eval().to(device) for k in ("joint", "factored")}
    nets["factored"].load_state_dict(nets["joint"].state_dict())
    verification = equivalence(nets["factored"], device)
    x = torch.randn(1, periods, slots, D).to(device)
    valid = torch.ones(1, periods, dtype=torch.bool, device=device)
    readings = {}
    for training in (False, True):
        ms = {k: [] for k in nets}
        peak = dict.fromkeys(nets, 0)
        for net in nets.values():
            net.train(training)
        for i in range(16):
            for key in (list(nets) if i % 2 == 0 else list(reversed(nets))):
                net = nets[key]
                torch.npu.synchronize()
                torch.npu.reset_peak_memory_stats(device)
                before = torch.npu.memory_allocated(device)
                with torch.set_grad_enabled(training):
                    start = perf_counter()
                    out = net(x, valid)
                    if training:
                        out.mean().backward()
                    torch.npu.synchronize()
                    elapsed = (perf_counter() - start) * 1000
                memory = torch.npu.max_memory_allocated(device) - before
                if i >= 4:
                    ms[key].append(elapsed)
                    peak[key] = max(peak[key], memory)
                check(out.device.type == "npu" and torch.isfinite(out).all().item(), "03 §3：输出异常")
                if training and i == 15:
                    ok = torch.stack([torch.isfinite(p.grad).all() for p in net.parameters()])
                    check(ok.all().item(), "03 §3：梯度异常")
                net.zero_grad(set_to_none=True)
                del out
        check(all(v > 0 for v in peak.values()), "03 §4：缺少新增显存读数")
        readings["backward_included" if training else "forward"] = {
            k: dict(median_ms=median(ms[k]), extra_bytes=peak[k]) for k in nets}
    return dict(periods=periods, slots=slots, batch_size=1, repeats=12, warmup=4, dtype="fp32",
                joint_scores=HEADS*(periods*slots)**2, factored_scores=HEADS*periods*slots*(slots+periods),
                synthetic=True, labels=0, optimizer_steps=0, registrable=False,
                verification=verification, readings=readings)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--periods", type=int, required=True, choices=(12, 64))
    t = parser.parse_args().periods
    print(json.dumps(probe(t, 12 if t == 12 else 26), allow_nan=False))
