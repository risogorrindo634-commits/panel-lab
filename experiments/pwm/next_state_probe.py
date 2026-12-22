"""03 §3。用独立解析梯度检查末次有效状态。仅生成人工张量，不训练、不读业务数据。"""
from __future__ import annotations

import argparse
import json

import torch

from model.loop import resolve_device
from model.next_attention import D, last_valid


def _expected(data, valid, upstream):
    """在主机上逐行逆序找到末次出席，不复用设备上的选择或求导逻辑。"""
    value = torch.zeros_like(upstream)
    gradient = torch.zeros_like(data)
    for row, flags in enumerate(valid.tolist()):
        for t in reversed(range(len(flags))):
            if flags[t]:
                value[row] = data[row, t]
                gradient[row, t] = upstream[row]
                break
    return value, gradient


def _measure(states, valid, upstream, expected, repeats):
    errors = dict(forward=0, backward=0)
    for _ in range(repeats):
        result = last_valid(states, valid)
        grad, = torch.autograd.grad(result, states, upstream)
        # 单次选择没有插值，前向和梯度都应逐元素相等。保留每次失败，不按均值抵消。
        errors["forward"] += int(not torch.equal(result, expected[0]))
        errors["backward"] += int(not torch.equal(grad, expected[1]))
    return errors


def probe(device, repeats=36):
    """512 人 × 12 期 × 256 维。分别测试连续张量和从 18 槽隐藏层取出的状态视图。"""
    if type(repeats) is not int or not 1 <= repeats <= 100:
        raise ValueError("03 §3：末次状态探针重复次数须为 1 至 100")
    rng = torch.Generator().manual_seed(17)
    data = torch.randn(512, 12, D, generator=rng)
    upstream = torch.randn(512, D, generator=rng)
    dense = torch.ones(512, 12, dtype=torch.bool)
    gaps = dense.clone()
    gaps[0] = False
    gaps[1:4, ::2] = False
    varied = torch.rand(512, 12, generator=rng) > .7
    # 为视图保留与主模型一致的步长。只读最后一槽，不对其他槽求导。
    packed = data.to(device)
    view = torch.empty(512, 12, 18, D, device=device)[:, :, -1]
    view.copy_(packed)
    up = upstream.to(device)
    cases = []
    for pattern, valid in (("gaps", gaps), ("dense", dense), ("varied", varied)):
        expected = tuple(t.to(device) for t in _expected(data, valid, upstream))
        flags = valid.to(device)
        for layout, x in (("packed", packed), ("view", view)):
            if x.is_contiguous() != (layout == "packed"):
                raise RuntimeError("03 §3：末次状态探针缺少预期内存布局")
            errors = _measure(x.detach().requires_grad_(), flags, up, expected, repeats)
            cases.append(dict(pattern=pattern, layout=layout, repeats=repeats, **errors))
    return dict(device=device.type, cases=cases, passed=not any(r["forward"] or r["backward"] for r in cases),
                optimizer_steps=0, labels=0, registrable=False)


def main(argv=None):
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--device", choices=("cpu", "npu"), required=True)
    args.add_argument("--repeats", type=int, default=36)
    options = args.parse_args(argv)
    device = torch.device("cpu")
    if options.device == "npu":
        device = resolve_device(1)
        if device.type != "npu" or torch.npu.device_count() != 1:
            raise RuntimeError("03 §4：检查须在独占单卡环境进行")
        torch.npu.set_device(0)
    result = probe(device, options.repeats)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
