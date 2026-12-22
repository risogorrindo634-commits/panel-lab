"""04 §2、03 §4.1。在合成输入上核对分解注意力的分数形状与耗时，不触碰任务标签。"""
from __future__ import annotations

import argparse
import json
from statistics import median
import time

import torch

from experiments.pwm.next_attention import Backbone, D, HEADS, block_mask, factored_mask
from experiments.pwm.next_config import check


@torch.inference_mode()
def compare(periods: int, slots: int, repeats: int):
    """同一组权重、输入和六层深度，仅计骨干前向。公开分数个数不等于峰值内存。"""
    check(1 <= periods <= 64 and 2 <= slots <= 26 and 1 <= repeats <= 20, "测量规模越界")
    torch.manual_seed(17)
    data = torch.randn(1, periods, slots, D)
    active = torch.ones(1, periods, dtype=torch.bool)
    nets = {name: Backbone(name).eval() for name in ("joint", "factored")}
    nets["factored"].load_state_dict(nets["joint"].state_dict())
    elapsed = {k: [] for k in nets}
    for i in range(repeats+1):
        for key in (list(nets) if i % 2 == 0 else list(reversed(nets))):
            start = time.perf_counter()
            out = nets[key](data, active)
            seconds = time.perf_counter()-start
            check(torch.isfinite(out).all().item(), "骨干输出包含非有限数")
            if i:
                elapsed[key].append(seconds)
    joint = HEADS*(periods*slots)**2
    small = HEADS*periods*slots*(slots+periods)
    full_keys = block_mask(active, slots)[0]
    compact = factored_mask(active, slots)[0]
    check(HEADS*full_keys.numel() == joint and HEADS*compact.numel()*slots == small, "掩码与分数数量不符")
    return dict(synthetic=True, training=False, registrable=False, periods=periods, slots=slots, repeats=repeats,
                joint_scores=joint, factored_scores=small,
                median_seconds={k: median(v) for k, v in elapsed.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    torch.set_num_threads(1)
    for periods, slots in ((4, 5), (12, 12), (64, 26)):
        print(json.dumps(compare(periods, slots, args.repeats), allow_nan=False))


if __name__ == "__main__":
    main()
