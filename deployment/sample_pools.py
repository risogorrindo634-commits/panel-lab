"""03 §4、07 §5.4。同一节点多个批次共享一次设备查询。只读、有界，不跟随训练步。"""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import subprocess
import time

from tools import system_sample as sample


def collect(folder, node, uid, batches, count):
    """设备范围、输出根目录和训练身份由执行侧核对。每个批次各算自己的进程增量。"""
    if not (0 <= node < 16 and uid >= 0 and 1 <= count <= 288 and batches
            and folder.is_dir() and not folder.is_symlink()):
        raise ValueError("03 §4：采样目录、节点或观测窗口无效")
    used, roots, ids = set(), set(), set()
    for batch, cpu, root, slots in batches:
        base = root.resolve(strict=True)
        if (not 1 <= batch < 10**9 or batch in ids or cpu not in (0, 1) or not base.is_dir()
                or base in roots or folder.resolve().is_relative_to(base) or not slots or min(slots) < 0
                or used.intersection(slots) or len(slots) != len(set(slots)) or len(used) + len(slots) > 16):
            raise ValueError("03 §4：采样范围无效或批次重叠")
        used.update(slots)
        roots.add(base)
        ids.add(batch)

    os.nice(19)
    ticks, first = os.sysconf("SC_CLK_TCK"), int(time.time())
    with ExitStack() as stack:
        streams, previous = {}, {}
        for batch, cpu, _, slots in batches:
            path = folder / f"{batch}-{node}-{len(slots)}-{cpu}-{first}.jsonl"
            streams[batch] = stack.enter_context(path.open("x", encoding="ascii"))
        for i in range(count):
            if i:
                time.sleep(300)
            # 只复用驱动读数。其他批次的训练进程或第三方进程都不能算成本批占卡。
            current = {}
            for batch, _, root, _ in batches:
                try:
                    current[batch] = sample._trainers(root, uid)
                except OSError:
                    # 已清理的输出根或不可读的进程不能解释为空闲，也不跨过缺口算差量。
                    previous.pop(batch, None)
            mark, when = time.monotonic(), int(time.time())
            try:
                raw = subprocess.check_output(["npu-smi", "info"], timeout=5, text=True, stderr=subprocess.DEVNULL)
            except (OSError, subprocess.SubprocessError):
                raw = ""
            for batch, _, _, slots in batches:
                if batch not in current:
                    continue
                now = current[batch]
                last, before = previous.get(batch, (mark, {}))
                ms = round((mark - last) * 1000)
                if ms > 450000:
                    ms, before = 0, {}
                row = [when, len(now), *sample._devices(raw, now, slots), ms, *sample._delta(before, now, ticks)]
                print(json.dumps(row, separators=(",", ":")), file=streams[batch], flush=True)
                previous[batch] = mark, now


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--node", type=int, required=True, help="本批次中的节点序号，从 0 开始")
    parser.add_argument("--uid", type=int, required=True)
    parser.add_argument("--samples", type=int, default=12)
    parser.add_argument("--batch", nargs="+", action="append", required=True,
                        help="批号、是否有 CPU 工作者（0 或 1）、输出根、一个或多个获准的卡号")
    args = parser.parse_args()
    try:
        batches = [(int(b), int(c), Path(root), list(map(int, slots))) for b, c, root, *slots in args.batch]
    except ValueError:
        parser.error("03 §4：批次参数不完整或不是整数")
    collect(args.out, args.node, args.uid, batches, args.samples)


if __name__ == "__main__":
    main()
