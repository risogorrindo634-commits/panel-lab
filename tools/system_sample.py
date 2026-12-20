"""M9 · 03§4、07§5。执行机上的单次定长观测，只读进程计数和设备遥测。

只统计指定执行身份、入口和输出目录同时匹配的训练进程。进程号、路径和
命令行均留在本进程内。输出只有计数，没有主机名、设备编号或用户数据。
"""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import time


def _trainers(outputs, uid):
    base = outputs.resolve(strict=True)
    found = {}
    for proc in Path("/proc").glob("[0-9]*"):
        try:
            if proc.stat().st_uid != uid or not (proc / "comm").read_text().startswith("python"):
                continue
            args = (proc / "cmdline").read_bytes().split(b"\0")
            if not any(Path(os.fsdecode(a)).name == "train.py" for a in args) or args.count(b"--out") != 1:
                continue
            dest = Path(os.fsdecode(args[args.index(b"--out") + 1]))
            if (not dest.is_absolute() or dest.parent != base or dest.is_symlink()
                    or not dest.is_dir()):
                continue
            stat = (proc / "stat").read_text().rsplit(")", 1)[1].split()
            io = dict(line.split(": ") for line in (proc / "io").read_text().splitlines())
            found[int(proc.name)] = (int(stat[19]), int(stat[11]) + int(stat[12]),
                                     int(io["rchar"]), int(io["wchar"]))
        except (FileNotFoundError, ProcessLookupError):
            continue
    return found


def _devices(raw, trainers, slots):
    # 解析双行设备表，另查进程表。其他项目使用的卡即使有读数也不归到本轮。
    readings, owners = {}, {}
    current = None
    processes = False
    for line in raw.splitlines():
        cells = [part.strip() for part in line.split("|")]
        if "Process id" in line or "Process ID" in line:
            processes = True
        if len(cells) < 5:
            continue
        head = cells[1].split()
        if len(head) == 2 and head[0].isdigit() and head[1] == "0" and cells[2].isdigit():
            owners.setdefault(int(head[0]), set()).add(int(cells[2]))
        elif len(head) == 2 and head[0].isdigit() and cells[2] == "OK":
            current = int(head[0])
        elif current is not None and cells[1] == "0" and ":" in cells[2]:
            match = re.fullmatch(r"(\d+)\s+\d+\s*/\s*\d+\s+(\d+)\s*/\s*(\d+)", cells[3])
            if match:
                ai, used, total = map(int, match.groups())
                if 0 <= ai <= 100 and 0 <= used <= total and total:
                    readings[current] = (ai, used, total)
            current = None
    if not processes:
        return [0] * 7
    available = [i for i in slots if i in readings and owners.get(i, set()) <= trainers.keys()]
    own = [i for i in available if owners.get(i)]
    return [len(available), len(own), sum(readings[i][0] for i in available),
            sum(readings[i][0] for i in own), sum(readings[i][0] > 0 for i in own),
            sum(readings[i][1] for i in own), sum(readings[i][2] for i in own)]


def _delta(before, now, ticks):
    # 只计两端都在且未发生进程号复用的进程，不对新启动或已结束任务外推。
    common = [i for i in now if i in before and now[i][0] == before[i][0]
              and all(x >= y for x, y in zip(now[i][1:], before[i][1:]))]
    inc = [sum(now[i][k] - before[i][k] for i in common) for k in (1, 2, 3)]
    return [len(common), round(inc[0] * 1000 / ticks), inc[1] // 1048576, inc[2] // 1048576]


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--outputs", required=True, type=Path)
    parser.add_argument("--uid", required=True, type=int)
    parser.add_argument("--slots", required=True, type=int, nargs="+")
    parser.add_argument("--interval", type=int, default=300)
    parser.add_argument("--samples", type=int, default=1)
    args = parser.parse_args()
    if (not 300 <= args.interval <= 3600 or not 1 <= args.samples <= 288 or args.uid < 0
            or min(args.slots) < 0 or len(set(args.slots)) != len(args.slots)
            or len(args.slots) > 16 or args.interval * (args.samples - 1) > 86400):
        parser.error("03§4 设备或观测窗口无效")
    # 03§4。低调度优先级，采样结束后再计时，卡顿或离线后不追赶补采。
    os.nice(19)
    last, previous = {}, None
    for k in range(args.samples):
        if k:
            time.sleep(args.interval)
        now = _trainers(args.outputs, args.uid)
        mark, when = time.monotonic(), int(time.time())
        try:
            raw = subprocess.check_output(["npu-smi", "info"], timeout=5, text=True,
                                          stderr=subprocess.DEVNULL)
        except (OSError, subprocess.SubprocessError):
            raw = ""
        device = _devices(raw, now, args.slots)
        dt = round((mark - previous) * 1000) if previous is not None else 0
        if dt > args.interval * 1500:
            dt, last = 0, {}
        print(json.dumps([when, len(now), *device, dt, *_delta(last, now, os.sysconf("SC_CLK_TCK"))],
                         separators=(",", ":")), flush=True)
        last, previous = now, mark


if __name__ == "__main__":
    main()
