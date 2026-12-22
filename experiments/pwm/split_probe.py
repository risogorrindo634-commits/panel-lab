"""03 §4.1。用合成人工分片比较两路暂存的写法，不接触任何面板或标签。"""

import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import random
import tempfile
import time

import numpy as np


def _scatter(block, rows, files, size):
    """按原字节重排行。除了已解码的一个分片，单次合写的数据上限为 4 MiB。"""
    if (not block.flags.c_contiguous or block.dtype.hasobject or not len(block)
            or type(size) is not int or not 1 <= size <= 64):
        raise ValueError("03 §4.1：只接受连续的定宽人工行，合写行数为 1 至 64")
    # 对齐的混合记录中可能有填充字节。直接索引结构化数组可能丢掉它们。
    raw = block.view(np.uint8).reshape(len(block), -1)
    width = raw.shape[1]
    if not 1 <= width <= 65536:
        raise ValueError("03 §4.1：人工行宽度须在 1 至 65536 字节之间")
    # 每一项都是（文件序号，目标行号，片内行号）。参考写法保留原始片内顺序。
    order = sorted(rows) if size > 1 else rows
    start = writes = peak = 0
    while start < len(order):
        target, pos, index = order[start]
        end = start + 1
        while (end < min(start + size, len(order))
               and order[end][:2] == (target, pos + end - start)):
            end += 1
        if end == start + 1:
            chunk = raw[index:index + 1]
        else:
            chunk = raw[[item[2] for item in order[start:end]]]
        output = files[target]
        output.seek(pos * width)
        expected = (end - start) * width
        if output.write(chunk) != expected:
            raise OSError("03 §4.1：人工分流写入不完整")
        peak = max(peak, expected)
        del chunk
        start = end
        writes += 1
    return writes, peak


def _orders(shards, rows, seed, run):
    """分开两份目标读序，每十七人跳过一人。跨片置乱短段，段内另行洗牌。"""
    rng = random.Random(seed)
    streams = [[], []]
    for part in range(shards):
        people = list(range(part * rows, (part + 1) * rows))
        rng.shuffle(people)
        for stream, dest in enumerate(streams):
            ids = [u for u in people if u % 17 and int(u % 4 == 0) == stream]
            dest.extend(ids[i:i + run] for i in range(0, len(ids), run))
    for dest in streams:
        rng.shuffle(dest)
    return [[user for chunk in dest for user in chunk] for dest in streams]


def _checksum(output, expected):
    if output.seek(0, 2) != expected:
        raise OSError("03 §4.1：人工分流文件长度不符")
    output.seek(0)
    checksum = hashlib.sha256()
    while expected:
        chunk = output.read(min(expected, 2**20))
        if not chunk:
            raise OSError("03 §4.1：人工分流文件提前结束")
        checksum.update(chunk)
        expected -= len(chunk)
    return checksum.hexdigest()


def measure(directory, *, shards, rows, width, seed, run, size):
    """报告每路摘要及端到端时间。写入时间只包括排序、重排、定位与写入。"""
    if not (all(type(i) is int for i in (shards, rows, width, seed, run, size))
            and 2 <= shards <= 16 and 16 <= rows <= 4096 and 16 <= width <= 65536
            and 0 <= seed <= 2**32 - 1 and 1 <= run <= rows and 1 <= size <= 64
            and shards * rows * width <= 256 * 2**20):
        raise ValueError("03 §4.1：人工分流规模超限或参数错误")
    wall, cpu = time.perf_counter(), time.process_time()
    rng = np.random.default_rng(seed)
    order = _orders(shards, rows, seed, run)
    pending = {u: (i, k) for i, users in enumerate(order) for k, u in enumerate(users)}
    if len(pending) != sum(map(len, order)):
        raise ValueError("01 §6、§8：两份清单中出现重复用户")
    writes = peak = 0
    elapsed = 0.
    with ExitStack() as stack:
        files = [stack.enter_context(tempfile.TemporaryFile(dir=directory, buffering=0)) for _ in order]
        for part in range(shards):
            block = rng.integers(0, 256, (rows, width), dtype=np.uint8)
            users = range(part * rows, (part + 1) * rows)
            routes = [(*pending.pop(u), j) for j, u in enumerate(users) if u in pending]
            begin = time.perf_counter()
            count, payload = _scatter(block, routes, files, size)
            elapsed += time.perf_counter() - begin
            writes += count
            peak = max(peak, payload)
            del block
        if pending:
            raise ValueError("01 §6：人工分片未覆盖全部目标用户")
        checks = [_checksum(f, len(dest) * width) for f, dest in zip(files, order, strict=True)]
    return dict(size=size, users=list(map(len, order)), digests=checks, writes=writes,
                max_write_bytes=peak, write_wall=round(elapsed, 6),
                wall=round(time.perf_counter() - wall, 6), cpu=round(time.process_time() - cpu, 6))


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--shards", type=int, default=4)
    parser.add_argument("--rows", type=int, default=512)
    parser.add_argument("--width", type=int, default=16656)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--run", type=int, default=32, help="洗牌前每个目标段的最大行数")
    parser.add_argument("--sizes", type=int, nargs="+", default=[1, 64])
    args = vars(parser.parse_args())
    out, sizes = args.pop("out"), args.pop("sizes")
    if not out.is_dir() or out.is_symlink() or not 2 <= len(sizes) <= 12 or sizes[0] != 1 or max(sizes) <= 1:
        parser.error("03 §1、§4.1：需要独立目录和逐行起始的合写对照，最多十二次")
    results = []
    for size in sizes:
        row = measure(out, size=size, **args)
        if results and any(row[k] != results[0][k] for k in ("digests", "users")):
            raise ValueError("03 §3：分流后训练或留出行与逐行写入不一致")
        results.append(row)
    print(json.dumps(dict(**args, results=results), ensure_ascii=False))


if __name__ == "__main__":
    main()
