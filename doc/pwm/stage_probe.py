"""03 §4.1。仅用临时合成行核对同一文件系统上的并发暂存时间，不读面板或运行模型。"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import random
import struct
import tempfile
import time


def measure(out, *, windows, rows, width, workers, seed=17, block_rows=None):
    """宽度为每行字节数。按窗口顺序返回校验值，不按并发完成顺序归并。"""
    report_blocks = block_rows is not None
    if not report_blocks:
        block_rows = 1
    if not (all(type(v) is int for v in (windows, rows, width, workers, seed, block_rows))
            and 1 <= windows <= 16 and 1 <= rows <= 4096 and 16 <= width <= 65536
            and 1 <= workers <= windows and 1 <= block_rows <= 64):
        raise ValueError("03 §4.1：人工暂存的规模或并发度不合法")

    def one(index):
        order = list(range(rows))
        random.Random(seed+index).shuffle(order)
        suffix = bytes(width-16)
        with tempfile.TemporaryFile(dir=out, buffering=0) as f:
            writes = 0
            if block_rows == 1:
                # 保留原探针的乱序写入路径。参考字节由独立顺序逐行写出。
                for i, pos in enumerate(order):
                    f.seek(pos*width)
                    if f.write(struct.pack("<QQ", index, i)+suffix) != width:
                        raise OSError("03 §4.1：人工行暂存不完整")
                    writes += 1
            else:
                # 合成样例里本窗位置连续且没有空洞。仅把目标相邻的行合写，
                # 标头仍为置乱前的来源序号。每次合成最多 4 MiB，不保留全窗字节。
                original = sorted(range(rows), key=order.__getitem__)
                for pos in range(0, rows, block_rows):
                    batch = original[pos:pos+block_rows]
                    payload = b"".join(struct.pack("<QQ", index, i)+suffix for i in batch)
                    f.seek(pos*width)
                    if f.write(payload) != len(batch)*width:
                        raise OSError("03 §4.1：人工分块暂存不完整")
                    writes += 1
            if f.seek(0, 2) != width*rows:
                raise OSError("03 §4.1：人工暂存长度不符")
            f.seek(0)
            result = hashlib.sha256()
            left = width*rows
            while left:
                chunk = f.read(min(left, 2**20))
                if not chunk:
                    raise OSError("03 §4.1：人工暂存提前结束")
                result.update(chunk)
                left -= len(chunk)
            return result.digest(), writes

    start, cpu = time.perf_counter(), time.process_time()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(one, range(windows)))
        digest = hashlib.sha256(b"".join(part for part, _ in results)).hexdigest()
    data = dict(workers=workers, wall=round(time.perf_counter()-start, 6),
                cpu=round(time.process_time()-cpu, 6), digest=digest)
    if report_blocks:
        data.update(block_rows=block_rows, writes=sum(n for _, n in results))
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--windows", type=int, default=9)
    p.add_argument("--rows", type=int, default=512)
    p.add_argument("--width", type=int, default=16656)
    p.add_argument("--workers", type=int, nargs="+", required=True)
    p.add_argument("--block-rows", type=int, nargs="+", help="固定并发，从逐行参考开始，最多合写 64 行")
    a = p.parse_args()
    if not a.out.is_dir() or a.out.is_symlink() or len(a.workers) > 12:
        p.error("03 §1、§4.1：需独立可写目录，一次最多十二次人工核对")
    if a.block_rows is not None:
        if (len(a.workers) != 1 or len(a.block_rows) > 12 or a.block_rows[0] != 1
                or not all(1 <= k <= 64 for k in a.block_rows)):
            p.error("03 §3、§4.1：分块核对须固定一种并发，先运行逐行参考，每块至多 64 行，最多十二次")
        sequence = [(a.workers[0], k) for k in a.block_rows]
    else:
        sequence = [(n, None) for n in a.workers]
    result = [measure(a.out, windows=a.windows, rows=a.rows, width=a.width, workers=n, block_rows=k)
              for n, k in sequence]
    if len({r["digest"] for r in result}) != 1:
        raise ValueError("03 §3：人工暂存的字节读序不一致")
    print(json.dumps(dict(rows=a.rows, width=a.width, windows=a.windows, results=result)))


if __name__ == "__main__":
    main()
