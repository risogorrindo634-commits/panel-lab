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


def measure(out, *, windows, rows, width, workers, seed=17):
    """宽度为每行字节数。按窗口顺序返回校验值，不按并发完成顺序归并。"""
    if not (all(type(v) is int for v in (windows, rows, width, workers, seed))
            and 1 <= windows <= 16 and 1 <= rows <= 4096 and 16 <= width <= 65536
            and 1 <= workers <= windows):
        raise ValueError("03 §4.1：人工暂存的规模或并发度不合法")

    def one(index):
        order = list(range(rows))
        random.Random(seed+index).shuffle(order)
        suffix = bytes(width-16)
        with tempfile.TemporaryFile(dir=out, buffering=0) as f:
            for i, pos in enumerate(order):
                f.seek(pos*width)
                if f.write(struct.pack("<QQ", index, i)+suffix) != width:
                    raise OSError("03 §4.1：人工行暂存不完整")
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
            return result.digest()

    start, cpu = time.perf_counter(), time.process_time()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        digest = hashlib.sha256(b"".join(pool.map(one, range(windows)))).hexdigest()
    return dict(workers=workers, wall=round(time.perf_counter()-start, 6),
                cpu=round(time.process_time()-cpu, 6), digest=digest)


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--windows", type=int, default=9)
    p.add_argument("--rows", type=int, default=512)
    p.add_argument("--width", type=int, default=16656)
    p.add_argument("--workers", type=int, nargs="+", required=True)
    a = p.parse_args()
    if not a.out.is_dir() or a.out.is_symlink() or len(a.workers) > 12:
        p.error("03 §1、§4.1：需独立可写目录，一次最多十二次人工核对")
    result = [measure(a.out, windows=a.windows, rows=a.rows, width=a.width, workers=n) for n in a.workers]
    if len({r["digest"] for r in result}) != 1:
        raise ValueError("03 §3：人工暂存的字节读序不一致")
    print(json.dumps(dict(rows=a.rows, width=a.width, windows=a.windows, results=result)))


if __name__ == "__main__":
    main()
