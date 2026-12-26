"""07 §5.4。把迁移批次的定长设备观测接到公开快照，不读执行目录和训练内容。

旧窗口的 system 绑定固定任务图。新批次以统一登记中的批号关联，单独核验，
只共享原来 14 个整数的读数格式、保留期和计算方法，不让新批次借用旧图。
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import time

from tools import system_monitor as monitor


def _check(ok):
    if not ok:
        raise ValueError("07 §5.4：迁移设备摘录的范围、时间、读数或历史不符")


def _key(pool):
    return pool["batch"], pool["pool"]


def _digest(at, pools):
    # 浏览器按相同次序构造数组，避免对象键顺序影响摘要。
    rows = [[*_key(p), p["slots"], p["cpu"], p["rows"]] for p in pools]
    raw = json.dumps([1, at, rows], separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def _scope(pool):
    _check(type(pool) is dict and set(pool) == {"batch", "pool", "slots", "cpu", "rows"})
    for key, low, high in (("batch", 1, 10**9), ("pool", 0, 15), ("cpu", 0, 1)):
        _check(type(pool[key]) is int and low <= pool[key] <= high)


def _series(pool, start, end):
    _scope(pool)
    # 训练进程取自整个批次的输出根。定长观测只看启动时指定的卡，后续扩卡或并行强树
    # 都可能使进程数大于采样范围。每个点保留原范围，绝不能按今天的卡数反推。
    rows, slots = pool["rows"], pool["slots"]
    monitor._series(rows, 16 + pool["cpu"], 300, start, end)
    _check(rows and type(slots) is list and len(rows) == len(slots))
    for i, (row, size) in enumerate(zip(rows, slots)):
        _check(type(size) is int and 1 <= size <= 16 and row[2] <= size)
        _check(not i or size == slots[i - 1] or row[9] == 0)


def validate(data):
    _check(type(data) is dict and set(data) == {"schema", "at", "pools", "digest"})
    at, pools = data["at"], data["pools"]
    _check(type(data["schema"]) is int and data["schema"] == 1)
    _check(type(at) is int and 0 < at <= 4_102_444_800 and type(pools) is list)
    last = (0, 0)
    for pool in pools:
        _series(pool, at - monitor.WEEK + 1, at)
        _check(_key(pool) > last)
        last = _key(pool)
    _check(data["digest"] == _digest(at, pools))
    return data


def _retained(old, at):
    if old is None:
        return {}
    _check(validate(old)["at"] <= at)
    return {_key(p): dict(p, rows=rows, slots=p["slots"][-len(rows):]) for p in old["pools"]
            if (rows := monitor._recent(p["rows"], at - monitor.WEEK))}


def advance(old, data, book, *, now=None):
    """发送端和接收端各核一次。只有登记中的在途或历史批次可以发布读数。"""
    at = validate(data)["at"]
    _check(at <= (int(time.time()) if now is None else now) + 60)
    before = _retained(old, at)
    known = {r["batch"] for q in book["questions"] for r in q["executions"]}
    known.update(r["batch"] for r in book.get("flying") or [])
    for p in data["pools"]:
        was = before.pop(_key(p), None)
        _check(p["batch"] in known)
        if was:
            n = len(was["rows"])
            _check(dict(p, rows=p["rows"][:n], slots=p["slots"][:n]) == was)
    _check(not before)
    return data


def _fragments(folder, now):
    """只读专用目录内的数字摘录。采集进程写到一半的末行等下次，不猜补内容。"""
    _check(folder.is_dir() and not folder.is_symlink())
    for path in sorted(folder.iterdir()):
        match = re.fullmatch(r"([1-9][0-9]{0,8})-([0-9]{1,2})-([1-9][0-9]?)-([01])-([0-9]{10})\.jsonl", path.name)
        _check(match and not path.is_symlink() and path.is_file() and path.stat().st_size <= 128 * 1024)
        batch, pool, slots, cpu, start = map(int, match.groups())
        raw = path.read_bytes()
        lines = raw[:raw.rfind(b"\n") + 1].splitlines()
        if not lines:
            continue
        rows = [json.loads(line) for line in lines]
        item = dict(batch=batch, pool=pool, slots=[slots] * len(rows), cpu=cpu, rows=rows)
        _series(item, start, now + 60)
        _check(len(rows) <= 288 and rows[0][0] <= start + 60)
        yield item


def project(old, book, folder=None, *, now=None):
    """时间以实际观测为准。无读数时只有到期清理才更新摘录，重建不会刷新采样时间。"""
    # 主干工作流离线重建只复核既有快照，不按构建机时钟删点。研究主机持目录推进保留期。
    if folder is None:
        return None if old is None else advance(old, old, book, now=old["at"])
    now = int(time.time()) if now is None else now
    streams = list(_fragments(folder, now))
    at = max(now, old["at"] if old else 0, *(p["rows"][-1][0] for p in streams))
    merged = _retained(old, at)
    for p in sorted(streams, key=lambda v: v["rows"][0][0]):
        rows = monitor._recent(p["rows"], at - monitor.WEEK)
        if not rows:
            continue
        target = merged.setdefault(_key(p), dict(p, rows=[], slots=[]))
        _check(p["cpu"] == target["cpu"])
        # 多次发布会重读同一段。相同时刻只接收相同读数，不允许回填断档或改写历史。
        seen = {r[0]: (r, s) for r, s in zip(target["rows"], target["slots"])}
        for row, size in zip(rows, p["slots"][-len(rows):]):
            if row[0] in seen:
                _check((row, size) == seen[row[0]])
            else:
                target["rows"].append(row)
                target["slots"].append(size)
    pools = [merged[k] for k in sorted(merged)]
    if not pools and old is None:
        return None
    if old and pools == old["pools"]:
        return advance(old, old, book, now=now)
    data = dict(schema=1, at=at, pools=pools, digest=_digest(at, pools))
    return advance(old, data, book, now=now)


def attach(latest, data):
    """只老化旧监控读数，旧任务进度、账目和实验登记均原样保留。"""
    if data is not None:
        latest["devices"] = data
        if latest.get("system") and latest["system"]["at"] < data["at"]:
            latest["system"] = monitor.roll(latest["system"], data["at"])
    return latest


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--latest", type=Path, required=True)
    parser.add_argument("--samples", type=Path)
    args = parser.parse_args()
    latest = json.loads(args.latest.read_bytes())
    old = json.loads(args.previous.read_bytes()).get("devices")
    data = project(old, latest["registry"], args.samples)
    if data is not None:
        args.latest.write_bytes(monitor.pages.encode(attach(latest, data)))


if __name__ == "__main__":
    main()
