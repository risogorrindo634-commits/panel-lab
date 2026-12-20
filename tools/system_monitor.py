"""M9 · 03§4、07§5。只核对公开计数和抽样区间。资源观测不写回执行或评测账本。"""
from datetime import datetime, timezone
import json
import re
import struct

from tools import research_pages as pages

CATALOG = "484bc08cef8cd18c3961c990fe282aa7be976ddf676a27d8b48a3fb184631726"
BAD = "系统观测缺少证据或超出登记范围"


def _check(ok):
    pages.require(ok, BAD)


def _integer(value, high, low=0):
    _check(type(value) is int and low <= value <= high)


def _sha(value):
    _check(type(value) is str and re.fullmatch("[0-9a-f]{64}", value))


def _array(item, length):
    _check(type(item) is list and len(item) == length)


def catalog(source):
    raw = pages.read(source / "window-studies.json")
    pages.require(pages.digest(raw) == CATALOG, "窗口登记摘要不匹配")
    data = json.loads(raw, object_pairs_hook=pages._unique)
    pages.exact(data, "preparations studies")
    specs = data["studies"]
    for item in data["preparations"]:
        _array(item, 3)
        dataset, strategy, weeks = item
        _check(dataset in ("yambda_5b", "vk_lsvd") and strategy in ("dense", "disjoint_targets", "recent"))
        _check(type(weeks) is list and weeks and all(type(w) is int and w > 0 for w in weeks))
        _check(sorted(set(weeks)) == weeks)
    for spec in specs:
        pages.exact(spec, "key prep version release study proposal pools interval task design primary audit diagnostic_until")
        _integer(spec["prep"], len(data["preparations"]) - 1)
        _check(re.fullmatch("[a-z0-9-]+", spec["key"]) and re.fullmatch("[0-9a-f]{40}", spec["release"]))
        for k in ("study", "proposal"):
            _sha(spec[k])
        _check(spec["task"] == "drop_50" and spec["version"] == "1.6" and spec["design"] == "weekpair"
               and spec["primary"] == "pwm_volume_delta1")
        _check(type(spec["pools"]) is list and spec["pools"])
        for cap in spec["pools"]:
            _integer(cap, 16, 1)
        _check(sum(spec["pools"]) <= 16)
        _integer(spec["interval"], 3600, 300)
        _integer(spec["diagnostic_until"], 4_102_444_800)
        if spec["audit"] is not None:
            _sha(spec["audit"])
    for field in ("study", "key", "proposal"):
        _check(len({s[field] for s in specs}) == len(specs))
    return data


def _series(rows, capacity, interval, start, end):
    """缺测用空序列或零覆盖表示。整卡采样与有本轮进程的子集分别计数。"""
    _check(type(rows) is list and len(rows) <= 5760)
    last = None
    for row in rows:
        _array(row, 14)
        (t, train, seen, owned, load, own_load, busy, used, total, ms, tracked, cpu, read, written) = row
        for value in row:
            _integer(value, 2**53 - 1)
        _check(start <= t <= end and (last is None or t - last[0] >= interval - 2))
        _check(owned <= train <= capacity and owned <= seen <= capacity and busy <= owned)
        _check(busy <= own_load <= busy * 100 and 0 <= load - own_load <= (seen - owned) * 100)
        _check(used <= total <= owned * 1024**2 and (owned == 0) == (total == 0))
        # 间断后必须重新取基点。不能把断线期间的累计值算到一个采样周期里。
        if ms:
            _check(last is not None and abs(t - last[0] - ms / 1000) < 2 and
                   interval * 1000 - 2000 <= ms <= interval * 1500 and tracked <= min(train, last[1]))
        else:
            _check(tracked == 0)
        _check(cpu <= ms * 4096 and max(read, written) <= 2**30)
        _check(tracked or cpu + read + written == 0)
        last = row


def _prep(item, end):
    if item is None:
        return
    _array(item, 4)
    start, until, status, cpu = item
    _integer(start, end, 1)
    _integer(until, end, start)
    _check(status in ("running", "done", "failed"))
    if cpu is not None:
        _integer(cpu, (until - start + 1) * 4096)


def _phases(phase, row):
    # 只接收已结算单次训练的五段墙钟毫秒。旧版本不从 CPU 或读写量推断分段。
    if phase is not None:
        _check(row["state"] == "settled")
        _array(phase, 5)
        for value in phase:
            _integer(value, 7_200_000)
        _check(0 < sum(phase) <= row["card_hours"] * 3_600_000 + 10)


def audit(rows):
    # 避免浏览器与 Python 对相同的浮点数采用不同的十进制序列化。
    payload = [[r["arm"], r["seed"], r["receipt"], r["expected_steps"], r["parameters"], r["peak_bytes"],
                struct.pack(">ddd", r["card_hours"], r["val_auc"], r["val_ap"]).hex()] for r in rows]
    return pages.digest(pages.encode(payload).rstrip())


def _telemetry(data):
    return [data["at"], data["preparations"],
            [[b["progress"]["study"], b["pools"], b["phases"]] for b in data["batches"]]]


def checksum(data):
    """遥测使用仅含整数、受控字符串、空值的固定顺序载荷，供浏览器逐字节核对。"""
    return pages.digest(pages.encode(_telemetry(data)).rstrip())


def validate(data, definitions, plans, history):
    pages.exact(data, "schema at preparations batches digest")
    _integer(data["schema"], 1, 1)
    _integer(data["at"], 4_102_444_800, 1)
    _array(data["preparations"], len(definitions["preparations"]))
    for item in data["preparations"]:
        _prep(item, data["at"])
    batches = data["batches"]
    _check(type(batches) is list and len(batches) <= len(definitions["studies"]))
    _check(not batches or (len(history) == len(plans) + 3 and
                            all(type(h) is dict and h.get("verified") is True for h in history)))
    previous = list(history)
    for batch, spec in zip(batches, definitions["studies"]):
        pages.exact(batch, "progress pools phases")
        base = next(p for p in plans if p["key"] == spec["design"])
        run = batch["progress"]
        # 配方顺序可复用，参数量、步数和回执不能跨窗口借用。整批成绩另绑定已核验的摘录摘要。
        _check(previous[-1]["verified"])
        pages._validate_training(run, spec["study"], tuple(item[0] for item in base["design"]))
        _check(run["date"] >= previous[-1]["date"])
        end = int(datetime.strptime(run["date"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp())
        prep = data["preparations"][spec["prep"]]
        _check(prep and prep[2] == "done" and prep[1] <= end <= data["at"])
        if run["verified"]:
            old = {r["receipt"] for p in previous for r in p["rows"]}
            _check(not any(row["receipt"] in old for row in run["rows"]))
            _check(spec["audit"] == audit(run["rows"]))
        _array(batch["pools"], len(spec["pools"]))
        for series, cap in zip(batch["pools"], spec["pools"], strict=True):
            cut = spec["diagnostic_until"]
            _check(type(series) is list and all(type(x) is list and len(x) == 14
                                                and type(x[0]) is int for x in series))
            diagnostic = sum(r[0] <= cut for r in series)
            _series(series[:diagnostic], cap, 15, prep[1], min(end, cut))
            _series(series[diagnostic:], cap, spec["interval"], max(prep[1], cut + 1), end)
        _array(batch["phases"], len(run["rows"]))
        for phase, row in zip(batch["phases"], run["rows"], strict=True):
            _phases(phase, row)
        previous.append(run)
    _check(data["digest"] == checksum(data))
    return data


def main():
    """将白名单摘要封装给研究页。不得给工具传训练目录、日志或回执。"""
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for field in ("source", "latest", "summary", "out"):
        parser.add_argument("--"+field, type=Path, required=True)
    args = parser.parse_args()
    plans = pages._plans(pages.read(args.source / "rounds.json"))
    previous = json.loads(pages.read(args.latest), object_pairs_hook=pages._unique)
    runs = [previous.get(k) for k in ("pilot", "bridge", "grouping")] + previous.get("followups", [])
    pages.require(previous.get("study") == pages.REVIEWED and previous.get("schema") == 1, "研究历史不符")
    public = json.loads(pages.read(args.summary), object_pairs_hook=pages._unique)
    pages.exact(public, "schema at preparations batches")
    try:
        public["digest"] = checksum(public)
    except (KeyError, TypeError) as exc:
        raise ValueError("07§5.4：观测摘要字段不完整") from exc
    specs = catalog(args.source)
    validate(public, specs, plans, runs)
    if "system" in previous:
        old = validate(previous["system"], specs, plans, runs)
        check_progress(old, public)
    with args.out.open("xb") as out:
        out.write(pages.encode(public))


def check_progress(old, new):
    """07 §5.4。追加读数，不覆盖结算、已有阶段时长、旧观察点或已结束准备作业。"""
    _check(old["at"] <= new["at"] and len(old["batches"]) <= len(new["batches"]))
    for first, last in zip(old["preparations"], new["preparations"], strict=True):
        if first is not None:
            _check(last and first[0] == last[0] and first[1] <= last[1]
                   and (first[2] == "running" or first == last))
    for before, after in zip(old["batches"], new["batches"]):
        a, b = before["progress"], after["progress"]
        _check(a["study"] == b["study"] and a["date"] <= b["date"] and
               (not a["verified"] or b["verified"]) and (not a["stop"] or b["stop"]))
        for x, y in zip(a["rows"], b["rows"], strict=True):
            if x["state"] in ("settled", "failed"):
                _check(all(y.get(k) == v for k, v in x.items()))
            else:
                states = {"queued": 0, "reserved": 1, "started": 2, "settled": 3, "failed": 3}
                _check(states[x["state"]] <= states[y["state"]])
        for x, y in zip(before["pools"], after["pools"], strict=True):
            _check(x == y[:len(x)])
        for x, y in zip(before["phases"], after["phases"], strict=True):
            _check(x is None or x == y)


if __name__ == "__main__":
    main()
