"""07 §5.4。真实入口的合成反例，刻意不提供训练目录、签名、标签或设备标识。"""
from copy import deepcopy
import json
from pathlib import Path
import time

import pytest

from deployment import device_samples as samples, pages_sync, sample_pools
from tools.system_monitor import WEEK

T = 1_780_000_000
BOOK = {"flying": [{"batch": 9, "question": None}],
        "questions": [{"executions": [{"batch": 8}]}]}


def point(t=T, ms=0):
    return [t, 3, 2, 2, 110, 110, 2, 25, 256, ms, 2 if ms else 0, ms * 2, 0, 0]


def record(folder, rows, key="9-0-2-1"):
    path = folder / f"{key}-{rows[0][0]}.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def test_bounded_devices_only_per_registered_batch(tmp_path):
    assert samples.project(None, BOOK, now=T) is None
    first = record(tmp_path, [point(), point(T + 300, 300000)])
    record(tmp_path, [point(T + 900)])
    record(tmp_path, [point()], "8-1-2-1")
    latest = samples.project(None, BOOK, tmp_path, now=T + 900)
    assert [(p["batch"], len(p["rows"])) for p in latest["pools"]] == [(8, 1), (9, 3)]
    # 同一目录连续发布不重复累计，不刷新最后一次采样时间。文件滚动也不能把历史清掉。
    assert samples.project(latest, BOOK, tmp_path, now=T + 1000) == latest
    first.unlink()
    assert samples.project(latest, BOOK, tmp_path, now=T + 1000) == latest
    record(tmp_path, [point(T + 600)])
    with pytest.raises(ValueError):
        samples.project(latest, BOOK, tmp_path, now=T + 1000)


def test_left_open_retention_does_not_keep_cpu_across_expiry(tmp_path):
    record(tmp_path, [point(), point(T + 300, 300000)])
    old = samples.project(None, BOOK, tmp_path, now=T + 300)
    new = samples.project(old, BOOK, tmp_path, now=T + WEEK)
    assert new["pools"][0]["rows"] == [point(T + 300)]
    assert old["pools"][0]["rows"][1][9] == 300000
    assert samples.project(new, BOOK, now=T + WEEK + 300) == new
    assert samples.project(new, BOOK, tmp_path, now=T + WEEK + 300)["pools"] == []


def test_larger_pool_does_not_change_old_denominator(tmp_path):
    # 以一张卡启动定长观测，期间本批已经有四个进程。下一段才观测四张卡。
    small = [T, 4, 1, 1, 36, 36, 1, 10, 20, 0, 0, 0, 0, 0]
    record(tmp_path, [small], "9-1-1-0")
    first = samples.project(None, BOOK, tmp_path, now=T)
    record(tmp_path, [point(T + 2700)], "9-1-4-0")
    second = samples.project(first, BOOK, tmp_path, now=T + 2700)
    assert second["pools"][0]["slots"] == [1, 4]
    assert second["pools"][0]["rows"][0] == small
    assert samples.project(second, BOOK, tmp_path, now=T + WEEK)["pools"][0]["slots"] == [4]
    altered = deepcopy(second)
    altered["pools"][0]["slots"] = [4, 4]
    altered["digest"] = samples._digest(altered["at"], altered["pools"])
    with pytest.raises(ValueError):
        samples.advance(first, altered, BOOK, now=T + 2700)


@pytest.mark.parametrize("change", ["unknown", "field", "missing", "slots", "cpu", "seen", "overwrite",
                                    "time", "bool", "repeat", "digest", "double", "future"])
def test_relay_does_not_trust_recomputed_digest(tmp_path, change):
    record(tmp_path, [point()])
    original = samples.project(None, BOOK, tmp_path, now=T)
    changed = deepcopy(original)
    pool = changed["pools"][0]
    if change == "unknown":
        pool["batch"] = 99
    elif change == "field":
        pool["path"] = "不应出现"
    elif change == "missing":
        changed["pools"].clear()
    elif change == "slots":
        pool["slots"] = [3]
    elif change == "cpu":
        pool["cpu"] = 0
    elif change == "seen":
        pool["rows"][0][2] = 3
    elif change == "overwrite":
        pool["rows"][0][7] += 1
    elif change == "time":
        changed["at"] -= 1
    elif change == "bool":
        pool["rows"][0][-1] = False
    elif change == "repeat":
        pool["rows"].append(point())
    elif change == "double":
        changed["pools"].append(pool)
    elif change == "future":
        changed["at"] += 61
    changed["digest"] = "0" * 64 if change == "digest" else samples._digest(changed["at"], changed["pools"])
    with pytest.raises(ValueError):
        samples.advance(original, changed, BOOK, now=T)


def test_only_complete_lines_from_the_dedicated_directory(tmp_path):
    p = record(tmp_path, [point()])
    with p.open("a") as out:
        out.write("[")
    assert samples.project(None, BOOK, tmp_path, now=T)["pools"][0]["rows"] == [point()]
    with p.open("a") as out:
        out.write("]\n")
    with pytest.raises(ValueError):
        samples.project(None, BOOK, tmp_path, now=T)
    p.rename(tmp_path / "other")
    p.symlink_to(tmp_path / "other")
    with pytest.raises(ValueError):
        samples.project(None, BOOK, tmp_path, now=T)


def test_public_rebuild_preserves_samples_and_registry(tmp_path):
    root = Path(__file__).resolve().parents[1]
    raw, previous, out = (tmp_path / k for k in ("samples", "previous", "out"))
    for folder in raw, previous, out:
        folder.mkdir()
    source = {"registry": BOOK, "research": {"runs": []}}
    for folder in previous, out:
        (folder / "latest.json").write_text(json.dumps(source))
    p = record(raw, [point(int(time.time()) - 10)])
    sent = pages_sync.devices(root, previous, out, raw)
    assert json.loads((out / "latest.json").read_bytes()) == dict(source, devices=sent)
    assert pages_sync.devices(root, out, previous) == sent
    before = (out / "latest.json").read_bytes()
    p.write_text('["私有内容"]\n')
    with pytest.raises(pages_sync.SyncError):
        pages_sync.devices(root, previous, out, raw)
    assert (out / "latest.json").read_bytes() == before


def test_two_batches_share_one_query_without_cross_accounting(tmp_path, monkeypatch):
    # 两批模拟计数，不调用驱动或真实进程，也不等待。第二轮驱动超时，第三轮有缺口。
    a, b, out = [tmp_path / n for n in ("a", "b", "out")]
    for p in a, b, out:
        p.mkdir()
    calls, sleeps, nice = [], [], []
    moment = [T]

    def sleep(seconds):
        sleeps.append(seconds)
        moment[0] += seconds if len(sleeps) == 1 else 900

    def query(cmd, **kwargs):
        calls.append((cmd, kwargs["timeout"]))
        if len(calls) == 2:
            raise sample_pools.subprocess.TimeoutExpired(cmd, 5)
        return """
| 0  NPU | OK | 1 | 0 |
| 0 | 00:01 | 7 0 / 0 50 / 100 |
| 1  NPU | OK | 1 | 0 |
| 0 | 00:02 | 9 0 / 0 10 / 100 |
| Process id | x | x |
| 0 0 | 101 | x |
| 1 0 | 102 | x |
"""

    monkeypatch.setattr(sample_pools.os, "nice", nice.append)
    monkeypatch.setattr(sample_pools.time, "sleep", sleep)
    monkeypatch.setattr(sample_pools.time, "monotonic", lambda: moment[0])
    monkeypatch.setattr(sample_pools.time, "time", lambda: moment[0])
    monkeypatch.setattr(sample_pools.subprocess, "check_output", query)
    monkeypatch.setattr(sample_pools.sample, "_trainers",
                        lambda p, uid: {101 if p == a else 102: (3, 4, 5, 6)})
    sample_pools.collect(out, 0, 916, [(8, 0, a, [0]), (9, 0, b, [1])], 3)
    assert calls == [(["npu-smi", "info"], 5)] * 3 and sleeps == [300, 300] and nice == [19]
    pools = samples.project(None, BOOK, out, now=moment[0])["pools"]
    assert [p["rows"][0][4] for p in pools] == [7, 9]
    for p in pools:
        assert p["rows"][1][2:6] == [0, 0, 0, 0] and p["rows"][1][9] == 300000
        assert p["rows"][2][9:] == [0] * 5


@pytest.mark.parametrize("overlap", ["batch", "slots", "root", "limit", "output"])
def test_reject_overlapping_scopes_before_sampling(tmp_path, overlap):
    a, b, out = [tmp_path / n for n in ("a", "b", "out")]
    for p in a, b, out:
        p.mkdir()
    other = (8 if overlap == "batch" else 9, 0, a if overlap == "root" else b,
             [0] if overlap == "slots" else [1])
    with pytest.raises(ValueError):
        sample_pools.collect(a if overlap == "output" else out, 0, 916,
                             [(8, 0, a, [0]), other], 289 if overlap == "limit" else 1)
    assert not list(out.iterdir())
