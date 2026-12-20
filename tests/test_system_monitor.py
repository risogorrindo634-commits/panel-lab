"""03 §4、07 §5.4。观测不改变训练与评价，不把进程数当作设备利用率。"""
import copy
import json
from pathlib import Path
import sys

import pytest

from tools import research_pages as pages
from tools import system_monitor as monitor
from tools import system_sample as sample


SOURCE = Path(__file__).resolve().parents[1] / "doc" / "research"


def test_exclusive_devices_only():
    text = """
| 0  NPU | OK | 1 2 0 / 0 |
| 0 | 00:01 | 5 0 / 0 50 / 100 |
| 1  NPU | OK | 1 2 0 / 0 |
| 0 | 00:02 | 0 0 / 0 20 / 100 |
| 2  NPU | OK | 1 2 0 / 0 |
| 0 | 00:03 | 99 0 / 0 90 / 100 |
| 3  NPU | OK | 1 2 0 / 0 |
| 0 | 00:04 | N/A 0 / 0 30 / 100 |
| NPU Chip | Process id | Name | Usage |
| 0 0 | 55 | trainer | 7 |
| 2 0 | 99 | external | 8 |
"""
    assert sample._devices(text, {55: ()}, range(4)) == [2, 1, 5, 5, 1, 50, 100]
    assert sample._devices(text + "| 0 0 | 98 | other | 7 |", {55: ()}, range(4)) == [1, 0, 0, 0, 0, 0, 0]
    assert sample._devices(text.split("Process")[0], {}, range(4)) == [0] * 7


def test_cpu_intersection_and_pid_reuse():
    last = {1: (100, 200, 0, 0), 2: (40, 10, 0, 0), 3: (60, 50, 10, 0)}
    now = {1: (100, 450, 1048576, 2097152), 2: (41, 99, 0, 0), 4: (88, 410, 100, 100)}
    assert sample._delta(last, now, 100) == [1, 2500, 1, 2]


@pytest.mark.parametrize("options", [["--interval", "15"], ["--interval", "299"], ["--samples", "289"],
                                    ["--samples", "0"], ["--slots", "1", "1"]])
def test_sampling_rejects_unbounded_or_frequent_calls(monkeypatch, tmp_path, options):
    monkeypatch.setattr(sys, "argv", ["sample", "--outputs", str(tmp_path), "--uid", "100", "--slots", "0", *options])
    with pytest.raises(SystemExit) as e:
        sample.main()
    assert e.value.code != 0


def test_default_interval_after_each_sample_no_catchup(tmp_path, monkeypatch, capsys):
    events = []
    monkeypatch.setattr(sys, "argv", ["sample", "--outputs", str(tmp_path), "--uid", "1", "--slots", "0",
                                      "--samples", "2"])
    monkeypatch.setattr(sample.os, "nice", lambda n: events.append(n))
    monkeypatch.setattr(sample.time, "sleep", lambda n: events.append(n))
    monkeypatch.setattr(sample, "_trainers", lambda *a: {})

    def query(cmd, **kwargs):
        assert cmd == ["npu-smi", "info"] and kwargs["timeout"] <= 5
        events.append("采集")
        raise sample.subprocess.TimeoutExpired(cmd, 5)

    monkeypatch.setattr(sample.subprocess, "check_output", query)
    sample.main()
    assert events == [19, "采集", 300, "采集"]
    rows = [json.loads(s) for s in capsys.readouterr().out.splitlines()]
    assert len(rows) == 2 and all(len(x) == 14 and x[2] == 0 for x in rows)


def _case():
    catalog = monitor.catalog(SOURCE)
    plans = pages._plans(pages.read(SOURCE / "rounds.json"))
    previous = [dict(verified=True, date="2026-12-19T12:20:00Z", rows=[dict(receipt="a"*64)])] * (len(plans)+3)
    spec = catalog["studies"][0]
    start = spec["diagnostic_until"] + 400
    run = dict(study=spec["study"], date="2026-12-20T13:40:00Z", queries=0, predictions=0, stop=False, verified=False,
               rows=[dict(arm=a[0], seed=s, state="queued") for a in plans[-1]["design"] for s in pages.SEEDS])
    for row in run["rows"][:16]:
        row["state"] = "started"
    series = [[start, 8, 8, 4, 180, 180, 4, 4000, 65536, 0, 0, 0, 0, 0],
              [start+300, 8, 8, 4, 120, 120, 4, 5000, 65536, 300000, 7, 100000, 500, 2]]
    item = dict(progress=run, pools=[series, []], phases=[None]*24)
    prep = [[start-600, start-500, "done", None]]+[None]*(len(catalog["preparations"])-1)
    packet = dict(schema=1, at=start+20000, preparations=prep, batches=[item])
    packet["digest"] = monitor.checksum(packet)
    return packet, catalog, plans, previous


def test_no_readings_and_zero_activity_are_distinct():
    data, catalog, plans, history = _case()
    assert monitor.validate(data, catalog, plans, history) == data
    series = data["batches"][0]["pools"][0]
    series.append([series[-1][0]+900, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
    data["digest"] = monitor.checksum(data)
    assert monitor.validate(data, catalog, plans, history)


@pytest.mark.parametrize("bad", [
    "host", "pid", "extra", "duplicate", "unknown", "shared", "percent", "hbm", "missing", "prior", "skip",
    "future", "cpu", "tracking", "negative", "phase", "privacy", "restart", "digest", "query", "duplicate_arm", "stale",
    "fake_cost", "late_prep", "unready", "missing_phase", "step", "float", "fake_interval", "zero", "replay",
])
def test_monitor_privacy_and_consistency_even_with_rebuilt_digest(bad):
    data, catalog, plans, history = _case()
    b = data["batches"][0]
    rows = b["pools"][0]
    run = b["progress"]
    if bad == "host":
        data["hostname"] = "保留在本机"
    elif bad == "pid":
        rows[0].append(1)
    elif bad == "extra":
        b["details"] = {}
    elif bad == "duplicate":
        rows.append(rows[-1])
    elif bad == "unknown":
        rows[0][1] = None
    elif bad == "shared":
        rows[0][3] = 9
    elif bad == "percent":
        rows[0][4] = 801
    elif bad == "hbm":
        rows[0][7] = 99999
    elif bad == "missing":
        rows[0][2] = 0
    elif bad == "prior":
        history.pop()
    elif bad == "skip":
        rows[1][0] += 600
    elif bad == "future":
        data["at"] = rows[0][0]
    elif bad == "cpu":
        rows[1][11] = -10
    elif bad == "tracking":
        rows[1][10] = 0
    elif bad == "negative":
        rows[1][12] = -1
    elif bad == "phase":
        b["phases"][0] = [1, 2, 3, 4, 5]
    elif bad == "privacy":
        data["preparations"][1] = ["私有日志"]
    elif bad == "digest":
        data["digest"] = "0"*64
    elif bad == "query":
        run["queries"] = 1
    elif bad == "duplicate_arm":
        run["rows"][3]["arm"] = run["rows"][0]["arm"]
    elif bad == "stale":
        run["study"] = "0"*64
    elif bad == "fake_cost":
        run["rows"][0]["card_hours"] = 0.25
    elif bad == "late_prep":
        data["preparations"][0][1] = data["at"]
    elif bad == "unready":
        data["preparations"][0][2] = "running"
    elif bad == "missing_phase":
        b["phases"].pop()
    elif bad == "step":
        rows[1][9] = 15000
    elif bad == "float":
        rows[0][1] = 8.0
    elif bad == "restart":
        rows[1][0] = rows[0][0]+60
        rows[1][9:] = [0]*5
    elif bad == "fake_interval":
        rows[1][0] = rows[0][0]+15
        rows[1][9] = 15000
    elif bad == "zero":
        rows[1][9] = 0
    elif bad == "replay":
        data["batches"].append(copy.deepcopy(b))
    if bad != "digest":
        data["digest"] = monitor.checksum(data)
    with pytest.raises(ValueError):
        monitor.validate(data, catalog, plans, history)


def test_complete_manifest_rejects_changed_grade_and_old_receipt():
    data, defs, plans, history = _case()
    b = data["batches"][0]
    run = b["progress"]
    run["verified"] = True
    for i, row in enumerate(run["rows"]):
        row.update(state="settled", card_hours=0.25, exit_code=0, expected_steps=70, parameters=120,
                   val_auc=0.7, val_ap=0.4, peak_bytes=1024, receipt=pages.digest(bytes(i)))
    b["phases"][0] = [1200, 2003, 1030, 430, 15000]
    data["digest"] = monitor.checksum(data)
    with pytest.raises(ValueError):
        monitor.validate(data, defs, plans, history)
    defs["studies"][0]["audit"] = monitor.audit(run["rows"])
    assert monitor.validate(data, defs, plans, history)
    run["rows"][0]["val_auc"] += 1e-8
    with pytest.raises(ValueError):
        monitor.validate(data, defs, plans, history)
    run["rows"][1]["receipt"] = "a"*64
    defs["studies"][0]["audit"] = monitor.audit(run["rows"])
    with pytest.raises(ValueError):
        monitor.validate(data, defs, plans, history)


def test_progress_cannot_erase_sampling_or_undo_queue():
    data, *_ = _case()
    monitor.check_progress(data, data)
    new = copy.deepcopy(data)
    new["batches"][0]["progress"]["rows"][0]["state"] = "queued"
    with pytest.raises(ValueError):
        monitor.check_progress(data, new)
    new = copy.deepcopy(data)
    new["batches"][0]["pools"][0].pop()
    with pytest.raises(ValueError):
        monitor.check_progress(data, new)
    new = copy.deepcopy(data)
    new["preparations"][0][1] += 1
    with pytest.raises(ValueError):
        monitor.check_progress(data, new)


def test_catalog_and_navigation_retain_both_views(tmp_path):
    root = SOURCE
    original = (root / "window-studies.json").read_bytes()
    (tmp_path / "window-studies.json").write_bytes(original+b"\n")
    with pytest.raises(ValueError, match="窗口登记"):
        monitor.catalog(tmp_path)
    js = pages.read(root / "viewer.js").decode()
    assert "['timeline','实验时间线'],['decisions','决策回放']" in js
    assert "研究过程视图" in js and "k==='window-study'" in js and "k==='windows'" not in js
    assert "window-study" not in {p["key"] for p in pages._plans(pages.read(root / "rounds.json"))}


def test_cli_accepts_only_checked_aggregate_and_new_output(tmp_path, monkeypatch):
    data, _, _, runs = _case()
    latest, input_file, out = [tmp_path / file for file in ("public", "summary", "out")]
    latest.write_bytes(pages.encode(dict(schema=1, study=pages.REVIEWED, pilot=runs[0], bridge=runs[1],
                                        grouping=runs[2], followups=runs[3:])))
    raw = {k: v for k, v in data.items() if k != "digest"}
    input_file.write_bytes(pages.encode(raw))
    monkeypatch.setattr(sys, "argv", ["monitor", "--source", str(SOURCE), "--latest", str(latest),
                                      "--summary", str(input_file), "--out", str(out)])
    monitor.main()
    assert json.loads(out.read_bytes()) == data
    with pytest.raises(FileExistsError):
        monitor.main()
    raw["internal"] = "不应公开"
    input_file.write_bytes(pages.encode(raw))
    with pytest.raises(ValueError):
        monitor.main()
