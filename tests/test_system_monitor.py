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
    assert "研究历程视图" in js and "k==='window-study'" in js and "k==='windows'" not in js
    assert "window-study" not in {p["key"] for p in pages._plans(pages.read(root / "rounds.json"))}


def test_cli_accepts_only_checked_aggregate_and_new_output(tmp_path, monkeypatch):
    data, _, _, runs = _case()
    monkeypatch.setattr(monitor.time, "time", lambda: data["at"])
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
    raw["at"] += monitor.WEEK
    input_file.write_bytes(pages.encode(raw))
    with pytest.raises(ValueError):
        monitor.main()
    raw["at"] = data["at"]
    raw["internal"] = "不应公开"
    input_file.write_bytes(pages.encode(raw))
    with pytest.raises(ValueError):
        monitor.main()


def test_window_removes_only_expired_prefix_and_cross_boundary_deltas():
    data, defs, plans, history = _case()
    b = data["batches"][0]
    rows = b["pools"][0]
    start = rows[0][0]
    rows.append([start+600] + rows[-1][1:])
    data["digest"] = monitor.checksum(data)
    before = copy.deepcopy(data)
    at = start + 7 * 86400
    warm = monitor.roll(data, at-1)
    assert warm["batches"][0]["pools"][0] == rows
    current = monitor.roll(data, at)
    left = current["batches"][0]["pools"][0]
    assert left == [rows[1][:9]+[0]*5, rows[2]]
    assert current["preparations"][0] == [None, data["preparations"][0][1], "done", None]
    assert current["batches"][0]["progress"] == b["progress"] and data == before
    assert monitor.validate(current, defs, plans, history) == current
    assert monitor.roll(current, at) == current
    monitor.check_progress(data, current)
    monitor.check_progress(warm, current)
    assert monitor.roll(current, at+600)["batches"][0]["pools"] == [[], []]
    with pytest.raises(ValueError):
        monitor.roll(current, at-1)


@pytest.mark.parametrize("bad", ["premature", "history", "delta", "resurrect", "duration", "cost", "tail"])
def test_expiry_cannot_rewrite_retained_history_or_settlement(bad):
    data, defs, plans, history = _case()
    b = data["batches"][0]
    b["progress"]["rows"][0].update(state="settled", card_hours=0.5, exit_code=0)
    start = b["pools"][0][0][0]
    data["digest"] = monitor.checksum(data)
    new = monitor.roll(data, start + monitor.WEEK)
    rows = new["batches"][0]["pools"][0]
    if bad == "premature":
        rows.clear()
    elif bad == "history":
        rows[0][7] += 100
    elif bad == "delta":
        rows[0][9:] = b["pools"][0][1][9:]
    elif bad == "resurrect":
        rows.insert(0, b["pools"][0][0])
    elif bad == "duration":
        new["preparations"][0] = data["preparations"][0]
    elif bad == "cost":
        new = copy.deepcopy(new)
        new["batches"][0]["progress"]["rows"][0]["card_hours"] = 0.25
    elif bad == "tail":
        new["preparations"][0][1] -= 1
    new["digest"] = monitor.checksum(new)
    with pytest.raises(ValueError):
        monitor.validate(new, defs, plans, history)
        monitor.check_progress(data, new)


def test_expire_without_new_sampling_preserves_evidence_and_input(tmp_path, monkeypatch):
    data, defs, plans, history = _case()
    b = data["batches"][0]
    b["progress"]["rows"][0].update(state="settled", card_hours=0.5, exit_code=0)
    b["phases"][0] = [300, 3000, 1500, 3100, 14000]
    data["digest"] = monitor.checksum(data)
    now = data["at"] + monitor.WEEK
    latest, out = tmp_path/"latest", tmp_path/"out"
    content = pages.encode(dict(schema=1, study=pages.REVIEWED, system=data, pilot=history[0],
                                bridge=history[1], grouping=history[2], followups=history[3:]))
    latest.write_bytes(content)
    monkeypatch.setattr(monitor.time, "time", lambda: now)
    monkeypatch.setattr(sys, "argv", ["monitor", "--source", str(SOURCE), "--latest", str(latest),
                                      "--expire", "--out", str(out)])
    monitor.main()
    assert latest.read_bytes() == content
    result = json.loads(out.read_bytes())
    assert result["at"] == now
    assert monitor.validate(result, defs, plans, history) == result
    assert result["batches"][0] == dict(progress=b["progress"], pools=[[], []], phases=[None]*24)
    assert result["preparations"][0] == [None, data["preparations"][0][1], "done", None]


def test_raw_input_is_checked_before_trimming_old_points(tmp_path, monkeypatch):
    data, defs, plans, history = _case()
    latest, input_file, out = [tmp_path/n for n in ("public", "summary", "out")]
    latest.write_bytes(pages.encode(dict(schema=1, study=pages.REVIEWED, system=data, pilot=history[0],
                                        bridge=history[1], grouping=history[2], followups=history[3:])))
    raw = {k: copy.deepcopy(v) for k, v in data.items() if k != "digest"}
    raw["at"] += monitor.WEEK
    monkeypatch.setattr(monitor.time, "time", lambda: raw["at"])
    monkeypatch.setattr(sys, "argv", ["monitor", "--source", str(SOURCE), "--latest", str(latest),
                                      "--summary", str(input_file), "--out", str(out)])
    rows = raw["batches"][0]["pools"][0]
    rows[0].append("不允许出现的旧字段")
    input_file.write_bytes(pages.encode(raw))
    with pytest.raises(ValueError):
        monitor.main()
    assert not out.exists()
    rows[0].pop()
    input_file.write_bytes(pages.encode(raw))
    monitor.main()
    new = json.loads(out.read_bytes())
    assert new == monitor.roll(data, raw["at"])
    assert monitor.validate(new, defs, plans, history)


def test_two_pools_full_week_is_bounded_by_measurement_time():
    # 先构造两周，确保产物中两池各有 2016 个常规点。以整数秒排序，不依赖日期或本地时区。
    packet, defs, plans, history = _case()
    b = packet["batches"][0]
    base = b["pools"][0][0]
    start = base[0]
    packet["at"] = start + monitor.WEEK*2
    b["progress"]["date"] = monitor.datetime.fromtimestamp(packet["at"], monitor.timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ")
    count = monitor.WEEK//300
    points = [[start+i*300, *base[1:]] for i in range(2*count+1)]
    b["pools"] = [points, points]
    packet["digest"] = monitor.checksum(packet)
    monitor.validate(packet, defs, plans, history, incoming=True)
    with pytest.raises(ValueError):
        monitor.validate(packet, defs, plans, history)
    recent = monitor.roll(packet, packet["at"])
    assert monitor.validate(recent, defs, plans, history)
    assert [len(s) for s in recent["batches"][0]["pools"]] == [2016, 2016]
    assert len(pages.encode(recent)) < 500_000


def test_previous_snapshot_allows_only_a_valid_preparation_prefix():
    data, defs, plans, history = _case()
    data["preparations"] = data["preparations"][:4]
    data["digest"] = monitor.checksum(data)
    assert monitor.previous_snapshot(data, defs, plans, history) == data
    data["preparations"] = []
    data["digest"] = monitor.checksum(data)
    with pytest.raises(ValueError):
        monitor.previous_snapshot(data, defs, plans, history)


def _after_failure():
    data, defs, plans, history = _case()
    first, = data["batches"]
    second = copy.deepcopy(first)
    origin = dict(defs["studies"][0], audit=None)
    parent = first["progress"]
    parent["stop"] = True
    for row in parent["rows"][:15]:
        row.update(state="settled", card_hours=0.375, exit_code=0)
    parent["rows"][15].update(state="failed", card_hours=0.125, exit_code=137)
    new = dict(origin, key="next", prep=2, version="1.9", study=pages.digest(b"new"),
               proposal=pages.digest(b"another"), diagnostic_until=0, memory=None)
    new["after_failure"] = monitor.failed_transition(parent, new["study"])
    defs["studies"] = [origin, new]
    second["progress"].update(study=new["study"], date="2026-12-20T14:00:00Z")
    second["pools"] = [[], []]
    data["preparations"][2] = list(data["preparations"][0])
    data["batches"].append(second)
    data["digest"] = monitor.checksum(data)
    return data, defs, plans, history


def test_settled_failure_can_precede_an_independent_study():
    data, defs, plans, history = _after_failure()
    first, last = data["batches"]
    assert monitor.validate(data, defs, plans, history)
    # 旧版本的截点没有新批，仍可作为“仅追加”的校验起点。
    old = copy.deepcopy(data)
    old["batches"].pop()
    old["digest"] = monitor.checksum(old)
    monitor.previous_snapshot(old, defs, plans, history)
    monitor.check_progress(old, data)
    assert not first["progress"]["verified"] and first["progress"]["stop"]
    run = last["progress"]
    run["verified"] = True
    for i, row in enumerate(run["rows"]):
        row.update(state="settled", card_hours=0.2, exit_code=0, expected_steps=30,
                   parameters=100, peak_bytes=2000, val_auc=0.71, val_ap=0.41, receipt=pages.digest(bytes(i)))
    spec = defs["studies"][-1]
    spec["audit"] = monitor.audit(run["rows"])
    assert monitor.validate(data, defs, plans, history)
    run["rows"][0]["receipt"] = history[0]["rows"][0]["receipt"]
    spec["audit"] = monitor.audit(run["rows"])
    with pytest.raises(ValueError):
        monitor.validate(data, defs, plans, history)


@pytest.mark.parametrize("error", ["missing", "cost", "exit", "active", "reserved", "still_open",
                                   "no_failure", "wrong_target", "legacy", "completed", "private"])
def test_reject_unaccounted_or_reassigned_failure(error):
    data, defs, plans, history = _after_failure()
    parent, child = (b["progress"] for b in data["batches"])
    new = defs["studies"][1]
    if error == "missing":
        del new["after_failure"]
    elif error == "cost":
        parent["rows"][0]["card_hours"] += 1e-10
    elif error == "exit":
        parent["rows"][15]["exit_code"] = 1
    elif error in ("active", "reserved"):
        parent["rows"][-1]["state"] = "started" if error == "active" else "reserved"
    elif error == "still_open":
        parent.update(stop=False)
        parent["rows"][15].update(state="settled", exit_code=0)
    elif error == "no_failure":
        parent["rows"][15].update(state="settled", exit_code=0)
    elif error == "wrong_target":
        child["study"] = new["study"] = pages.digest(b"wrong")
    elif error == "legacy":
        new["version"] = "1.8"
    elif error == "completed":
        defs["studies"][0]["audit"] = "1"*64
    else:
        parent["rows"][0]["host"] = "private"
    data["digest"] = monitor.checksum(data)
    with pytest.raises(ValueError):
        monitor.validate(data, defs, plans, history)


def test_two_window_batches_need_distinct_receipts_and_completed_prefix():
    """04 §4、07 §5.4。同配方和种子可重复，不跨窗口借用回执、成绩或步数。"""
    data, defs, plans, history = _case()
    first = data["batches"][0]
    second = copy.deepcopy(first)
    # 不依赖公开清单里已有多少个批次。后一个窗口可以在前一批运行时先准备好。
    one = defs["studies"][0]
    two = dict(one, key="short", prep=2, study=pages.digest(b"short"), proposal=pages.digest(b"plan"),
               audit=None, diagnostic_until=0, memory=None)
    defs["studies"] = [one, two]
    second["progress"]["study"] = two["study"]
    second["progress"]["date"] = "2026-12-20T14:00:00Z"
    second["pools"] = [[], []]
    data["preparations"][2] = list(data["preparations"][0])
    data["batches"].append(second)
    data["digest"] = monitor.checksum(data)
    with pytest.raises(ValueError):
        monitor.validate(data, defs, plans, history)

    def close(batch, spec, steps):
        batch["progress"]["verified"] = True
        for i, row in enumerate(batch["progress"]["rows"]):
            fingerprint = pages.digest(f"{spec['study']}:{i}".encode())
            row.update(state="settled", card_hours=0.5, exit_code=0, expected_steps=steps,
                       parameters=123, val_auc=0.74, val_ap=0.52, peak_bytes=1024, receipt=fingerprint)
        spec["audit"] = monitor.audit(batch["progress"]["rows"])

    close(first, one, 90)
    assert monitor.validate(data, defs, plans, history)
    previous = copy.deepcopy(data)
    close(second, two, 30)
    assert monitor.validate(data, defs, plans, history)
    monitor.check_progress(previous, data)
    rows = second["progress"]["rows"]
    rows[0]["receipt"] = first["progress"]["rows"][0]["receipt"]
    two["audit"] = monitor.audit(rows)
    with pytest.raises(ValueError):
        monitor.validate(data, defs, plans, history)


@pytest.mark.parametrize("weeks", [[19], [19, 20], [21], [20, 20], [0]])
def test_capacity_requires_the_final_training_anchor(tmp_path, monkeypatch, weeks):
    catalog = monitor.catalog(SOURCE)
    row = next(r for r in catalog["preparations"] if r[1] == "capacity" and r[0] == "vk_lsvd")
    assert row[2] == [20]
    row[2] = weeks
    raw = json.dumps(catalog).encode()
    (tmp_path/"window-studies.json").write_bytes(raw)
    monkeypatch.setattr(monitor, "CATALOG", pages.digest(raw))
    with pytest.raises(ValueError):
        monitor.catalog(tmp_path)


def test_capacity_not_an_alias_of_an_existing_layout(tmp_path, monkeypatch):
    catalog = monitor.catalog(SOURCE)
    catalog["preparations"].append(["vk_lsvd", "recent", [20]])
    raw = json.dumps(catalog).encode()
    (tmp_path/"window-studies.json").write_bytes(raw)
    monkeypatch.setattr(monitor, "CATALOG", pages.digest(raw))
    with pytest.raises(ValueError):
        monitor.catalog(tmp_path)


def _window_choice():
    """人工摘录。两个缩窗方案都严格提高，正式选择器按已登记的窗数取较短者。"""
    modes = ["dense", "disjoint_targets", "recent"]
    windows = [[1, 2, 3, 4, 5], [1, 5], [3, 4, 5]]
    specs = [dict(key=k, prep=i, task="drop_50", version="1.6", design="weekpair", primary="main",
                  release="a"*40, audit=str(i)*64) for i, k in enumerate(modes)]
    choice = dict(selected=modes[1], better_than_dense=modes[1:], feedback_sha256="b"*64,
                  missing=[], next_trial=None, training_authorized=False, registrable=False)
    s = dict(members=modes, decision=choice, sha256=pages.digest(pages.encode(choice).rstrip(b"\n")))
    definitions = dict(preparations=[["yambda_5b", k, w] for k, w in zip(modes, windows, strict=True)],
                       studies=specs, selections=[s])
    batches = [dict(progress=dict(verified=True, rows=[dict(arm="main", seed=seed,
                    val_auc=0.5+i/10, val_ap=0.25+i/10) for seed in [17, 29, 43]])) for i in range(3)]
    return dict(batches=batches), definitions


def test_single_study_does_not_reopen_prior_window_selection():
    data, definitions = _window_choice()
    definitions["preparations"].append(["yambda_5b", "single", [5]])
    definitions["studies"].append(dict(definitions["studies"][0], key="new", prep=3, audit=None))
    monitor._approved_sets(definitions)
    monitor._verify_decisions(data, definitions)
    # 04 §4。独立末窗既不能补旧选择的缺项，也不能被算成第四种选窗。
    definitions["studies"][-1]["audit"] = "a" * 64
    definitions["selections"][0]["members"].append("new")
    with pytest.raises(ValueError):
        monitor._approved_sets(definitions)


def test_choice_requires_verified_rows_and_uses_frozen_rule():
    data, definitions = _window_choice()
    monitor._approved_sets(definitions)
    monitor._verify_decisions(data, definitions)
    # 哪怕 AUC、AP 均值都更好，一个平手也不能通过。旧快照不带入尚未核验的新决策。
    data["batches"][1]["progress"]["rows"][1]["val_ap"] = 0.25
    with pytest.raises(ValueError):
        monitor._verify_decisions(data, definitions)
    monitor._verify_decisions(dict(batches=data["batches"][:2]), definitions)
    data["batches"][2]["progress"]["verified"] = False
    monitor._verify_decisions(data, definitions)


@pytest.mark.parametrize("bad", ["digest", "approval", "extra", "partial", "same", "capacity",
                                 "release", "domain", "last", "member", "audit", "order", "winner"])
def test_window_choice_excludes_invalid_sets(bad):
    data, definitions = _window_choice()
    group = definitions["selections"][0]
    result = group["decision"]
    if bad == "digest":
        group["sha256"] = "0"*64
    if bad == "approval":
        result["training_authorized"] = True
    if bad == "extra":
        result["raw"] = True
    if bad == "partial":
        group["members"].pop()
    if bad == "same":
        definitions["selections"].append(group.copy())
    if bad == "capacity":
        definitions["preparations"][1][1] = "capacity"
    if bad == "release":
        definitions["studies"][2]["release"] = "c"*40
    if bad == "domain":
        definitions["preparations"][1][0] = "vk_lsvd"
    if bad == "last":
        definitions["preparations"][1][2][-1] = 4
    if bad == "member":
        group["members"][2] = "missing"
    if bad == "audit":
        definitions["studies"][1]["audit"] = None
    if bad == "order":
        group["members"].reverse()
    if bad == "winner":
        result["selected"] = "recent"
    if bad != "digest":
        group["sha256"] = pages.digest(pages.encode(result).rstrip(b"\n"))
    with pytest.raises(ValueError):
        monitor._approved_sets(definitions)
        monitor._verify_decisions(data, definitions)


def test_registered_window_designs_match_their_own_predeclarations():
    """04 §4。新窗口可以有多条研究分支，每条只能显示此前登记的比较。"""
    from rsi import pairing
    from tools.research_records import _proposal

    catalog = monitor.catalog(SOURCE)
    for definition in catalog["designs"]:
        key = definition["key"]
        plan = _proposal(SOURCE.parents[1], key)
        names = {arm: label for arm, label, _ in definition["design"]}
        assert len(names) == len(set(names.values())) == len(definition["design"])
        assert list(names) == list(plan["pair"]) == plan["classes"]["order"]
        assert definition["primary"] == plan["goal"]["primary"]
        pairs = plan["classes"]["contrasts"]
        expected = [[names[a], names[b]] for a, b in pairs.values()]
        # 04 §4。交互由配对程序明确指定，不能从窗口数推断。查询和回访均为多窗，
        # 但两组直接比较共用中间臂，相减不能解释为额外的四臂交互。
        sample = {(arm, 17): dict(val_auc=.5, val_ap=.25) for arm in names}
        derived = set(pairing.paired(sample, pairs, [17])) - set(pairs)
        if derived:
            assert len(derived) == 1 and next(iter(derived)).endswith("_interaction")
            expected.append(expected[0] + expected[1])
        assert definition["contrasts"] == expected
        assert any(row["design"] == key for row in catalog["studies"])


@pytest.mark.parametrize("design", ["query", "survival"])
def test_readout_contrasts_do_not_create_an_extra_interaction(design):
    from rsi import pairing
    from tools.research_records import _proposal

    plan = _proposal(SOURCE.parents[1], design)
    pairs = plan["classes"]["contrasts"]
    assert len(pairs) == 5 and list(pairs.values())[0][1] == list(pairs.values())[1][0]
    sample = {(arm, 17): dict(val_auc=.5, val_ap=.25) for arm in plan["pair"]}
    assert list(pairing.paired(sample, pairs, [17])) == list(pairs)


def test_independent_design_preserves_the_five_window_history():
    """04 §4。只从冻结提案复核臂顺序和交互，不能把新方案插入五窗历史。"""
    from tools.research_records import _proposal
    from tools.research_memory import window_links

    packet, catalog, plans, history = _case()
    extra = next(d for d in catalog["designs"] if d["key"] == "rhythm")
    spec = next(s for s in catalog["studies"] if s["design"] == extra["key"])
    plan = _proposal(SOURCE.parents[1], "rhythm")
    tags = {arm: name for arm, name, _ in extra["design"]}
    assert len(tags) == len(set(tags.values())) == 8
    assert list(tags) == list(plan["pair"]) == plan["classes"]["order"]
    assert plan["goal"]["primary"] == spec["primary"] == extra["primary"]
    assert [[tags[a], tags[b]] for a, b in plan["classes"]["contrasts"].values()] == extra["contrasts"][:-1]
    assert extra["contrasts"][-1] == ["R", "U", "L", "D"]
    assert spec["memory"]["use"] == []
    assert window_links(SOURCE, spec)["matches"] > 0
    assert extra["key"] not in {p["key"] for p in plans}
    # 合成运行快照仅复用本例事件时间，替换登记的设计。不向外发布测试数据。
    catalog["studies"] = [dict(spec, study=packet["batches"][0]["progress"]["study"])]
    catalog["selections"] = []
    batch = packet["batches"][0]
    batch["pools"] = [[], []]
    packet["digest"] = monitor.checksum(packet)
    with pytest.raises(ValueError):
        monitor.validate(packet, catalog, plans, history)
    run = batch["progress"]
    for i, row in enumerate(run["rows"]):
        row["arm"] = extra["design"][i // len(pages.SEEDS)][0]
    packet["digest"] = monitor.checksum(packet)
    assert monitor.validate(packet, catalog, plans, history) == packet
    catalog["designs"].append(extra)
    with pytest.raises(ValueError):
        monitor.validate(packet, catalog, plans, history)


@pytest.mark.parametrize("bad", ["primary", "design", "order", "contrast", "external", "missing", "duplicate", "unbound", "unknown", "wrong_type"])
def test_registered_design_is_bound_to_the_question(monkeypatch, tmp_path, bad):
    catalog = monitor.catalog(SOURCE)
    spec = next(s for s in catalog["studies"] if s["design"] == "rhythm")
    design = next(d for d in catalog["designs"] if d["key"] == "rhythm")
    if bad == "primary":
        spec["primary"] = "pwm_lag_plain"
    elif bad == "design":
        spec["design"] = "weekpair"
    elif bad == "order":
        design["design"].reverse()
    elif bad == "contrast":
        design["contrasts"][-1].reverse()
    elif bad == "external":
        design["source"] = "不应出现的外部字段"
    elif bad == "missing":
        catalog.pop("designs")
    elif bad == "duplicate":
        catalog["designs"].append(design)
    elif bad == "unbound":
        catalog["studies"].remove(spec)
    elif bad == "unknown":
        design["key"] = spec["design"] = "unknown"
    elif bad == "wrong_type":
        design["key"] = []
    raw = pages.encode(catalog)
    monkeypatch.setattr(monitor, "CATALOG", pages.digest(raw))
    (tmp_path/"window-studies.json").write_bytes(raw)
    with pytest.raises(ValueError):
        monitor.catalog(tmp_path)


def _capacity_case():
    data, defs, plans, history = _case()
    defs.pop("selections", None)
    spec, = defs["studies"][:1]
    defs["studies"] = [spec]
    spec["memory"] = None
    spec["prep"] = next(i for i, (_, mode, _) in enumerate(defs["preparations"]) if mode == "capacity")
    data["preparations"][spec["prep"]] = data["preparations"][0]
    batch = data["batches"][0]
    full = batch["progress"]
    arms = tuple(row[0] for row in plans[-1]["design"])
    full["verified"] = True
    for i, row in enumerate(full["rows"]):
        row.update(state="settled", card_hours=0.25, exit_code=0, val_auc=.5, val_ap=.4, expected_steps=12,
                   parameters=50, peak_bytes=128, receipt=pages.digest(f"模拟容量{i}".encode()))
    batch["progress"] = monitor.capacity_projection(full, spec["study"], arms)
    spec["audit"] = monitor.audit(batch["progress"]["rows"], capacity=True)
    data["digest"] = monitor.checksum(data)
    return (data, defs, plans, history), full, arms


def test_capacity_minimal_evidence():
    args, full, arms = _capacity_case()
    data, defs, _, _ = args
    run = data["batches"][0]["progress"]
    assert monitor.validate(*args)
    assert all(set(row) == set("arm seed state card_hours exit_code expected_steps receipt".split())
               for row in run["rows"])
    assert all("val_auc" in r for r in full["rows"])
    assert defs["studies"][0]["audit"] != monitor.audit(full["rows"])
    for entry in (dict(extra="禁止发布"), dict(val_ap=None), dict(state="started")):
        unsafe = copy.deepcopy(full)
        unsafe["rows"][0].update(entry)
        with pytest.raises(ValueError):
            monitor.capacity_projection(unsafe, full["study"], arms)
    with pytest.raises(ValueError):
        pages._validate_training(run, run["study"], arms)
    with pytest.raises(ValueError):
        monitor.capacity_projection(full, "0"*64, arms)


@pytest.mark.parametrize("bad", [
    "val_auc", "val_ap", "parameters", "peak_bytes", "card_hours", "expected_steps", "receipt", "layout", "audit",
])
def test_capacity_excludes_scores_and_rejects_tampering(bad):
    args, full, _ = _capacity_case()
    data, defs, _, _ = args
    spec = defs["studies"][0]
    run = data["batches"][0]["progress"]
    if bad == "layout":
        spec["prep"] = 0
    elif bad == "audit":
        spec["audit"] = monitor.audit(full["rows"])
    elif bad in ("val_auc", "val_ap", "parameters", "peak_bytes"):
        run["rows"][0][bad] = full["rows"][0][bad]
    else:
        run["rows"][0][bad] = {"card_hours": .375, "expected_steps": 13, "receipt": "b"*64}[bad]
    data["digest"] = monitor.checksum(data)
    with pytest.raises(ValueError):
        monitor.validate(*args)


def test_capacity_has_no_study_credit_or_memory(tmp_path, monkeypatch):
    """04 §4、03 §4。单窗耗时不得复用同一计划的科研结论或采纳记录。"""
    catalog = monitor.catalog(SOURCE)
    studies = {s["key"]: s for s in catalog["studies"]}
    personal = studies["y9r"]
    cost = studies["vc"]
    assert personal["design"] == "rhythm" and personal["audit"] is not None
    assert personal["memory"]["use"] == []
    dataset, mode, weeks = catalog["preparations"][cost["prep"]]
    dense, = [ends for source, layout, ends in catalog["preparations"]
              if (source, layout) == (dataset, "dense")]
    assert (dataset, mode, weeks) == ("vk_lsvd", "capacity", dense[-1:])
    assert cost["design"] == "weekpair" and cost["memory"] is None
    assert all(cost["key"] not in selection["members"] for selection in catalog["selections"])
    cost["memory"] = personal["memory"]
    raw = pages.encode(catalog)
    (tmp_path/"window-studies.json").write_bytes(raw)
    monkeypatch.setattr(monitor, "CATALOG", pages.digest(raw))
    with pytest.raises(ValueError):
        monitor.catalog(tmp_path)


def _separate_window():
    """先模拟一个没有成绩的容量批次，再从锁定的末窗配方为新问题生成独立试验。"""
    from tools.research_records import _proposal

    (data, defs, plans, history), full, _ = _capacity_case()
    cost, = defs["studies"]
    spec = dict(cost, same_window_as=cost["key"], key="second", study="c"*64, proposal="d"*64,
                design="boundary", primary="pwm_boundary_half_step", audit=None,
                memory=dict(visible=1, retrieval="e"*64, use=[]))
    defs["studies"].append(spec)
    proposal = _proposal(SOURCE.parents[1], "boundary")
    names = dict(zip(proposal["classes"]["order"], ("E", "J", "TH", "AV", "TC", "LH", "LC", "TW"), strict=True))
    axes = [[names[a], names[b]] for a, b in proposal["classes"]["contrasts"].values()]
    defs["designs"] = [dict(key="boundary", primary=spec["primary"], contrasts=axes+[axes[0]+axes[1]],
                            design=[[k, v, v] for k, v in names.items()])]
    run = dict(full, study=spec["study"])
    for i, (row, arm) in enumerate(zip(run["rows"], (a for a in names for _ in pages.SEEDS), strict=True)):
        row.update(arm=arm, receipt=pages.digest(f"独立复验{i}".encode()))
    spec["audit"] = monitor.audit(run["rows"])
    data["batches"].append(dict(progress=run, pools=[[], []], phases=[None]*len(run["rows"])))
    data["digest"] = monitor.checksum(data)
    return data, defs, plans, history


def test_single_shares_only_a_training_view(tmp_path, monkeypatch):
    data, defs, plans, history = _separate_window()
    extra, = defs["designs"]
    # 测试设计说明只含短名，登记摘要也仅在本例里替换。正式目录仍使用自己的固定摘要。
    monkeypatch.setitem(monitor.WINDOW_DESIGNS, "boundary", pages.digest(pages.encode(extra).rstrip()))
    raw = pages.encode(defs)
    (tmp_path/"window-studies.json").write_bytes(raw)
    monkeypatch.setattr(monitor, "CATALOG", pages.digest(raw))
    assert monitor.catalog(tmp_path) == defs
    assert monitor.validate(data, defs, plans, history) == data
    assert "val_auc" not in data["batches"][0]["progress"]["rows"][0]
    assert "val_auc" in data["batches"][1]["progress"]["rows"][0]


@pytest.mark.parametrize("bad", ["missing", "unknown", "unverified", "same_proposal", "same_study",
                                  "same_audit", "borrowed", "prep", "primary", "task", "cost", "adopt", "chain"])
def test_single_never_reclassifies_a_prior_batch(bad):
    data, defs, plans, history = _separate_window()
    old, new = defs["studies"]
    if bad == "missing":
        del new["same_window_as"]
    elif bad == "unknown":
        new["same_window_as"] = "absent"
    elif bad == "unverified":
        old["audit"] = None
    elif bad.startswith("same_"):
        k = bad.split("_")[1]
        new[k] = old[k]
    elif bad == "borrowed":
        previous, current = [b["progress"] for b in data["batches"]]
        current["rows"][0]["receipt"] = previous["rows"][0]["receipt"]
        new["audit"] = monitor.audit(current["rows"])
    elif bad == "prep":
        new["prep"] = 0
    elif bad == "primary":
        new["primary"] = "joint_E"
    elif bad == "task":
        new["task"] = "other"
    elif bad == "cost":
        old["same_window_as"] = new["key"]
    elif bad == "adopt":
        new["memory"]["use"] = [["old", "x", "y"]]
    elif bad == "chain":
        defs["studies"].append(dict(new, same_window_as=new["key"], key="chain"))
        with pytest.raises(ValueError):
            monitor._capacity(defs, 2)
        return
    data["digest"] = monitor.checksum(data)
    with pytest.raises(ValueError):
        monitor.validate(data, defs, plans, history)


@pytest.mark.parametrize("bad", ["same", "scope", "primary", "memory", "borrow", "mixed", "audit", "proposal",
                                 "study", "key", "open", "other", "repeat"])
def test_next_same_preparation_requires_a_new_verified_identity(bad):
    first = dict(key="a", prep=0, design="next_supervised", primary="pwm_next_joint", version="1.6",
                 task="drop_50", study="s0", audit="a0", proposal="p0", memory=dict(use=[]))
    other = dict(first, key="b", design="next_full", primary="pwm_next_full", study="s1", audit=None, proposal="p1")
    data = dict(preparations=[["yambda_5b", "single", [19]]], studies=[first, other])
    monitor._single(data, 0)
    monitor._single(data, 1)
    # 预训练排第一时，同样必须允许它先登记。不能过早关联历史监督结果。
    monitor._single(dict(data, studies=[other]), 0)
    if bad in ("key", "study", "proposal", "audit"):
        other[bad] = first[bad]
    elif bad == "same":
        other.update(design=first["design"], primary=first["primary"])
    elif bad == "scope":
        data["preparations"][0][1] = "dense"
    elif bad == "primary":
        other["primary"] = first["primary"]
    elif bad == "memory":
        other["memory"] = None
    elif bad == "borrow":
        other["same_window_as"] = "a"
    elif bad == "mixed":
        other["version"] = "1.5"
    elif bad == "open":
        first["audit"] = None
    elif bad == "other":
        other["design"] = "unknown"
    else:
        first["design"] = "boundary"
    with pytest.raises(ValueError):
        monitor._single(data, 1)


def test_excluded_trial_retains_only_its_own_cost_evidence(monkeypatch):
    """01 §9、03 §4.2。隔离不改原始记录，不得混用正常评分或容量核对。"""
    data, defs, plans, history = _separate_window()
    spec = defs["studies"][-1]
    batch = data["batches"][-1]
    full = copy.deepcopy(batch["progress"])
    arms = tuple(r[0] for r in defs["designs"][0]["design"])
    with pytest.raises(ValueError):
        monitor.excluded_projection(full, spec["study"], arms)
    monkeypatch.setitem(monitor.EXCLUSIONS, spec["study"], "cutoff_and_device")
    spec["exclusion"] = "cutoff_and_device"
    with pytest.raises(ValueError):
        monitor.validate(data, defs, plans, history)
    with pytest.raises(ValueError):
        monitor.capacity_projection(full, spec["study"], arms)
    with pytest.raises(ValueError):
        monitor.excluded_projection(dict(full, verified=False), spec["study"], arms)
    safe = monitor.excluded_projection(full, spec["study"], arms)
    assert full == batch["progress"]
    for a, b in zip(safe["rows"], full["rows"], strict=True):
        assert all(a[k] == b[k] for k in a)
        assert set(b) - set(a) == {"val_auc", "val_ap", "peak_bytes", "parameters"}
    batch["progress"] = safe
    old = spec["audit"]
    new = monitor.audit(safe["rows"], excluded=True)
    capacity = monitor.audit(safe["rows"], capacity=True)
    assert len({old, new, capacity}) == 3
    spec["audit"] = new
    assert monitor.validate(data, defs, plans, history) == data
    for patch in (dict(exclusion=None), dict(exclusion="other"), dict(audit=capacity), dict(audit=old)):
        changed = copy.deepcopy(defs)
        changed["studies"][-1].update(patch)
        with pytest.raises(ValueError):
            monitor.validate(data, changed, plans, history)
    for field in (dict(card_hours=0.5), dict(expected_steps=13), dict(val_auc=.91), dict(val_ap=.88)):
        tampered = copy.deepcopy(data)
        tampered["batches"][-1]["progress"]["rows"][0].update(field)
        with pytest.raises(ValueError):
            monitor.validate(tampered, defs, plans, history)


def test_public_exclusion_cannot_be_reassigned_to_other_trials(tmp_path, monkeypatch):
    original = monitor.catalog(SOURCE)
    affected, = [s for s in original["studies"] if s.get("exclusion")]
    assert affected["key"] == "vt"
    for change in ("missing", "move", "unlisted"):
        data = copy.deepcopy(original)
        first = data["studies"][0]
        row = next(s for s in data["studies"] if s["key"] == "vt")
        if change == "missing":
            del row["exclusion"]
        elif change == "move":
            first["exclusion"] = row["exclusion"]
        else:
            row["exclusion"] = "unlisted"
        raw = pages.encode(data)
        (tmp_path / "window-studies.json").write_bytes(raw)
        monkeypatch.setattr(monitor, "CATALOG", pages.digest(raw))
        with pytest.raises(ValueError):
            monitor.catalog(tmp_path)


@pytest.mark.parametrize("invalid", ["overlap", "older", "wrong_task", "unverified", "reused",
                                      "target", "missing", "contract", "alias", "no_link", "different_data"])
def test_only_a_separate_earlier_next_run_can_check_stability(tmp_path, monkeypatch, invalid):
    doc = monitor.catalog(SOURCE)
    # 独立构造追加前窗之前的登记，保留原选择、历史和只读摘录。
    # 04 §4。删去首窗时，同源的学习率配对及其专属说明也必须随测试副本一起移出。
    doc["studies"] = [s for s in doc["studies"] if not {"time_check_of", "paired_with"}.intersection(s)]
    retained = {s["design"] for s in doc["studies"]}
    doc["designs"] = [d for d in doc["designs"] if d["key"] in retained]
    doc["preparations"] = [p for p in doc["preparations"] if p[1] not in ("prior", "first")]
    last = next(s for s in doc["studies"] if s["key"] == "yf")
    target = dict(copy.deepcopy(last), key="test-earlier", version="1.8", audit=None,
                  prep=len(doc["preparations"]), study="b"*64, proposal="c"*64, time_check_of=last["key"])
    doc["studies"].append(target)
    sample = ["yambda_5b", "prior", [15]]
    doc["preparations"].append(sample)

    def validate():
        raw = json.dumps(doc).encode()
        (tmp_path/"window-studies.json").write_bytes(raw)
        monkeypatch.setattr(monitor, "CATALOG", pages.digest(raw))
        return monitor.catalog(tmp_path)

    assert validate()["selections"] == doc["selections"]
    target["version"] = "1.9"
    assert validate()["selections"] == doc["selections"]
    if invalid == "overlap":
        sample[2] = [16]
    elif invalid == "older":
        sample[2] = [14]
    elif invalid == "wrong_task":
        target["task"] = "other"
    elif invalid == "unverified":
        last["audit"] = None
    elif invalid == "reused":
        target["audit"] = last["audit"]
    elif invalid == "target":
        target.update(primary="pwm_next_joint", design="next_supervised")
    elif invalid == "missing":
        target["time_check_of"] = "missing"
    elif invalid == "contract":
        target["version"] = "1.7"
    elif invalid == "alias":
        target["proposal"] = last["proposal"]
    elif invalid == "no_link":
        del target["time_check_of"]
    else:
        sample[0], sample[2] = "vk_lsvd", [16]
    with pytest.raises(ValueError):
        validate()


def test_first_is_a_distinct_registered_origin_not_any_available_window(tmp_path, monkeypatch):
    doc = monitor.catalog(SOURCE)
    earlier = next(s for s in doc["studies"] if s["key"] == "y15")
    # 首窗已经登记。直接在快照副本上构造反例，保留其他研究问题及各自的准备记录。
    item = next(s for s in doc["studies"] if s["key"] == "y11")
    sample = doc["preparations"][item["prep"]]
    assert sample == ["yambda_5b", "first", [11]]

    def validate():
        raw = json.dumps(doc).encode()
        (tmp_path / "window-studies.json").write_bytes(raw)
        monkeypatch.setattr(monitor, "CATALOG", pages.digest(raw))
        return monitor.catalog(tmp_path)

    assert item in validate()["studies"]
    doc["preparations"].append(["yambda_5b", "first", [11]])
    with pytest.raises(ValueError):
        validate()
    doc["preparations"].pop()
    for key, value in (("version", "1.8"), ("time_check_of", "y15"), ("proposal", earlier["proposal"])):
        before, item[key] = item[key], value
        with pytest.raises(ValueError):
            validate()
        item[key] = before
    for ends in ([12], [10], [15], [11, 12]):
        sample[2] = ends
        with pytest.raises(ValueError):
            validate()
    sample[2] = [11]
    doc["studies"].remove(earlier)
    with pytest.raises(ValueError):
        validate()


def test_weekly_phase_and_cost_limits_are_versioned():
    """03 §4.1。只有新契约下的窗口可登记超过两小时的训练。"""
    data, catalog, plans, history = _case()
    batch = data["batches"][0]
    row = batch["progress"]["rows"][0]
    row.update(state="settled", card_hours=12, exit_code=0)
    batch["phases"][0] = [43_200_000, 0, 0, 0, 0]
    data["digest"] = monitor.checksum(data)
    with pytest.raises(ValueError):
        monitor.validate(data, catalog, plans, history)
    catalog["studies"][0]["version"] = "1.10"
    assert monitor.validate(data, catalog, plans, history)
    row["card_hours"] = 12.01
    data["digest"] = monitor.checksum(data)
    with pytest.raises(ValueError):
        monitor.validate(data, catalog, plans, history)
