"""07§3.5、§5：只读展示。用最小内存样例验证记录范围、负例和重建一致性。"""
import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

from tools import research_pages as pages


def _step(arm, seed, role="train"):
    return dict(arm=arm, seed=seed, role=role, backend="npu" if arm in pages.NETWORKS else "cpu",
                exit_code=0, wall_seconds=12, card_hours=0)


def _example():
    rows = [_step(arm, seed) for seed in pages.SEEDS for arm in sorted(pages.TREES)]
    state = dict(date="2026-01-01T12:00:00+00:00", comparisons=0, queries=0, finish=False,
                 stop=False, verified=False, done=24, cost=0, steps=rows, pending=None, evidence=[])
    return state


def _final():
    state = _example()
    rows = state["steps"]
    rows.extend(_step(arm, seed) for seed in pages.SEEDS for arm in sorted(pages.NETWORKS))
    selected = rows[0]["arm"]
    rows.extend(_step(r["arm"], r["seed"], "predict") for r in list(rows)
                if r["arm"] in pages.NETWORKS | {selected} for _ in range(2))
    evidence = [dict(week=w, factor=f, candidate="joint_E", reference="joint_J" if f == "moe" else selected,
                     mean_d_auc=-0.01, mean_d_ap=0.0, verdict="未通过", direction="更低", n_pairs=3)
                for w in (23, 27) for f in sorted(pages.FACTORS)]
    state.update(comparisons=6, queries=6, finish=True, verified=True, done=48, evidence=evidence)
    return state


def _pilot(verified=True):
    """07§5：仅在测试中生成演示行，网页构建不内置成绩。"""
    rows = []
    for arm in pages.PILOT_ARMS:
        for seed in pages.SEEDS:
            row = dict(arm=arm, seed=seed, state="queued")
            if verified:
                row.update(state="settled", card_hours=0.1, exit_code=0, expected_steps=3,
                           peak_bytes=512, parameters=42, val_ap=0.1, val_auc=0.6,
                           receipt=pages.digest(pages.encode([arm, seed])))
            rows.append(row)
    return dict(study=pages.PILOT_STUDY, date="2026-12-19T10:30:00Z", queries=0, predictions=0,
                verified=verified, stop=False, rows=rows)


def test_pilot_pending_and_failed():
    p = _pilot(False)
    for i in range(16):
        p["rows"][i].update(state="started" if i else "reserved")
    pages.validate_pilot(p)
    p["rows"][16].update(state="started")
    with pytest.raises(ValueError, match="在途"):
        pages.validate_pilot(p)
    p["rows"][16].update(state="failed", card_hours=0.2, exit_code=2)
    with pytest.raises(ValueError, match="结算"):
        pages.validate_pilot(p)
    p["stop"] = True
    pages.validate_pilot(p)
    p["rows"][0].update(val_auc=0.85)
    with pytest.raises(ValueError, match="字段"):
        pages.validate_pilot(p)


@pytest.mark.parametrize("bad", [
    lambda p: p.update(study=pages.REVIEWED),
    lambda p: p.update(host="不可公开"),
    lambda p: p.update(date="2026-02-30T02:40:35Z"),
    lambda p: p.update(date="2026-12-19T10:30:00.123Z"),
    lambda p: p.update(queries=1),
    lambda p: p.update(predictions=False),
    lambda p: p.update(stop=True),
    lambda p: p.update(verified=False),
    lambda p: p["rows"].pop(),
    lambda p: p["rows"].reverse(),
    lambda p: p["rows"][1].update(receipt=p["rows"][0]["receipt"]),
    lambda p: p["rows"][0].update(receipt="模拟地址"),
    lambda p: p["rows"][0].update(arm="pwm_unsupported"),
    lambda p: p["rows"][0].update(user_id=99),
    lambda p: p["rows"][0].update(seed=17.0),
    lambda p: p["rows"][0].update(state="started"),
    lambda p: p["rows"][0].update(state="pending"),
    lambda p: p["rows"][0].update(state="failed"),
    lambda p: p["rows"][0].update(exit_code=2),
    lambda p: p["rows"][0].update(card_hours=2.5),
    lambda p: p["rows"][0].update(card_hours=0),
    lambda p: p["rows"][0].update(val_auc=float("nan")),
    lambda p: p["rows"][0].update(val_ap=1.01),
    lambda p: p["rows"][0].update(peak_bytes=None),
    lambda p: p["rows"][0].update(parameters=23),
    lambda p: p["rows"][0].update(expected_steps=19),
])
def test_pilot_rejects_scope_change_and_unverified_metrics(bad):
    item = _pilot()
    bad(item)
    with pytest.raises(ValueError, match="07§"):
        pages.validate_pilot(item)


def test_pilot_progress_is_independent_of_cross_period(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1] / "doc" / "research"
    study, state, pilot = (tmp_path / n for n in ("study", "state", "pilot"))
    study.write_bytes(pages.encode({"edition": pages.EDITION}))
    monkeypatch.setattr(pages, "REVIEWED", pages.digest(study.read_bytes()))
    state.write_bytes(pages.encode(_final()))
    before = _pilot(False)
    pilot.write_bytes(pages.encode(before))
    a, b = tmp_path / "pending", tmp_path / "closed"
    build_id = pages.build(root, study, state, a, pilot=pilot)
    pilot.write_bytes(pages.encode(_pilot()))
    assert pages.build(root, study, state, b, pilot=pilot) == build_id
    assert pages.build(root, study, state, b, check=True, pilot=pilot) == build_id
    with pytest.raises(ValueError, match="过期"):
        pages.build(root, study, state, a, check=True, pilot=pilot)
    left, right = [json.loads((folder / "latest.json").read_bytes()) for folder in (a, b)]
    assert left.pop("pilot") == before and right.pop("pilot") == _pilot()
    assert left == right and left["formal"] == _final()
    pilot.write_bytes(pages.encode(dict(_pilot(), extra="未知字段")))
    with pytest.raises(ValueError, match="字段"):
        pages.build(root, study, state, tmp_path / "other", pilot=pilot)
    assert not (tmp_path / "other").exists()


def test_closed_and_partial():
    state = _example()
    state["pending"] = dict(arm="joint_E", backend="npu", role="train", seed=17)
    pages.validate(state)
    failed = _example()
    failed["steps"][-1]["exit_code"] = 137
    failed.update(done=23, stop=True)
    pages.validate(failed)
    finished = _final()
    before = copy.deepcopy(finished)
    pages.validate(finished)
    assert finished == before


@pytest.mark.parametrize("bad", [
    lambda p: p.update(address="不公开"),
    lambda p: p.update(date="未核对"),
    lambda p: p["steps"][1].update(extra="附加字段"),
    lambda p: p["steps"][0].update(arm="未知配置"),
    lambda p: p["steps"][0].update(seed=17.0),
    lambda p: p["steps"][0].update(exit_code=True),
    lambda p: p["steps"][0].update(card_hours=1),
    lambda p: p["steps"][0].update(wall_seconds=float("nan")),
    lambda p: p["steps"][0].update(arm=p["steps"][1]["arm"]),
    lambda p: p["steps"][0].update(exit_code=137),
    lambda p: p["steps"][-1].update(backend="cpu", arm=p["steps"][1]["arm"]),
    lambda p: p["steps"].pop(),
    lambda p: p.update(done=47),
    lambda p: p.update(cost=1),
    lambda p: p.update(verified=False),
    lambda p: p.update(finish=False),
    lambda p: p.update(stop=True),
    lambda p: p.update(queries=5),
    lambda p: p["evidence"].pop(),
    lambda p: p["evidence"][0].update(raw="不公开"),
    lambda p: p["evidence"][0].update(week=29),
    lambda p: p["evidence"][0].update(factor=p["evidence"][1]["factor"]),
    lambda p: p["evidence"][0].update(reference="joint_E"),
    lambda p: p["evidence"][0].update(mean_d_auc=None),
    lambda p: p["evidence"][0].update(verdict="自行判定"),
    lambda p: p["evidence"][0].update(n_pairs=2),
])
def test_reject_invalid_or_excess(bad):
    state = _final()
    bad(state)
    with pytest.raises(ValueError, match="07§"):
        pages.validate(state)


def test_pending_is_not_a_free_text_channel():
    state = _example()
    state["pending"] = dict(arm="joint_E", backend="npu", role="train", seed=17, note="多出的字段")
    with pytest.raises(ValueError, match="字段"):
        pages.validate(state)


def test_digest_and_staging(tmp_path, monkeypatch):
    source = Path(__file__).resolve().parents[1] / "doc" / "research"
    study = tmp_path / "study.json"
    study.write_bytes(pages.encode({"edition": pages.EDITION}))
    state = tmp_path / "status.json"
    state.write_bytes(pages.encode(_example()))
    a, b = tmp_path / "out1", tmp_path / "out2"
    with pytest.raises(ValueError, match="摘录未复核"):
        pages.build(source, study, state, a)
    assert not a.exists()
    # 真实摘录只在静态分支维护。仅本例替换摘要，确保测试样例不会覆盖真实记录。
    monkeypatch.setattr(pages, "REVIEWED", pages.digest(study.read_bytes()))
    assert pages.build(source, study, state, a) == pages.build(source, study, state, b)
    assert {p.name: p.read_bytes() for p in a.iterdir()} == {p.name: p.read_bytes() for p in b.iterdir()}
    assert {p.name for p in a.iterdir()} == {*pages.ASSETS, "latest.json", ".nojekyll", f"study-{pages.REVIEWED}.json"}
    manifest = json.loads((a / "latest.json").read_bytes())
    assert manifest["formal"] == _example()
    assert manifest["study"] == pages.REVIEWED
    html = (a / "index.html").read_text(encoding="utf-8")
    assert "__REV__" not in html and manifest["shell"] in html
    assert "__PWM__" not in html and "pwm-synthetic-v1" in html
    js = (a / "viewer.js").read_text(encoding="utf-8")
    assert "/*__BENCHMARK__*/" not in js and js.count("const benchmarkCatalog=") == 1
    assert "function benchmarkPage(" in js and ".bm-panel" in (a / "study.css").read_text()
    assert js.count("const algorithmCatalog=") == 1
    assert "function algorithmPage(" in js and ".am-tree" in (a / "study.css").read_text()
    original = pages.read
    for count in (0, 2):
        marker = b"/*__BENCHMARK__*/"
        with monkeypatch.context() as patch:
            patch.setattr(pages, "read", lambda p: original(p).replace(marker, marker*count)
                          if p.name == "viewer.js" else original(p))
            with pytest.raises(ValueError, match="基准评测入口"):
                pages.build(source, study, state, tmp_path / "malformed")
            assert not (tmp_path / "malformed").exists()
    bad = tmp_path / "unexpected"
    bad.mkdir()
    for key in pages.ASSETS:
        (bad / key).write_bytes((source / key).read_bytes())
    (bad / "pwm-summary.json").write_bytes(pages.encode({"content": "</script>"}))
    with pytest.raises(ValueError, match="PWM"):
        pages.build(bad, study, state, tmp_path / "bad-out")
    assert not (tmp_path / "bad-out").exists()
    assert "connect-src 'self'" in html and "script-src 'self'" in html
    pages.build(source, study, state, a, check=True)
    (a / "latest.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="已过期"):
        pages.build(source, study, state, a, check=True)
    assert (a / "latest.json").read_bytes() == b"{}"
    (a / "extra").write_bytes(b"")
    with pytest.raises(ValueError, match="多余"):
        pages.build(source, study, state, a, check=True)
    with pytest.raises(ValueError, match="新的输出目录"):
        pages.build(source, study, state, a)
    study.write_bytes(study.read_bytes() + b" ")
    with pytest.raises(ValueError, match="摘录未复核"):
        pages.build(source, study, state, tmp_path / "out3")


def test_json_rejects_duplicate_keys_and_links(tmp_path):
    with pytest.raises(ValueError, match="重复"):
        json.loads('{"steps": [], "steps": [1]}', object_pairs_hook=pages._unique)
    x = tmp_path / "original"
    x.write_bytes(b"{}")
    link = tmp_path / "link"
    link.symlink_to(x)
    with pytest.raises(ValueError, match="普通小文件"):
        pages.read(link)


def test_pwm_embedding_is_independent_and_pinned():
    source = Path(__file__).resolve().parents[1] / "doc" / "research"
    pwm = json.loads(pages.read(source / "pwm-summary.json"))
    assert pages.digest(pages.encode(pwm)) == pages.PWM_REVIEWED
    assert not pwm["training_authorized"] and not pwm["registrable"] and not pwm["promoted"]
    first, second = pwm["cards"]
    assert second["parent"] == [first["card"]]
    assert first["factor"] == "pwm_bundle" and second["factor"] == "pwm_groups"
    for step in (first, second):
        assert [p["period"] for p in step["periods"]] == ["A01", "A02"]
        for arm in ("candidate", "reference"):
            assert [r["seed"] for r in step["costs"][arm]] == list(pages.SEEDS)
    assert [r["weights_sha256"] for r in first["costs"]["candidate"]] == [
        r["weights_sha256"] for r in second["costs"]["candidate"]]


def test_navigation_is_by_activity_and_retains_the_original_evidence_links():
    """07 §5：导航统一按读者操作分类。旧证据地址和数据区仍然可用。"""
    from html.parser import HTMLParser

    class Navigation(HTMLParser):
        def __init__(self):
            super().__init__()
            self.inside = False
            self.links = []

        def handle_starttag(self, tag, attrs):
            if tag == "nav":
                self.inside = True
            if self.inside and tag == "a":
                attrs = dict(attrs)
                self.links.append((attrs["data-page"], attrs["href"]))

        def handle_endtag(self, tag):
            if tag == "nav":
                self.inside = False

    root = Path(__file__).resolve().parents[1] / "doc" / "research"
    nav = Navigation()
    nav.feed(pages.read(root / "index.html").decode())
    nav.close()
    # “研究”菜单先落到第一个标签“研究路线”，区域名不变。
    assert nav.links == [(key, "#" + dict(research="routes").get(key, key)) for key in
                         ("home", "research", "algorithm-map", "benchmark", "system-monitor")]
    js = pages.read(root / "viewer.js").decode()
    assert "正式首轮" not in js
    assert "用户状态演化模型" in js and "面板世界模型" not in js
    assert "研究提案 · 未排期" not in js
    assert "pwm/yambda" in js and "timeline/pilot" in js and "decisions/pilot" in js
    assert "共 21 次训练" in js and "只看训练内留出，不查询测试集" in js
    for route in ("round", "pwm", "routes"):
        assert "route==='" + route + "'" in js
    for section in ("timeline", "decisions"):
        for route in ("round", "pwm"):
            assert f"'{section}/{route}'" in js


def test_route_cards_keep_independent_counts_and_review_sources():
    """07 §5.4：计数单位和时间来自各自快照，不把第二轮提案当回传。"""
    source = Path(__file__).resolve().parents[1] / "doc" / "research"
    js = pages.read(source / "viewer.js").decode()
    card = js.split("function routeProgress(pwm){", 1)[1].split("function directionsHome()", 1)[0]
    assert "pwm?pilotInfo:statusInfo" in card and "routeClock(info)" in card
    assert "r.state==='settled'" in card and "info.done" in card and "pwm?21:48" in card
    assert "27" not in card and "failed" not in card
    assert "routeProgress(false)" in js and "routeProgress(true)" in js
    assert "if(!reviewMatches)" in js and "r.arm,r.seed,r.receipt,r.val_auc,r.val_ap" in js
    assert "if(!pilot?.verified||pilot.stop" in js and "===pilotReview" in js
    assert "if(!s.verified||s.stop)" in js and "按原计划先比较" in js


def test_bridge_design_requires_its_own_evidence():
    """04 §4：旧快照只展示提案。第二轮与首轮的记录、指标和批准范围严格区分。"""
    source = Path(__file__).resolve().parents[1] / "doc/research"
    js = pages.read(source / "viewer.js").decode()
    assert "pilotInfo?.verified?way('pwm/bridge'" in js
    assert "route==='pwm'&&k==='bridge'" in js
    proposal = js.split("const bridgeCommit=", 1)[1].split("const bridgeRelease=", 1)[0]
    assert "if(!bridgeInfo)return '提案 · 暂无真实训练回传'" in js and "拟训练 27 次" in proposal
    assert "if(!bridgeInfo?.verified)return ''" in js and "checkBridge(bridge,pilot,bridgeInfo)" in js
    assert "if(pwm&&bridgeInfo)return bridgeProgress()" in js and "bridgeCount('settled')" in js
    assert "timeline/bridge" in js and "decisions/bridge" in js and pages.BRIDGE_STUDY in js
    assert "if(series==='bridge'&&bridgeInfo)" in js and "bridgeResults(key)" in proposal
    assert "bridge-answer" in proposal and 'aria-pressed' in proposal
    assert all(key not in proposal for key in ("val_auc", "val_ap", "card_hours", "pilotInfo.rows", "fetch("))
    for pair in ("'M','S'", "'Lm','Ls'", "'M','Lm'", "'R','S'", "'N','B'"):
        assert pair in proposal
    assert len(pages.PILOT_ARMS) == 7 and "pwm_bridge_mean" not in pages.PILOT_ARMS
    # 原校验器只接收首轮的 21 行，不能套用新方案名字来冒充已执行。
    old = _pilot()
    old["rows"][6]["arm"] = "pwm_bridge_mean"
    with pytest.raises(ValueError):
        pages.validate_pilot(old)


def _bridge(verified=False):
    """07§5：独立的新批次，回执摘要只来自测试对象。"""
    rows = []
    for arm in pages.BRIDGE_ARMS:
        for seed in pages.SEEDS:
            r = dict(arm=arm, seed=seed, state="queued")
            if verified:
                r.update(state="settled", exit_code=0, card_hours=0.8, expected_steps=3,
                         peak_bytes=12, parameters=42, val_auc=0.6, val_ap=0.4,
                         receipt=pages.digest(pages.encode(["bridge", arm, seed])))
            rows.append(r)
    return dict(date="2026-12-19T14:00:00Z", study=pages.BRIDGE_STUDY, predictions=0, queries=0,
                verified=verified, stop=False, rows=rows)


def test_bridge_progress_and_closed_snapshots(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1] / "doc" / "research"
    study, state, pilot, bridge = (tmp_path / name for name in ("study", "state", "initial", "followup"))
    study.write_bytes(pages.encode({"edition": pages.EDITION}))
    monkeypatch.setattr(pages, "REVIEWED", pages.digest(study.read_bytes()))
    state.write_bytes(pages.encode(_final()))
    pilot.write_bytes(pages.encode(_pilot()))
    pending, final = _bridge(), _bridge(True)
    for i in range(12):
        pending["rows"][i]["state"] = "started"
    assert len(pending["rows"]) == 27
    assert [r["arm"] for r in pending["rows"][::3]] == [
        "joint_E", "joint_J", "pwm_bridge_mean", "pwm_base", "pwm_both_mean",
        "pwm_readout_mean", "pwm_local_mean", "pwm_local_state", "pwm_mean"]
    builds = set()
    for i, item in enumerate([pending, final]):
        bridge.write_bytes(pages.encode(item))
        out = tmp_path / f"out-{i}"
        builds.add(pages.build(root, study, state, out, pilot=pilot, bridge=bridge))
        latest = json.loads((out / "latest.json").read_bytes())
        assert latest["bridge"] == item and latest["pilot"] == _pilot() and latest["formal"] == _final()
        pages.build(root, study, state, out, check=True, pilot=pilot, bridge=bridge)
        assert len(list(out.iterdir())) == 7
    assert len(builds) == 1
    with pytest.raises(ValueError, match="过期"):
        pages.build(root, study, state, tmp_path/"out-0", check=True, pilot=pilot, bridge=bridge)
    with pytest.raises(ValueError, match="首轮"):
        pages.build(root, study, state, tmp_path/"no-parent", bridge=bridge)
    with pytest.raises(ValueError, match="首轮"):
        pages.validate_bridge(pending, _pilot(False))
    pending["stop"] = True
    pending["rows"][0].update(state="failed", exit_code=2, card_hours=0.1)
    pages.validate_bridge(pending, _pilot())


@pytest.mark.parametrize("damage", [
    lambda x: x.update(study=pages.PILOT_STUDY),
    lambda x: x.update(date="2026-12-18T00:00:00Z"),
    lambda x: x.update(queries=1),
    lambda x: x.update(predictions=1),
    lambda x: x.update(source="原始日志"),
    lambda x: x["rows"].pop(),
    lambda x: x["rows"][6].update(arm="pwm_mean"),
    lambda x: x["rows"][7].update(seed=43),
    lambda x: x["rows"][8].update(peak_bytes=None),
    lambda x: x["rows"][0].update(receipt=_pilot()["rows"][0]["receipt"]),
    lambda x: x["rows"][18].update(receipt=x["rows"][7]["receipt"]),
    lambda x: x["rows"][8].update(val_auc=float("nan")),
    lambda x: x["rows"][9].update(expected_steps=1),
    lambda x: [r.update(parameters=77) for r in x["rows"][6:9]],
    lambda x: x.update(verified=False),
])
def test_bridge_rejects_relabelled_or_incomplete_evidence(damage):
    item = _bridge(True)
    damage(item)
    with pytest.raises(ValueError, match="07§"):
        pages.validate_bridge(item, _pilot())


def test_bridge_never_uses_intermediate_scores_or_foreign_results():
    for change in (dict(val_auc=0.88), dict(receipt="a" * 64), dict(host="节点")):
        item = _bridge()
        item["rows"][0].update(state="started", **change)
        with pytest.raises(ValueError, match="字段"):
            pages.validate_bridge(item, _pilot())
    with pytest.raises(ValueError):
        pages.validate_pilot(_bridge(True))


def _grouping(monkeypatch, verified=True):
    """只用测试对象自身的摘要，不能让生产入口接受测试任务图。"""
    study = pages.digest(pages.encode(["分组反例", list(pages.GROUPING_ARMS)]))
    monkeypatch.setattr(pages, "GROUPING_STUDY", study)
    # 同步替换隔离样例所引用的计划，不沿用正式的评测目录或放宽构建验证。
    source = Path(__file__).resolve().parents[1] / "doc" / "research" / "health-records.json"
    records = json.loads(source.read_bytes())
    next(r for r in records["records"] if r["key"] == "grouping")["study"] = study
    body = pages.encode(records)
    read = pages.read
    # 合成任务图没有正式研究记忆，同时隔离摘录及索引摘要。
    from tools import research_memory
    empty = research_memory.encode([])
    lookup = {source: body, source.with_name("memory-cases.json"): empty}
    monkeypatch.setattr(pages, "read", lambda path: lookup[path] if path in lookup else read(path))
    monkeypatch.setattr(pages.research_records, "DIGEST", pages.digest(body))
    monkeypatch.setattr(research_memory, "CASES_SHA256", pages.digest(empty))
    rows = []
    for arm in pages.GROUPING_ARMS:
        for seed in pages.SEEDS:
            r = dict(arm=arm, seed=seed, state="started")
            if verified:
                r.update(state="settled", exit_code=0, card_hours=.75, expected_steps=3, peak_bytes=12,
                         parameters=42, val_auc=.5, val_ap=.4,
                         receipt=pages.digest(pages.encode(["grouping", arm, seed])))
            rows.append(r)
    return dict(date="2026-12-19T15:00:00Z", study=study, predictions=0, queries=0,
                verified=verified, stop=False, rows=rows)


def test_grouping_keeps_previous_receipts_and_progress(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1] / "doc" / "research"
    files = {k: tmp_path / k for k in ("study", "progress", "pilot", "bridge", "grouping")}
    for name, value in [("study", {"edition": pages.EDITION}), ("progress", _final()),
                        ("pilot", _pilot()), ("bridge", _bridge(True))]:
        files[name].write_bytes(pages.encode(value))
    monkeypatch.setattr(pages, "REVIEWED", pages.digest(files["study"].read_bytes()))
    for verified in (False, True):
        run = _grouping(monkeypatch, verified)
        files["grouping"].write_bytes(pages.encode(run))
        dest = tmp_path / str(verified)
        pages.build(root, out=dest, **files)
        pages.build(root, out=dest, check=True, **files)
        copy = json.loads((dest / "latest.json").read_bytes())
        assert copy["grouping"] == run and len(run["rows"]) == 15
        assert copy["bridge"] == _bridge(True) and copy["pilot"] == _pilot() and copy["formal"] == _final()
        js = (dest / "viewer.js").read_text()
        assert all(name in js for name in ("pwm/grouping", "timeline/grouping", "decisions/grouping"))
        assert "if(!groupingInfo?.verified)return ''" in js
        assert "k==='agenda'&&groupingInfo" in js and "pwm/agenda" in js
        assert all(s in js for s in ("研究方向与停止条件", "停止条件", "人工反例", "待工程扩展"))
        assert "AIResearch/blob/" in js and "/recsys/" in js
        assert "AIResearch/blob/main" not in js
        assert "applications/telecom-lessons-from-ten-companies.md#L419-L426" in js
        assert "近四周次序" in js
        assert "agenda-meter" in js and "agenda-key" in js and "groupingBadge()" in js


@pytest.mark.parametrize("case", [
    "no_parent", "incomplete_parent", "time", "foreign", "source", "same_study", "different_seed", "missing",
    "test", "private", "capacity", "steps", "pending_score", "unverified", "renamed",
])
def test_grouping_rejects_wrong_scope_or_results(monkeypatch, case):
    pilot, bridge = _pilot(), _bridge(True)
    item = _grouping(monkeypatch, case != "pending_score")
    rows = item["rows"]
    if case == "no_parent":
        bridge = None
    elif case == "incomplete_parent":
        bridge = _bridge()
    elif case == "time":
        item["date"] = "2026-12-19T13:59:00Z"
    elif case in ("foreign", "source"):
        first = pilot if case == "foreign" else bridge
        rows[0]["receipt"] = first["rows"][0]["receipt"]
    elif case == "same_study":
        item["study"] = bridge["study"]
    elif case == "different_seed":
        rows[10]["seed"] = 43
    elif case == "missing":
        rows.pop()
    elif case == "test":
        item["queries"] = 1
    elif case == "private":
        rows[1]["path"] = "不可披露"
    elif case in ("capacity", "steps"):
        for row in rows[6:9] if case == "capacity" else rows:
            row["parameters" if case == "capacity" else "expected_steps"] += 1
    elif case == "pending_score":
        rows[8]["val_auc"] = .9
    elif case == "unverified":
        item["verified"] = False
    else:
        rows[11]["arm"] = "pwm_both_mean"
    with pytest.raises(ValueError):
        pages.validate_grouping(item, bridge, pilot)


def _follow(plan, verified=True):
    rows = []
    for arm, _, _, size in plan["design"]:
        for seed in pages.SEEDS:
            row = dict(arm=arm, seed=seed, state="queued")
            if verified:
                row.update(state="settled", exit_code=0, card_hours=.7, peak_bytes=999,
                           parameters=size, expected_steps=plan["steps"], val_auc=.55, val_ap=.35,
                           receipt=pages.digest(pages.encode([plan["study"], arm, seed])))
            rows.append(row)
    return dict(date="2026-12-20T12:00:00Z", study=plan["study"], predictions=0, queries=0,
                verified=verified, stop=False, rows=rows)


def _follow_plan():
    root = Path(__file__).resolve().parents[1] / "doc" / "research"
    return root, pages._plans((root/"rounds.json").read_bytes())


def test_ongoing_work_is_separate_from_completed_rounds(tmp_path, monkeypatch):
    """04 §4：后续各轮必须复用原对照，但每轮重新训练，完整配对回传后才显示指标。"""
    root, plans = _follow_plan()
    assert plans and plans[0]["key"] == "windows" and len(plans[0]["design"]) == 8
    files = {}
    for name, value in [("study", {"edition": pages.EDITION}), ("progress", _final()),
                        ("pilot", _pilot()), ("bridge", _bridge(True)), ("grouping", _grouping(monkeypatch))]:
        files[name] = tmp_path / name
        files[name].write_bytes(pages.encode(value))
    monkeypatch.setattr(pages, "REVIEWED", pages.digest(files["study"].read_bytes()))
    for final in (False, True):
        packets = [_follow(plan, final or i < len(plans)-1) for i, plan in enumerate(plans)]
        paths = [tmp_path / str(i) for i in range(len(plans))]
        for path, item in zip(paths, packets, strict=True):
            path.write_bytes(pages.encode(item))
        dest = tmp_path / str(final)
        pages.build(root, out=dest, followup=paths, **files)
        pages.build(root, out=dest, check=True, followup=paths, **files)
        copy = json.loads((dest/"latest.json").read_bytes())
        assert copy["followups"] == packets and copy["grouping"]["verified"]
        assert copy["pilot"] == _pilot() and copy["bridge"] == _bridge(True) and copy["formal"] == _final()
        js = (dest/"viewer.js").read_text()
        assert "/*__ROUNDS__*/" not in js and all(p["study"] in js and p["release"] in js for p in plans)
        assert "evidenceTrail()" in js and "每轮主候选与主网 E 的距离" in js
        # 04 §4：不能从未核验轮、旧版本、控制组或四舍五入后的平均差推出逐种子方向。
        rounds = js.split("function primaryRounds(){", 1)[1].split("function seriesResult(){", 1)[0]
        assert "pilotInfo" not in rounds and "bridgeInfo" in rounds and "groupingInfo" in rounds
        assert "r.design[2][0]" in rounds
        series = js.split("function seriesResult(){", 1)[1].split("function evidenceTrail(){", 1)[0]
        assert "run?.verified&&!run.stop" in series and "complete.at(-1)" in series
        assert "['val_auc','val_ap'].every" in series and ".every(d=>d>0)" in series
        assert "row.seed===seed&&row.arm===name" in series and "roundMeans(" not in series
        assert "最近一轮主候选" in js and "${seriesResult()}" in js
        # 04 §4：同名同种子只有在指标、参数和步数一致时才可跨轮去重。
        census = js.split("function allArms(){", 1)[1].split("function evidenceTrail(){", 1)[0]
        assert "if(!run?.verified||run.stop)continue" in census and "primaryRounds()" in census
        assert "row.val_auc,row.val_ap,row.parameters,row.expected_steps" in census
        assert census.index("seen.get(id)!==proof") < census.index("if(!row.arm.startsWith('pwm_'))")
        assert "refs.get(k+row.seed)" in census and "every(v=>v<0)" in census
        assert "${allArms()}" in js and "暂停跨轮去重" in census

        assert "if(!run.verified)return '—'" in js
        assert "if(!r.info.verified)return ''" in js and "comparisonRows(r)" in js
        # 04 §4：只读直接前序的核验结果，不能从在途项或多个历史主候选中挑分。
        proof = js.split("function previousResult(r){", 1)[1].split("function comparisonRows(r){", 1)[0]
        assert "if(r.info.verified)return ''" in proof
        assert "p.key===r.previous" in proof and "if(!last?.info.verified||last.info.stop)return ''" in proof
        assert "const [e,j,main]=roundMeans(last)" in proof and "r.info.rows" not in proof
        assert "previousResult(r)+progress" in js
        assert "runs.filter(d=>d.verified&&!d.stop)" in js
        assert "JSON.stringify([row.arm,row.seed])" in js and "ledger-repeat" in js
        assert "previous.verified&&!info.verified" in js
        with pytest.raises(ValueError):
            pages.build(root, out=tmp_path/"missing", followup=paths, **{**files, "grouping": None})
        with pytest.raises(ValueError):
            pages.build(root, out=tmp_path/"extra", followup=paths+paths, **files)


@pytest.mark.parametrize("damage", [
    "gap", "closed", "date", "borrow", "steps", "params", "queries", "predictions", "graph",
    "extra", "partial", "misplaced", "arm", "seed", "active", "short",
])
def test_followup_rejects_unbound_data(damage, monkeypatch):
    root, plans = _follow_plan()
    history = [_pilot(), _bridge(True), _grouping(monkeypatch)]
    plan = plans[0]
    run = _follow(plan, damage not in ("partial", "active"))
    rows = run["rows"]
    if damage == "gap":
        history.clear()
    elif damage == "closed":
        history[-1]["verified"] = False
    elif damage == "date":
        run["date"] = "2026-12-19T14:59:59Z"
    elif damage == "borrow":
        rows[0]["receipt"] = history[0]["rows"][0]["receipt"]
    elif damage == "steps":
        for row in rows:
            row["expected_steps"] += 1
    elif damage == "params":
        for row in rows[:3]:
            row["parameters"] += 1
    elif damage in ("queries", "predictions"):
        run[damage] = 1
    elif damage == "graph":
        run["study"] = history[-1]["study"]
    elif damage == "extra":
        rows[0]["diagnostic"] = "非公开字段"
    elif damage == "partial":
        rows[0]["val_ap"] = .9
    elif damage == "misplaced":
        rows[2], rows[3] = rows[3], rows[2]
    elif damage == "arm":
        rows[-1]["arm"] = "other"
    elif damage == "seed":
        rows[-1]["seed"] = 99
    elif damage == "active":
        for row in rows[:17]:
            row["state"] = "started"
    else:
        rows.pop()
    with pytest.raises(ValueError):
        pages.validate_followup(run, plan, history)


def test_followup_design_is_pinned_and_distinct(monkeypatch):
    root, plans = _follow_plan()
    with pytest.raises(ValueError, match="摘要"):
        pages._plans((root/"rounds.json").read_bytes()+b" ")
    for bad in (plans+plans, [dict(plans[0], contrasts=[["X1", "unknown"]])],
                [dict(plans[0], design=plans[0]["design"][:-1]+[plans[0]["design"][0]])]):
        data = pages.encode(bad)
        monkeypatch.setattr(pages, "PLAN_DIGEST", pages.digest(data))
        with pytest.raises(ValueError):
            pages._plans(data)


def test_seed_figure_cannot_mix_hypotheses_or_unverified_periods():
    """04 §4：同配对同种子，无同批回传或步骤不符时不能画为正差或零差。"""
    source = Path(__file__).resolve().parents[1] / "doc" / "research"
    js = (source / "viewer.js").read_text()
    body = js.split('function pairedTrailRows(', 1)[1].split('function pairedTrailPlot(', 1)[0]
    assert "primaryRounds()" in body and "if(!run?.verified||run.stop)continue" in body
    assert "r.seed===seed" in body and "item.length!==2" in body and "!target||!base" in body
    assert "target.expected_steps!==base.expected_steps" in body
    assert "diff.push(target[metric]-base[metric])" in body
    assert "['val_auc','val_ap']" in body and "['joint_E','joint_J']" in body


def test_phone_comparison_labels_share_the_original_table():
    """07 §5.4：紧凑布局只改显示，字段名与数值仍由原表提供。"""
    source = Path(__file__).resolve().parents[1] / "doc" / "research"
    js, css = ((source / name).read_text() for name in ("viewer.js", "study.css"))
    assert 'data-heading="${safe(labels[i])}"' in js and 'attr(data-heading)' in css
    for group in ("primary-list", "all-arms", "mechanism-pairs", "reference-table"):
        assert f",'{group}')" in js and f".{group} td:" in css


def test_home_targets_follow_goals():
    """04 §4：首页与评测页的目标阶梯抄自 rsi/goals.py。改一处漏同步要失败，门槛和顺序不在页面里另写。"""
    from rsi import goals
    root = Path(__file__).resolve().parents[1] / "doc" / "research"
    js = (root / "viewer.js").read_text()
    embedded = json.loads(js.split("// <mission-catalog>\nconst missionCatalog=", 1)[1].split("\n// </mission-catalog>", 1)[0])
    assert [(s["key"], s["reference"], s["threshold"], s["strict"], s["formal"]) for s in embedded["stages"]] == \
        [(s.key, s.reference, s.threshold, s.strict, s.formal) for s in goals.STAGES]
    assert embedded["focus"] == goals.FOCUS
    assert embedded["challenge"]["threshold"] == goals.stage("final").threshold
    assert "HOME_STAGE" not in js and "HOME_FINAL" not in js
    assert subprocess.run([sys.executable, str(root / "mission.py"), "--check"], capture_output=True).returncode == 0


def test_mission_sync_rejects_drift(tmp_path):
    """04 §3：长期门槛以契约原句和 rsi/goals.py 两处为准，改一处、丢标记或副本过期都要报错。"""
    import importlib.util
    repo = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("mission", repo / "doc" / "research" / "mission.py")
    mission = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mission)
    for name in ("rsi/goals.py", "contracts/04_research_contract.md", "README.md"):
        copy_to = tmp_path / name
        copy_to.parent.mkdir(parents=True, exist_ok=True)
        copy_to.write_text((repo / name).read_text(encoding="utf-8"), encoding="utf-8")
    viewer = (repo / "doc" / "research" / "viewer.js").read_text(encoding="utf-8")
    assert mission.render(viewer, mission.catalog(tmp_path)) == viewer
    goals = tmp_path / "rsi" / "goals.py"
    original = goals.read_text(encoding="utf-8")
    goals.write_text(original.replace('Stage("G2", "tree", 0.004', 'Stage("G2", "tree", 0.003'), encoding="utf-8")
    assert mission.render(viewer, mission.catalog(tmp_path)) != viewer
    goals.write_text(original.replace("0.200", "0.150"), encoding="utf-8")
    with pytest.raises(ValueError, match="长期门槛不一致"):
        mission.catalog(tmp_path)
    with pytest.raises(ValueError, match="目标标记"):
        mission.render(viewer.replace(mission.END, ""), mission.catalog(repo))


@pytest.mark.parametrize("change", [
    lambda r: r.update(records=[]), lambda r: r.update(records=["263"]), lambda r: r.update(limit=" "),
    lambda r: r.update(stage="final"), lambda r: r.update(stage="G9"), lambda r: r.pop("declared"),
])
def test_unverified_pass_record_needs_scope_and_source(tmp_path, monkeypatch, change):
    """04 §4、07§5：读数没公开的通过记录要写明层级、批次、限制和记录它的 PR；正式挑战不能这样声明。"""
    import importlib.util
    repo = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("mission", repo / "doc" / "research" / "mission.py")
    mission = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mission)
    declared = json.loads((repo / "doc" / "research" / "mission.json").read_text(encoding="utf-8"))
    change(declared["reported"][0])
    (tmp_path / "mission.json").write_text(json.dumps(declared, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setattr(mission, "SOURCE", tmp_path)
    with pytest.raises(ValueError, match="通过记录"):
        mission.catalog(repo)


def test_linked_topics_are_bounded(monkeypatch):
    """07 §5.4：每一项新实验都必须绑定研究问题。超过已列出的问题数时拒绝。"""
    import hashlib
    _, plans = _follow_plan()
    for n in [*range(1, pages.TOPIC_COUNT + 2), 0, True, 1.5]:
        raw = json.dumps([dict(plans[0], topic=n)], ensure_ascii=False).encode()
        monkeypatch.setattr(pages, "PLAN_DIGEST", hashlib.sha256(raw).hexdigest())
        if type(n) is int and 1 <= n <= pages.TOPIC_COUNT:
            assert pages._plans(raw)[0]["topic"] == n
        else:
            with pytest.raises(ValueError):
                pages._plans(raw)


def test_research_questions_keep_registered_first_pair():
    """04 §4：首项比较按提案表达的研究顺序展示，不能用规范 JSON 的键名字母序代替。"""
    from rsi import pwm_pilot

    root, plans = _follow_plan()
    recipes = root.parents[1] / "recipes"
    for plan in plans:
        key = plan["key"] if plan["key"] != "windows" else "window"
        proposal = getattr(pwm_pilot, key + "_proposal")(recipes)
        ids = {arm: label for arm, label, _, _ in plan["design"]}
        expected = [[ids[k] for k in pair] for pair in proposal["classes"]["contrasts"].values()]
        listed = [p for p in plan["contrasts"] if len(p) == 2]
        # 全部比较均存在也不能保证第一项正确。模拟按名称重排后挤掉主检验的情况。
        assert sorted(listed) == sorted(expected)
        assert plan["contrasts"][0] == expected[0]
        shifted = [*listed[1:], listed[0]]
        assert sorted(shifted) == sorted(expected) and shifted[0] != expected[0]


def test_paired_direction_inventory_matches_initial_proposals():
    """04 §4。前两张旧实验卡的内部对照要与已登记方向一致，不能遗漏负对照或混入主网。"""
    from rsi import pwm_pilot

    root, _ = _follow_plan()
    js = (root / "viewer.js").read_text()
    pairs = json.loads(js.split("const initialPairs=", 1)[1].splitlines()[0])
    labels = dict(zip(pages.BRIDGE_ARMS[2:], ("M", "S", "B", "R", "Lm", "Ls", "N"), strict=True))
    comparison = pwm_pilot.grouping_proposal(root.parents[1] / "recipes")["classes"]["contrasts"]
    group_labels = dict(zip(pages.GROUPING_ARMS[2:], ("G", "N", "U"), strict=True))
    first = [[labels[a], labels[b]] for a, b in pwm_pilot.CONTRASTS.values() if b in labels]
    first.insert(2, [*first[0], *first[1]])
    second = [[group_labels[a], group_labels[b]] for a, b in comparison.values() if b in group_labels]
    assert pairs == {"bridge": first, "grouping": second}
    assert ["S", "M"] not in first and ["G", "J"] not in second
    body = js.split("function mechanismPairs(){", 1)[1].split("function agendaLink(){", 1)[0]
    assert "if(!round.info?.verified||round.info.stop)continue" in body
    assert "i<2?initialPairs[round.key]:round.contrasts" in body
    assert "p.every(k=>k!=='E'&&k!=='J')" in body
    assert "pairedRows({...round,contrasts})" in body
    assert "direction!=='方向未一致'" in body and "${mechanismGuide()}" in js


def test_baseline_guide_refuses_incomplete_or_cross_round_pairs():
    """04 §4。选中轮次必须给出自己的完整配对。缺证据不能借用已核验的相邻轮次。"""
    from rsi import first_round, pwm_pilot

    root, _ = _follow_plan()
    recipes = root.parents[1] / "recipes"
    assert first_round._network_pair(recipes) == pwm_pilot.BASELINES
    js = (root / "viewer.js").read_text()
    body = js.split("function referenceSeeds(info){", 1)[1].split("function referencePage(", 1)[0]
    assert "if(!info?.verified||info.stop)return null" in body
    assert "found.length!==1" in body and "if(pair.flat().includes(null))return null" in body
    assert "r.arm===arm&&r.seed===seed" in body and "row.expected_steps!==31040" in body
    assert "row.parameters!==(arm==='joint_E'?138197:104577)" in body
    assert "e.val_auc-j.val_auc" in body and "e.val_ap-j.val_ap" in body
    assert "choice?rounds.find(([k])=>k===choice):rounds.at(-1)" in body
    assert "if(!selected)return tip" in body and "if(!values)return tip" in body
    assert "currentPath.startsWith('pwm/baseline-guide')" in js
    assert "k==='baseline-guide'&&groupingInfo" in js
    assert "recipes/joint_E.json" in js and "recipes/joint_J.json" in js
    assert js.count("a('pwm/baseline-guide',") >= 4


def test_attention_diagram_only_names_the_published_axis_models(monkeypatch):
    """04 §4：固定结构说明只覆盖第十轮的六个状态模型，不能被实验键占用。"""
    import hashlib
    import re

    root, plans = _follow_plan()
    source = (root / "viewer.js").read_text()
    plan = next(p for p in plans if p["key"] == "axis")
    cases = source.split("const attentionCases=[", 1)[1].split("function temporalMap", 1)[0]
    names = re.findall(r"\['([A-Z]+)',", cases)
    models = {label: size for name, label, _, size in plan["design"] if name.startswith("pwm_")}
    assert len(names) == len(models) == 6
    assert set(names) == set(models) and set(models.values()) == {104697}
    assert "k==='transformer'&&lookupRound('axis')" in source
    assert "pwm/transformer" in source and "2410.05258" in source
    raw = json.dumps([dict(plan, key="transformer")], ensure_ascii=False).encode()
    monkeypatch.setattr(pages, "PLAN_DIGEST", hashlib.sha256(raw).hexdigest())
    with pytest.raises(ValueError):
        pages._plans(raw)


def test_attention_results_are_bound_to_the_axis_reports_and_not_the_selected_week():
    """04 §4：第十轮的成套成绩紧邻结构图。示意中的周次、字段组和语言模型都不提供回传。"""
    root, plans = _follow_plan()
    plan = next(p for p in plans if p["key"] == "axis")
    assert len(plan["design"]) == 8
    js = (root / "viewer.js").read_text()
    block = js.split("function attentionResults(r,mode){", 1)[1].split("function transformerPage()", 1)[0]
    for check in ("r?.key!=='axis'", "!info?.verified", "info.stop", "info.rows.length!==total",
                  "info.queries!==0", "info.predictions!==0", "rows.length!==1", "t.state!=='settled'",
                  "t.exit_code!==0", "t.expected_steps!==r.steps", "x.seed===s", "roundMeans(r)"):
        assert check in block
    assert "positive('XL','N')&&positive('XL','XS')&&!lower('XL','J')" in block
    assert "tx-week" not in block and "tx-group" not in block and "0.735430" not in block
    assert "if(t.id==='tx-mode')$('tx-results').innerHTML=attentionMetric(lookupRound('axis'),t.value)" in js
    assert "Qwen4-35B-A3B/blob/main/config.json" in js and "Qwen2-7B/blob/main/config.json" in js
    assert "https://huggingface.co/blog/qwen4" in js and "没有参加这次 Yambda 训练" in js


def test_model_names_and_first_appearance_in_tree_summary():
    """04 §3、§4。按批次核对强树，对重复的配方不重复计数，不能把消融成绩替换主候选。"""
    root, plans = _follow_plan()
    ref = pages._tree_reference(pages.read(root / "tree-reference.json"), plans)
    js = pages.read(root / "viewer.js").decode()
    summary = js.split("function trainingTreeTally(){", 1)[1].split("function trainingTreeEvidence(){", 1)[0]
    for test in ("run.study!==study", "!treeEligible(run)", "info[2][0]!==primary", "treeDifferences(run,arm)",
                 "seen.get(arm).trace!==trace", "arm===primary", "primaries!==matched.length", "r.gain>0.200",
                 "r.delta.every(x=>x>0)"):
        assert test in summary
    assert ".sort(" not in summary and ".toFixed(" not in summary
    assert "+note+trainingTreeEvidence()" in js
    # 第 2、3 轮另有固定结构。其余已对齐的轮次必须按首见次序逐项标记同名参数与代号。
    first = {}
    for plan in plans[:len(ref["coverage"])-2]:
        for arm, tag, _, parameters in plan["design"]:
            assert first.setdefault(arm, (tag, parameters)) == (tag, parameters)
    assert "pwm_mean" in first and {"joint_E", "joint_J"} <= first.keys()


def test_strong_tree_holdout_is_only_paired_after_verification():
    """04 §3–4。对照只来自原先选参聚合。同名模型、错配轮次、未通过核验的整批都不能借分。"""
    from rsi import first_round
    from rsi.schema import digest

    root, plans = _follow_plan()
    raw = pages.read(root / "tree-reference.json")
    ref = pages._tree_reference(raw, plans)
    assert ref["recipe"] == digest(first_round.tree_recipe("qualified_statistics", 63))
    assert ref["anchor"] == 19 and ref["seeds"] == [17, 29, 43]
    assert ref["scores"] == [0.7362249030321703, 0.7361360910589215, 0.7363034765230972]
    with pytest.raises(ValueError, match="强树留出摘要"):
        pages._tree_reference(raw + b" ", plans)
    js = pages.read(root / "viewer.js").decode()
    checks = js.split("function treeEligible(info){", 1)[1].split("function treeSummary(", 1)[0]
    for test in ("verified===true", "stop===false", "queries===0", "predictions===0",
                 "info.study!==pair[0]", "await checksum(key)===pair[1]", "proof.key!==treeKey(info)",
                 "r.seed!==seeds[i]", "r.val_auc-treeSource.scores[i]"):
        assert test in checks
    assert "treeSummary(info,arms[mode],mode)" in js and "treeSummary(run,arm,tag)" in js


@pytest.mark.parametrize("case", ["date", "arm", "missing", "reorder", "fraction", "outlier", "flag",
                                  "extra", "secret", "wrong", "duplicate", "recycle", "empty", "beyond"])
def test_tree_reference_rejects_changes_even_when_rehashed(monkeypatch, case):
    """07 §5.4。独立于文件摘要检查字段、种子顺序、范围及整批绑定。"""
    root, plans = _follow_plan()
    item = json.loads((root / "tree-reference.json").read_bytes())
    rows = item["coverage"]
    if case == "date":
        item["anchor"] = 23
    elif case == "arm":
        item["name"] = "qualified_statistics_31"
    elif case == "missing":
        item["scores"].pop()
    elif case == "reorder":
        item["seeds"].reverse()
    elif case == "fraction":
        item["seeds"][0] = 17.0
    elif case == "outlier":
        item["scores"][0] = 1.01
    elif case == "flag":
        item["scores"][0] = True
    elif case == "extra":
        item["predictions"] = []
    elif case == "secret":
        item["reports"] = "a" * 63 + "/"
    elif case == "wrong":
        rows.reverse()
    elif case == "duplicate":
        rows[1][1] = rows[0][1]
    elif case == "recycle":
        rows[0][1] = rows[0][0]
    elif case == "empty":
        rows.clear()
    elif case == "beyond":
        rows.extend([rows[-1]] * (len(plans) + 3))
    raw = pages.encode(item)
    monkeypatch.setattr(pages, "TREE_DIGEST", pages.digest(raw))
    with pytest.raises(ValueError):
        pages._tree_reference(raw, plans)


def test_predictability_is_a_diagnostic_and_cannot_publish_a_model_result():
    """02 §3、04 §1。推算不能接受未对齐快照，假设 0.800 不能通过严格条件。"""
    root, _ = _follow_plan()
    js = pages.read(root / "viewer.js").decode()
    code = js.split("function marginConditions(base){", 1)[1].split("function treeSummary(", 1)[0]
    assert "Number.isFinite(base)" in code and "base<0||base>1" in code
    assert "possible:base<.8" in code and "room > 0 ? .200/room : null" in code
    assert "if(!trainingTreeTally())return null" in code
    assert "marginConditions(treeMean(treeSource.scores))" in code
    assert all(x in code for x in ("缺少已配对", "假设情景", "不进入成绩表或选优", "真实未来"))
    assert not any(term in code for term in ("fetch(", ".verified=", "val_auc", "val_ap", "progressLine("))
    assert "here==='routes/predictability'" in js and js.count("${questionRoom()}") == 2
    assert "setAttribute('aria-pressed',String(b===btn))" in js


def test_home_topics_show_the_latest_run_only_and_link_to_unexecuted_hypotheses():
    """04 §4。计划、已开工、停发和核验分列。重复研究同一问题不能抬高首页的问题数。"""
    root, plans = _follow_plan()
    js = pages.read(root / "viewer.js").decode()
    body = js.split("function researchTopics(){", 1)[1].split("function directionsHome(){", 1)[0]
    assert "followups.filter(x=>x.topic===id).at(-1)" in body
    assert "!r?'pending':r.info.stop?'stopped':r.info.verified?'reviewed':'active'" in body
    # 提案跳到原始问题，已经开工的实验跳到同一项登记。
    assert "x.r?x.r.key:'agenda/'+x.id" in body
    assert "g.reviewed[0]?.r" in body and "treeDifferences(latest.info,arm)" in body
    assert "hypothesis-" in js and "content=agendaPage(p)" in js
    assert "currentPath.startsWith('pwm/agenda/')" in js
    route = js.split("function directionsHome(){", 1)[1].split("const treeSource=", 1)[0]
    assert route.index("researchHome()") < route.index('class="path-grid"')
    assert [p["topic"] for p in plans[:8]] == [1, 2, 3, 4, 5, 7, 8, 12]


def test_weekpair_has_its_own_topic_and_original_evidence():
    """04 §4。提案须列出原始证据与反例。进度由服务交付的快照决定。"""
    root, _ = _follow_plan()
    js = pages.read(root / "viewer.js").decode()
    proposals = js.split("const studies=[", 1)[1].split("\n]", 1)[0]
    assert proposals.count("\n ['") == pages.TOPIC_COUNT >= 16
    assert "['总量与周变化','已知有效播放总量" in proposals
    assert "单项差值不能相加" in proposals and "doc/pwm/yambda-11.md" in proposals


def test_field_projection_question_is_distinct_from_group_reordering():
    """04 §4。两条路径保留各自的对照，不能用同一条回传代答。"""
    root, _ = _follow_plan()
    js = pages.read(root / "viewer.js").decode()
    section = js.split("const studies=[", 1)[1].split("\n]", 1)[0]
    assert "['分组投影','各组使用相同通道" in section
    assert "['逐列投影','每个字段直接送进 Transformer" in section
    assert "广播 ZG 和错位 ZR" in section and "model/pwm.py#L249" in section


def test_value_center_and_activity_boundary_are_different_hypotheses():
    """04 §4。时间层的权重和读出层的计数门槛分别登记。手动提案不能附带任务状态。"""
    root, _ = _follow_plan()
    js = pages.read(root / "viewer.js").decode()
    section = js.split("const studies=[", 1)[1].split("\n]", 1)[0]
    blocks = section.split("\n ['")[1:]
    assert len(blocks) == pages.TOPIC_COUNT >= 19
    assert blocks[17].startswith("个人平均状态") and "当期偏差 HD" in blocks[17]
    assert blocks[18].startswith("个人减半线") and "方向的 BH" in blocks[18]
    assert "判定通过" not in blocks[17] + blocks[18]
    assert "arxiv.org/pdf/2306.17759#page=8" in blocks[17]
    assert "04_research_contract.md#2-" in blocks[18]


def test_branch_navigation_covers_every_question_once_and_uses_registered_primary():
    """04 §4。遗漏、二次计数、换成旁支最佳分都会误导读者。"""
    root, _ = _follow_plan()
    js = pages.read(root / "viewer.js").decode()
    body = js.split("const branchFamilies=", 1)[1].split("\nfunction branchGroups", 1)[0]
    groups = json.loads(body.replace("'", '"'))
    assert len({g[0] for g in groups}) == len(groups)
    assert sorted(i for g in groups for i in g[3]) == list(range(1, pages.TOPIC_COUNT + 1))
    assert "new Set(ids).size!==items.size" in js
    assert "branchNav()" in js and "content=branchesPage(p)" in js
    entry = js.split("function branchEntry(r){", 1)[1].split("function branchesPage", 1)[0]
    assert "r.info.stop||!r.info.verified" in entry
    assert "r.design[2]" in entry and "treeDifferences(r.info,arm)" in entry
    assert "等待强树配对" in entry and "Math.max" not in entry


def _path_rows(name):
    """只读取独立登记的取舍表。这个表不能带入种子成绩，也不能扩大候选范围。"""
    root, _ = _follow_plan()
    js = pages.read(root / "viewer.js").decode()
    body = js.split("const "+name+"=", 1)[1].split("\n]", 1)[0]+"]"
    return json.loads(body.replace("'", '"'))


def test_research_path_never_substitutes_an_ablation_for_the_primary():
    """04 §4。图中同批可有一项停止、一项保留，须分别指向自己的配方和对照。"""
    main = _path_rows("researchDecisions")
    extra = _path_rows("reusedRecipes")
    _, plans = _follow_plan()
    assert [(r[0], r[1]) for r in main[:3]] == [("pilot", "S"), ("bridge", "M"), ("grouping", "G")]
    assert len(main) == len(set(row[0] for row in main))
    assert [(k, tag) for k, tag, *_ in main[3:]] == [
        (plan["key"], plan["design"][2][1]) for plan in plans[:len(main)-3]]
    labels = {p["key"]: {row[1] for row in p["design"]} for p in plans}
    labels.update(pilot={"S", "J", "N"}, bridge={"M", "S"}, grouping={"G", "N"})
    for key, arm, title, ref, reason in main + extra:
        assert {arm, ref} <= labels[key] and arm != ref and title and reason
    assert [(r[0], r[1]) for r in extra] == [("pilot", "N"), ("windows", "D1"), ("volume", "AV")]
    assert len({tuple(x[:2]) for x in main + extra}) == len(main)+len(extra)
    assert {("refine", "RR", "N"), ("weekpair", "VD", "AV")} <= {(r[0], r[1], r[3]) for r in main}


def test_research_path_separates_execution_from_research_evidence():
    """07 §5.4。停发、待核验与研究上停止追加不能共用标记。换回执不得沿用回顾。"""
    root, _ = _follow_plan()
    js = pages.read(root / "viewer.js").decode()
    block = js.split("function pathRounds(){", 1)[1].split("function researchTopics(){", 1)[0]
    for condition in ("pairable=treeEligible(info)", "reviewMatches:!!treeDifferences(info,design[2][0])",
                      "info.stop?'halt'", "r.known&&decision", "state:fresh?'end':r.state",
                      "r?.known&&r.arms[tag]&&r.arms[ref]", "carry.length===3", "joined&&!future",
                      "if(!n.known||!n.ref)", "a.length!==seeds.length", "v.seed!==seeds[i]",
                      "treeDifferences(n.info,n.arms[n.tag])", "pathDelta(n,reference)"):
        assert condition in block
    assert "data-fork=" in block and "aria-pressed=" in block and "routes/map/" in block
    assert "study.groups.filter(q=>q.style===style)" in block
    assert "pathCallout(key)" in js and "content=researchMap(false,p)" in js
    assert "currentPath.startsWith('routes/map')" in js


@pytest.mark.parametrize("version", [None, 1.6, "current", "1.7", True])
def test_research_release_never_follows_the_viewer_version(monkeypatch, version):
    """00 §7。运行版本从相应提交取得，未知版本和数值近似不能被当作已登记版本。"""
    root, plans = _follow_plan()
    assert {p["contract"] for p in plans[:11]} == {"1.5"}
    assert plans[11]["key"] == "weekpair" and plans[11]["contract"] == "1.6"
    raw = pages.encode([dict(plans[11], contract=version)])
    monkeypatch.setattr(pages, "PLAN_DIGEST", pages.digest(raw))
    with pytest.raises(ValueError, match="契约版本"):
        pages._plans(raw)
    js = (root / "viewer.js").read_text()
    assert "roundContract(key)" in js and "versionLedger(version,runs)" in js


def test_weekpair_page_matches_supervised_proposal():
    """04 §4。只允许原八组配方与三项配对交互。计划内不含执行状态。"""
    from rsi.pwm_pilot import weekpair_proposal

    root, plans = _follow_plan()
    spec = next(p for p in plans if p["key"] == "weekpair")
    frozen = weekpair_proposal(root.parents[1]/"recipes")
    names = {k: tag for k, tag, *_ in spec["design"]}
    assert list(names) == frozen["classes"]["order"]
    assert frozen["goal"]["primary"] == spec["design"][2][0]
    assert spec["topic"] == 16 and "verified" not in spec
    assert [[names[x] for x in pair] for pair in frozen["classes"]["contrasts"].values()] == [
        pair for pair in spec["contrasts"] if len(pair) == 2]
    assert [pair for pair in spec["contrasts"] if len(pair) == 4] == [
        ["VD", "AV", "D1", "N"], ["VA", "AV", "A1", "N"], ["VD", "VA", "D1", "A1"]]


def test_memory_extraction_needs_exact_paired_publication(tmp_path, monkeypatch):
    """07 §5.4。用合成样例独立构造公开证据，不让实际历史替测试放行。"""
    from tools import research_memory as memory

    src = Path(__file__).resolve().parents[1] / "doc" / "research"
    path = tmp_path / "public.json"
    packet = dict(schema=1, shell="a"*16, study=pages.REVIEWED, formal=_final())
    path.write_bytes(pages.encode(packet))
    assert memory.extract(src, path) == []
    with pytest.raises(ValueError, match="旧证据缺失"):
        memory.main(["--code", str(src.parents[1]), "--refresh", str(path)])
    packet.update(pilot=_pilot(False))
    path.write_bytes(pages.encode(packet))
    assert memory.extract(src, path) == []
    packet.update(pilot=_pilot())
    path.write_bytes(pages.encode(packet))
    with pytest.raises(ValueError, match="原配对凭据"):
        memory.extract(src, path)
    rows = packet["pilot"]["rows"]
    proof = memory.digest([[r[k] for k in ("arm", "seed", "receipt", "val_auc", "val_ap")] for r in rows])
    read = pages.read
    before = memory._inputs(src)[-1][pages.PILOT_STUDY]
    monkeypatch.setattr(pages, "read", lambda p: read(p).replace(before.encode(), proof.encode())
                        if p.name == "viewer.js" else read(p))
    index = memory.extract(src, path)
    assert index == [["pilot", proof, ["pwm_state"], [["pwm_base", "joint_J", "000", "000"]]]]
    rows[0]["val_auc"] += 0.001
    path.write_bytes(pages.encode(packet))
    with pytest.raises(ValueError, match="原配对凭据"):
        memory.extract(src, path)
    rows[0]["private"] = "额外记录"
    path.write_bytes(pages.encode(packet))
    with pytest.raises(ValueError):
        memory.extract(src, path)


def test_home_renders_matching_goal_ladders_for_all_datasets():
    """04 §4、07 §5.4：首页每个数据集都按统一阶梯风格单独展示，越级达成不折叠且不硬编码读数。"""
    source = Path(__file__).resolve().parents[1] / "doc" / "research"
    js = pages.read(source / "viewer.js").decode()
    body = js.split("function rgDatasetLadder(dataset)", 1)[1].split("function rgLadder()", 1)[0]
    assert "registryCore.current(researchBook, missionCatalog.stages, dataset)" in body
    assert "registryCore.level(researchBook, s.key, dataset)" in body
    assert "!x.reached.length" in body
    assert "rgStagePeak(x.reached)" in body
    assert "return rgSets().map(rgDatasetLadder).join('')" in js
    assert "0.774" not in body and "0.742" not in body

