"""04 §4：研究状态重建。处置链由真实的研究宿主写出，回传是合成回传，只读身份检查用夹具。"""
import ast
import json
from pathlib import Path
import shutil
import sys

import pytest

from rsi import cycle, handoff, inquiry, research, schema, state
from rsi.schema import digest
from test_m9_ledger import _green, _journal, _plan
from test_m9_ledger import JOBS
from test_research_agent import ROOT
from test_research_cycle import DURATION
from test_research_replication import observation
from test_research_revision import refresh
from tools import research_agent, research_state

GRAPHS = [digest("第一批"), digest("第二批")]


@pytest.fixture(autouse=True)
def readonly_delivery(monkeypatch):
    # 测试机没有独立投递账号，只替换只读身份检查。
    monkeypatch.setattr(handoff, "_immutable", lambda path: None)


def batch(folder, study, graph, *, lower=False):
    def configure(row):
        value = .5 if row["arm"].startswith("candidate") else .6
        row.update(val_auc=value, val_ap=value)

    event = observation(study, configure=configure if lower else None, raw_event=True)
    event["packet"]["graph"] = event["summary"]["graph"] = graph
    event["summary"]["queries"] = 0  # 服务回传总带查询次数，合成包里补上。
    refresh(event)
    schema.save(folder / "round-1.json", event)


def build(base):
    """三页处置链、两批回传：先等回传，再按首批读数提出下一题，第二批回来后再处置。"""
    archive, memory = base / "archive", base / "memory"
    archive.mkdir(parents=True)
    opening = research.register(DURATION, DURATION["variants"], cards=2)
    schema.save(base / "study.json", opening)

    def host(n, *args):
        argv = ["research_agent", "--out", base / f"host{n}", "--memory", memory, "--limit", "2", *args]
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(sys, "argv", [str(a) for a in argv])
            research_agent.main()

    host(0, "--study", base / "study.json", "--archive", archive)
    batch(archive / "1", opening, GRAPHS[0], lower=True)
    host(1)
    batch(archive / "2", schema.read(base / "host1/next/study.json"), GRAPHS[1])
    host(2)
    return dict(base=base, memory=memory, archive=archive)


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(handoff, "_immutable", lambda path: None)
        return build(tmp_path_factory.mktemp("chain").resolve())


def copied(built, tmp_path):
    memory = tmp_path.resolve() / "memory"
    shutil.copytree(built["memory"], memory)
    return memory


def snapshot(path, *runs):
    rows = [dict(study=g, verified=v, stop=s) for g, v, s in runs]
    doc = dict(schema=1, pilot=rows[0] if rows else None, followups=rows[1:])
    schema.save(path, doc, replace=True)
    return path


def files(root):
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def test_rebuild_matches_chain_and_writes_nothing(built):
    before = files(built["base"])
    result = state.rebuild(built["memory"])
    restored, history = cycle.restore(built["memory"], None, [], None)
    assert result["status"] == "ready" and result["sequence"] == restored["sequence"] == 3
    assert result["head"] == restored["previous"]
    assert {b["location"]: b["evidence"] for b in result["batches"]} == restored["receipts"]
    assert [b["graph"] for b in result["batches"]] == GRAPHS
    assert result["question"]["study_sha256"] == digest(restored["pending"])
    assert result["offer"]["study_sha256"] == digest(restored["offer"])
    assert result["last_disposition"]["evidence"] == result["batches"][1]["evidence"]
    assert result["next"] and not result["registrable"]
    # 没给公开快照时一律只写进度，不把结论带出来。
    assert all(not b["published"] and "results" not in b for b in result["batches"])
    assert files(built["base"]) == before


def test_two_rebuilds_are_byte_identical(built, tmp_path, capsys):
    outs = [tmp_path.resolve() / f"{n}.json" for n in "ab"]
    public = snapshot(tmp_path.resolve() / "latest.json", (GRAPHS[0], True, False))
    for out in outs:
        assert research_state.main(["--code", str(ROOT), "--memory", str(built["memory"]),
                                    "--publication", str(public), "--out", str(out)]) == 0
    assert outs[0].read_bytes() == outs[1].read_bytes()
    result = schema.read(outs[0])
    assert result["next_registered_study"]["available"]
    assert json.loads(capsys.readouterr().out.split("}\n{")[0] + "}")["sequence"] == 3


def test_next_draft_matches_registry(tmp_path, monkeypatch):
    from tools import research_records

    knowledge = ROOT / "doc/research"
    records = schema.read(knowledge / "health-records.json")
    assert research_state.next_draft(ROOT, knowledge) == dict(available=True, draft=None)
    assert research_state.next_draft(ROOT, tmp_path.resolve()) == dict(available=False, draft=None)
    short = tmp_path.resolve() / "knowledge"
    last = records["records"].pop()
    schema.save(short / "health-records.json", records)
    shutil.copy(knowledge / "rounds.json", short / "rounds.json")
    # 健康账本按摘要钉住，删一条就拒读。
    with pytest.raises(ValueError, match="摘要不匹配"):
        research_state.next_draft(ROOT, short)
    monkeypatch.setattr(research_records, "checked", lambda raw, specs, topics: json.loads(raw))
    assert research_state.next_draft(ROOT, short)["draft"]["study"] == last["study"]


def test_published_scores_only_for_verified_batches(built, tmp_path):
    public = tmp_path.resolve() / "latest.json"
    # 快照落后一批：可以重建，第二批只写进度。
    lag = state.rebuild(built["memory"], snapshot(public, (GRAPHS[0], True, False)))
    assert "results" in lag["batches"][0] and "results" not in lag["batches"][1]
    assert not lag["last_disposition"]["published"]
    full = state.rebuild(built["memory"], snapshot(public, (GRAPHS[0], True, False), (GRAPHS[1], True, False)))
    assert all("results" in b for b in full["batches"]) and full["last_disposition"]["published"]
    # 中止或未核验的批次不写分数。
    for flags in ((False, False), (False, True)):
        held = state.rebuild(built["memory"], snapshot(public, (GRAPHS[0], True, False), (GRAPHS[1], *flags)))
        assert "results" not in held["batches"][1]
    with pytest.raises(schema.Blocked, match="中止和已核验"):
        state.rebuild(built["memory"], snapshot(public, (GRAPHS[0], True, True)))


@pytest.mark.parametrize("removed", [1, 2])
def test_missing_page_stops(built, tmp_path, removed):
    memory = copied(built, tmp_path)
    (memory / f"{removed:08}.json").unlink()
    with pytest.raises(schema.Blocked, match="04 §4：研究处置链损坏或缺页"):
        state.rebuild(memory)


def test_skipped_sequence_stops(built, tmp_path):
    memory = copied(built, tmp_path)
    page = memory / "00000003.json"
    entry = schema.read(page)
    entry["body"]["sequence"] = 4
    entry["sha256"] = digest(entry["body"])
    schema.save(page, entry, replace=True)
    with pytest.raises(schema.Blocked, match="缺页"):
        state.rebuild(memory)


def test_tampered_page_stops(built, tmp_path):
    memory = copied(built, tmp_path)
    page = memory / "00000002.json"
    entry = schema.read(page)
    entry["body"]["decision"]["status"] = "stop"
    schema.save(page, entry, replace=True)
    with pytest.raises(schema.Blocked, match="04 §4"):
        state.rebuild(memory)


def test_empty_chain_is_not_a_new_study(tmp_path):
    for memory in (tmp_path.resolve() / "no-such-dir", tmp_path.resolve()):
        with pytest.raises(schema.Blocked, match="一页也没有"):
            state.rebuild(memory)


def test_projection_cannot_stand_in_for_return(built, tmp_path):
    fake = tmp_path.resolve() / "projected"
    packet = schema.read(built["archive"] / "1/round-1.json")["packet"]
    schema.save(fake / "9/feedback.json", packet)
    with pytest.raises(schema.Blocked, match="03 §1.1：仅有反馈投影"):
        state.rebuild(built["memory"], archives=[fake])


def test_return_replaced_by_projection_stops(tmp_path):
    chain = build(tmp_path.resolve() / "own")
    folder = chain["archive"] / "1"
    schema.save(folder / "feedback.json", schema.read(folder / "round-1.json")["packet"])
    (folder / "round-1.json").unlink()
    with pytest.raises(schema.Blocked, match="仅有反馈投影"):
        state.rebuild(chain["memory"])


@pytest.mark.parametrize("extra", [
    [(digest("别的研究"), True, False)],
    [(GRAPHS[1], True, False), (digest("处置链还没有的下一批"), True, False)],
])
def test_snapshot_pointing_elsewhere_stops(built, tmp_path, extra):
    public = snapshot(tmp_path.resolve() / "latest.json", (GRAPHS[0], True, False), *extra)
    with pytest.raises(schema.Blocked, match="不同批次"):
        state.rebuild(built["memory"], public)


def test_blocked_report_gives_no_state(built, tmp_path):
    memory = copied(built, tmp_path)
    (memory / "00000002.json").unlink()
    result = state.rebuild(memory, strict=False)
    assert result["status"] == "blocked" and "缺页" in result["problem"]
    assert not {"sequence", "next", "question", "batches"} & set(result)


def test_cli_names_the_fault(built, tmp_path, capsys):
    memory = copied(built, tmp_path)
    (memory / "00000002.json").unlink()
    out = tmp_path.resolve() / "state.json"
    args = ["--code", str(ROOT), "--memory", str(memory), "--out"]
    assert research_state.main([*args, str(out)]) == 2
    assert "04 §4" in capsys.readouterr().err and not out.exists()
    # 03 §1：不往处置链里写。
    assert research_state.main([*args, str(memory / "state.json")]) == 2
    assert research_state.main([*args, str(ROOT / "rsi/state.json")]) == 2
    assert not (memory / "state.json").exists() and not (ROOT / "rsi/state.json").exists()


def test_every_restart_is_recorded(built, tmp_path):
    memory = copied(built, tmp_path)
    log = tmp_path.resolve() / "restarts"
    args = ["--code", str(ROOT), "--memory", str(memory), "--record", str(log), "--out"]
    assert research_state.main([*args, str(tmp_path.resolve() / "one.json")]) == 0
    (memory / "00000002.json").unlink()
    assert research_state.main([*args, str(tmp_path.resolve() / "two.json")]) == 2
    rows = [schema.read(p) for p in sorted(log.glob("*.json"))]
    assert [r["status"] for r in rows] == ["ready", "blocked"]
    assert rows[0]["sequence"] == 3 and "缺页" in rows[1]["problem"]


def test_defect_is_not_followed(built, tmp_path):
    restored, history = cycle.restore(built["memory"], None, [], None)
    evidence = schema.read(built["memory"] / "00000003.json")["body"]["decision"]["evidence"]
    case = next(c for c in inquiry.agenda(history) if c["evidence"] == evidence)
    issue = dict(case=case["key"], previous=None, action="defect", evidence=evidence, explanation="合成缺陷")
    journal = tmp_path.resolve() / "events.json"
    schema.save(journal, dict(events=restored["events"] + [issue]))
    result = state.rebuild(built["memory"], journal=journal)
    assert [b["excluded"] for b in result["batches"]] == [False, True]
    assert result["next"][-1]["action"] == "review_defect"


def test_in_flight_batch_is_reported(tmp_path):
    chain = build(tmp_path.resolve() / "own")
    h = "a" * 64
    schema.save(chain["archive"] / "3/research-accepted.json", dict(
        schema="research-accepted-v1", budget_id="synthetic", closing=h, authorization=h, registration=h,
        graph=digest("第三批"), workload=h, study=digest("第三题"), source=h, request=None, first_job=h,
        dispatch=h, commit="1" * 40, prior=dict(rounds=2, trials=4, card_hours=1.0, queries=0)))
    result = state.rebuild(chain["memory"])
    assert [(r["status"], r["graph"]) for r in result["in_flight"]] == [("accepted", digest("第三批"))]
    assert result["next"][0]["action"] == "wait_in_flight"
    assert len(result["batches"]) == 2


def test_ledger_reservation_and_truncation(built, tmp_path):
    journal = _journal(tmp_path.resolve())
    frozen = _plan(journal)
    _green(journal)
    journal.reserve(frozen, JOBS)
    result = state.rebuild(built["memory"], ledger=journal.root)
    assert result["ledger"]["outstanding"] == ["C0"] and result["ledger"]["reserved_trials"] == len(JOBS)
    assert "settle_ledger" in [s["action"] for s in result["next"]]
    raw = journal.events.read_bytes()
    journal.events.write_bytes(raw[:-20])
    with pytest.raises(schema.Blocked, match="截尾"):
        state.rebuild(built["memory"], ledger=journal.root)
    journal.events.write_bytes(raw[:raw[:-1].rindex(b"\n") + 1])
    with pytest.raises(schema.Blocked, match="链头"):
        state.rebuild(built["memory"], ledger=journal.root)


def test_no_executor_access():
    """重建只读记录：不导入启动器、调度和编排，也不调用任何写盘接口。"""
    tree = ast.parse((ROOT / "rsi/state.py").read_text(encoding="utf-8"))
    imported = {a.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module == "rsi"
                for a in n.names}
    assert imported == {"cycle", "dag_ledger", "experience", "handoff", "inquiry", "station"}
    modules = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert modules <= {"__future__", "pathlib", "rsi", "rsi.recorded", "rsi.schema"}
    called = {n.func.id if isinstance(n.func, ast.Name) else getattr(n.func, "attr", None)
              for n in ast.walk(tree) if isinstance(n, ast.Call)}
    assert not called & {"save", "finish", "write_text", "write_bytes", "open", "mkdir", "unlink", "Journal"}
