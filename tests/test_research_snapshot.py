"""04 §4。历史快照可定位、可恢复、不被覆盖；检索、采纳和验证分开记。回传一律是合成件。"""
from datetime import datetime, timedelta, timezone
import importlib.util
import json
import subprocess
import sys

import pytest

from rsi import cycle, guard, handoff, schema, snapshot, trace, workspace
from rsi.schema import digest, read, save
from test_research_agent import ROOT
from test_research_replication import observation
from test_research_workspace import lab, opening  # noqa: F401  lab 是夹具

SOURCE = ROOT/"doc"/"research"
STORE = ROOT/"doc"/"snapshots"
_spec = importlib.util.spec_from_file_location("snapshots", SOURCE/"snapshots.py")
snapshots = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(snapshots)


def run(code, *args, date=None):
    env = dict(PATH="/usr/bin:/bin:/usr/local/bin", HOME=str(code))
    if date:
        env.update(GIT_COMMITTER_DATE=date, GIT_AUTHOR_DATE=date)
    subprocess.run(["git", "-C", str(code), "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args],
                   check=True, capture_output=True, env=env)


def commit(code, day, **files):
    for name, text in files.items():
        path = code/dict(policy="rsi/strategies.py", lessons="doc/research/notes.md", priors="rsi/priors.py",
                         rounds="doc/research/rounds.json", model="model/net.py", page="tests/x.py")[name]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    run(code, "add", "-A")
    run(code, "commit", "-qm", day, date=f"2026-01-{day}T12:00:00+08:00")


@pytest.fixture
def repo(tmp_path):
    """五天的小仓库：旧策略和旧经验，随后策略、经验、无关文件各变一次，最后只过了时间。"""
    code = tmp_path/"code"
    code.mkdir()
    run(code, "init", "-q", "-b", "main")
    commit(code, "01", policy="旧策略", lessons="旧经验", priors="旧条目", rounds='[{"key":"r4"}]', model="m1")
    commit(code, "02", policy="新策略")
    commit(code, "03", lessons="新经验", priors="新条目", rounds='[{"key":"r4"},{"key":"r5"}]')
    commit(code, "04", page="无关改动")
    commit(code, "20", page="又一处无关改动")
    return code


def test_daily_registration_is_append_only(repo, tmp_path):
    store = tmp_path/"store"
    assert snapshots.register(repo, store) == 4
    rows = snapshot.chain(store, "科研快照")
    # 01-04 只有无关改动，不留页。末页是当前主干，记为能力基准。
    assert [(r["formed"][:10], r["trigger"], r["backfilled"]) for r in rows] == [
        ("2026-01-01", "backfill", True), ("2026-01-02", "strategy", True),
        ("2026-01-03", "evidence", True), ("2026-01-20", "baseline", False)]
    before = {p.name: p.read_bytes() for p in store.iterdir()}
    assert snapshots.register(repo, store) == 0
    commit(repo, "21", page="还是无关")
    assert snapshots.register(repo, store) == 0
    commit(repo, "29", page="满一周")
    assert snapshots.register(repo, store) == 1
    assert snapshot.chain(store, "科研快照")[-1]["trigger"] == "periodic"
    assert all((store/name).read_bytes() == data for name, data in before.items())
    # 提交里没有的东西如实标未知。
    assert set(rows[0]["unknown"]) == {"memory", "deliveries", "agent", "environment"} and rows[0]["agent"] is None


def test_strategy_and_experience_restore_independently(repo, tmp_path):
    store = tmp_path/"store"
    snapshots.register(repo, store)
    old, new = tmp_path/"old", tmp_path/"mixed"
    snapshot.restore(repo, store, dict(strategy="1", experience="1"), old)
    text = lambda root, name: (root/"tree"/name).read_text(encoding="utf-8")
    assert text(old, "rsi/strategies.py") == "旧策略" and text(old, "doc/research/notes.md") == "旧经验"
    assert not (old/"tree"/"model").exists()
    # 新策略配旧经验。写在代码里的经验条目随经验走，不会从新策略混进来。
    record = snapshot.restore(repo, store, dict(strategy="4", experience="2026-01-02T23:00:00+08:00"), new)
    assert text(new, "rsi/strategies.py") == "新策略" and text(new, "doc/research/notes.md") == "旧经验"
    assert text(new, "rsi/priors.py") == "旧条目"
    assert record["sources"]["experience"]["snapshot"] == 2 and record["information_cutoff"][:10] == "2026-01-20"
    with pytest.raises(schema.Blocked, match="新目录"):
        snapshot.restore(repo, store, dict(strategy="1"), new)
    with pytest.raises(schema.Blocked, match="时区"):
        snapshot.restore(repo, store, dict(strategy="2026-01-02T23:00:00"), tmp_path/"naive")
    with pytest.raises(schema.Blocked, match="之前没有快照"):
        snapshot.restore(repo, store, dict(strategy="2025-01-02T23:00:00+08:00"), tmp_path/"early")
    with pytest.raises(schema.Blocked, match="契约目录只读"):
        snapshot.restore(repo, store, dict(strategy="1"), repo/"contracts"/"back")
    assert not (repo/"contracts"/"back").exists()


def test_unpushed_work_survives_branch_deletion(repo, tmp_path):
    memory = tmp_path/"memory"
    run(repo, "update-ref", "refs/remotes/origin/main", "HEAD")
    run(repo, "checkout", "-q", "-b", "draft")
    commit(repo, "21", policy="分支上的策略")
    (repo/"rsi"/"draft.py").write_text("未提交", encoding="utf-8")
    (repo/"model"/"net.py").unlink()
    first = snapshot.keep(repo, memory, model="模型甲")
    assert first["saved"] == "baseline" and snapshot.keep(repo, memory)["saved"] is None
    run(repo, "checkout", "-qf", "main")
    run(repo, "branch", "-qD", "draft")
    run(repo, "reflog", "expire", "--expire=now", "--all")
    run(repo, "gc", "-q", "--prune=now")
    (repo/"rsi"/"draft.py").unlink()
    snapshot.restore(repo, memory/"snapshots", dict(strategy="1", algorithms="1"), tmp_path/"out")
    assert (tmp_path/"out/tree/rsi/strategies.py").read_text(encoding="utf-8") == "分支上的策略"
    assert (tmp_path/"out/tree/rsi/draft.py").read_text(encoding="utf-8") == "未提交"
    assert not (tmp_path/"out/tree/model/net.py").exists()
    # 底层模型换了要单独留一页；没有新的自报时沿用原记录，连同自报时间。
    page = snapshot.chain(memory/"snapshots", "科研快照")[-1]
    assert page["agent"]["name"] == "模型甲" and page["unknown"] == []


@pytest.mark.parametrize("damage,match", [("page", "损坏或缺页"), ("missing", "损坏或缺页"), ("object", "被改写")])
def test_damage_is_reported(repo, tmp_path, damage, match):
    memory = tmp_path/"memory"
    run(repo, "update-ref", "refs/remotes/origin/main", "HEAD")
    # 还没有研究记忆时只核对，不凭空建目录；首轮研究写下记忆页后才有基准。
    assert snapshot.keep(repo, memory)["saved"] is None and not memory.exists()
    memory.mkdir()
    (repo/"rsi"/"strategies.py").write_text("改动一", encoding="utf-8")
    snapshot.keep(repo, memory)
    (repo/"rsi"/"strategies.py").write_text("改动二", encoding="utf-8")
    snapshot.keep(repo, memory)
    store = memory/"snapshots"
    page = store/"00000001.json"
    if damage == "page":
        entry = json.loads(page.read_text(encoding="utf-8"))
        entry["body"]["formed"] = "2020-01-01T00:00:00+00:00"
        page.write_text(json.dumps(entry), encoding="utf-8")
    elif damage == "missing":
        page.unlink()
    else:
        for path in (store/"objects").iterdir():
            path.write_text("篡改", encoding="utf-8")
    with pytest.raises(schema.Blocked, match=match):
        snapshot.restore(repo, store, dict(strategy="2"), tmp_path/"out")


def test_due_only_for_meaningful_change():
    base = dict(parts=dict(strategy="a"), registered=None, memory=dict(receipts=1), agent=None,
                deliveries=dict(without_result=[]), formed="2026-01-01T00:00:00+00:00")
    assert snapshot.due(None, base) == "baseline" and snapshot.due(base, base) is None
    running = dict(base, deliveries=dict(without_result=[dict(batch="2", state="accepted")]))
    assert snapshot.due(base, running) is None
    stopped = dict(base, deliveries=dict(without_result=[dict(batch="2", state="stopped")]))
    assert snapshot.due(running, stopped) == "evidence"
    assert snapshot.due(base, dict(base, agent=dict(name="甲"))) == "model"
    later = (datetime(2026, 1, 1, tzinfo=timezone.utc)+timedelta(days=7)).isoformat()
    assert snapshot.due(base, dict(base, formed=later)) == "periodic"


def test_parts_never_overlap_and_exclude_themselves():
    files = {p: "0"*40 for p in subprocess.run(["git", "-C", str(ROOT), "ls-files", "-z"], capture_output=True,
                                               check=True).stdout.decode().split("\0") if p}
    parts = snapshot.split(files)
    assert all(parts.values()) and sum(map(len, parts.values())) == len(set().union(*parts.values()))
    assert snapshot.part_of("doc/snapshots/00000001.json") is None
    assert snapshot.part_of("rsi/priors.py") == "experience" == snapshot.part_of("contracts/06_lessons.md")
    # 策略、机制和研究指令都收得到，否则恢复出来的不是当时的能力。
    for name in ("AGENTS.md", "rsi/strategies.py", "doc/algorithms/research.md", "tools/research_agent.py",
                 "contracts/04_research_contract.md", "doc/research/mission.json"):
        assert snapshot.part_of(name) == "strategy", name
    assert snapshot.part_of("model/net.py") == "algorithms" == snapshot.part_of("recipes/next_transfer.json")


def test_repository_baseline_restores_and_page_is_synced(tmp_path):
    """仓库里那份能力基准：摘要可复算，恢复结果与原提交逐字节一致，页面副本没有过期。"""
    rows = snapshot.chain(STORE, "科研快照")
    number = next(n for n, r in enumerate(rows, 1) if r["trigger"] == "baseline")
    viewer = (SOURCE/"viewer.js").read_text(encoding="utf-8")
    assert snapshots.render(viewer, snapshots.catalog()) == viewer
    if snapshot.git(ROOT, "cat-file", "-e", rows[number-1]["commit"]) is None:
        pytest.skip("浅克隆里没有基准提交，先 git fetch --unshallow")
    record = snapshot.restore(ROOT, STORE, dict(strategy=str(number), experience=str(number)), tmp_path/"out")
    assert record["information_cutoff"] == rows[number-1]["formed"]
    for name in ("AGENTS.md", "rsi/strategies.py", "contracts/06_lessons.md"):
        original = snapshot.git(ROOT, "show", f"{rows[number-1]['commit']}:{name}", text=False)
        assert (tmp_path/"out"/"tree"/name).read_bytes() == original


def test_snapshots_stay_outside_frozen_identity():
    """快照与追溯不得改变交付源码摘要，否则在途研究的冻结计划和既有回执会失配。"""
    from tools.env_policy import delivered_python
    assert not any(delivered_python(p) for p in ("rsi/snapshot.py", "rsi/trace.py", "doc/research/snapshots.py"))
    assert read(ROOT/"recipes"/"next_transfer.json")["source"] == guard.code_digest(ROOT)


def test_workflow_records_reuse_without_extra_steps(lab):
    study, first = opening(lab)
    memory = lab.root/"memory"
    # 只跑了标准流程，没有任何额外命令。每页记忆都有对应的追溯记录和当时的版本。
    sides = [read(p)["body"] for p in sorted((memory/"trace").glob("*.json"))]
    assert len(sides) == len(list(memory.glob("*.json"))) == 2
    assert all(not s["problems"] and s["version"]["strategy"] and s["recorded"] for s in sides)
    last = sides[-1]
    evidence = first["evidence"]
    assert last["tested"]["evidence"] == evidence and last["tested"]["outcome"] == "falsified"
    assert last["tested"]["card_hours"] > 0 and last["direction"]["choice"] == "switch"
    assert last["learned"] and last["next"]["study"] == first["recipient"]
    assert last["next"]["repetition"]["kind"] == "new"
    assert any(a["source"] == evidence and a["role"] == "verdict" for a in last["adopted"])
    # 检索命中的历史轮次没有影响选择，只留在 retrieved。
    assert {r["kind"] for r in last["retrieved"]} == {"library"}
    assert not {r["evidence"] for r in last["retrieved"]} & {a["source"] for a in last["adopted"]}

    pending = workspace.reused(lab.root)["rounds"][-1]["adopted"]
    assert pending and all(a["validation"]["state"] == "pending" for a in pending)
    offer = read(lab.root/"rounds"/"0002"/"next"/"study.json")
    save(lab.archive/"2"/"round-1.json", observation(offer, raw_event=True))
    lab.follow(lab.session())
    rows = workspace.reused(lab.root)["rounds"]
    checked = rows[1]["adopted"]
    assert all(a["validation"]["state"] == "downstream" for a in checked)
    assert checked[0]["validation"]["results"][0]["evidence"] == rows[2]["tested"]["evidence"]
    # 证据增加自动留了新的一页，恢复旧页时看不到之后的记忆。
    pages = snapshot.chain(memory/"snapshots", "科研快照")
    assert [p["memory"]["receipts"] for p in pages][-1] == 2 and pages[0]["trigger"] == "baseline"
    early = next(n for n, p in enumerate(pages, 1) if p["memory"]["sequence"] == 2)
    snapshot.restore(ROOT, memory/"snapshots", dict(experience=str(early)), lab.root/"back", memory=memory)
    assert len(list((lab.root/"back"/"memory").glob("*.json"))) == 2


def test_declared_reuse_needs_real_source_and_influence(lab):
    opening(lab)
    lab.record("analyzing", why="预训练目标已被证伪，先查初始化", uses=["06§3#4=不再把轮次花在读出改动上"],
               learned=["长视野目标在该窗口没有收益"], adjust="下一轮优先复验初始化")
    declared, = workspace.reused(lab.root)["declared"]
    assert declared["adopted"][0]["source"] == "06§3#4"
    # 还没有提交记录，先后无从核对，不提前算作事前采纳。
    assert declared["timing"] == "unknown"
    assert declared["round"] == 2 and declared["why"] and declared["adjust"] and declared["adopted"][0]["validation"]["state"] == "pending"
    with pytest.raises(schema.Blocked, match="找不到历史经验"):
        lab.record("analyzing", uses=["不存在的结论=影响"])
    with pytest.raises(schema.Blocked, match="影响了哪项决策"):
        lab.record("analyzing", uses=["06§3#4"])
    # 不填就是没有说明，不影响记交接。
    assert lab.record("analyzing")["why"] is None


def test_explanation_written_after_the_result_is_marked(lab):
    study, _ = opening(lab)
    lab.record("analyzing", study=digest(study), why="事后补写")
    assert workspace.reused(lab.root)["declared"][0]["timing"] == "posthoc"


def declare(lab, study, stage="analyzing", **options):
    lab.record(stage, study=digest(study), why="说明", uses=["06§3#4=改变下一题的对照"], **options)


def timings(lab):
    return [d["timing"] for d in workspace.reused(lab.root)["declared"]]


def offered(lab):
    opening(lab)
    return read(lab.root/"rounds"/"0002"/"next"/"study.json")


def test_note_between_return_and_analysis_is_posthoc(lab):
    """结果已投递、研究轮次还没读它，此时没有追溯记录。补写的说明仍是事后。"""
    offer = offered(lab)
    lab.record("submitted", study=digest(offer), batch=lab.archive/"2")
    save(lab.archive/"2"/"round-1.json", observation(offer, raw_event=True))
    assert len(list((lab.root/"memory"/"trace").iterdir())) == 2
    declare(lab, offer)
    assert timings(lab) == ["posthoc"]
    lab.follow(lab.session())       # 之后才生成的追溯记录不能把它翻成事前
    assert timings(lab) == ["posthoc"]


def test_only_notes_frozen_before_submission_count_as_prior(lab):
    offer = offered(lab)
    declare(lab, offer, "adopted")
    assert timings(lab) == ["unknown"]
    declare(lab, offer, "submitted", batch=lab.archive/"2")
    declare(lab, offer)             # 提交之后、结果之前写的，影响不了已经交出去的实验
    assert timings(lab) == ["prior", "unknown", "unknown"]
    save(lab.archive/"2"/"round-1.json", observation(offer, raw_event=True))
    lab.follow(lab.session())
    declare(lab, offer)
    assert timings(lab) == ["prior", "unknown", "unknown", "posthoc"]


def test_unprovable_order_is_unknown(lab, monkeypatch):
    offer = offered(lab)
    # 投递目录读不到，不知道当时有没有结果。
    with monkeypatch.context() as broken:
        broken.setattr(workspace.handoff, "_immutable", lambda path: handoff._policy(False, "不可读"))
        declare(lab, offer)
    declare(lab, offer)
    # 服务端已经签收，实验先于说明交出。
    save(lab.archive/"2"/"research-accepted.json", dict(study=digest(offer)))
    declare(lab, offer)
    save(lab.archive/"2"/"round-1.json", observation(offer, raw_event=True))
    # 提交记录是结果出来以后才补的，不能反过来证明第二页说明写在提交之前。
    lab.record("submitted", study=digest(offer), batch=lab.archive/"2")
    assert timings(lab) == ["unknown"]*3
    # 旧交接记录没有当时可见的批次，保持未知。
    marks = [{k: v for k, v in m.items() if k != "visible"} for m in workspace.progress(lab.root)]
    assert trace.timing(0, marks, []) == "unknown"


def test_restored_history_never_sees_later_receipts(lab, tmp_path):
    """快照之后回传目录继续收到结果和中止通报。恢复旧快照只能看到当时登记的回执。"""
    study, first = opening(lab)
    offer = read(lab.root/"rounds"/"0002"/"next"/"study.json")
    lab.session()
    memory = lab.root/"memory"
    number = len(snapshot.chain(memory/"snapshots", "科研快照"))
    save(lab.archive/"2"/"round-1.json", observation(offer, raw_event=True))
    save(lab.archive/"1"/"research-stopped.json", dict(reason="快照之后才中止"))

    out = tmp_path/"history"
    snapshot.restore(ROOT, memory/"snapshots", dict(experience=str(number)), out, memory=memory)
    # 正常工作区照旧自动发现最新回执和批次状态。
    live = cycle.restore(memory, None, [], None)[1]
    later, = {r["evidence"] for r in live} - {first["evidence"]}
    assert [r["evidence"] for r in live if r.get("halted")] == [first["evidence"]]

    state, history = cycle.restore(out/"memory", None, [], None)
    assert [r["evidence"] for r in history] == [first["evidence"]] and not history[0].get("halted")
    assert state["archives"] == [] and set(state["receipts"].values()) == {first["evidence"]}
    for extra in (dict(archive=lab.archive, folders=[]), dict(archive=None, folders=[lab.archive/"2"])):
        with pytest.raises(schema.Blocked, match="不接收快照之后的回传"):
            cycle.restore(out/"memory", extra["archive"], extra["folders"], None)
    # 把恢复目录当工作区用，简报、追溯、交接和下一轮研究同样看不到。
    brief = workspace.brief(out, ROOT)
    assert brief["state"] != "evidence_unverifiable" and brief["batches"] == []
    workspace.checkpoint(out, ROOT, stage="analyzing", intent="历史对照", next_action="重做选题",
                         study=digest(offer), why="只凭当时证据")
    assert workspace.progress(out)[-1]["visible"] == []
    lab.follow(brief)
    seen = [p.read_text(encoding="utf-8") for p in out.rglob("*.json")]
    assert not any(later in text or "快照之后才中止" in text for text in seen)
    assert later not in json.dumps(workspace.reused(out))
    # 再存一页快照再恢复，仍然是历史模式。
    again = tmp_path/"again"
    snapshot.restore(ROOT, out/"memory"/"snapshots", dict(experience="1"), again, memory=out/"memory")
    assert len(cycle.restore(again/"memory", None, [], None)[1]) == 1


def test_restored_history_checks_receipt_digests(lab, tmp_path):
    study, _ = opening(lab)
    memory, out = lab.root/"memory", tmp_path/"history"
    pages = snapshot.chain(memory/"snapshots", "科研快照")
    snapshot.restore(ROOT, memory/"snapshots", dict(experience=str(len(pages))), out, memory=memory)
    # 早期快照没记中止状态。之后出现中止通报时无法还原，拒绝而不是猜。
    listing = out/"memory"/"restored"/"receipts.json"
    body = read(listing)["body"]
    unknown = dict(body, halted=None)
    save(listing, dict(body=unknown, sha256=digest(unknown)), replace=True)
    assert len(cycle.restore(out/"memory", None, [], None)[1]) == 1
    save(lab.archive/"1"/"research-stopped.json", dict(reason="后来中止"))
    with pytest.raises(schema.Blocked, match="无法还原"):
        cycle.restore(out/"memory", None, [], None)
    save(listing, dict(body=unknown, sha256=digest(body)), replace=True)
    with pytest.raises(schema.Blocked, match="清单损坏"):
        cycle.restore(out/"memory", None, [], None)
    save(listing, dict(body=body, sha256=digest(body)), replace=True)
    # 原件被换成另一份有效回传，摘要对不上就拒绝。
    save(lab.archive/"1"/"round-1.json", observation(study, raw_event=True), replace=True)
    with pytest.raises(schema.Blocked, match="不一致"):
        cycle.restore(out/"memory", None, [], None)


def test_old_pages_keep_unknown_fields(lab):
    opening(lab)
    for path in (lab.root/"memory"/"trace").iterdir():
        path.unlink()
    row = workspace.reused(lab.root)["rounds"][-1]
    assert row["retrieved"] is None and "retrieved" in row["unknown"] and row["recorded"] is None
    assert row["adopted"][0]["role"] == "verdict"
    # 旧格式记忆照常续用。
    assert lab.session()["rounds"] == 2


def test_failure_to_record_never_blocks_research(lab, monkeypatch):
    def broken(*args, **kwargs):
        raise schema.Blocked("没有 Git")
    monkeypatch.setattr(snapshot, "keep", broken)
    _, hand = opening(lab)
    assert hand["status"] == "proposed"
    brief = lab.session()
    assert brief["state"] == "generated" and brief["snapshot"] is None
    assert any("没有留下历史快照" in w for w in brief["warnings"])
    side = read(lab.root/"memory"/"trace"/"00000002.json")["body"]
    assert side["version"] is None and side["problems"] and side["tested"]


def test_installed_version_without_git_keeps_its_commit(lab, tmp_path):
    opening(lab)
    release = tmp_path/"release"
    save(release/".installed.json", dict(commit="a"*40))
    (lab.root/"memory"/"trace"/"00000002.json").unlink()
    body = trace.write(lab.root/"memory", {}, dict(source="b"*64), code=release)
    assert body["version"] == dict(head="a"*40) and body["source"] == "b"*64
    # 分析内容缺失时写明原因，不留下看似完整的记录。
    assert body["problems"] and "study" not in body
    with pytest.raises(schema.Blocked, match="不是 Git 检出"):
        snapshot.keep(release, lab.root/"memory")


def test_failed_batches_and_cost_are_kept(lab):
    opening(lab)
    totals = dict(rounds=2, trials=18, card_hours=3.5, queries=0)
    save(lab.archive/"2"/"closing-x.json", dict(closed=True, totals=totals))
    save(lab.archive/"3"/"research-stopped.json", dict(reason="设备故障"))
    lab.session()
    kept = snapshot.chain(lab.root/"memory"/"snapshots", "科研快照")[-1]
    assert kept["trigger"] == "evidence"
    assert {(r["batch"], r["state"]) for r in kept["deliveries"]["without_result"]} == {
        ("2", "closed_without_result"), ("3", "stopped")}
    assert kept["deliveries"]["settled"] == [dict(batch="2", totals=totals)]


def test_repetition_separates_replication_from_waste(lab):
    study, _ = opening(lab)
    record = workspace.cycle.restore(lab.root/"memory", None, [], None)[1][0]
    source = record["provenance"]["source"]
    kind = lambda doc, rows, version=source: trace.repetition(doc, rows, version)["kind"]
    assert kind(study, [record]) == "repeat" and kind(study, []) == "new"
    assert kind(dict(study, seeds=[s+1000 for s in study["seeds"]]), [record]) == "replication"
    assert kind(study, [record], "0"*64) == "cross_version"
    assert kind(study, [dict(record, halted=True)]) == "retry"


def test_verdicts_keep_mixed_results_out_of_falsification(lab):
    opening(lab)
    record = workspace.cycle.restore(lab.root/"memory", None, [], None)[1][0]
    task = record["primary"]["rule"]["tasks"][0]
    primary = record["primary"]
    assert trace.verdict(record) == "falsified"
    mixed = dict(primary, directions=dict(primary["directions"], **{task: "mixed"}))
    assert trace.verdict(dict(record, primary=mixed)) == "insufficient"
    assert trace.verdict(dict(record, primary=dict(primary, action="hold"))) == "insufficient"
    assert trace.verdict(dict(record, primary=dict(primary, supported=True))) == "supported"
    assert trace.verdict(dict(record, halted=True)) == "technical_failure"


def test_command_line_lists_and_restores(tmp_path):
    out = subprocess.run([sys.executable, "-m", "rsi.snapshot", str(STORE)], cwd=ROOT, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert any(r["trigger"] == "baseline" for r in json.loads(out.stdout)["snapshots"])
