"""04 §4、07 §5.4。登记入口、回传同步和公开投影。回传件与核验走真实代码，只模拟目录的只读身份。"""
from copy import deepcopy
from datetime import datetime, timedelta, timezone
import json
import os
import subprocess
import sys

import pytest

from rsi import public_feed, register, registry, registry_import, registry_public, workspace
from rsi.schema import Blocked, canonical, digest, read, save
from test_public_feed import AT, ROOT, lab  # noqa: F401
from test_registry_import import RUNS

NOW = datetime.fromtimestamp(AT, timezone.utc)
ASK = dict(hypothesis="冻结更久能提高迁移", counterexample="任一窗口均值降低", stop="两窗末轮")


def plan(lab, study, **more):
    q = register.question(lab.root, **ASK)
    return q, register.design(lab.root, question=q, study=study, reason="第一次试")


def edit(folder, change):
    """改合成回传后重算自身摘要。模拟执行端签发的内容，不模拟篡改。"""
    event = read(folder/"round-1.json")
    change(event)
    save(folder/"round-1.json", event, replace=True)


def test_registered_return_is_recorded_without_manual_edits(lab):
    study = lab.deliver("70")
    q, d = plan(lab, study)
    result = register.sync(lab.root, ROOT, now=NOW)
    assert result["problems"] == [] and result["waiting"] == 0
    row, = result["book"].view()["questions"]
    run, = row["executions"]
    assert (run["batch"], run["progress"], run["validity"], run["identity"]) == (70, "closed", "usable", "known")
    assert result["book"].records["execution"][run["id"]]["origin"] == "registered"
    assert {c["reference"] for c in result["book"].records["comparison"].values()} == {"random_init", "ablation"}
    # 强树还没有，必须显示为缺对照。
    assert [m["reference"] for m in row["missing_controls"]] == ["tree"]
    pages = len(list((lab.root/"registry").iterdir()))
    register.sync(lab.root, ROOT, now=NOW)
    assert len(list((lab.root/"registry").iterdir())) == pages


def test_unplanned_return_is_history_and_grouped_by_change(lab):
    lab.deliver("70")
    lab.deliver("71", seeds=(5, 7, 11), at=AT - 999)
    book = register.sync(lab.root, ROOT, now=NOW)["book"]
    row, = book.view()["questions"]
    assert [x["batch"] for x in row["executions"]] == [70, 71] and len(row["designs"]) == 2
    assert {x["origin"] for x in book.records["execution"].values()} == {"history"}


def test_bad_return_is_isolated(lab):
    lab.deliver("70")
    lab.deliver("71", seeds=(5, 7, 11))
    event = read(lab.archive/"71/round-1.json")
    next(r for r in event["packet"]["rows"] if r["role"] == "train")["val_auc"] = .99
    (lab.archive/"71/round-1.json").write_bytes(canonical(event))
    result = register.sync(lab.root, ROOT, now=NOW)
    assert result["problems"] == [dict(batch=71, reason="回传没有通过核验")]
    assert [x["batch"] for x in result["book"].records["execution"].values()] == [70]


def test_halted_batch_makes_its_evidence_unusable(lab):
    study = lab.deliver("70")
    q, _ = plan(lab, study)
    book = register.sync(lab.root, ROOT, now=NOW)["book"]
    basis = next(k for k, c in book.records["comparison"].items() if c["reference"] == "random_init")
    first = register.decide(lab.root, question=q, outcome="insufficient", text="只有一窗", scope="训练内", next="补第二窗",
                            basis=[basis])
    save(lab.archive/"70/research-stopped.json", dict(reason="x"))
    view = register.sync(lab.root, ROOT, now=NOW)["book"].view()["questions"][0]
    assert view["status"] == "needs_review" and view["decision"] == first


def test_design_controls_cannot_be_chosen_by_the_researcher(lab):
    study = lab.deliver("70")
    _, d = plan(lab, study)
    needs = registry.load(lab.root/"registry").records["design"][d]["needs"]
    assert needs == registry.required(study["data"]["tasks"]) and dict(reference="tree", task="drop_50") in needs


def test_ticket_needs_a_reason_only_for_reruns(lab):
    study = lab.deliver("70")
    _, d = plan(lab, study)
    first = register.ticket(lab.root, design=d)
    assert first["study"] == digest(study) and first["rerun"] is None
    with pytest.raises(Blocked, match="还没有执行"):
        register.ticket(lab.root, design=d, reason="replay", of="X-0001", note="核对")
    register.sync(lab.root, ROOT, now=NOW)
    with pytest.raises(Blocked, match="须写明重跑原因") as caught:
        register.ticket(lab.root, design=d)
    assert caught.value.code == "DUPLICATE"
    with pytest.raises(Blocked, match="对应的执行编号"):
        register.ticket(lab.root, design=d, reason="replay", of="X-0009", note="核对")
    again = register.ticket(lab.root, design=d, reason="replay", of="X-0001", note="核对确定性")
    assert again["rerun"] == dict(of="X-0001", reason="replay", note="核对确定性")


def test_registered_text_must_be_publishable(lab):
    for text in ("见 /home/me/x", "见 https://a.b", "主机 10.0.0.8", "<b>好</b>", "问 a@b.c", " "):
        with pytest.raises(Blocked, match="会公开"):
            register.question(lab.root, **dict(ASK, hypothesis=text))
    # 普通分数、比例和仓库内相对路径不受影响。
    register.question(lab.root, **dict(ASK, hypothesis="两窗 1/2 的种子提高，见 doc/algorithms/station.md"))


def test_results_without_a_decision_become_pending_after_a_day(lab):
    plan(lab, lab.deliver("70"))
    book = register.sync(lab.root, ROOT, now=NOW)["book"]
    kinds = lambda hours: {r["kind"] for r in register.pending(book, NOW+timedelta(hours=hours))}
    assert kinds(23) == {"missing_control", "no_route", "no_node"}
    assert kinds(25) == {"missing_control", "no_route", "no_node", "no_decision"}


def history(at=1798111093, runs=RUNS):
    return dict(schema="research-feed-v1", at=at, waiting=0, excluded=[], runs=deepcopy(runs))


def test_projection_has_only_public_fields_and_matches_the_registry():
    doc = registry_public.current(ROOT, dict(research=history()))
    q, = doc["questions"]
    assert doc["source"] == "history" and q["change"] == dict(factor="finetune.freeze_epochs", value=2, control=1)
    found = {(r["goal"], r["task"]): r["result"] for r in q["ladder"]}
    assert found["G0", "drop_50"] == "reached" and found["G1", "drop_50"] == "not_reached"
    text = json.dumps(doc)
    assert not any(word in text for word in ("implementation\": \"", "note", "proof"))
    for change in (lambda d: d.update(host="n1"), lambda d: d["questions"][0].update(path="x"),
                   lambda d: d["questions"][0].update(hypothesis="/data/x"), lambda d: d["comparisons"][0]["auc"].update(mean=2),
                   lambda d: d["comparisons"][0].update(question="Q-0099"), lambda d: d["questions"][0].update(status="done")):
        bad = deepcopy(doc)
        change(bad)
        with pytest.raises(Blocked):
            registry_public.validate(bad)


def test_published_registry_only_moves_forward():
    old = registry_public.current(ROOT, dict(research=history(runs=RUNS[:2])))
    new = registry_public.current(ROOT, dict(research=history(at=1798111093+60), registry=old))
    assert len(new["comparisons"]) > len(old["comparisons"])
    with pytest.raises(Blocked, match="拒绝回退"):
        registry_public.advance(new, old)
    changed = deepcopy(new)
    changed["comparisons"][0]["auc"]["mean"] += 0.001
    with pytest.raises(Blocked, match="消失或被改写"):
        registry_public.advance(old, changed)
    host = dict(new, source="workspace")
    assert registry_public.advance(new, host) is host
    # 主机接管后，看不到主机的工作流只沿用，不能退回历史推导。
    assert registry_public.current(ROOT, dict(research=history(), registry=host)) is host
    with pytest.raises(Blocked, match="不能退回"):
        registry_public.advance(host, new)


def test_question_added_during_execution_is_not_preregistration(lab):
    # 先投递只读签收件，回传还未送达。签收件不包含研究问题编号。
    study = lab.deliver("71")
    folder = lab.archive/"71"
    (folder/"round-1.json").unlink()
    ack = folder/"research-accepted.json"
    save(ack, dict(schema="research-accepted-v1", study=digest(study)))
    os.utime(ack, (1, 1))
    q, d = plan(lab, study)
    doc = registry_public.current(ROOT, {}, lab.root)
    assert doc["registration"] == {q: "after"} and doc["questions"][0]["origin"] == "registered"
    assert [(x["batch"], x["design"], x["question"]) for x in doc["flying"]] == [(71, d, q)]
    old = dict(doc)
    del old["registration"]
    assert registry_public.validate(old) is old
    for bad in ([], {q: "/private"}, {"Q-9000": "before"}, {q: {"batch": 71}}):
        with pytest.raises(Blocked):
            registry_public.validate(dict(doc, registration=bad))
    # 新复制文件的时间偏晚，不能单凭文件的新旧反过来证明立项在先。
    os.utime(ack, (2_000_000_000, 2_000_000_000))
    assert registry_public.current(ROOT, {}, lab.root)["registration"] == {}


def test_registration_requires_the_first_receipt_and_its_original_ticket(lab):
    study = lab.deliver("72")
    q, d = plan(lab, study)
    ticket = register.ticket(lab.root, design=d)
    folder = lab.archive/"72"
    # 没有核准的时点证据时保留未知，不因从登记命令写入而认作预登记。
    book = register.sync(lab.root, ROOT)["book"]
    assert registry_public._registration(lab.root, book, []) == {}
    ack = folder/"research-accepted.json"
    save(ack, dict(schema="research-accepted-v1", study=digest(study)))
    os.utime(ack, (2_000_000_000, 2_000_000_000))
    assert registry_public._registration(lab.root, book, []) == {}
    for change in ({"question": "Q-9999"}, {"design": "D-9999"}, {"study": "b"*64},
                   {"registry": digest(book.rows[0])}, {"registry": digest(book.rows[-1])}, {}):
        edit(folder, lambda e: e["summary"]["proposal"]["goal"].update(ticket=dict(ticket, **change)))
        assert registry_public._registration(lab.root, book, []) == ({} if change else {q: "before"})
    # 更早一批仍在途，后来复验的票据不能追认它。
    earlier = lab.archive/"70/research-accepted.json"
    save(earlier, read(ack))
    os.utime(earlier, (1, 1))
    assert registry_public._registration(lab.root, book, [dict(batch=70, design=d)]) == {q: "after"}


def test_host_takes_over_with_the_same_numbers(lab):
    lab.deliver("70")
    lab.deliver("71", seeds=(5, 7, 11))
    feed = public_feed.collect(lab.root, now=AT)
    # 合成研究不在 recipes/ 里，这里直接用回传自带的研究本体推导历史登记。
    known = {digest(i["record"]["study"]): i["record"]["study"] for i in public_feed.gather(lab.root, now=AT)[1].values()}
    kw = dict(at=AT, waiting=0, problems=[], known=known)
    old = registry_public.project(registry_import.build(feed, known, at=NOW.isoformat()), source="history", **kw)
    new = registry_public.project(register.sync(lab.root, ROOT, now=NOW)["book"], source="workspace", **kw)
    assert registry_public.advance(old, new) is new
    # 主机能补上公开数据里没有的身份。
    assert all(x["missing"] == [] for q in new["questions"] for x in q["executions"])


def test_command_line_reports_refusals(lab):
    run = lambda *a: subprocess.run([sys.executable, "-m", "rsi.register", str(lab.root), *a], cwd=ROOT,
                                    capture_output=True, text=True)
    asked = [x for k, v in ASK.items() for x in ("--"+k, v)]
    assert json.loads(run("question", *asked).stdout) == dict(id="Q-0001")
    bad = run("decide", "--question", "Q-0001", "--outcome", "support", "--text", "好", "--scope", "训练内", "--next", "无")
    assert bad.returncode == 1 and "须引用比较" in bad.stderr
    save(lab.root/"study.json", read(ROOT/"tests/fixtures/next/duration.json"))
    assert json.loads(run("design", "--question", "Q-0001", "--study", str(lab.root/"study.json"),
                          "--after", "none", "--why", "第一次试").stdout) == dict(id="D-0001")
    assert json.loads(run("ticket", "--design", "D-0001").stdout)["question"] == "Q-0001"
    claim = run("decide", "--question", "Q-0001", "--outcome", "open", "--text", "确认", "--scope", "训练内", "--next", "无",
                "--confirm", "G0:drop_50:reached")
    assert claim.returncode == 1 and "与程序推导的目标层级不符" in claim.stderr


def test_cause_is_added_later_and_only_for_history(lab):
    study = lab.deliver("70")
    register.sync(lab.root, ROOT, now=NOW)
    # 同一研究换环境再跑一次：公开数据说不清原因，查明后补记。
    lab.deliver("72", at=AT-500)
    edit(lab.archive/"72", lambda e: e["packet"].update(rows=[dict(r, job=digest([r["job"]]), receipt=digest([r["receipt"]]),
         **(dict(parent=digest([r["parent"]])) if r["parent"] else {})) for r in e["packet"]["rows"]]))
    edit(lab.archive/"72", lambda e: e["summary"].update(feedback=digest(e["packet"])))
    result = register.sync(lab.root, ROOT, now=NOW)
    assert result["problems"] == []
    book = result["book"]
    x = book.records["execution"]["X-0002"]
    assert x["attempt"] == 2 and x["rerun"]["reason"] == registry.UNRECORDED
    assert [r["batches"] for r in registry_import.gaps(book)["unexplained_repeats"]] == [[70, 72]]
    register.cause(lab.root, batch=72, value="recovery", text="交接记录写明断电后重跑")
    book = registry.load(lab.root/"registry")
    assert registry_import.gaps(book)["unexplained_repeats"] == [] and book.causes == {"X-0002": "recovery"}
    with pytest.raises(Blocked, match="已经补记"):
        register.cause(lab.root, batch=72, value="replay", text="改口")
    with pytest.raises(Blocked, match="没有带回执或已中止的登记"):
        register.cause(lab.root, batch=99, value="replay", text="无")
    assert digest(study) == book.records["design"]["D-0001"]["study"]


def test_halted_batch_without_a_return_keeps_its_number(lab):
    study = lab.deliver("70")
    save(lab.archive/"71/research-accepted.json", dict(study=digest(study), source="a"*64))
    save(lab.archive/"71/research-stopped.json", dict(reason="failed"))
    book = register.sync(lab.root, ROOT, now=NOW)["book"]
    x = book.records["execution"]["X-0002"]
    assert x["batch"] == 71 and book.progress["X-0002"] == "stopped" and "evidence" in x["missing"]
    gaps = registry_import.gaps(book)
    assert gaps == dict(absent_batches=[], unexplained_repeats=[], quoted_only=[])


def test_an_unverified_first_batch_is_not_overlooked(lab):
    """首批先签收、后补登，回传又没通过核验。后来带票据的复验不能被当成首次执行。"""
    study = lab.deliver("70")
    q, d = plan(lab, study)
    ticket = register.ticket(lab.root, design=d)
    lab.deliver("72")
    edit(lab.archive/"72", lambda e: e["summary"]["proposal"]["goal"].update(ticket=ticket))
    ack = dict(schema="research-accepted-v1", study=digest(study))
    (lab.archive/"70/round-1.json").write_bytes(b"{}")
    book = register.sync(lab.root, ROOT)["book"]
    assert [x["batch"] for x in book.records["execution"].values()] == [72]
    for name in ("70", "72"):
        save(lab.archive/name/"research-accepted.json", ack)
    os.utime(lab.archive/"72/research-accepted.json", (2_000_000_000, 2_000_000_000))
    first = lab.archive/"70/research-accepted.json"
    timing = lambda: registry_public._registration(lab.root, book, [])
    # 签收早于立项，可以确定是补登。时间偏晚或与复验相同，都只能待核实。
    for at, want in ((1, {q: "after"}), (1_999_999_999, {}), (2_000_000_000, {}), (2_000_000_001, {})):
        os.utime(first, (at, at))
        assert timing() == want
    # 没有这一批时，复验确实是首次执行。别的研究的签收件不影响判断。
    save(first, dict(ack, study="c"*64), replace=True)
    assert timing() == {q: "before"}


def test_omissions_are_listed_in_the_brief_and_can_be_filled(lab, capsys):
    study = lab.deliver("70")
    save(lab.archive/"71/research-accepted.json", dict(study=digest(study), source="a"*64))
    save(lab.archive/"71/research-stopped.json", dict(reason="failed"))
    register.sync(lab.root, ROOT, now=NOW)
    # 历史回传的设计。另立一个没写地图节点的新问题。
    d = registry.load(register.folder(lab.root)).records["execution"]["X-0001"]["design"]
    q = register.question(lab.root, **ASK)
    due = lambda: {r["kind"]: r["items"] for r in workspace.brief(lab.root, ROOT)["todo"]}
    before = workspace.brief(lab.root, ROOT)
    assert due()["no_cause"] == ["第 71 批"] and q in due()["no_node"]
    # 只提醒：待办没清也照样能开票据，补完后 state 不变。
    assert register.ticket(lab.root, design=d, reason="replay", of="X-0001", note="核对")["design"] == d
    call = lambda *args: (register.main([str(lab.root), *args]), capsys.readouterr())[1]
    with pytest.raises(SystemExit):
        call("cause", "--batch", "71", "--value", "implementation", "--text", "这是重跑原因")
    call("cause", "--batch", "71", "--value", "technical", "--text", "显存不足")
    with pytest.raises(Blocked, match="没有节点"):
        register.place(lab.root, question=q, nodes=["NOPE"], reason="写错")
    node = read(ROOT/register.CHART)["nodes"][0]["id"]
    call("place", "--question", q, "--node", node, "--reason", "同一方向")
    assert "no_cause" not in due() and q not in due().get("no_node", [])
    book = registry.load(register.folder(lab.root))
    assert book.view()["questions"][-1]["nodes"] == [node]
    # 地图上确实没有对应方向时，写明理由就不再提醒。
    register.place(lab.root, question=q, reason="地图上还没有这个方向")
    assert book.placed(q) == ([node], True) and q not in due().get("no_node", [])
    after = workspace.brief(lab.root, ROOT)
    assert after["state"] == before["state"]
    page = next((lab.root/"registry").iterdir())
    page.write_bytes(page.read_bytes()+b" x")
    broken = workspace.brief(lab.root, ROOT)
    assert broken["todo"] is None and broken["state"] == before["state"] and any("待办未列出" in w for w in broken["warnings"])


def test_registered_batch_stops_with_no_return_and_cannot_be_used(lab, monkeypatch):
    study = lab.deliver("71")
    folder = lab.archive/"71"
    (folder/"round-1.json").unlink()
    common = dict(budget_id="one", authorization="a"*64, graph="b"*64)
    ack = dict(common, schema="research-accepted-v1", study=digest(study), source="f"*64)
    save(folder/"research-accepted.json", ack)
    os.utime(folder/"research-accepted.json", (1, 1))
    q, d = plan(lab, study)
    assert register.sync(lab.root, ROOT)["flying"][0]["question"] == q
    stop = dict(common, schema="research-stopped-v1", reason="failed")
    for change in ({"graph": "c"*64}, {"authorization": "c"*64}, {"budget_id": "other"}, {"reason": ""}):
        save(folder/"research-stopped.json", dict(stop, **change), replace=True)
        result = register.sync(lab.root, ROOT)
        assert result["problems"][0]["batch"] == 71 and not result["book"].records["execution"]
    save(folder/"research-stopped.json", stop, replace=True)
    # 模拟在执行页与中止状态页之间中断，下一次同步须能接续原编号。
    append = register.snapshot.append

    def pause(path, rows, body):
        if body["kind"] == "status":
            raise OSError("模拟写入中断")
        return append(path, rows, body)

    with monkeypatch.context() as m:
        m.setattr(register.snapshot, "append", pause)
        with pytest.raises(OSError, match="模拟写入中断"):
            register.sync(lab.root, ROOT)
    doc = registry_public.current(ROOT, {}, lab.root)
    assert not doc["problems"] and not doc["flying"] and doc["registration"] == {q: "after"}
    row, = doc["questions"]
    notice, = row["executions"]
    assert (notice["design"], notice["batch"], notice["origin"], notice["progress"]) == (d, 71, "stop_notice", "stopped")
    assert notice["missing"] == ["inputs", "environment", "evidence"]
    assert not row["missing_controls"] and not doc["comparisons"] and not row["decision"]
    again = register.sync(lab.root, ROOT)["book"]
    assert len(again.rows) == doc["pages"] and digest(again.rows[-1]) == doc["head"]
    assert next(iter(again.records["status"].values()))["proof"] == digest([ack, stop])
    with pytest.raises(Blocked, match="重跑原因"):
        register.ticket(lab.root, design=d)
    # 这类批次也会催原因，写了就不再催，仍然不能当成结果。
    due = lambda: [t["items"] for t in register.todo(lab.root) if t["kind"] == "no_cause"]
    assert due() == [["第 71 批"]]
    with pytest.raises(Blocked, match="中止原因"):
        register.cause(lab.root, batch=71, value="implementation", text="这是重跑原因")
    register.cause(lab.root, batch=71, value="technical", text="显存不足")
    book = registry.load(register.folder(lab.root))
    assert due() == [] and set(book.causes.values()) == {"technical"} and set(book.validity.values()) == {"pending"}
    with pytest.raises(Blocked, match="已经补记"):
        register.cause(lab.root, batch=71, value="priority", text="改口")
    assert register.sync(lab.root, ROOT)["problems"] == []


def control_sample(tmp_path):
    """同一组完整的合成网络和独立强树回传。"""
    from test_research_replication import observation
    from test_transfer_tree import context
    ctx, tree = context(tmp_path/"plan")
    doc = read(ROOT/"recipes/transfer/next/finetune/research_next_freeze_epochs_lr3e-4.json")["study"]
    net = observation(doc, raw_event=True)
    source, goal = net["summary"]["proposal"]["goal"], tree["goal"]
    source.update(transfer=goal["transfer"], dataset=goal["dataset"])
    goal.update({k: source[k] for k in ("inputs_sha256", "evidence_sha256")})
    design = dict(schema="transfer-tree-v1", search=tree["classes"]["tree_search"], reference=digest(doc), task="drop_50",
                  seeds=doc["seeds"], inputs=source["inputs_sha256"])
    goal["study_sha256"] = digest(design)
    rows = [dict(job=j["fingerprint"], receipt=digest(j["fingerprint"]), arm=j["arm"], anchor=11, task="drop_50", role="train",
                 hours=0, seed=j["seed"], population="1"*64, validation="0"*64, seconds=11, users=8, val_auc=.6, val_ap=.4,
                 recipe_sha256=j["recipe_sha256"]) for j in ctx.tune["jobs"]]
    body = dict(schema="transfer-tree-report-v1", study_sha256=digest(design), env="synthetic", graph="8"*64, queries=0,
                rows=rows, trials=24, predictions=0, promoted=False, registrable=False, card_hours=0)
    event = dict(packet=body, promoted=False, budget_id=net["budget_id"],
                 summary=dict(proposal=tree, feedback=digest(body), queries=0, graph=body["graph"], own_hours=0, own_trials=24))
    return ctx, net, event


def test_tree_receipts_replace_the_quoted_reading(lab, tmp_path, monkeypatch):
    """第 53 批和它的强树第 58 批。先只有文字，找到原始回执后由逐种子差值取代。"""
    from rsi import same_input
    _, net, event = control_sample(tmp_path)
    save(lab.archive/"53/round-1.json", net)
    book = register.sync(lab.root, ROOT, now=NOW)["book"]
    assert registry_import.gaps(book)["quoted_only"] == [58]

    head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    archive = tmp_path/"trees"
    save(archive/"58/round-1.json", event)
    save(archive/"58/research-accepted.json", dict(commit=head))
    original, used = same_input.verify, []

    def verify(code, item):
        used.append((code/"rsi/same_input.py").is_file() and code != ROOT)   # 复核用的是签收提交里的代码
        return original(ROOT, item)                                          # 工作区可能有未提交改动，摘要仍按工作区算

    monkeypatch.setattr(same_input, "verify", verify)
    with pytest.raises(Blocked, match="归档目录不存在"):
        register.tree_folders(lab.root, tmp_path/"none")
    register.tree_folders(lab.root, archive)
    # 没有清账件的强树批次先不读。
    assert registry_import.gaps(register.sync(lab.root, ROOT, now=NOW)["book"])["quoted_only"] == [58] and not used
    save(archive/f"58/closing-{'0'*64}.json", dict(closed=True))
    result = register.sync(lab.root, ROOT, now=NOW)
    assert result["problems"] == [] and used == [True]
    book = result["book"]
    assert registry_import.gaps(book)["quoted_only"] == []
    live = [c for k, c in book.records["comparison"].items() if c["reference"] == "tree" and book.usable(k)]
    assert [c["auc"]["mean"] for c in live] == [pytest.approx(.01)] and len(live[0]["auc"]["deltas"]) == 3
    row = next(r for r in book.view()["questions"][0]["ladder"] if (r["goal"], r["task"]) == ("G1", "drop_50"))
    assert row["result"] == "reached" and not row["quoted"]
    pages = len(book.rows)
    assert len(register.sync(lab.root, ROOT, now=NOW)["book"].rows) == pages


def test_browser_fixture_matches_the_public_format():
    """看板的浏览器测试用这份登记。格式改了而测试数据没跟上，页面就会测着一份不存在的格式。"""
    doc = registry_public.validate(json.loads((ROOT/"tests/fixtures/registry-public.json").read_text(encoding="utf-8")))
    assert {q["status"] for q in doc["questions"]} == {"open", "support"} and doc["problems"]
    with pytest.raises(Blocked):
        registry_public.validate(dict(doc, extra=1))


def test_routes_are_opened_filled_and_concluded_from_the_command_line(lab, capsys):
    study = lab.deliver("70")
    call = lambda *args: (register.main([str(lab.root), *args]), json.loads(capsys.readouterr().out))[1]
    top = call("route", "--title", "预训练", "--aim", "胜过随机初始化")["id"]
    leaf = call("route", "--title", "冻结", "--aim", "冻结多久", "--parent", top)["id"]
    q = call("question", "--route", leaf, *[x for k, v in ASK.items() for x in ("--"+k, v)])["id"]
    register.design(lab.root, question=q, study=study, reason="第一次试")
    book = register.sync(lab.root, ROOT, now=NOW)["book"]
    assert book.under(top) == [q] == book.under(leaf)
    pair = next(k for k, c in book.records["comparison"].items() if c["reference"] == "ablation" and c["attributable"])
    v = register.decide(lab.root, question=q, outcome="insufficient", basis=[pair], text="一窗", scope="训练内", next="换窗")
    dataset = study["data"]["dataset"]
    due = lambda: {(r.get("route"), r["kind"]) for r in register.pending(registry.load(register.folder(lab.root)), NOW) if "route" in r}
    # 只催直接带问题的分支，上级路线不催。
    assert due() == {(leaf, "no_verdict")}
    w = call("conclude", "--route", leaf, "--dataset", dataset, "--state", "pause", "--cause", "insufficient", "--basis", v,
             "--text", "只有一个窗口", "--next", "补第二个窗口")["id"]
    assert not due()
    doc = registry_public.project(registry.load(register.folder(lab.root)), at=AT, source="workspace", waiting=0, problems=[])
    shown = next(r for r in doc["routes"] if r["id"] == leaf)
    assert shown["current"] == {dataset: dict(verdict=w, status="pause")} and shown["verdicts"][0]["text"] == "只有一个窗口"
    # 问题有了新结论，路线结论就要重新看。
    register.decide(lab.root, question=q, outcome="pause", text="先停", scope="训练内", next="等排期")
    assert due() == {(leaf, "route_review")}
    for change in (lambda d: d["routes"][0].update(host="n1"), lambda d: d["routes"][-1].update(title="/data/x"),
                   lambda d: next(r for r in d["routes"] if r["verdicts"])["verdicts"][0].update(state="done")):
        bad = deepcopy(doc)
        change(bad)
        with pytest.raises(Blocked):
            registry_public.validate(bad)
    lost = deepcopy(doc)
    lost["routes"] = [r for r in lost["routes"] if r["id"] != leaf]
    with pytest.raises(Blocked, match="消失或被改写"):
        registry_public.advance(doc, dict(lost, at=doc["at"]+1))


def test_history_questions_join_the_seeded_routes_once(lab):
    doc = registry_public.current(ROOT, dict(research=history()))
    home = next(r for r in doc["routes"] if r["questions"])
    assert home["title"] == "微调学习率与冻结" and home["origin"] == "history" and home["parent"] == "R-0001"
    # 改归之后，同步不会再搬回去。
    lab.deliver("70")
    pages = len(register.sync(lab.root, ROOT, now=NOW)["book"].rows)
    book = register.sync(lab.root, ROOT, now=NOW)["book"]
    assert len(book.rows) == pages and len(book.records["route"]) == 4
    q = next(iter(book.records["question"]))
    old = book.route_of(q)
    new = next(k for k in book.records["route"] if k != old)
    register.assign(lab.root, question=q, route=new, reason="改归")
    assert register.sync(lab.root, ROOT, now=NOW)["book"].route_of(q) == new


def test_published_document_without_routes_is_still_accepted():
    """主机更新之前，线上仍是没有路线的旧文档。发布不能因此中断。"""
    new = registry_public.current(ROOT, dict(research=history()))
    old = {k: v for k, v in new.items() if k not in ("routes", "flying")}
    assert registry_public.validate(old) is old
    assert registry_public.current(ROOT, dict(research=history(), registry=dict(old, source="workspace")))["source"] == "workspace"
    assert "routes" in registry_public.advance(old, dict(new, source="workspace", at=new["at"]+1))


def test_batches_in_flight_name_their_question(lab):
    study = lab.deliver("70")
    q, d = plan(lab, study)
    for n, key in (("71", digest(study)), ("72", "b"*64)):
        save(lab.archive/n/"research-accepted.json", dict(study=key, source="a"*64))
    result = register.sync(lab.root, ROOT, now=NOW)
    rows = {r["batch"]: r for r in result["flying"]}
    assert set(rows) == {71, 72} and len(rows) == result["waiting"]
    assert (rows[71]["question"], rows[71]["design"], rows[71]["dataset"]) == (q, d, study["data"]["dataset"])
    assert rows[72]["question"] is None and rows[72]["change"] is None
    doc = registry_public.project(result["book"], at=AT, source="workspace", waiting=2, problems=[], flying=result["flying"])
    assert doc["flying"] == result["flying"]


def test_a_new_design_says_which_step_it_came_from(lab, capsys):
    """立项时写明从哪一步来。复验沿用原来的来历，不重复写。"""
    study = read(ROOT/"tests/fixtures/next/duration.json")
    after = deepcopy(study)
    after["recipe"]["finetune"]["epochs"] += 1
    q = register.question(lab.root, **ASK)
    with pytest.raises(Blocked, match="须写明从哪一步来"):
        register.design(lab.root, question=q, study=study)
    first = register.design(lab.root, question=q, study=study, reason="第一次试", title="短微调")
    again = deepcopy(study)
    again["seeds"] = [x+100 for x in study["seeds"]]
    with pytest.raises(Blocked, match="这次是复验"):
        register.design(lab.root, question=q, study=again, after=first, reason="换种子")
    replica = register.design(lab.root, question=q, study=again)
    with pytest.raises(Blocked, match="没有登记的D编号"):
        register.design(lab.root, question=q, study=after, after="D-0099", reason="接着试")
    save(lab.root/"after.json", after)
    second = (register.main([str(lab.root), "design", "--question", q, "--study", str(lab.root/"after.json"), "--after", first,
                             "--why", "微调太短，多练一轮"]), json.loads(capsys.readouterr().out)["id"])[1]
    book = registry.load(register.folder(lab.root))
    known = {digest(s): s for s in (study, again, after)}
    top, leaf = register.lineage(book, known)
    assert (top["designs"], top["after"], top["title"], top["source"]) == ([first, replica], None, "短微调", "registered")
    assert (leaf["after"], leaf["reason"], leaf["author"]) == (first, "微调太短，多练一轮", "agent")
    assert "finetune.epochs" in {c["factor"] for c in leaf["changes"]}
    # 旧流程登记的设计没有来历：列入待处理，也不能开票据。
    bare = registry.append(register.folder(lab.root), "design", dict(book.records["design"][second], study="1"*64, recipe="2"*64))
    assert dict(question=q, kind="no_step", items=[bare]) in register.pending(registry.load(register.folder(lab.root)), NOW)
    with pytest.raises(Blocked, match="还没写从哪一步来"):
        register.ticket(lab.root, design=bare)
    register.step(lab.root, design=bare, after=second, reason="补写来历")
    assert register.ticket(lab.root, design=bare)["design"] == bare
    register.step(lab.root, design=bare, after=None, reason="其实是新起点")
    assert registry.load(register.folder(lab.root)).step_of(bare) == "P-0004"
    for kw, why in ((dict(design=first, after=second), "更早登记"), (dict(design=replica, after=first), "复验")):
        with pytest.raises(Blocked, match=why):
            register.step(lab.root, reason="倒着走", **kw)
    with pytest.raises(Blocked, match="不能为空"):
        register.step(lab.root, design=bare, after=None, reason="看 /data/x")
