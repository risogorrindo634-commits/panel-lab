"""04 §4。模拟没有任何对话历史的新会话，只凭工作区路径接续研究。回传一律是合成件。"""
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from rsi import cycle, experience, handoff, inquiry, research, schema, strategies, workspace
from rsi.schema import digest, read, save
from tools import env_policy, research_agent
from test_research_agent import ROOT, packet
from test_research_learning import current, observed
from test_research_protocol import STUDY
from test_research_replication import observation
from test_research_revision import refresh

DURATION = read(ROOT/"tests"/"fixtures"/"next"/"duration.json")


@pytest.fixture
def lab(tmp_path, monkeypatch):
    """测试机没有独立站点账号，只模拟服务投递目录的只读身份检查。"""
    monkeypatch.setattr(handoff, "_immutable", lambda path: None)
    root, archive = tmp_path/"research", tmp_path/"archive"
    archive.mkdir()
    workspace.configure(root, archive=archive)

    def session(code=ROOT):
        return workspace.brief(root, code)

    def follow(brief, *extra):
        """照抄简报给出的命令执行，新会话不补任何记忆路径。"""
        args = [*brief["command"][3:], *map(str, extra)]
        monkeypatch.setattr(sys, "argv", ["research_agent", *args])
        research_agent.main()
        return read(Path(args[args.index("--out")+1])/"handoff.json")

    def record(stage, **options):
        options.setdefault("intent", "验证长视野目标是否带来下游收益")
        options.setdefault("next_action", "核实执行端状态")
        return workspace.checkpoint(root, options.pop("code", ROOT), stage=stage, **options)

    return type("Lab", (), dict(root=root, archive=archive, session=staticmethod(session),
                                follow=staticmethod(follow), record=staticmethod(record)))


def negative(row):
    value = .5 if row["arm"].startswith("candidate") else .6
    row.update(val_auc=value, val_ap=value)


def opening(lab):
    """登记首题、运行首轮、投递负结果并分析，得到一个尚未提交的诊断候选。"""
    study = research.register(DURATION, DURATION["variants"], cards=2)
    lab.session()
    save(lab.root/"study.json", study, replace=True)
    lab.follow(lab.session())
    save(lab.archive/"1"/"round-1.json", observation(study, configure=negative, raw_event=True))
    return study, lab.follow(lab.session())


def site(tmp_path):
    """复制交付代码，用来模拟开发改动和代码树里的采纳，不碰本仓工作区。"""
    target = tmp_path/"site"
    target.mkdir(parents=True)
    for name in env_policy.ENTRY_MODULES:
        shutil.copy(ROOT/name, target/name)
    for name in env_policy.DELIVERED_DIRS:
        if name not in env_policy.READONLY_DIRS:
            shutil.copytree(ROOT/name, target/name, ignore=shutil.ignore_patterns("__pycache__"))
    for command in (["init", "-q"], ["add", "-A"],
                    ["-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-qm", "base"]):
        subprocess.run(["git", "-C", str(target), *command], check=True)
    return target


def test_first_session_needs_only_the_workspace(lab):
    brief = lab.session()
    # 仓库里已采纳的研究可能早已交给执行端，空记忆不能推断它没有提交。
    assert brief["state"] == "adopted" and brief["rounds"] == 0
    assert read(lab.root/"study.json") == read(ROOT/"recipes"/"next_transfer.json")["study"]
    assert "--archive" in brief["command"] and not brief["warnings"]
    assert lab.follow(brief)["status"] == "await_feedback"
    again = lab.session()
    assert again["rounds"] == 1 and "--study" not in again["command"] and "--archive" not in again["command"]


def test_generated_candidate_is_not_waiting_for_results(lab, tmp_path):
    _, first = opening(lab)
    assert first["status"] == "proposed"
    brief = lab.session()
    assert brief["state"] == "generated" and not brief["study"]["adopted"] and not brief["batches"]
    assert brief["study"]["sha256"] == first["recipient"]
    assert brief["study"]["proposed_from"] == first["parent"] != first["recipient"]
    # 重跑没有新证据时分析的仍是当前题目，提出同一候选，不把它写成等回传。
    repeat = lab.follow(lab.session())
    assert repeat["status"] == "proposed" and repeat["recipient"] == first["recipient"]
    assert lab.session()["state"] == "generated"

    frozen = read(lab.root/"rounds"/"0002"/"next"/"next_transfer.json")
    # 写进当前冻结件或按研究摘要预装，都只说明进了代码树。
    names = ("next_transfer.json", research.recipe_name(frozen), research.recipe_name(frozen, distinct=True))
    for number, name in enumerate(names):
        code = site(tmp_path/str(number))
        save(code/"recipes"/name, frozen, replace=True)
        adopted = lab.session(code)
        assert adopted["state"] == "adopted" and "核实" in adopted["advice"]


def test_running_experiment_is_verified_not_resubmitted(lab):
    opening(lab)
    batch = lab.archive/"2"
    batch.mkdir()
    # 没有交接记录时，未结批次归属不明，不能断言候选没提交。
    assert lab.session()["state"] == "unknown"
    lab.record("submitted", batch=batch)
    brief = lab.session()
    assert brief["state"] == "submitted" and "不得重复提交" in brief["advice"]
    assert brief["checkpoint"]["batch"] == str(batch) and brief["checkpoint"]["intent"]
    assert [r["state"] for r in brief["batches"]] == ["unsettled"]
    # 另一项研究的回传到了，不改变本题在途的判断，但要提醒先读入。
    save(lab.archive/"3"/"round-1.json", observation(research.register(DURATION, DURATION["variants"], cards=4),
                                                      raw_event=True))
    brief = lab.session()
    assert brief["state"] == "submitted" and any("尚未分析" in w for w in brief["warnings"])
    save(batch/("closing-"+"0"*64+".json"), dict(closed=True))
    assert lab.session()["state"] == "failed"


def test_service_receipts_show_running_and_stopped_batches(lab):
    opening(lab)
    candidate = lab.session()["study"]["sha256"]
    batch = lab.archive/"2"
    save(batch/"research-accepted.json", dict(study=candidate))
    # 站点服务已签收，没有交接记录也算在途。
    brief = lab.session()
    assert brief["state"] == "submitted" and [r["state"] for r in brief["batches"]] == ["accepted"]
    save(batch/"research-stopped.json", dict(reason="合成中止"))
    assert lab.session()["state"] == "failed" and not lab.session()["in_flight"]
    # 修正后重新采纳，旧批的中止不再盖住新一次的状态。
    lab.record("adopted")
    assert lab.session()["state"] == "generated"


def test_stop_after_adoption_is_not_masked(lab, tmp_path):
    opening(lab)
    candidate = lab.session()["study"]["sha256"]
    # 采纳后提交，会话中断，没来得及记 submitted。服务签收后又中止。
    lab.record("adopted")
    batch = lab.archive/"2"
    save(batch/"research-accepted.json", dict(study=candidate))
    save(batch/"research-stopped.json", dict(reason="合成中止"))
    assert lab.session()["state"] == "failed"
    # 回传读不到时写下的采纳，分不清与中止的先后，只能提示核实。
    lab.archive.rename(tmp_path/"away")
    lab.record("adopted")
    (tmp_path/"away").rename(lab.archive)
    assert lab.session()["state"] == "unknown"
    lab.record("developing")
    assert lab.session()["state"] == "unknown"


def test_station_order_is_not_overridden_by_a_returned_file(lab):
    opening(lab)
    study = read(lab.root/"rounds"/"0002"/"next"/"study.json")
    batch = lab.archive/"2"
    save(batch/"research-accepted.json", dict(study=digest(study)))
    save(batch/"round-1.json", observation(study, raw_event=True))
    # 站点批次有回传而没清账时仍未结清。
    brief = lab.session()
    row, = [r for r in brief["batches"] if r["path"] == str(batch)]
    assert brief["state"] == "completed" and row["await_closing"]
    assert any("清账" in w for w in brief["warnings"])
    # 中止件优先于回传件，与站点账本的次序一致。
    save(batch/"research-stopped.json", dict(reason="合成中止"))
    brief = lab.session()
    row, = [r for r in brief["batches"] if r["path"] == str(batch)]
    assert brief["state"] == "failed" and row["state"] == "stopped" and row["returned"]
    assert any("中止" in w for w in brief["warnings"]) and not brief["defects"]
    # 照简报给出的命令继续，中止回执不进入决策；同目录下其他批次照常计票。
    handed = lab.follow(brief)
    first = read(lab.root/"rounds"/"0001"/"context.json"), read(lab.archive/"1"/"round-1.json")
    assert row["evidence"] not in [*handed["used"], handed["evidence"]]
    assert handed["used"] == [experience.analyze(first[1])["evidence"]]
    assert lab.session()["state"] != "completed"


def test_stop_after_analysis_withdraws_the_candidate(lab, tmp_path):
    study, first = opening(lab)
    case = read(lab.root/"rounds"/"0002"/"context.json")["journal"]["cases"][0]
    issue = dict(case=case["key"], evidence=first["evidence"], action="defer", previous=None,
                 explanation="合成处置：暂缓")
    save(tmp_path/"journal.json", dict(events=[issue]))
    lab.follow(lab.session(), "--journal", tmp_path/"journal.json")
    # 已经分析过、也有处置记录的批次后来被中止。处置链仍可回放，依据它的候选撤下。
    save(lab.archive/"1"/"research-stopped.json", dict(reason="合成中止"))
    brief = lab.session()
    assert brief["state"] == "basis_defective" and brief["study"]["sha256"] != digest(study)
    handed = lab.follow(brief)
    assert handed["status"] == "basis_defective" and handed["recipient"] is None and not handed["used"]
    assert lab.session()["study"]["sha256"] == digest(study)
    halted, = read(Path(brief["command"][brief["command"].index("--out")+1])/"context.json")["transfer_hints"]
    assert halted["reason"] == "halted" and not halted["voting"] and not halted["retain"]


def test_review_citing_a_halted_receipt_does_not_count():
    original = research.register(STUDY)
    first = observation(original)
    second = observation(research.register(dict(original, seeds=[29])))
    case = inquiry.agenda([first])[0]
    retest = dict(case=case["key"], previous=None, action="retest", evidence=first["evidence"], explanation="复验")
    review = dict(retest, previous=digest(retest), action="reviewed", evidence=second["evidence"])

    def state():
        log = inquiry.journal(inquiry.agenda([first, second]), [retest, review])
        return next(c for c in log["cases"] if c["key"] == case["key"])["state"], log["excluded"]

    assert state() == ("reviewed", [])
    second["halted"] = True
    assert state() == ("retest", [second["evidence"]])


def test_halted_copy_does_not_stand_in_for_the_retest():
    first = observed(current(), True)
    case = inquiry.agenda([first])[0]
    event = dict(case=case["key"], previous=None, action="retest", evidence=case["evidence"], explanation="复核")
    log = inquiry.journal(inquiry.agenda([first]), [event])
    again = observed(strategies.replicate(ROOT, first, [first], log["cases"])["proposal"], True)
    again["halted"] = True
    log = inquiry.journal(inquiry.agenda([first, again]), [event])
    assert strategies.replicate(ROOT, first, [first, again], log["cases"])


def test_station_closing_without_return_fails_closed(lab):
    opening(lab)
    batch = lab.archive/"2"
    save(batch/"research-accepted.json", dict(study=lab.session()["study"]["sha256"]))
    save(batch/("closing-"+"0"*64+".json"), dict(closed=True))
    brief = lab.session()
    assert brief["state"] == "evidence_unverifiable" and "command" not in brief


@pytest.mark.parametrize("fault", ["missing", "writable", "projection"])
def test_first_configured_archive_is_verified(lab, monkeypatch, fault):
    # 记忆里还没有任何归档，工作区登记的根目录也须先经恢复流程核验。
    if fault == "missing":
        lab.archive.rmdir()
    elif fault == "writable":
        monkeypatch.undo()
    else:
        save(lab.archive/"1"/"feedback.json", {})
    brief = workspace.brief(lab.root, ROOT)
    assert brief["state"] == "evidence_unverifiable" and "command" not in brief


def test_new_proposal_does_not_hide_a_submitted_study(lab):
    opening(lab)
    other = "f"*64
    lab.record("submitted", study=other, batch=lab.archive/"9")
    brief = lab.session()
    assert brief["state"] == "generated" and brief["in_flight"] == [dict(study_sha256=other,
                                                                        batch=str(lab.archive/"9"))]
    assert any("in_flight" in w for w in brief["warnings"])
    lab.record("failed", study=other, batch=lab.archive/"9")
    assert not lab.session()["in_flight"]


def test_finished_experiment_is_analyzed_once(lab):
    opening(lab)
    candidate = lab.session()
    study = read(lab.root/"rounds"/"0002"/"next"/"study.json")
    lab.record("submitted", batch=lab.archive/"2")
    save(lab.archive/"2"/"round-1.json", observation(study, raw_event=True))
    brief = lab.session()
    assert candidate["state"] == "generated" and brief["state"] == "completed"
    assert [r["state"] for r in brief["batches"]] == ["completed"]
    result = lab.follow(brief)
    assert result["parent"] == digest(study) and result["evidence"]
    after = lab.session()
    assert after["state"] != "completed" and not after["batches"] and after["rounds"] == 3


def test_defective_evidence_withdraws_the_candidate(lab, tmp_path):
    study, first = opening(lab)
    context = read(lab.root/"rounds"/"0002"/"context.json")
    case = context["journal"]["cases"][0]
    issue = dict(case=case["key"], evidence=first["evidence"], action="defect", previous=None,
                 explanation="合成缺陷：留出人群混入训练")
    save(tmp_path/"journal.json", dict(events=[issue]))
    result = lab.follow(lab.session(), "--journal", tmp_path/"journal.json")
    # 当前题目的回执失效，依据它提出的候选撤下，回到原题复验。
    assert result["status"] == "basis_defective" and result["parent"] == digest(study)
    assert result["recipient"] is None
    brief = lab.session()
    assert brief["state"] == "basis_defective" and brief["defects"] == [first["evidence"]]
    assert brief["study"]["sha256"] == digest(study) and "--reference" not in brief["command"]
    assert lab.follow(brief)["status"] == "basis_defective"


def test_exhausted_space_then_unfinished_development(lab, tmp_path, monkeypatch):
    # 从首轮起关闭自动扩展，确保上一题没有提前引入新机制。保留原登记的 7 轮对照。
    monkeypatch.setattr(research_agent.inquiry, "extend", lambda code, doc, *args, **kwargs: doc)
    opening(lab)
    second = read(lab.root/"rounds"/"0002"/"next"/"study.json")
    save(lab.archive/"2"/"round-1.json", observation(second, configure=negative, raw_event=True))
    assert lab.follow(lab.session())["status"] == "proposed"
    third = read(lab.root/"rounds"/"0003"/"next"/"study.json")
    assert third["factor"] == "pretrain.epochs" and third["recipe"]["pretrain"]["epochs"] == 7
    save(lab.archive/"3"/"round-1.json", observation(third, configure=negative, raw_event=True))
    assert lab.follow(lab.session())["status"] == "needs_hypothesis"
    brief = lab.session()
    assert brief["state"] == "needs_hypothesis" and "新假设" in brief["advice"]

    code = site(tmp_path)
    with (code/"model"/"catalog.py").open("a") as stream:
        stream.write("\n# 开发中的新时序组件\n")
    lab.record("developing", code=code, intent="实现按周期间隔衰减的注意力偏置",
               next_action="补反例测试后重新登记 L2 研究")
    resumed = lab.session(code)
    assert resumed["state"] == "developing"
    assert resumed["checkpoint"]["next_action"] == "补反例测试后重新登记 L2 研究"
    assert resumed["code"]["uncommitted"] == [" M model/catalog.py"]
    assert resumed["code"]["changed_since_last_round"] and resumed["warnings"]


def two_inputs(lab):
    """同一研究在两组输入版本上各有一份回执。"""
    study = research.register(DURATION, DURATION["variants"], cards=2)
    lab.session()
    save(lab.root/"study.json", study, replace=True)
    evidence = []
    for n, inputs in enumerate(("1"*64, "2"*64)):
        event = observation(study, configure=negative, raw_event=True)
        event["packet"]["provenance"]["inputs"] = event["summary"]["proposal"]["goal"]["inputs_sha256"] = inputs
        evidence.append(refresh(event)["evidence"])
        save(lab.archive/str(n)/"round-1.json", event)
    # 两组输入版本并存而未指定对照时，实验并不是还没回来。
    assert lab.follow(lab.session())["status"] == "receipt_not_comparable"
    return study, evidence


def test_remembered_reference_is_rechecked(lab):
    study, evidence = two_inputs(lab)
    stuck = lab.session()
    assert stuck["state"] == "not_comparable" and "--reference" not in stuck["command"]
    assert any("指定 --reference" in n for n in stuck["command_notes"])
    lab.record("analyzing", arguments=["--reference", evidence[0]])
    # 之后记一页不带参数的进度，不丢掉已作的选择。
    lab.record("developing")
    brief = lab.session()
    assert brief["command"][brief["command"].index("--reference")+1] == evidence[0]
    assert lab.follow(brief)["used"] == [evidence[0]]
    # 之后的会话换了候选题目，对照从计票记录继承，不依赖交接日志。
    inherited = lab.session()["command"]
    assert inherited[inherited.index("--reference")+1] == evidence[0]


@pytest.mark.parametrize("arguments", [
    ["--reference="+"0"*64],
    ["--reference", "1"*64, "--reference="+"0"*64],
])
def test_equals_form_is_rechecked_too(lab, arguments):
    two_inputs(lab)
    lab.record("analyzing", arguments=arguments)
    brief = lab.session()
    assert not any("0"*64 in part or "1"*64 in part for part in brief["command"])
    assert any("指定 --reference" in n for n in brief["command_notes"])


def test_resubmission_is_not_hidden_by_an_old_receipt(lab):
    two_inputs(lab)
    assert lab.session()["state"] == "not_comparable"
    batch = lab.archive/"9"
    lab.record("submitted", batch=batch)
    brief = lab.session()
    assert brief["state"] == "submitted" and [b["batch"] for b in brief["in_flight"]] == [str(batch)]
    # 之后的采纳记录盖不住还没结束的批次。
    lab.record("adopted")
    assert lab.session()["state"] == "submitted"
    lab.record("failed")
    brief = lab.session()
    assert brief["state"] == "not_comparable" and not brief["in_flight"]
    # 查明失败后接着开发，状态不再停在旧结论上。
    lab.record("developing")
    assert lab.session()["state"] == "developing"


def test_stale_draft_is_reported(lab):
    lab.session()
    save(lab.root/"study.json", dict(read(lab.root/"study.json"), seeds=[99]), replace=True)
    brief = lab.session()
    assert "--study" in brief["command"] and any("study.json" in w for w in brief["warnings"])
    assert read(lab.root/"study.json")["seeds"] == [99]


@pytest.mark.parametrize("change, match", [
    (dict(stage="completed"), "独立回传件"),
    (dict(intent=" "), "研究意图"),
    (dict(arguments=["--out", "x"]), "研究参数"),
    (dict(arguments=["--arch=x"]), "研究参数"),
    (dict(arguments=["local"]), "研究参数"),
    (dict(stage="submitted"), "--batch"),
])
def test_progress_cannot_claim_results_or_redirect_output(lab, change, match):
    options = dict(stage="analyzing", intent="意图", next_action="下一步")
    with pytest.raises(schema.Blocked, match=match):
        workspace.checkpoint(lab.root, ROOT, **dict(options, **change))
    assert not workspace.progress(lab.root)


def test_damaged_records_and_unverified_delivery_fail_closed(lab, tmp_path, monkeypatch):
    lab.record("developing")
    lab.record("analyzing")
    page = lab.root/"progress"/"00000001.json"
    entry = read(page)
    entry["body"]["intent"] = "改写"
    save(page, entry, replace=True)
    with pytest.raises(schema.Blocked, match="缺页"):
        lab.session()
    shutil.rmtree(lab.root/"progress")

    save(lab.archive/"1"/"round-1.json", packet(STUDY))
    monkeypatch.undo()
    brief = workspace.brief(lab.root, ROOT)
    # 投递目录不满足只读身份要求时不猜状态，也不给研究命令。
    assert brief["state"] == "evidence_unverifiable" and "command" not in brief


def test_workspace_cannot_be_silently_repointed(lab, tmp_path):
    other = tmp_path/"other"
    other.mkdir()
    with pytest.raises(schema.Blocked, match="其他记忆"):
        workspace.configure(lab.root, archive=other)
    inside = tmp_path/"fresh"
    (inside/"inbox").mkdir(parents=True)
    with pytest.raises(schema.Blocked):
        workspace.configure(inside, archive=inside/"inbox")


def test_command_line_records_and_recovers(tmp_path):
    """照 AGENTS.md 的写法走一遍真实命令行，不替换任何函数。"""
    root = tmp_path/"research"

    def run(*args):
        return subprocess.run([sys.executable, "-B", "-m", "rsi.workspace", str(root), *args],
                              cwd=ROOT, capture_output=True, text=True, timeout=120)

    first = run("--stage", "developing", "--intent", "改时间编码", "--next", "补反例测试",
                "--keep=--strategy", "--keep=local")
    assert first.returncode == 0, first.stderr
    later = run()
    brief = schema.decode(later.stdout.encode())
    assert brief["checkpoint"]["next_action"] == "补反例测试" and brief["state"] == "developing"
    assert brief["command"][-2:] == ["--strategy", "local"]
    assert run("--intent", "漏了阶段").returncode != 0
    assert run("--stage", "completed", "--intent", "a", "--next", "b").returncode != 0
    assert len(workspace.progress(root)) == 1


def test_brief_keeps_execution_closed(lab):
    brief = lab.session()
    assert brief["execution_authorized"] is False
    assert not (lab.root/"memory").exists() and not cycle.restore(lab.root/"memory", None, [], None)[0]["receipts"]


def test_receipt_index_is_not_a_decision(lab):
    """三份回传同时到达，只有逐题引用的证据能离开待办。"""
    for n,doc in enumerate((read(ROOT/"recipes/next_transfer.json")["study"],read(ROOT/"recipes/transfer/next/tokenizer/research_next_tokenizer_lr3e-4.json")["study"],
                            read(ROOT/"recipes/transfer/next/objective/research_next_objective_lr3e-4.json")["study"])):
        event = observation(doc,raw_event=True)
        if n != 1:
            event["packet"]["provenance"]["source"]="b"*64
            refresh(event)
        save(lab.archive/str(n)/"round-1.json",event)
    assert lab.follow(lab.session())["status"]=="receipt_not_comparable"
    brief = lab.session()
    assert len(brief["pending_review"]) == len(brief["batches"]) == 3
    item, = [r for r in brief["pending_review"] if "command" in r]
    assert lab.follow(item)["evidence"] == item["evidence"]
    pending = lab.session()["pending_review"]
    assert len(pending)==2 and all(not r["same_version"] for r in pending)


def test_indexed_old_offer_is_not_analyzed(lab):
    """同一简报中的父题处置不能充当异版候选的分析结论。"""
    def fill(row):
        value = {"candidate":.75,"ablation":.65,"random":.62,"untrained":.59}[row["arm"].split("-")[0]]
        row.update(val_auc=value,val_ap=value)
    # 04 §4：只回放生成该分词器提案的学习率父题，避免新首发配方引入其他变体。
    parent = read(ROOT/"recipes/transfer/next/finetune/research_next_finetune_lr3e-4_6837d195c7.json")["study"]
    lab.session()
    save(lab.root/"study.json", parent, replace=True)
    save(lab.archive/"one"/"round-1.json",observation(parent,configure=fill,raw_event=True))
    other = read(ROOT/"recipes/transfer/next/tokenizer/research_next_tokenizer_lr3e-4.json")["study"]
    # 同一候选的异版回传须与当前提议种子相同，避免同时改变研究身份。
    other = research.register(dict(other, seeds=parent["seeds"]), other["variants"])
    event = observation(other,configure=fill,raw_event=True)
    event["packet"]["provenance"]["source"] = "b"*64
    refresh(event)
    save(lab.archive/"two"/"round-1.json",event)
    hand = lab.follow(lab.session())
    brief = lab.session()
    assert hand["recipient"] == brief["study"]["sha256"] == digest(other)
    assert brief["pending_review"][0]["study"] == digest(other)
    assert brief["state"] == "not_comparable"


@pytest.fixture
def trunk(tmp_path):
    """带主干和待审分支的最小仓库。只供合入判断，不参与研究编译。"""
    code = tmp_path/"trunk"
    code.mkdir()

    def git(*args):
        return subprocess.run(["git", "-C", str(code), "-c", "user.name=t", "-c", "user.email=t@t", *args],
                              check=True, capture_output=True, text=True).stdout.strip()
    git("init", "-q", "-b", "main")
    git("commit", "-q", "--allow-empty", "-m", "起点")
    git("checkout", "-q", "-b", "feature")
    git("commit", "-q", "--allow-empty", "-m", "待审能力 (#7)")
    return code, git


@pytest.mark.parametrize("how", ["merge", "squash"])
def test_blocked_pull_only_holds_its_own_study(trunk, how):
    code, git = trunk
    mark = dict(stage="blocked", pull=7, study_sha256="a"*64, intent="待审", next_action="恢复复验",
                branch="feature", commit=git("rev-parse", "feature"), protected="25")
    assert [b["resumable"] for b in workspace.blocked([mark], code)] == [False]
    git("checkout", "-q", "main")
    # 提到编号、编号前缀相同或仅关闭 PR，都不是合入。
    git("commit", "-q", "--allow-empty", "-m", "说明 #7 的背景")
    git("commit", "-q", "--allow-empty", "-m", "其他 (#77)")
    assert not workspace.merged(code, 7, mark["commit"])
    if how == "merge":
        git("merge", "-q", "--no-ff", "feature", "-m", "合入待审能力")
    else:
        git("commit", "-q", "--allow-empty", "-m", "待审能力 (#7)")
    assert workspace.blocked([mark], code)[0]["resumable"]
    done = dict(mark, stage="submitted", batch="x")
    assert workspace.blocked([mark, dict(mark, stage="analyzing")], code)
    assert workspace.blocked([mark, dict(done, study_sha256="b"*64)], code)
    assert not workspace.blocked([mark, done], code)


def test_blocked_study_resumes_without_losing_context(lab, monkeypatch):
    """待审 PR 不清除研究上下文，不能抢跑依赖它的实验，合入后自动提示恢复。"""
    study, hand = opening(lab)
    waiting = lab.session()["study"]["sha256"]
    state = dict(done=False)
    monkeypatch.setattr(workspace, "merged", lambda code, pull, head: state["done"])
    lab.record("blocked", pull=272, study=waiting, intent="并行树能力待审", next_action="合入后重编译并提交")
    brief = lab.session()
    assert brief["state"] == "blocked" and brief["blocked"][0]["pull"] == 272
    assert "其他" in brief["advice"] and any("不影响其他方向" in w for w in brief["warnings"])
    with pytest.raises(schema.Blocked, match="尚未合入"):
        lab.record("submitted", study=waiting, batch=lab.archive/"2")
    # 另一项研究照常登记和提交。
    lab.record("submitted", study="b"*64, batch=lab.archive/"3")
    lab.record("analyzing", study=waiting)
    assert lab.session()["state"] == "blocked"
    state["done"] = True
    brief = lab.session()
    assert brief["state"] == "resumable" and any("合入后重编译并提交" in w for w in brief["warnings"])
    assert not brief["execution_authorized"]
    lab.record("submitted", study=waiting, batch=lab.archive/"2")
    brief = lab.session()
    assert brief["blocked"] == [] and brief["state"] == "submitted"


@pytest.mark.parametrize("options", [dict(stage="blocked"), dict(stage="blocked", pull=0),
                                     dict(stage="blocked", pull=True), dict(stage="analyzing", pull=3)])
def test_blocked_record_names_one_pull(lab, options):
    opening(lab)
    with pytest.raises(schema.Blocked, match="PR 编号"):
        lab.record(**options)


def _held(rows):
    return {(b["pull"], b["study_sha256"][0]): (b["merged"], b["resumable"]) for b in rows}


def test_blocked_records_are_kept_per_pull_and_study(monkeypatch, tmp_path):
    """00§5.2：同一 PR 挡住多题时各自保存。同一题依赖多个 PR 时全部合入才恢复。"""
    done = set()
    monkeypatch.setattr(workspace, "merged", lambda code, pull, head: pull in done)

    def mark(pull, study, stage="blocked"):
        return dict(stage=stage, pull=pull, study_sha256=study*64, intent=f"等 {pull}", next_action=f"恢复 {study}",
                    branch="x", commit="c", protected="25")

    # a、b 同等 PR 7，b 还等 PR 8，c 只等 PR 8。
    marks = [mark(7, "a"), mark(7, "b"), mark(8, "b"), mark(8, "c")]
    held = lambda *more: _held(workspace.blocked([*marks, *more], tmp_path))
    assert held() == {k: (False, False) for k in ((7, "a"), (7, "b"), (8, "b"), (8, "c"))}
    assert {b["then"] for b in workspace.blocked(marks, tmp_path)} == {"恢复 a", "恢复 b", "恢复 c"}
    # 同一题重复登记只更新自己，不多出一条。
    assert len(held(mark(7, "a"))) == 4
    done.add(7)
    assert held() == {(7, "a"): (True, True), (7, "b"): (True, False), (8, "b"): (False, False), (8, "c"): (False, False)}
    # 提交或放弃一题只了结该题，包括它的全部 PR，不动其他题。
    for stage in ("submitted", "abandoned"):
        assert set(held(mark(None, "a", stage))) == {(7, "b"), (8, "b"), (8, "c")}
        assert set(held(mark(None, "b", stage))) == {(7, "a"), (8, "c")}
    assert set(held(mark(None, "a", "abandoned"), mark(7, "a"))) == {(7, "a"), (7, "b"), (8, "b"), (8, "c")}
    done.add(8)
    assert all(v == (True, True) for v in held().values()) and len(held()) == 4


def test_studies_sharing_a_pull_resume_together(lab, monkeypatch):
    """走真实记录与简报：后登记的题不覆盖前一题，合入后两题都提示恢复，缺一个 PR 仍不得提交。"""
    opening(lab)
    first, second, done = lab.session()["study"]["sha256"], "b"*64, set()
    monkeypatch.setattr(workspace, "merged", lambda code, pull, head: pull in done)
    for pull, study in ((272, first), (272, second), (280, first)):
        lab.record("blocked", pull=pull, study=study)
    assert lab.session()["state"] == "blocked"
    done.add(272)
    brief = lab.session()
    assert brief["state"] == "blocked"                          # 本题还差 PR 280
    assert _held(brief["blocked"]) == {(272, first[0]): (True, False), (272, "b"): (True, True), (280, first[0]): (False, False)}
    assert any("可恢复研究 "+second[:12] in w for w in brief["warnings"])
    assert not any("可恢复研究 "+first[:12] in w for w in brief["warnings"])
    with pytest.raises(schema.Blocked, match=r"PR \[280\] 尚未合入"):
        lab.record("submitted", study=first, batch=lab.archive/"2")
    lab.record("submitted", study=second, batch=lab.archive/"3")
    assert set(_held(lab.session()["blocked"])) == {(272, first[0]), (280, first[0])}
    done.add(280)
    brief = lab.session()
    assert brief["state"] == "resumable" and sum("可恢复研究 "+first[:12] in w for w in brief["warnings"]) == 2
