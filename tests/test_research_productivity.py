"""W2：研究产出与记忆有效性度量（04 §4、03 §4.2）。

六个数只报告、不决策，所以这里最重要的两组反例是：度量不得流进判定或派发（扫描），
以及失败和在途不得被剔除来抬高产出率。
"""
import ast
from copy import deepcopy
import json
import math

import pytest

from rsi import experience, handoff, policy, productivity, research, schema
from rsi.dag_ledger import plan_hash, read_rows
from tools import research_productivity as tool
from test_m9_ledger import JOBS, _green, _journal
from test_power import _inbox, delivered
from test_research_protocol import ROOT, STUDY
from test_research_replication import observation

RECIPE = {"trial": "same", "lr": 0.001}


# —— 账本：一张卡、一次结算 ——

def _card(journal, name, *, recipe=None, parents=(), views=("v1",), tag=None):
    """按 rsi/plan.prepare 的形状冻结一张卡。fingerprint 另给，用来模拟换了代码版本重跑。"""
    question = {"question_id": "Q" + name, "judge_anchors": ["synth/A01", "synth/A02"]}
    data = {"card_id": name, "lineage_id": "synth", "question_id": question["question_id"],
            "question": question, "question_sha256": schema.digest(question),
            "card_sha256": schema.digest(name), "parents": list(parents),
            "train": [{"hash": v} for v in views], "evaluation": [],
            "recipe_sha256": schema.digest(recipe or RECIPE), "control_sha256": schema.digest({}),
            "fingerprint": schema.digest(["fingerprint", tag or name]),
            "manifest": {"seeds": policy.SEEDS, "candidate": recipe or RECIPE, "reference": {},
                         "policy_sha256": schema.digest(journal.policy)}}
    data["plan_sha256"] = plan_hash(data)
    return journal.freeze(data)


def _charge(journal, frozen, trial, *, cost, failed=False):
    """按 rsi/runner.py 的形状结算一条试验：训练一期，两个锚点各一期推理。"""
    card = frozen["card_id"]
    identity = {k: trial[k] for k in ("trial_id", "seed", "arm")} | dict(card_id=card)
    journal.log("started", **identity, slot=0)
    run = "run-" + trial["trial_id"]
    anchors = frozen["question"]["judge_anchors"]
    stages = ["train"] if failed else ["train", *anchors]
    charges = [dict(stage=stage, run_id=run if index == 0 else f"{run}-{index}",
                    card_hours=round(cost / len(stages), 9), record_sha256=schema.digest([run, index]),
                    exit_code=2 if failed else 0)
               for index, stage in enumerate(stages)]
    extra = {} if failed else dict(
        predictions={anchor.split("/")[1]: dict(run_id=item["run_id"], record_sha256=item["record_sha256"])
                     for anchor, item in zip(anchors, charges[1:], strict=True)})
    journal.log("settled", **identity, code="OOM" if failed else "DONE", launched=True, run_id=run,
                uncertain=False, charges=charges, access_sha256=charges[0]["record_sha256"],
                card_hours=round(math.fsum(c["card_hours"] for c in charges), 9), **extra)


def _finish(journal, frozen, *, cost=0.1, failed=()):
    """结算全部试验并登记回执。失败的试验照样占卡时（AGENTS.md 第七节：失败也计数）。"""
    for index, trial in enumerate(journal.reserve(frozen, JOBS)["trials"]):
        _charge(journal, frozen, trial, cost=cost, failed=index in failed)
    if not failed:
        for panel in frozen["question"]["judge_anchors"]:
            data = {"card_id": frozen["card_id"], "question_sha256": frozen["question_sha256"], "panel": panel}
            journal.log("query", **data)
            journal.log("comparison", **data)
    journal.log("receipt", card_id=frozen["card_id"], run_id=frozen["run_id"],
                code="OOM" if failed else "DONE")


def ledger(tmp_path, *, cost=0.1, parents=(), failed=(), cards=2, settle_second=True):
    """两张配置完全相同的卡。第二张的 parents 可以换，用来分开「重复」和「换了上游」。"""
    journal = _journal(tmp_path.resolve(), npu=True, hours=4, trials=12)
    _green(journal)
    _finish(journal, _card(journal, "C0"), cost=cost, failed=failed)
    if cards > 1:
        second = _card(journal, "C1", parents=parents, tag="C1")
        if settle_second:
            _finish(journal, second, cost=cost)
        else:
            journal.reserve(second, JOBS)
    return read_rows(tmp_path.resolve() / "records")


# —— 回传：方向逐种子一致，可判定 ——

def batch(study=None):
    event = observation(research.register(deepcopy(study or STUDY)), raw_event=True)
    return productivity.observed(event, experience.analyze(event))


def case(key, source, left, right, *, auc="+++", ap="+++"):
    """按公开索引（tools/research_memory.checked_cases）的形状造一条已核验轮次。"""
    configs = {"a": source["configs"][left], "b": source["configs"][right]}
    return dict(key=key, number=1, study="0" * 64, evidence="1" * 64, mechanisms=["pwm_window"],
                action="continue", outcome="support",
                design=dict(primary=configs["a"], mechanisms=["pwm_window"], controls=[configs["b"]],
                            components=[], configs=configs),
                pairs=[dict(a="a", b="b", auc=auc, ap=ap, test=True)])


def registration(source, *, key="y1", use=None):
    return dict(key=key, proposal=source["proposal"], use=use)


def brief(key, *, primary, mechanisms, hits):
    return dict(key=key, design=dict(primary=primary, mechanisms=mechanisms),
                reminders=[dict(key=name, design=dict(primary=p, mechanisms=m)) for name, p, m in hits])


# 跨会话接续记录目前没有生产者（见 rsi/productivity.py 模块说明）。这里只用来固定口径：
# 将来真有接续结果时，失败那次也必须留在分母里。
RESTARTS = [dict(schema="research-restart-v1", status="ready", sequence=2, head="a" * 64, problem=None),
            dict(schema="research-restart-v1", status="blocked", sequence=None, head=None, problem="缺页"),
            dict(schema="research-restart-v1", status="ready", sequence=3, head="b" * 64, problem=None)]


# —— 最重要的一条反例：这六个数不得流进判定或派发 ——

def _imports_productivity(source: str) -> bool:
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            # 相对导入在 rsi/ 里同样指向 rsi.productivity。
            module = ("rsi" + ("." + node.module if node.module else "")) if node.level else node.module or ""
            names = [module] + [f"{module}.{a.name}" for a in node.names]
        else:
            continue
        if any(n == "rsi.productivity" or n.startswith("rsi.productivity.") for n in names):
            return True
    return False


def test_metrics_never_reach_judgement_or_dispatch():
    """04 §4：产出率不能影响派发、判定或晋级，否则被度量的一方同时在出题和打分。"""
    files = [*sorted((ROOT / "evaluator").rglob("*.py")), ROOT / "rsi/decisions.py", ROOT / "rsi/levels.py",
             ROOT / "rsi/judge.py", ROOT / "rsi/plan.py", ROOT / "rsi/propose.py", ROOT / "rsi/dag_ledger.py"]
    assert len(files) > 6
    assert not [str(p) for p in files if _imports_productivity(p.read_text(encoding="utf-8"))]


@pytest.mark.parametrize("line", ["import rsi.productivity", "from rsi import productivity",
                                  "from rsi.productivity import report", "from . import productivity",
                                  "from .productivity import report"])
def test_scan_catches_an_inserted_import(line):
    source = (ROOT / "rsi/plan.py").read_text(encoding="utf-8")
    assert not _imports_productivity(source)
    assert _imports_productivity(source + "\n" + line + "\n")


# —— 验收 1：六个数都算得出，且与手工核对一致 ——

def test_six_numbers_are_hand_checkable(tmp_path):
    # 卡时取 0.15：12 次试验合计 1.8 卡时，与这一批回传自报的 1.8 卡时同范围，
    # 分子分母归属核得上，产出率才给数（修复一）。
    rows = ledger(tmp_path, cost=0.15)
    found = batch()
    report = productivity.report(
        rows=rows, batches=[found], registrations=[registration(found, use=[["old", "a", "b"]])],
        history=[case("old", found, "candidate-drop_50", "ablation-drop_50")],
        briefs=[brief("r2", primary="p1", mechanisms=["m1"],
                      hits=[("r1", "p1", ["m1"]), ("r0", "p0", ["m1"])])])
    assert report["schema"] == productivity.SCHEMA and not report["registrable"]
    # 两张卡配置相同：第二张的 6 条试验全是重复，各 0.15 卡时。
    assert report["ledger"]["card_hours"] == pytest.approx(1.8)
    assert report["duplicates"]["distinct_trainings"] == 6 and report["duplicates"]["repeated"] == 6
    assert report["duplicates"]["rate"] == pytest.approx(0.5)
    # 6 个配对全部归因成立、方向为正或负。
    assert report["output"]["comparisons"] == 6 and report["output"]["decidable"] == 6
    assert report["output"]["insufficient_rate"] == 0.0
    assert report["decidable_per_card_hour"] == pytest.approx(6 / 1.8)
    assert report["decidable_per_card_hour_reason"] is None
    # 登记采用 1 条，本批同配置同方向重现。
    assert report["replication"] == dict(registered=1, checked=1, unchecked=0, reproduced=1, rate=1.0,
                                         uses=report["replication"]["uses"])
    # 两次命中里只有一次换了主候选。
    assert report["influence"]["hits"] == 2 and report["influence"]["rate"] == pytest.approx(0.5)
    # 重启恢复率现在没有生产者，一律 null，并写明原因。
    assert report["restarts"]["rate"] is None and "退出码" in report["restarts"]["reason"]
    assert not report["provisional"]


# —— 验收 2：失败的试验仍在分母里 ——

def test_failed_trials_stay_in_the_denominator(tmp_path):
    """失败也计数。按 code 把失败剔出去能凭空抬高每卡时结论数，这里断言分母不变。"""
    clean = productivity.duplicates(ledger(tmp_path / "a"))
    failed = productivity.duplicates(ledger(tmp_path / "b", failed=(0, 3)))
    # 分期计费各自取整到 9 位，失败只记训练一期，两份账本的卡时只在 1e-8 量级上不同。
    assert clean["total_card_hours"] == pytest.approx(1.2, abs=1e-6)
    assert failed["total_card_hours"] == pytest.approx(1.2, abs=1e-6)
    assert clean["repeated_card_hours"] == pytest.approx(0.6, abs=1e-6)
    assert failed["repeated_card_hours"] == pytest.approx(0.6, abs=1e-6)
    assert [r["code"] for r in failed["repeats"]] == ["DONE"] * 6
    assert any(row["code"] == "OOM" for row in ledger(tmp_path / "c", failed=(0,)) if row["event"] == "settled")


def test_denominator_counts_every_settled_trial(tmp_path):
    """同一份账本里结算事件的卡时之和就是分母，不做任何按状态的过滤。"""
    rows = ledger(tmp_path, failed=(1,))
    settled = sum(r["card_hours"] for r in rows if r["event"] == "settled")
    assert productivity.duplicates(rows)["total_card_hours"] == pytest.approx(settled)


# —— 验收：上游不同不是重复 ——

def test_new_upstream_is_not_a_repeat(tmp_path):
    """同配置重跑但换了上游：不计为重复实验。"""
    same = productivity.duplicates(ledger(tmp_path / "same"))
    moved = productivity.duplicates(ledger(tmp_path / "moved", parents=("C0",)))
    assert same["rate"] == pytest.approx(0.5) and same["repeated"] == 6
    assert moved["rate"] == 0.0 and moved["repeated"] == 0
    assert moved["distinct_trainings"] == 12


def test_repeat_survives_a_new_code_version(tmp_path):
    """账本自己的 fingerprint 含交付源码摘要，换版本重跑同一实验在账本里是两张卡。"""
    rows = ledger(tmp_path)
    prints = {r["fingerprint"] for r in rows if r["event"] == "plan"}
    assert len(prints) == 2
    assert productivity.duplicates(rows)["repeated"] == 6


# —— 验收 3：证据不足的配对不能计成结论 ——

def test_insufficient_pair_cannot_be_counted():
    found = batch()
    bad = deepcopy(found)
    bad["pairs"][0]["direction"]["val_auc"] = "insufficient"
    with pytest.raises(schema.Blocked, match="自相矛盾"):
        productivity.conclusions([bad])
    missing = deepcopy(found)
    missing["pairs"][0]["attributable"] = False
    with pytest.raises(schema.Blocked, match="自相矛盾"):
        productivity.conclusions([missing])


def test_undecided_pairs_are_reported_not_dropped():
    found = batch()
    for pair in found["pairs"][:2]:
        pair.update(attributable=False, direction={m: "insufficient" for m in productivity.METRICS})
    counted = productivity.conclusions([found])
    assert counted["comparisons"] == 6 and counted["decidable"] == 4
    assert counted["insufficient_rate"] == pytest.approx(2 / 6)


def test_mixed_direction_is_insufficient_evidence():
    found = batch()
    found["pairs"][0]["direction"]["val_auc"] = "mixed"
    counted = productivity.conclusions([found])
    assert counted["by_metric"]["val_auc"] == dict(decidable=5, undecided=1, flat=0)
    assert counted["by_metric"]["val_ap"] == dict(decidable=6, undecided=0, flat=0)


def test_check_rejects_a_doctored_conclusion_count():
    rows, found = None, batch()
    report = productivity.report(rows=rows, batches=[found])
    report["output"]["by_metric"]["val_auc"]["decidable"] += 1
    with pytest.raises(schema.Blocked, match="可判定结论数"):
        productivity.check(report)


# —— 验收 4：在途预留必须标暂定 ——

def test_reservation_must_be_marked_provisional(tmp_path):
    rows = ledger(tmp_path, cost=0.3, settle_second=False)
    report = productivity.report(rows=rows, batches=[batch()])
    assert report["provisional"] and report["ledger"]["reserved_trials"] == 6
    # 在途的卡时不外推：产出率仍只按已结算的卡时算，并把预留另列出来。
    assert report["ledger"]["reserved_hours"] > 0
    # 第一张卡结算 6 × 0.3 = 1.8 卡时，与这一批回传同范围，所以仍给数，只是标暂定。
    assert report["decidable_per_card_hour"] == pytest.approx(6 / report["ledger"]["card_hours"])
    report["provisional"] = False
    with pytest.raises(schema.Blocked, match="暂定"):
        productivity.check(report)


def test_unsettled_receipt_alone_is_already_provisional(tmp_path):
    """最后一次训练已结算、回执尚未入账时也算在途（dag_ledger.outstanding）。"""
    journal = _journal(tmp_path.resolve(), npu=True, hours=4, trials=12)
    _green(journal)
    frozen = _card(journal, "C0")
    for trial in journal.reserve(frozen, JOBS)["trials"]:
        _charge(journal, frozen, trial, cost=0.1)
    rows = read_rows(tmp_path.resolve() / "records")
    report = productivity.report(rows=rows, batches=[])
    assert report["ledger"]["outstanding"] == ["C0"] and report["provisional"]


# —— 分母为零不给数 ——

def test_zero_denominator_gives_null():
    report = productivity.report()
    assert report["ledger"] is None and report["duplicates"] is None and not report["provisional"]
    for value in (report["decidable_per_card_hour"], report["card_hours"],
                  report["replication"]["rate"], report["influence"]["rate"], report["restarts"]["rate"],
                  report["output"]["insufficient_rate"]):
        assert value is None


def test_no_conclusion_is_not_zero_productivity(tmp_path):
    """回传里一条结论都没有：产出率是 0，不是没有数；两者不能混。

    这一批自报的 1.8 卡时与账本范围内结算的 1.8 卡时同范围，只是六个配对全都缺归因证据。
    """
    found = batch()
    blank = dict(found, pairs=[dict(pair, attributable=False,
                                    direction={metric: "insufficient" for metric in productivity.METRICS})
                               for pair in found["pairs"]])
    report = productivity.report(rows=ledger(tmp_path, cost=0.15), batches=[blank])
    assert report["output"]["decidable"] == 0 and report["output"]["insufficient_rate"] == 1.0
    assert report["decidable_per_card_hour"] == 0.0
    assert report["decidable_per_card_hour_reason"] is None


def test_hours_without_any_return_cannot_be_attributed(tmp_path):
    """花了卡时却没有任何回传可归属：给 null 并写明原因，不当成「产出为零」（修复一）。"""
    report = productivity.report(rows=ledger(tmp_path, cost=0.15), batches=[])
    assert report["decidable_per_card_hour"] is None
    assert "不一致" in report["decidable_per_card_hour_reason"]
    assert report["ledger"]["card_hours"] == pytest.approx(1.8)


# —— 复验命中率 ——

def test_replication_needs_the_same_configuration_and_direction():
    found = batch()
    history = [case("old", found, "candidate-drop_50", "ablation-drop_50")]
    use = [["old", "a", "b"]]
    assert productivity.replication([registration(found, use=use)], [found], history)["rate"] == 1.0
    # 方向相反：登记过但没重现。
    other = [case("old", found, "candidate-drop_50", "ablation-drop_50", auc="---")]
    missed = productivity.replication([registration(found, use=use)], [found], other)
    assert missed["rate"] == 0.0 and missed["uses"][0]["reason"] == "本批方向为 positive"
    # 配置不同：本批里这两个配置从来没有互相比较过。
    elsewhere = [case("old", found, "candidate-drop_50", "candidate-drop_75")]
    assert productivity.replication([registration(found, use=use)], [found],
                                    elsewhere)["uses"][0]["reason"] == "本批没有同配置的配对"


def test_unchecked_registrations_are_not_failures():
    """没有那一批的回传就是没核对过，不进分母：缺证据不能显示成「没重现」。"""
    found = batch()
    history = [case("old", found, "candidate-drop_50", "ablation-drop_50")]
    result = productivity.replication([registration(found, use=[["old", "a", "b"]])], [], history)
    assert result == dict(registered=1, checked=0, unchecked=1, reproduced=0, rate=None,
                          uses=result["uses"])
    assert result["uses"][0]["reason"] == "本批回传不在输入里，无法核对"


def test_mixed_prior_direction_has_nothing_to_reproduce():
    """仓库里现存的四条登记引用的旧配对逐种子方向都是混合的，按原文算只会恒为 0。"""
    found = batch()
    history = [case("old", found, "candidate-drop_50", "ablation-drop_50", auc="++-")]
    result = productivity.replication([registration(found, use=[["old", "a", "b"]])], [found], history)
    assert result["checked"] == 0 and result["rate"] is None
    assert result["uses"][0]["reason"] == "原配对方向为 mixed，没有可复验的方向"


@pytest.mark.parametrize("use", [None, []])
def test_unregistered_and_declared_none_are_both_out_of_the_denominator(use):
    found = batch()
    result = productivity.replication([registration(found, use=use)], [found], [])
    assert result == dict(registered=0, checked=0, unchecked=0, reproduced=0, rate=None, uses=[])


@pytest.mark.parametrize("use,message", [([["none", "a", "b"]], "不在已核验索引里"),
                                         ([["old", "x", "b"]], "这两臂"),
                                         ([["old", "b", "a"]], "这个配对")])
def test_a_registration_that_cannot_be_located_is_an_error(use, message):
    found = batch()
    history = [case("old", found, "candidate-drop_50", "ablation-drop_50")]
    with pytest.raises(schema.Blocked, match=message):
        productivity.replication([registration(found, use=use)], [found], history)


# —— 采用影响率与重启恢复率 ——

def test_influence_only_reports_a_difference_not_a_cause():
    same = brief("r1", primary="p", mechanisms=["m"], hits=[("r0", "p", ["m"])])
    changed = brief("r2", primary="p", mechanisms=["m", "n"], hits=[("r0", "p", ["m"])])
    assert productivity.influence([same])["rate"] == 0.0
    result = productivity.influence([changed])
    assert result["rate"] == 1.0 and result["matches"][0]["mechanism_differences"] == ["n"]
    assert not result["matches"][0]["changed_primary"]


def test_restart_rate_is_null_until_real_continuations_are_measured():
    """W1 的记录命令已撤回：没有生产者时给 null 并写明原因，不拿命令退出码充数。"""
    empty = productivity.restarts()
    assert empty["rate"] is None and empty["restarts"] == 0
    assert "退出码" in empty["reason"] and "真实接续结果" in empty["reason"]


def test_restart_records_keep_the_failed_attempt():
    """口径不变：将来有真实接续记录时，没恢复出可执行状态的那次仍在分母里。"""
    assert productivity.restarts(RESTARTS)["rate"] == pytest.approx(2 / 3)
    assert productivity.restarts(RESTARTS)["blocked"] == [dict(status="blocked", sequence=None, problem="缺页")]
    with pytest.raises(schema.Blocked, match="research-restart-v1"):
        productivity.restarts([dict(schema="other", status="ready")])
    with pytest.raises(schema.Blocked, match="research-restart-v1"):
        productivity.restarts([dict(schema="research-restart-v1", status="ok")])


def test_direction_reads_only_recorded_signs():
    assert productivity.direction("+++") == "positive" and productivity.direction("---") == "negative"
    assert productivity.direction("++-") == "mixed" and productivity.direction("000") == "flat"
    with pytest.raises(schema.Blocked, match="方向符号串"):
        productivity.direction("+1+")


# —— 命令行 ——

def _run(tmp_path, *args, out="work/productivity.json"):
    return tool.main(["--code", str(ROOT), *map(str, args), "--out", str(tmp_path / out)])


def test_tool_writes_one_report(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(handoff, "_immutable", lambda path: None)
    inbox = _inbox(tmp_path, "r1", delivered("a", 1))
    ledger(tmp_path / "book")
    assert _run(tmp_path, "--returns", inbox, "--ledger", tmp_path / "book/records") == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["restart_rate"] is None and shown["provisional"] is False
    written = schema.read(tmp_path / "work/productivity.json")
    assert written["schema"] == productivity.SCHEMA and written["scope"]["batches"] == 1
    assert written["duplicates"]["rate"] == pytest.approx(0.5)
    assert written["output"]["comparisons"] == 6


def test_tool_refuses_to_write_into_the_returns(tmp_path, monkeypatch):
    monkeypatch.setattr(handoff, "_immutable", lambda path: None)
    inbox = _inbox(tmp_path, "r1", delivered("a", 1))
    assert _run(tmp_path, "--returns", inbox, out="r1/productivity.json") == 2


def test_tool_rejects_a_feedback_only_delivery(tmp_path):
    (tmp_path / "r1").mkdir()
    (tmp_path / "r1/feedback.json").write_text("{}", encoding="utf-8")
    assert _run(tmp_path, "--returns", tmp_path / "r1") == 2


def test_tool_rejects_a_truncated_ledger(tmp_path):
    ledger(tmp_path / "book")
    events = tmp_path / "book/records/events.jsonl"
    events.write_bytes(events.read_bytes()[:-20])
    assert _run(tmp_path, "--ledger", tmp_path / "book/records") == 2


def test_tool_scopes_by_round(tmp_path):
    ledger(tmp_path / "book")
    assert _run(tmp_path, "--ledger", tmp_path / "book/records", "--round-id", "other",
                out="work/other.json") == 0
    assert schema.read(tmp_path / "work/other.json")["duplicates"]["total_card_hours"] == 0


# —— 合入前的修复：去重、同范围、排除无效证据 ——

def test_the_same_receipt_is_counted_once(tmp_path):
    """修复一：同一份回传传两次只按一批算，口径同「同一回执不得多次计票」。"""
    found, rows = batch(), ledger(tmp_path, cost=0.15)
    once = productivity.report(rows=rows, batches=[found])
    twice = productivity.report(rows=rows, batches=[found, deepcopy(found)])
    assert twice["scope"]["batches"] == 1 and twice["scope"]["duplicate_receipts"] == [found["evidence"]]
    assert twice["output"]["comparisons"] == once["output"]["comparisons"] == 6
    assert twice["decidable_per_card_hour"] == once["decidable_per_card_hour"] == pytest.approx(6 / 1.8)


def test_the_same_receipt_with_different_content_is_refused(tmp_path):
    """修复一：同一回执摘要却有两份不同内容时拒收，不挑一份用。"""
    found = batch()
    edited = deepcopy(found)
    edited["pairs"] = edited["pairs"][:3]
    with pytest.raises(schema.Blocked, match="两份内容不同的记录"):
        productivity.report(rows=ledger(tmp_path, cost=0.15), batches=[found, edited])


def test_output_rate_is_null_when_the_two_scopes_differ(tmp_path):
    """修复一：结论与卡时不是同一批实验时产出率给 null 并写明原因。"""
    report = productivity.report(rows=ledger(tmp_path), batches=[batch()])
    assert report["ledger"]["card_hours"] == pytest.approx(1.2)
    assert report["decidable_per_card_hour"] is None
    reason = report["decidable_per_card_hour_reason"]
    assert "1.8" in reason and "不是同一统计范围" in reason
    # 结论本身照常报，只有相除那一步不给数。
    assert report["output"]["decidable"] == 6


def test_output_rate_needs_a_ledger():
    """修复一：没有账本就没有可核对的分母。"""
    report = productivity.report(batches=[batch()])
    assert report["decidable_per_card_hour"] is None
    assert "没有账本" in report["decidable_per_card_hour_reason"]


def test_halted_or_defective_receipts_leave_the_numerator(tmp_path):
    """修复二：中止和缺陷的回执不计入科研结论，并且产出率随之转 null 并点名。"""
    found = batch()
    report = productivity.report(rows=ledger(tmp_path, cost=0.15), batches=[found],
                                 excluded=[found["evidence"]])
    assert report["scope"]["batches"] == 0 and report["scope"]["excluded"] == [found["evidence"]]
    assert report["output"]["comparisons"] == 0 and report["output"]["decidable"] == 0
    assert report["decidable_per_card_hour"] is None
    reason = report["decidable_per_card_hour_reason"]
    assert "中止和缺陷排除规则" in reason and found["evidence"] in reason


def test_a_null_rate_must_carry_its_reason(tmp_path):
    """修复一：自检挡住「产出率有数却说归属核不上」这种自相矛盾的报告。"""
    report = productivity.report(rows=ledger(tmp_path), batches=[batch()])
    report["decidable_per_card_hour"] = 3.0
    with pytest.raises(schema.Blocked, match="归属无法核对"):
        productivity.check(report)


def test_halted_batches_are_skipped_by_the_shared_reader(tmp_path, capsys):
    """修复二：中止件由 tools.power.packets 按 rsi.station.phase 整份跳过，两个工具共用。"""
    from tools.power import packets
    folder = tmp_path / "round"
    folder.mkdir()
    schema.save(folder / "round-1.json", {"any": 1})
    (folder / "research-stopped.json").write_text("{}", encoding="utf-8")
    assert list(packets([folder])) == []
    assert "跳过中止批次" in capsys.readouterr().err
