"""04 §4、07 §5.4。统一研究登记：真实批次样例，以及每条不变量的反例。"""
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

import pytest

from rsi import registry
from rsi.schema import Blocked, digest, read

ROOT = Path(__file__).resolve().parents[1]
RUNS = {r["batch"]: r for r in json.loads(
    (ROOT/"tests/fixtures/registry/public_runs.json").read_text(encoding="utf-8"))["runs"]}
RECIPES = ROOT/"recipes/transfer/next/finetune"
STUDIES = {53: "research_next_freeze_epochs_lr3e-4.json", 55: "research_next_freeze_epochs_lr3e-4_6e462c4e7c.json",
           61: "research_next_freeze_epochs_lr3e-4_29c6510948.json"}
DOC = "doc/algorithms/next-alignment.md"
QUOTE = ("此前第 53/58、55/59 批用另一组种子 128–130 在 W11、W15 核对过同输入强树。drop_50 相对随机 ΔAUC 分别 +0.034270、"
         "+0.030739，相对强树 −0.014578、−0.013304，ΔAP −0.036332、−0.034631。")
AT = "2026-12-25T08:00:00+00:00"
TASK = "drop_50"
NEEDS = [dict(reference="random_init", task=TASK), dict(reference="tree", task=TASK)]


class Book:
    """边写边核对的小工具。改 rows 再重放，就能构造反例。"""

    def __init__(self):
        self.book = registry.Registry()

    def add(self, kind, **record):
        key = self.book.next_id(kind)
        self.book.add(dict(schema=registry.SCHEMA, kind=kind, id=key, at=AT, record=record))
        return key

    def status(self, execution, line, value, reason="样例", proof=None):
        return self.add("status", execution=execution, line=line, value=value, reason=reason, proof=proof)

    def close(self, execution, proof=None):
        self.status(execution, "progress", "closed", proof=proof)
        self.status(execution, "validity", "usable")


def execution(design, batch=None, **more):
    return dict(dict(origin="history", design=design, batch=batch, implementation=None, inputs=None, environment=None,
                     evidence=None, attempt=1, rerun=None,
                     missing=["implementation", "inputs", "environment", "evidence"]), **more)


def sample(trees=True):
    """第 53、55、61 批和它们的强树对照第 58、59 批。没有记录的身份如实留空。"""
    b = Book()
    studies = {n: read(RECIPES/name)["study"] for n, name in STUDIES.items()}
    asked = studies[53]["question"]
    q = b.add("question", origin="history", hypothesis=asked["hypothesis"], counterexample=asked["counterexample"],
              stop=asked["stop"], goal="G0", nodes=["d7.lowlr.freeze"], parent=None)
    network = {}
    for n, doc in studies.items():
        data, run = doc["data"], RUNS[n]
        assert digest(doc) == run["study"] and doc["seeds"] == run["seeds"]
        d = b.add("design", origin="history", question=q, role="network", study=run["study"], recipe=digest(doc["recipe"]),
                  dataset=data["dataset"], anchor=run["anchor"], span=data["span"], tasks=data["tasks"], seeds=doc["seeds"],
                  needs=NEEDS)
        x = network[n] = b.add("execution", **execution(d, n, evidence=run["evidence"],
                                                        missing=["implementation", "inputs", "environment"]))
        b.close(x)
        for f in run["findings"]:
            b.add("comparison", reference="random_init" if f["factor"] == "initialization" else "ablation", task=f["task"],
                  candidate=dict(execution=x, arm=f["left"]), control=dict(execution=x, arm=f["right"]),
                  **{m: dict(mean=f[m]["mean"], deltas=f[m]["deltas"]) for m in ("auc", "ap")},
                  attributable=f["attributable"], basis=dict(kind="receipt", evidence=run["evidence"]))
    if trees:
        for n, tree, auc, ap in ((53, 58, -0.014578, -0.036332), (55, 59, -0.013304, -0.034631)):
            data = studies[n]["data"]
            d = b.add("design", origin="history", question=q, role="tree", study=None, recipe=None, dataset=data["dataset"],
                      anchor=RUNS[n]["anchor"], span=data["span"], tasks=[TASK], seeds=studies[n]["seeds"], needs=[])
            x = b.add("execution", **execution(d, tree))
            b.close(x)
            b.add("comparison", reference="tree", task=TASK, candidate=dict(execution=network[n], arm="candidate-"+TASK),
                  control=dict(execution=x, arm="tree"), auc=dict(mean=auc, deltas=None), ap=dict(mean=ap, deltas=None),
                  attributable=True, basis=dict(kind="quote", path=DOC, text=QUOTE))
    return b


def stage(book, goal, task=TASK):
    row, = [r for r in book.view()["questions"][0]["ladder"] if (r["goal"], r["task"]) == (goal, task)]
    return row


def test_real_batches_derive_g0_reached_and_g1_missed():
    book = sample().book
    g0, g1 = stage(book, "G0"), stage(book, "G1")
    assert g0["result"] == "reached" and g0["confirmation"] == "稳定复验" and not g0["quoted"]
    assert set(g0["windows"]) == {"11", "15"}
    # 第 15 周有两次独立种子，取较低的一次。
    assert g0["windows"]["15"] == min(f["auc"]["mean"] for n in (55, 61) for f in RUNS[n]["findings"]
                                      if f["task"] == TASK and f["factor"] == "initialization")
    assert g1["result"] == "not_reached" and g1["windows"] == {"11": -0.014578, "15": -0.013304}
    # 强树读数目前只有文字出处，页面必须能标出来。
    assert g1["quoted"] and stage(book, "G2")["result"] == "not_reached"
    assert g1["confirmed_by"] is None
    registry.check_quotes(book, ROOT)


def test_mean_only_gain_is_not_called_stable():
    """drop_75 两个窗口的均值都为正，但种子方向不一，只能算初步观察。"""
    row = stage(sample().book, "G0", "drop_75")
    assert row["result"] == "reached" and min(row["windows"].values()) > 0
    assert (row["seeds"], row["confirmation"]) == ("mixed", "初步观察")
    assert stage(sample().book, "G0")["seeds"] == "agree"


def test_missing_control_is_not_reported_as_unknown_or_failed():
    book = sample(trees=False).book
    assert stage(book, "G1")["result"] == "missing_control"
    absent = book.view()["questions"][0]["missing_controls"]
    assert {(r["design"], r["reference"]) for r in absent} == {(d, "tree") for d in ("D-0001", "D-0002", "D-0003")}
    # 第 61 批没有自己的树对照，不能借用第 59 批的。
    assert [r["design"] for r in sample().book.view()["questions"][0]["missing_controls"]] == ["D-0003"]


def test_unfinished_designs_do_not_count_as_missing_controls():
    """在途、中止和还没执行的设计没有结果可比，不列进缺对照。清账可用后才列。"""
    b = sample()
    q = next(iter(b.book.records["question"]))
    done = b.book.records["design"]["D-0001"]
    d = b.add("design", **dict(done, question=q, study="a"*64, recipe="b"*64))
    listed = lambda: {m["design"] for m in b.book.view()["questions"][0]["missing_controls"]}
    assert d not in listed()
    x = b.add("execution", **execution(d, 66, evidence="c"*64, missing=["implementation", "inputs", "environment"]))
    assert d not in listed()
    b.add("status", execution=x, line="progress", value="stopped", reason="中止", proof=None)
    assert d not in listed()
    y = b.add("execution", **execution(d, 70, evidence="d"*64, missing=["implementation", "inputs", "environment"]))
    b.close(y)
    assert d in listed()


def test_history_gaps_are_kept_visible():
    runs = {r["batch"]: r for r in sample().book.view()["questions"][0]["executions"]}
    assert set(runs) == {53, 55, 58, 59, 61} and all(r["identity"] == "unknown" for r in runs.values())
    assert "evidence" in runs[58]["missing"] and "evidence" not in runs[53]["missing"]
    b = sample()
    with pytest.raises(Blocked, match="逐项写进 missing"):
        b.add("execution", **execution("D-0001", 70, missing=[]))


def test_quote_must_exist_and_contain_the_reading():
    b = sample()
    row = deepcopy(b.book.records["comparison"]["C-0019"])
    assert row["reference"] == "tree"
    row["candidate"]["arm"] = "variant0-drop_50"
    with pytest.raises(Blocked, match="找不到这个读数"):
        b.add("comparison", **dict(row, auc=dict(mean=0.014578, deltas=None)))
    b.add("comparison", **dict(row, basis=dict(row["basis"], text=QUOTE + "改写")))
    with pytest.raises(Blocked, match="与原文不符"):
        registry.check_quotes(b.book, ROOT)


# —— 新登记。以下全部是合成身份，只用来检验规则。

def sha(text):
    return digest(["合成", text])


def fresh(goal="G0"):
    b = Book()
    q = b.add("question", origin="registered", hypothesis="甲优于乙", counterexample="甲不高于乙", stop="固定末轮",
              goal=goal, nodes=[], parent=None)
    return b, q


def design(question, name="一", anchor=11, **more):
    return dict(dict(origin="registered", question=question, role="network", study=sha("研究"+name), recipe=sha("配方"),
                     dataset="yambda_5b", anchor=anchor, span=4, tasks=[TASK], seeds=[1, 2, 3], needs=NEEDS), **more)


def run(d, **more):
    return dict(dict(origin="registered", design=d, batch=None, implementation=sha("实现"), inputs=sha("输入"),
                     environment=sha("环境"), evidence=None, attempt=1, rerun=None, missing=[]), **more)


def finish(b, x, proof="回执"):
    for value in registry.PROGRESS[1:]:
        b.status(x, "progress", value, proof=None if value == "running" else sha(proof+x))
    b.status(x, "validity", "usable")


def compare(b, x, deltas=(0.01, 0.02, 0.03), **more):
    effect = dict(mean=sum(deltas)/len(deltas), deltas=list(deltas))
    return dict(dict(reference="random_init", task=TASK, candidate=dict(execution=x, arm="candidate-"+TASK),
                     control=dict(execution=x, arm="random-"+TASK), auc=effect, ap=effect, attributable=True,
                     basis=dict(kind="receipt", evidence=sha("回执"+x))), **more)


def decide(q, basis, **more):
    return dict(dict(question=q, basis=basis, outcome="support", goal=None, text="说明", scope="训练内 W11",
                     next="换窗复验", supersedes=None, author="agent"), **more)


def ready(deltas=(0.01, 0.02, 0.03)):
    b, q = fresh()
    x = b.add("execution", **run(b.add("design", **design(q))))
    finish(b, x)
    return b, q, x, b.add("comparison", **compare(b, x, deltas))


def test_design_needs_a_question_and_declared_controls():
    b, q = fresh()
    for change, reason in ((dict(question="Q-0009"), "没有登记的Q编号"), (dict(needs=[]), "必需的对照"),
                           (dict(needs=NEEDS[:1]), "缺少必需的对照"), (dict(needs=NEEDS[1:]), "缺少必需的对照"),
                           (dict(study=None), "必须有 study"), (dict(needs=[NEEDS[0]]*2), "必需对照重复"),
                           (dict(seeds=[1, 1, 2]), "种子为空或重复")):
        with pytest.raises(Blocked, match=reason):
            b.add("design", **dict(design(q), **change))
    b.add("design", **design(q))
    with pytest.raises(Blocked, match="已经登记过设计"):
        b.add("design", **design(q))


def test_same_execution_is_refused_without_a_reason():
    b, q = fresh()
    d = b.add("design", **design(q))
    x = b.add("execution", **run(d))
    with pytest.raises(Blocked, match="须写明重跑原因") as caught:
        b.add("execution", **run(d, attempt=2))
    assert caught.value.code == "DUPLICATE"
    with pytest.raises(Blocked, match="次数应为 2"):
        b.add("execution", **run(d))
    with pytest.raises(Blocked, match="重跑原因只认"):
        b.add("execution", **run(d, attempt=2, rerun=dict(of=x, reason="再试", note="无")))
    again = b.add("execution", **run(d, attempt=2, rerun=dict(of=x, reason="replay", note="核对确定性")))
    # 换了实现就是另一次执行，不算重复。
    b.add("execution", **run(d, implementation=sha("新实现")))
    for n, key in enumerate((x, again)):
        finish(b, key)
        b.add("comparison", **compare(b, key))
    # 重放不增加独立证据。
    assert stage(b.book, "G0")["confirmation"] == "初步观察"


def test_new_execution_needs_full_identity_and_proof():
    b, q = fresh()
    d = b.add("design", **design(q))
    with pytest.raises(Blocked, match="必须写明实现"):
        b.add("execution", **run(d, implementation=None))
    with pytest.raises(Blocked, match="不能登记历史执行"):
        b.add("execution", **execution(d))
    x = b.add("execution", **run(d))
    with pytest.raises(Blocked, match="须附执行端凭据"):
        b.status(x, "progress", "accepted")
    with pytest.raises(Blocked, match="不能从 frozen 变为 closed"):
        b.status(x, "progress", "closed", proof=sha("清账"))
    with pytest.raises(Blocked, match="未清账"):
        b.status(x, "validity", "usable")
    with pytest.raises(Blocked, match="尚未清账"):
        b.add("comparison", **compare(b, x))
    b.status(x, "progress", "failed", proof=sha("失败"))
    with pytest.raises(Blocked, match="执行已结束"):
        b.status(x, "progress", "accepted", proof=sha("改写"))


def test_stop_notice_cannot_supply_evidence_or_turn_into_a_result():
    b, q = fresh()
    d = b.add("design", **design(q))
    notice = run(d, origin="stop_notice", batch=71, inputs=None, environment=None,
                 missing=["inputs", "environment", "evidence"])
    for change in ({"batch": None}, {"evidence": sha("回传")}, {"missing": []}, {"implementation": None},
                   {"rerun": {}}, {"attempt": 2}, {"inputs": sha("输入")}):
        with pytest.raises(Blocked, match="中止通报"):
            b.add("execution", **dict(notice, **change))
    x = b.add("execution", **notice)
    for line, value in (("progress", "accepted"), ("progress", "closed"), ("validity", "usable"), ("cause", "replay")):
        with pytest.raises(Blocked, match="中止通报"):
            b.status(x, line, value, proof=sha("伪造"))
    with pytest.raises(Blocked, match="中止通报"):
        b.status(x, "progress", "stopped")
    b.status(x, "progress", "stopped", proof=sha("签收与中止"))
    with pytest.raises(Blocked, match="尚未清账"):
        b.add("comparison", **compare(b, x))


def test_comparison_checks_both_sides_and_the_arithmetic():
    b, q, x, _ = ready()
    other = b.add("execution", **run(b.add("design", **design(q, "二", anchor=15))))
    finish(b, other)
    wide = dict(candidate=dict(execution=x, arm="candidate-x"))
    for change, reason in ((dict(control=dict(execution=other, arm="random")), "窗口不同"),
                           (dict(auc=dict(mean=0.5, deltas=[0.01, 0.02, 0.03])), "均值与逐种子差值不符"),
                           (dict(auc=dict(mean=0.01, deltas=[0.01])), "缺项或多项"),
                           (dict(auc=dict(mean=0.01, deltas=None)), "必须给出逐种子差值"),
                           (dict(reference="tree"), "对照类型与对照执行不符"),
                           (dict(basis=dict(kind="receipt", evidence=sha("别处"))), "不属于这两次执行"),
                           (dict(basis=dict(kind="quote", path=DOC, text=QUOTE)), "不能引用文字"),
                           (dict(task="drop_75"), "任务不在双方设计内")):
        with pytest.raises(Blocked, match=reason):
            b.add("comparison", **compare(b, x, **dict(wide, **change)))
    with pytest.raises(Blocked, match="同一比较已登记"):
        b.add("comparison", **compare(b, x))


def test_one_bad_window_is_not_averaged_away():
    b, q, _, _ = ready()
    x = b.add("execution", **run(b.add("design", **design(q, "二", anchor=15))))
    finish(b, x)
    # 还没有第二个窗口的比较，只能算不完整。
    assert stage(b.book, "G0")["result"] == "incomplete"
    b.add("comparison", **compare(b, x, (-0.001, -0.001, 0.001)))
    assert stage(b.book, "G0")["result"] == "not_reached"


def test_overlapping_windows_are_not_two_periods():
    b, q, _, _ = ready()
    x = b.add("execution", **run(b.add("design", **design(q, "二", anchor=12))))
    finish(b, x)
    b.add("comparison", **compare(b, x))
    assert stage(b.book, "G0")["confirmation"] == "初步观察"


def test_decisions_supersede_and_cannot_contradict_the_basis():
    b, q, x, c = ready()
    with pytest.raises(Blocked, match="须引用比较"):
        b.add("decision", **decide(q, []))
    with pytest.raises(Blocked, match="不能记为反对"):
        b.add("decision", **decide(q, [c], outcome="oppose"))
    first = b.add("decision", **decide(q, [c]))
    assert b.book.view()["questions"][0]["status"] == "support" and not b.book.view()["questions"][0]["undecided"]
    with pytest.raises(Blocked, match="须取代当前决定"):
        b.add("decision", **decide(q, [c]))
    # 依据被标为缺陷后，旧结论自动待复核，目标层级同时撤下。
    b.status(x, "validity", "defective", reason="反向梯度错误")
    row = b.book.view()["questions"][0]
    assert row["status"] == "needs_review" and row["decision"] == first
    assert stage(b.book, "G0")["result"] == "missing_control"
    with pytest.raises(Blocked, match="证据不可用"):
        b.add("decision", **decide(q, [c], supersedes=first))
    with pytest.raises(Blocked, match="不能从 defective 变为 usable"):
        b.status(x, "validity", "usable")

    b, q, _, c = ready((0.01, -0.02, 0.03))
    with pytest.raises(Blocked, match="不能记为支持"):
        b.add("decision", **decide(q, [c]))


def test_goal_is_confirmed_by_the_owner_and_only_as_derived():
    b, q, _, c = ready()
    goal = dict(key="G0", task=TASK, result="reached")
    with pytest.raises(Blocked, match="只能由负责人确认"):
        b.add("decision", **decide(q, [c], goal=goal))
    with pytest.raises(Blocked, match="程序推导的目标层级不符"):
        b.add("decision", **decide(q, [c], author="owner", goal=dict(goal, key="G1")))
    v = b.add("decision", **decide(q, [c], author="owner", goal=goal))
    assert stage(b.book, "G0")["confirmed_by"] == v


def test_unattributable_and_variant_readings_do_not_count():
    b, q = fresh()
    x = b.add("execution", **run(b.add("design", **design(q))))
    finish(b, x)
    b.add("comparison", **compare(b, x, attributable=False))
    b.add("comparison", **compare(b, x, candidate=dict(execution=x, arm="variant0-"+TASK)))
    assert stage(b.book, "G0")["result"] == "missing_control"


def verdict(r, basis, **more):
    return dict(dict(route=r, dataset="yambda_5b", state="works", cause=None, text="说明", next="换窗", basis=basis,
                     supersedes=None, author="agent"), **more)


def routed(outcome="support", deltas=(0.01, 0.02, 0.03)):
    b, q, _, c = ready(deltas)
    r = b.add("route", origin="registered", title="冻结", aim="冻结多久", parent=None)
    b.add("link", question=q, route=r, reason="立项")
    return b, q, r, b.add("decision", **decide(q, [c], outcome=outcome))


def test_route_verdict_needs_matching_current_decisions():
    b, q, r, v = routed("oppose", (0.01, -0.02, 0.03))
    stop = dict(state="stop", cause="refuted")
    for bad, why in ((dict(), "不能记为走通"), (dict(state="stop"), "终止原因"), (dict(state="stop", cause="technical"), "只能搁置"),
                     (dict(state="stop", cause="insufficient"), "与终止原因不符"), (dict(stop, basis=[]), "须引用"),
                     (dict(state="active", cause="refuted"), "不写终止原因"), (dict(stop, dataset="vk_lsvd"), "数据集"),
                     (dict(stop, supersedes="W-0009"), "取代")):
        with pytest.raises(Blocked, match=why):
            b.add("verdict", **{**verdict(r, [v]), **bad})
    w = b.add("verdict", **verdict(r, [v], **stop))
    assert b.book.routes()[0]["current"] == {"yambda_5b": dict(verdict=w, status="stop")}
    b.add("decision", **decide(q, [], outcome="pause", supersedes=v))
    assert b.book.routes()[0]["current"]["yambda_5b"]["status"] == "needs_review"
    with pytest.raises(Blocked, match="已被取代"):
        b.add("verdict", **verdict(r, [v], supersedes=w, **stop))
    # 没有证据也可以因排期搁置，但不能因此终止。
    b.add("verdict", **verdict(r, [], supersedes=w, state="pause", cause="priority"))


def test_route_works_on_support_and_foreign_decisions_are_refused():
    b, _, r, v = routed()
    other = b.add("route", origin="registered", title="目标", aim="预测什么", parent=None)
    with pytest.raises(Blocked, match="数据集"):
        b.add("verdict", **verdict(other, [v]))
    b.add("verdict", **verdict(r, [v]))
    with pytest.raises(Blocked, match="已在这条路线里"):
        b.add("link", question="Q-0001", route=r, reason="重复")
    with pytest.raises(Blocked, match="同名路线"):
        b.add("route", origin="registered", title="目标", aim="另一个", parent=None)


def write(folder, book):
    for row in book.rows:
        registry.append(folder, row["kind"], row["record"], at=row["at"])


def test_chain_roundtrip_tamper_and_cli(tmp_path):
    folder = tmp_path.resolve()/"registry"
    book = sample().book
    write(folder, book)
    assert registry.load(folder).view() == book.view()
    command = [sys.executable, "-m", "rsi.registry", str(folder), "--code", str(ROOT)]
    done = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=True)
    assert json.loads(done.stdout) == book.view()
    with pytest.raises(Blocked):
        registry.append(folder, "design", design("Q-0009"))
    assert len(list(folder.iterdir())) == len(book.rows)   # 被拒绝的记录不落盘

    page = folder/"00000004.json"
    page.write_text(page.read_text(encoding="utf-8").replace("closed", "failed"), encoding="utf-8")
    assert subprocess.run(command, cwd=ROOT, capture_output=True).returncode == 1
    page.unlink()
    with pytest.raises(Blocked, match="损坏或缺页"):
        registry.load(folder)
