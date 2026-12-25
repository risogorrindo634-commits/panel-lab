"""04 §4、07 §5.4。把已公开的回传摘录一次性导入统一登记。只读来源，不补猜缺失的身份。

    python3 -m rsi.registry_import --latest <公开目录>/latest.json --code . --out <新目录>

- 问题按“改了哪个因素、从什么值改到什么值”归并，不按假设的措辞归并。换窗、换种子仍是同一问题。
- 公开摘录没有实现、输入和环境摘要，逐次写进 `missing`。同一研究的多批因此只能列出，不能断言是重放。
- 读数逐位搬运。只有文字出处的强树对照来自 doc/research/registry-history.json。
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from rsi import public_feed, registry, research
from rsi.schema import Blocked, decode, digest, fields, plain, read, require

#: 目标层级按主任务推导，强树对照只对它是必需的（doc/algorithms/station.md「NEXT 同输入树对照」）。
PRIMARY = "drop_50"
HISTORY = Path("doc")/"research"/"registry-history.json"


def studies(code):
    """研究摘要 → 研究本体。摘要与内容不符时拒绝，不按文件名认。"""
    found = {}
    for path in research.research_files(code/"recipes"):
        doc = read(path)
        require(digest(doc["study"]) == doc["study_sha256"], f"00 §5.3：研究内容与摘要不符 {path.name}")
        found[doc["study_sha256"]] = doc["study"]
    return found


def _value(tree, factor):
    for part in factor.split("."):
        require(isinstance(tree, dict) and part in tree, f"04 §4：研究里找不到因素 {factor}")
        tree = tree[part]
    return tree


def topic(study):
    """同一问题的判据：数据集、算法、因素、候选值和消融值都相同。"""
    factor = study["factor"]
    return digest([study["data"]["dataset"], study["recipe"]["algorithm"], factor,
                   _value(study["recipe"], factor), _value(study["ablation"], factor)])


def _reference(finding):
    """initialization 与 control_initialization 都以随机初始化为对照，其余是同批消融或变体。"""
    return "random_init" if finding["factor"] in ("initialization", "control_initialization") else "ablation"


def build(feed, known, trees=(), *, at):
    """返回登记。同样的输入和时间给出同样的字节，便于重复核对。"""
    feed = public_feed.validate(feed)
    book = registry.Registry()

    def add(kind, **record):
        key = book.next_id(kind)
        book.add(dict(schema=registry.SCHEMA, kind=kind, id=key, at=at, record=record))
        return key

    def settle(execution, validity, reason, proof=None):
        add("status", execution=execution, line="progress", value="closed", reason="历史回传，导入前已清账", proof=proof)
        add("status", execution=execution, line="validity", value=validity, reason=reason, proof=None)

    questions, designs, batches = {}, {}, {}
    for run in feed["runs"]:
        require(run["study"] in known, f"04 §4：第 {run['batch']} 批的研究本体不在 recipes/ 里")
        study = known[run["study"]]
        data, asked, key = study["data"], study["question"], topic(study)
        require(run["seeds"] == study["seeds"] and [run["anchor"]] == data["anchors"] and run["dataset"] == data["dataset"]
                and run["factor"] == study["factor"], f"04 §4：第 {run['batch']} 批与研究本体不符")
        if key not in questions:
            # 措辞取最早一批的原文。后来各批的原文仍在各自的研究本体里。
            questions[key] = add("question", origin="history", hypothesis=asked["hypothesis"],
                                 counterexample=asked["counterexample"], stop=asked["stop"], goal="G0", nodes=[], parent=None)
        if run["study"] not in designs:
            needs = [dict(reference="random_init", task=t) for t in data["tasks"]]
            needs += [dict(reference="tree", task=PRIMARY)] if PRIMARY in data["tasks"] else []
            designs[run["study"]] = add("design", origin="history", question=questions[key], role="network",
                                        study=run["study"], recipe=digest(study["recipe"]), dataset=data["dataset"],
                                        anchor=run["anchor"], span=data["span"], tasks=data["tasks"], seeds=study["seeds"],
                                        needs=needs)
        x = add("execution", origin="history", design=designs[run["study"]], batch=run["batch"], implementation=None,
                inputs=None, environment=None, evidence=run["evidence"], attempt=1, rerun=None,
                missing=list(registry.IDENTITY))
        out = run["evidence"] in feed["excluded"]
        settle(x, "defective" if out else "usable", "公开摘录标为中止或缺陷" if out else "公开摘录已核验", run["evidence"])
        batches[run["batch"]] = x, designs[run["study"]]
        for f in run["findings"]:
            add("comparison", reference=_reference(f), task=f["task"], candidate=dict(execution=x, arm=f["left"]),
                control=dict(execution=x, arm=f["right"]), attributable=f["attributable"],
                basis=dict(kind="receipt", evidence=run["evidence"]),
                **{m: dict(mean=f[m]["mean"], deltas=f[m]["deltas"]) for m in ("auc", "ap")})
    for tree in trees:
        fields(tree, "batch network task auc ap path text")
        require(tree["network"] in batches, f"04 §4：第 {tree['batch']} 批强树找不到对应的网络批次")
        network, source = batches[tree["network"]]
        same = book.records["design"][source]
        d = add("design", origin="history", role="tree", study=None, recipe=None, tasks=[tree["task"]], needs=[],
                **{k: same[k] for k in ("question", "dataset", "anchor", "span", "seeds")})
        x = add("execution", origin="history", design=d, batch=tree["batch"], implementation=None, inputs=None,
                environment=None, evidence=None, attempt=1, rerun=None, missing=[*registry.IDENTITY, "evidence"])
        settle(x, "usable", "仓库文档记录已核对，原始回执未导入")
        add("comparison", reference="tree", task=tree["task"], candidate=dict(execution=network, arm="candidate-"+tree["task"]),
            control=dict(execution=x, arm="tree"), auc=dict(mean=tree["auc"], deltas=None),
            ap=dict(mean=tree["ap"], deltas=None), attributable=True,
            basis=dict(kind="quote", path=tree["path"], text=tree["text"]))
    return book


def gaps(book):
    """导入后仍说不清的地方，逐项列出，交给有原始归档的一侧补。"""
    runs = book.records["execution"]
    numbers = sorted(x["batch"] for x in runs.values() if x["batch"] is not None)
    groups = {}
    for x in runs.values():
        groups.setdefault(x["design"], []).append(x)
    findings = {}
    for c in book.records["comparison"].values():
        findings.setdefault(c["candidate"]["execution"], []).append(
            [c["reference"], c["task"], c["candidate"]["arm"], c["control"]["arm"], c["auc"], c["ap"]])
    by_batch = {x["batch"]: [f for f in findings.get(k, []) if f[0] != "tree"] for k, x in runs.items()}
    repeats = []
    for d, items in groups.items():
        if len(items) > 1:
            same = {digest(by_batch[x["batch"]]) for x in items}
            repeats.append(dict(design=d, batches=[x["batch"] for x in items], identical=len(same) == 1))
    return dict(absent_batches=[n for n in range(numbers[0], numbers[-1]+1) if n not in numbers] if numbers else [],
                unexplained_repeats=repeats,
                quoted_only=[x["batch"] for x in runs.values() if "evidence" in x["missing"]])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--latest", type=Path, required=True)
    parser.add_argument("--code", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="新的登记目录，已有内容时拒绝")
    args = parser.parse_args(argv)
    code, out = args.code.resolve(), plain(args.out)
    try:
        require(not out.exists() or not any(out.iterdir()), "04 §4：登记目录已有内容，历史只导入一次")
        latest = decode(args.latest.read_bytes())
        require(isinstance(latest, dict) and "research" in latest, "07 §5.4：公开快照没有研究摘录")
        history = read(code/HISTORY)
        fields(history, "schema note trees")
        feed = latest["research"]
        # 登记时间取公开摘录的同步时间，同一份来源重复导入得到同样的链。
        at = datetime.fromtimestamp(feed["at"], timezone.utc).isoformat()
        book = build(feed, studies(code), history["trees"], at=at)
        registry.check_quotes(book, code)
        out.mkdir(parents=True, exist_ok=True)
        registry.write(out, book)
        require(registry.load(out).view() == book.view(), "04 §4：写入后重读的登记不一致")
    except Blocked as exc:
        parser.exit(1, f"{exc}\n")
    print(json.dumps(dict(counts=book.view()["counts"], gaps=gaps(book)), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
