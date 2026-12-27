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

HISTORY = Path("doc")/"research"/"registry-history.json"


def studies(code):
    """研究摘要 → 研究本体。摘要与内容不符时拒绝，不按文件名认。"""
    found = {}
    folder = code/"recipes"
    start = folder/"next_transfer.json"
    # 起始研究也是已安装的配方。只扫 research_* 会让正在排队的设计在看板上丢失来历。
    files = list(research.research_files(folder))
    if start.exists():
        files.append(start)
    for path in files:
        doc = read(path)
        if path == start and set(doc) == {"hypothesis", "stop", "seed", "model", "pretrain", "finetune"}:
            continue  # 旧版单种子入口没有研究声明。
        require(isinstance(doc.get("study"), dict) and digest(doc["study"]) == doc.get("study_sha256"),
                f"00 §5.3：研究内容与摘要不符 {path.name}")
        found[doc["study_sha256"]] = doc["study"]
    return found


def _value(tree, factor):
    for part in factor.split("."):
        require(isinstance(tree, dict) and part in tree, f"04 §4：研究里找不到因素 {factor}")
        tree = tree[part]
    return tree


def change(study):
    """这份研究改了什么。看板用它做标题，不用再解析假设原文。"""
    factor = study["factor"]
    return dict(factor=factor, value=_value(study["recipe"], factor), control=_value(study["ablation"], factor))


def topic(study):
    """同一问题的判据：数据集、算法、因素、候选值和消融值都相同。"""
    factor = study["factor"]
    return digest([study["data"]["dataset"], study["recipe"]["algorithm"], factor,
                   _value(study["recipe"], factor), _value(study["ablation"], factor)])


def _reference(finding):
    """initialization 与 control_initialization 都以随机初始化为对照，其余是同批消融或变体。"""
    return "random_init" if finding["factor"] in ("initialization", "control_initialization") else "ablation"


class Importer:
    """把回传逐批写进登记。首次导入和主机上的后续同步共用，两处不会有两种归并口径。"""

    def __init__(self, book, known, *, at, nodes=()):
        self.book, self.known, self.at, self.nodes = book, known, at, nodes
        self.questions = {}
        for d in book.records["design"].values():
            if d["role"] == "network" and d["study"] in known:
                self.questions.setdefault(topic(known[d["study"]]), d["question"])

    def add(self, kind, **record):
        key = self.book.next_id(kind)
        self.book.add(dict(schema=registry.SCHEMA, kind=kind, id=key, at=self.at, record=record))
        return key

    def settle(self, execution, validity, reason, proof=None):
        self.add("status", execution=execution, line="progress", value="closed", reason="历史回传，导入前已清账", proof=proof)
        self.add("status", execution=execution, line="validity", value=validity, reason=reason, proof=None)

    def design(self, run):
        """返回该研究的设计编号。没有登记过的按历史补一份，问题按改动内容归并。"""
        found = next((k for k, d in self.book.records["design"].items() if d["study"] == run["study"]), None)
        if found:
            return found
        require(run["study"] in self.known, f"04 §4：第 {run['batch']} 批的研究本体不在 recipes/ 里")
        study = self.known[run["study"]]
        data, asked, key = study["data"], study["question"], topic(study)
        if key not in self.questions:
            # 措辞取最早一批的原文。后来各批的原文仍在各自的研究本体里。
            self.questions[key] = self.add("question", origin="history", hypothesis=asked["hypothesis"],
                                           counterexample=asked["counterexample"], stop=asked["stop"], goal="G0",
                                           nodes=self.node(study), parent=None)
        return self.add("design", origin="history", question=self.questions[key], role="network", study=run["study"],
                        recipe=digest(study["recipe"]), dataset=data["dataset"], anchor=data["anchors"][0],
                        span=data["span"], tasks=data["tasks"], seeds=study["seeds"], needs=registry.required(data["tasks"]))

    def node(self, study):
        value = _value(study["recipe"], study["factor"])
        return [n["node"] for n in self.nodes if n["factor"] == study["factor"] and digest(n["value"]) == digest(value)][:1]

    def match(self, run):
        study = self.known[run["study"]]
        require(run["seeds"] == study["seeds"] and [run["anchor"]] == study["data"]["anchors"]
                and run["dataset"] == study["data"]["dataset"] and run["factor"] == study["factor"],
                f"04 §4：第 {run['batch']} 批与研究本体不符")

    def history(self, run, *, excluded=False, identity=None):
        """没有事先登记的回传。身份缺哪项就写哪项，不补猜。"""
        design = self.design(run)
        if run["study"] in self.known:
            self.match(run)
        parts = {k: (identity or {}).get(k) for k in registry.IDENTITY}
        record = dict(origin="history", design=design, batch=run["batch"], evidence=run["evidence"], attempt=1, rerun=None,
                      missing=[k for k in registry.IDENTITY if parts[k] is None], **parts)
        same = [k for k, x in self.book.records["execution"].items()
                if self.book.identity(record) and self.book.identity(x) == self.book.identity(record)]
        if same:
            record.update(attempt=len(same)+1, rerun=dict(of=same[0], reason=registry.UNRECORDED, note="历史回传没有记录重跑原因"))
        x = self.add("execution", **record)
        self.settle(x, "defective" if excluded else "usable", "回传标为中止或缺陷" if excluded else "回传已核验", run["evidence"])
        self.findings(run, x)
        return x

    def findings(self, run, x):
        for f in run["findings"]:
            self.add("comparison", reference=_reference(f), task=f["task"], candidate=dict(execution=x, arm=f["left"]),
                     control=dict(execution=x, arm=f["right"]), attributable=f["attributable"],
                     basis=dict(kind="receipt", evidence=run["evidence"]),
                     **{m: dict(mean=f[m]["mean"], deltas=f[m]["deltas"]) for m in ("auc", "ap")})

    def tree_design(self, network, task, *, study=None, recipe=None):
        """强树对照的设计只沿用网络设计的问题、窗口和种子。同一网络设计和任务只建一份。"""
        source = self.book.records["design"][self.book.records["execution"][network]["design"]]
        same = {k: source[k] for k in ("question", "dataset", "anchor", "span", "seeds")}
        return self.add("design", origin="history", role="tree", study=study, recipe=recipe, tasks=[task], needs=[], **same)

    def quoted(self, tree, network):
        """只有文字出处的强树对照。原始回执、研究摘要和逐种子读数都没有。"""
        x = self.add("execution", origin="history", design=self.tree_design(network, tree["task"]), batch=tree["batch"],
                     implementation=None, inputs=None, environment=None, evidence=None, attempt=1, rerun=None,
                     missing=[*registry.IDENTITY, "evidence"])
        self.settle(x, "usable", "仓库文档记录已核对，原始回执未导入")
        self.add("comparison", reference="tree", task=tree["task"], attributable=True,
                 candidate=dict(execution=network, arm="candidate-"+tree["task"]), control=dict(execution=x, arm="tree"),
                 auc=dict(mean=tree["auc"], deltas=None), ap=dict(mean=tree["ap"], deltas=None),
                 basis=dict(kind="quote", path=tree["path"], text=tree["text"]))


    def routes(self, seeds):
        """历史问题按改动因素归入路线。路线已在、问题已归入的不重复写，之后的改归由研究 Agent 登记。"""
        book, ids = self.book, {}
        have = {r["title"]: k for k, r in book.records["route"].items()}
        for s in seeds:
            fields(s, "title aim parent factors")
            require(s["parent"] is None or s["parent"] in ids, "04 §4：上级路线须写在前面")
            ids[s["title"]] = have.get(s["title"]) or self.add(
                "route", origin="history", title=s["title"], aim=s["aim"], parent=ids.get(s["parent"]))
        for key, q in book.records["question"].items():
            if q["origin"] != "history" or book.route_of(key):
                continue
            studies = [self.known[d["study"]] for d in book.records["design"].values() if d["question"] == key and d["study"] in self.known]
            home = next((s for s in seeds if studies and studies[0]["factor"] in s["factors"]), None)
            if home:
                self.add("link", question=key, route=ids[home["title"]], reason="历史问题按改动因素归入")


def build(feed, known, trees=(), *, at, nodes=(), routes=(), identities=None):
    """返回登记。同样的输入和时间给出同样的字节，便于重复核对。

    强树紧跟它对照的网络批次写入，之后再来的批次只会往后编号。`identities` 只在研究主机上有，
    按回执给出实现、输入和环境摘要。公开摘录里没有这三项。
    """
    feed = public_feed.validate(feed)
    load = Importer(registry.Registry(), known, at=at, nodes=nodes)
    for tree in trees:
        fields(tree, "batch network task auc ap path text")
    left = {t["batch"]: t for t in trees}
    for run in feed["runs"]:
        x = load.history(run, excluded=run["evidence"] in feed["excluded"], identity=(identities or {}).get(run["evidence"]))
        for tree in [t for t in left.values() if t["network"] == run["batch"]]:
            load.quoted(left.pop(tree["batch"]), x)
    require(not left, f"04 §4：强树批次 {sorted(left)} 找不到对应的网络批次")
    load.routes(routes)
    return load.book


def gaps(book):
    """导入后仍说不清的地方，逐项列出，交给有原始归档的一侧补。"""
    runs = book.records["execution"]
    numbers = sorted(x["batch"] for x in runs.values() if x["batch"] is not None)
    groups, keys = {}, {id(x): k for k, x in runs.items()}
    for x in runs.values():
        if x["evidence"]:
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
            # 首次之后的每次执行都有重跑原因，才算说清楚。
            if all(x["rerun"] and x["rerun"]["reason"] != registry.UNRECORDED or book.causes.get(keys[id(x)]) for x in items[1:]):
                continue
            repeats.append(dict(design=d, batches=[x["batch"] for x in items], identical=len(same) == 1))
    return dict(absent_batches=[n for n in range(numbers[0], numbers[-1]+1) if n not in numbers] if numbers else [],
                unexplained_repeats=repeats,
                quoted_only=[x["batch"] for x in runs.values() if "evidence" in x["missing"] and book.validity[keys[id(x)]] == "usable"])


def history(code):
    doc = read(code/HISTORY)
    fields(doc, "schema note nodes routes trees")
    for node in doc["nodes"]:
        fields(node, "factor value node")
    return doc


def from_feed(feed, code, *, identities=None):
    """由公开摘录建出历史登记，并逐字核对引述。登记时间取摘录的同步时间，重复导入得到同样的链。"""
    past = history(code)
    at = datetime.fromtimestamp(feed["at"], timezone.utc).isoformat()
    book = build(feed, studies(code), past["trees"], at=at, nodes=past["nodes"], routes=past["routes"],
                 identities=identities)
    registry.check_quotes(book, code)
    return book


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
        book = from_feed(latest["research"], code)
        out.mkdir(parents=True, exist_ok=True)
        registry.write(out, book)
        require(registry.load(out).view() == book.view(), "04 §4：写入后重读的登记不一致")
    except Blocked as exc:
        parser.exit(1, f"{exc}\n")
    print(json.dumps(dict(counts=book.view()["counts"], gaps=gaps(book)), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
