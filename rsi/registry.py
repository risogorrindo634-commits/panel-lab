"""04 §4、07 §5.4。统一研究登记：路线、问题、设计、步骤、执行、比较、决定、路线结论，加上执行的状态事件。

    python3 -m rsi.registry <登记目录>            # 核对整条链并输出汇总
    python3 -m rsi.registry <登记目录> --code .   # 同时逐字核对引述的原文

登记不是执行凭据，也不替代签名回执、账本和评测器。它只把已有证据用编号连起来，
看板、计划和选题从 `view` 推导，不另写状态。格式说明见 doc/algorithms/registry.md。

- 只追加。已写的页不改，状态变化另写一页，结论用新决定取代旧决定。
- 比较里的读数从回执搬运，本模块只核对种子数、均值与方向，不另算指标（护栏 3）。
- 目标层级由 `ladder` 按 `rsi.goals` 的口径推导，只到训练内，不作正式判定。
- 历史记录缺的身份写进 `missing`，不补猜。

放在 rsi/ 的理由同 `rsi.workspace`：tools/ 计入交付源码摘要，改一行就会让冻结计划和既有回执失配。
"""
import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import re

from rsi import goals, snapshot
from rsi.schema import Blocked, digest, fields, number, plain, require, words

SCHEMA = "research-registry-v1"
#: 编号前缀。每种记录各自从 1 连续编号，编号不复用。
PREFIX = dict(question="Q", design="D", execution="X", comparison="C", decision="V", status="S",
              route="R", link="L", verdict="W", step="P", place="N")
FIELDS = dict(
    question="origin hypothesis counterexample stop goal nodes parent",
    design="origin question role study recipe dataset anchor span tasks seeds needs",
    execution="origin design batch implementation inputs environment evidence attempt rerun missing",
    comparison="reference task candidate control auc ap attributable basis",
    decision="question basis outcome goal text scope next supersedes author",
    status="execution line value reason proof",
    route="origin title aim parent",
    link="question route reason",
    verdict="route dataset state cause text next basis supersedes author",
    step="design after title reason supersedes author",
    place="question nodes reason",
)
#: 参照系沿用 rsi.goals。supervised 是充分训练的同结构模型，单独显示，不改写 G0（负责人 2026-12-25 同意）。
CONTROLS = (*goals.REFERENCES, "supervised")
ORIGINS = ("registered", "history")
#: 只有独立签收与中止通报，没有执行回传。仅用于标记中止，不能转成正常执行。
STOP_NOTICE = "stop_notice"
ROLES = ("network", "tree")
IDENTITY = ("implementation", "inputs", "environment")
#: 相同执行默认拒绝，写明下列原因之一才放行（负责人 2026-12-25 同意）。
RERUNS = ("replay", "recovery", "stability")
#: 历史回传里身份相同、又没有留下原因的重复。只有历史导入能用，新执行必须写明原因。
UNRECORDED = "unrecorded"
#: 事后查明的历史重跑原因，用状态事件补记，不改原页。implementation 指交付实现变化后重跑。
CAUSES = (*RERUNS, "implementation")
#: 批次中止或失败的原因：技术故障、优先级让位、查过但没有留下记录。
HALTS = ("technical", "priority", UNRECORDED)
#: 主任务。同输入强树只在它上面做（04 §3，`rsi.same_input`）。
PRIMARY = "drop_50"
PROGRESS = ("frozen", "accepted", "running", "returned", "closed")
ENDED = ("closed", "failed", "stopped")
VALIDITY = ("pending", "usable", "incomparable", "defective")
#: 效力只能变严。修好的结果另起一次执行，不把旧件改回可用。
VALID_NEXT = dict(pending=("usable", "incomparable", "defective"), usable=("incomparable", "defective"),
                  incomparable=("defective",), defective=())
OUTCOMES = ("open", "support", "oppose", "insufficient", "pause")
AUTHORS = ("agent", "owner")
#: 路线在一个数据集上的去向：走通、进行中、搁置、终止。只说训练内，跨期和锁定由评测器判定。
STATES = ("works", "active", "pause", "stop")
#: 搁置或终止的原因：效果被否定、证据不足、技术故障、优先级让位（负责人 2026-12-26 同意）。
STOPS = ("refuted", "insufficient", "technical", "priority")


def required(tasks):
    """每份网络设计至少要有的对照：每个任务对匹配随机初始化，主任务对同输入强树。

    执行端在 `launcher/admission.py` 独立写了同一条规则，两处由测试对账。
    """
    needs = [dict(reference="random_init", task=t) for t in tasks]
    return needs + ([dict(reference="tree", task=PRIMARY)] if PRIMARY in tasks else [])


def _sha(value, what):
    require(type(value) is str and re.fullmatch("[0-9a-f]{64}", value), f"04 §4：{what}须为 64 位小写摘要")


def _text(value, what):
    require(type(value) is str and value.strip(), f"04 §4：{what}不能为空")


#: 登记的说明文字会公开。绝对路径、网址、IP 地址、邮箱和 HTML 标签一律不收。
PRIVATE = re.compile(r"(?:^|[\s（(：:\"'`])[~/][\w.-]+/|[A-Za-z]:\\|\w+://|\b\d{1,3}(?:\.\d{1,3}){3}\b|[<>&]|\w@\w")


def public_text(value, limit=600):
    require(type(value) is str and value.strip() and len(value) <= limit and not PRIVATE.search(value),
            "07 §5.4：登记说明会公开，不能为空，不能含路径、网址、邮箱或标签，也不能超过 600 字")
    return value


def _choice(value, allowed, what):
    require(type(value) is str and value in allowed, f"04 §4：{what}只认 {tuple(allowed)}")


def _distinct(value, what):
    require(type(value) is list and value and len({digest(v) for v in value}) == len(value),
            f"04 §4：{what}为空或重复")


def _when(value):
    try:
        ok = datetime.fromisoformat(value).utcoffset() is not None
    except (TypeError, ValueError):
        ok = False
    require(ok, "04 §4：登记时间须带时区")


def direction(deltas):
    """逐种子差值的方向，与公开摘录同名。持平不算提高。"""
    signs = {(d > 0) - (d < 0) for d in deltas}
    return {frozenset({1}): "positive", frozenset({-1}): "negative", frozenset({0}): "flat"}.get(frozenset(signs), "mixed")


class Registry:
    """按顺序重放登记页。每加一页都用同一套规则核对，写入和读取不会有两种口径。"""

    def __init__(self, rows=()):
        self.records = {kind: {} for kind in PREFIX}
        self.progress, self.validity, self.causes = {}, {}, {}
        self.rows = []
        for row in rows:
            self.add(row)

    def next_id(self, kind):
        return f"{PREFIX[kind]}-{len(self.records[kind]) + 1:04}"

    def get(self, kind, key):
        require(type(key) is str and key in self.records[kind], f"04 §4：引用了没有登记的{PREFIX[kind]}编号 {key}")
        return self.records[kind][key]

    def add(self, row):
        body = {k: v for k, v in row.items() if k != "previous"}
        fields(body, "schema kind id at record")
        require(body["schema"] == SCHEMA, "04 §4：登记格式版本不识别")
        _choice(body["kind"], PREFIX, "记录种类")
        _when(body["at"])
        kind, record = body["kind"], body["record"]
        require(body["id"] == self.next_id(kind), f"04 §4：编号不连续，应为 {self.next_id(kind)}")
        fields(record, FIELDS[kind])
        getattr(self, "_" + kind)(record)
        self.records[kind][body["id"]] = record
        if kind == "execution":
            # 历史执行直接从回执导入，进度仍须用状态事件写出，不默认已清账。
            self.progress[body["id"]], self.validity[body["id"]] = "frozen", "pending"
        elif kind == "status":
            dict(progress=self.progress, validity=self.validity, cause=self.causes)[record["line"]][record["execution"]] = record["value"]
        self.rows.append(row)

    def _question(self, r):
        _choice(r["origin"], ORIGINS, "来源")
        for key, what in (("hypothesis", "假设"), ("counterexample", "反例"), ("stop", "停止条件")):
            _text(r[key], what)
        _choice(r["goal"], [s.key for s in goals.STAGES], "目标层级")
        words(r["nodes"])
        if r["parent"] is not None:
            self.get("question", r["parent"])

    def _design(self, r):
        _choice(r["origin"], ORIGINS, "来源")
        _choice(r["role"], ROLES, "设计角色")
        self.get("question", r["question"])
        for key in ("study", "recipe"):
            # 只有历史记录可以缺。缺了就无法核对重复，view 会标明。
            require(r[key] is not None or r["origin"] == "history", f"04 §4：新设计必须有 {key} 摘要")
            if r[key] is not None:
                _sha(r[key], key)
        _text(r["dataset"], "数据集")
        number(r["anchor"], integer=True)
        number(r["span"], integer=True, minimum=1)
        words(r["tasks"])
        _distinct(r["tasks"], "任务")
        _distinct(r["seeds"], "种子")
        for seed in r["seeds"]:
            number(seed, integer=True)
        require(type(r["needs"]) is list, "04 §4：必需对照须为列表")
        for need in r["needs"]:
            fields(need, "reference task")
            _choice(need["reference"], CONTROLS, "对照类型")
            _choice(need["task"], r["tasks"], "对照任务")
        require(len({digest(n) for n in r["needs"]}) == len(r["needs"]), "04 §4：必需对照重复")
        require(r["needs"] or r["role"] == "tree", "04 §4：网络设计须先列出必需的对照")
        absent = [n for n in required(r["tasks"]) if n not in r["needs"]] if r["role"] == "network" else []
        require(r["origin"] == "history" or not absent, f"04 §3：设计缺少必需的对照 {absent}", "MISSING_CONTROL")
        # 同一研究摘要只能有一份设计，否则一份回传会被两个问题各计一次。
        require(r["study"] is None or all(d["study"] != r["study"] for d in self.records["design"].values()),
                "04 §4：该研究已经登记过设计，重跑请登记新的执行", "DUPLICATE")

    def identity(self, r):
        """设计、实现、输入、环境四项。缺任何一项都给 None，不能当成相同或不同。"""
        study = self.records["design"][r["design"]]["study"]
        parts = [study, *(r[k] for k in IDENTITY)]
        return None if None in parts else digest(parts)

    def _execution(self, r):
        _choice(r["origin"], (*ORIGINS, STOP_NOTICE), "来源")
        design = self.get("design", r["design"])
        if r["batch"] is not None:
            number(r["batch"], integer=True)
            # 只有文字出处的批次后来找到原始回执时，另登记一次执行来取代它。
            require(all(x["batch"] != r["batch"] or x["evidence"] is None and r["evidence"] is not None
                        and self.validity[k] == "incomparable" for k, x in self.records["execution"].items()),
                    "04 §4：批次号已登记", "DUPLICATE")
        absent = [k for k in (*IDENTITY, "evidence") if r[k] is None]
        for key in (*IDENTITY, "evidence"):
            if r[key] is not None:
                _sha(r[key], key)
        if r["origin"] == STOP_NOTICE:
            # 签收件只有实现摘要。不能虚构输入和环境，也不能把新设计当历史执行。
            require(design["origin"] == "registered" and design["role"] == "network" and r["batch"] is not None
                    and absent == r["missing"] == ["inputs", "environment", "evidence"]
                    and type(r["attempt"]) is int and r["attempt"] == 1 and r["rerun"] is None,
                    "04 §4：中止通报只能关联已登记设计和签收批次，不得携带结果")
            return
        # 新执行在回传前还没有证据摘要，由 closed 状态的 proof 补上。身份三项任何时候都不能缺。
        require(r["origin"] == "history" or not set(absent) & set(IDENTITY), "04 §4：新执行必须写明实现、输入和环境")
        require(r["missing"] == (absent if r["origin"] == "history" else []), "04 §4：历史缺项须逐项写进 missing")
        require(r["evidence"] is None or all(x["evidence"] != r["evidence"] for x in self.records["execution"].values()),
                "03 §1.1：同一份回执不能登记两次", "DUPLICATE")
        key = self.identity(r)
        same = [k for k, x in self.records["execution"].items() if key is not None and self.identity(x) == key]
        require(number(r["attempt"], integer=True, minimum=1) == len(same) + 1 or key is None,
                f"04 §4：相同执行的次数应为 {len(same) + 1}")
        if r["rerun"] is None:
            require(not same, f"03 §4.2：与 {same} 的设计、实现、输入、环境都相同，须写明重跑原因", "DUPLICATE")
        else:
            fields(r["rerun"], "of reason note")
            _choice(r["rerun"]["reason"], (*RERUNS, UNRECORDED) if r["origin"] == "history" else RERUNS, "重跑原因")
            _text(r["rerun"]["note"], "重跑说明")
            earlier = self.get("execution", r["rerun"]["of"])
            require(earlier["design"] == r["design"], "04 §4：重跑须指向同一设计的执行")
            require(not same or r["rerun"]["of"] in same, "04 §4：重跑须指向身份相同的执行")
        require(design["origin"] == "history" or r["origin"] == "registered", "04 §4：新设计不能登记历史执行")

    def _status(self, r):
        execution = self.get("execution", r["execution"])
        _choice(r["line"], ("progress", "validity", "cause"), "状态线")
        _text(r["reason"], "状态原因")
        if r["proof"] is not None:
            _sha(r["proof"], "状态凭据")
        if execution["origin"] == STOP_NOTICE:
            # 登记为中止以后，还可以补写一次中止原因。原因只是说明，不带来任何结果。
            told = r["line"] == "cause" and self.progress[r["execution"]] == "stopped"
            require(told or r["line"] == "progress" and r["value"] == "stopped" and r["proof"] is not None,
                    "03 §1.1：中止通报只能附凭据登记中止，不能转成执行结果")
        if r["line"] == "cause":
            require(r["execution"] not in self.causes, "04 §4：原因已经补记")
            if self.progress[r["execution"]] in ("failed", "stopped"):
                _choice(r["value"], HALTS, "中止原因")
                return
            _choice(r["value"], CAUSES, "重跑原因")
            require(execution["origin"] == "history", "04 §4：新执行的重跑原因在开票据时写明，不能事后补记")
            return
        if r["line"] == "validity":
            _choice(r["value"], VALIDITY, "证据效力")
            old = self.validity[r["execution"]]
            require(r["value"] in VALID_NEXT[old], f"04 §4：证据效力不能从 {old} 变为 {r['value']}")
            require(r["value"] != "usable" or self.progress[r["execution"]] == "closed", "03 §4.2：未清账的结果不能标为可用")
            return
        _choice(r["value"], (*PROGRESS, "failed", "stopped"), "执行进度")
        old = self.progress[r["execution"]]
        require(old not in ENDED, f"04 §4：执行已结束（{old}），不能改写")
        # 历史导入可以跳过没有留下记录的中间状态，新执行逐级前进。失败和中止可以从任何未结束状态进入。
        if r["value"] in PROGRESS:
            step = PROGRESS.index(r["value"]) - PROGRESS.index(old)
            require(step == 1 or step > 1 and execution["origin"] == "history",
                    f"04 §4：执行进度不能从 {old} 变为 {r['value']}")
        require(r["proof"] is not None or execution["origin"] == "history" or r["value"] == "running",
                "03 §1.1：签收、回传、清账、失败和中止须附执行端凭据")

    def _step(self, r):
        """这份设计从哪一步来、为什么走这一步。没有前一步的写空，表示新起点。"""
        own = self.get("design", r["design"])
        require(own["role"] == "network", "04 §4：只有网络设计有来历，强树是对照")
        _text(r["reason"], "走这一步的理由")
        if r["title"] is not None:
            _text(r["title"], "这一步的名称")
        _choice(r["author"], AUTHORS, "决定人")
        head = self.step_of(r["design"])
        require(r["supersedes"] == head, f"04 §4：须取代当前来历 {head}，不能另立一条")
        if r["after"] is not None:
            last = self.get("design", r["after"])
            order = list(self.records["design"])
            require(last["role"] == "network" and order.index(r["after"]) < order.index(r["design"]), "04 §4：前一步须是更早登记的网络设计")
            require(last["recipe"] is None or (last["dataset"], last["recipe"]) != (own["dataset"], own["recipe"]),
                    "04 §4：配方相同是对同一步的复验，不是下一步")

    def step_of(self, design):
        return next((k for k, s in reversed(self.records["step"].items()) if s["design"] == design), None)

    def _route(self, r):
        _choice(r["origin"], ORIGINS, "来源")
        for key, what in (("title", "路线名称"), ("aim", "路线目标")):
            _text(r[key], what)
        require(all(x["title"] != r["title"] for x in self.records["route"].values()), "04 §4：同名路线已登记", "DUPLICATE")
        if r["parent"] is not None:
            self.get("route", r["parent"])

    def _link(self, r):
        """问题归入哪条路线。改归另写一条，最近一条有效，问题本身不改。"""
        self.get("question", r["question"])
        self.get("route", r["route"])
        _text(r["reason"], "归入理由")
        require(self.route_of(r["question"]) != r["route"], "04 §4：问题已在这条路线里", "DUPLICATE")

    def route_of(self, question):
        return next((x["route"] for x in reversed(self.records["link"].values()) if x["question"] == question), None)

    def _place(self, r):
        """问题对应算法地图上的哪些节点。最近一条有效，立项时写的不改。查过确实没有对应节点的写空。"""
        self.get("question", r["question"])
        words(r["nodes"])
        _text(r["reason"], "对应理由")

    def placed(self, question):
        """（当前节点, 是否已经交代过）。"""
        last = next((x for x in reversed(self.records["place"].values()) if x["question"] == question), None)
        nodes = (last or self.records["question"][question])["nodes"]
        return nodes, bool(nodes or last)

    def under(self, route):
        """这条路线连同各级分支的问题。"""
        family = {route}
        for key, r in self.records["route"].items():   # 上级必须先登记，按顺序走一遍即可
            if r["parent"] in family:
                family.add(key)
        return [q for q in self.records["question"] if self.route_of(q) in family]

    def datasets(self, questions):
        return sorted({d["dataset"] for d in self.records["design"].values() if d["question"] in questions})

    def verdict_head(self, route, dataset):
        return next((k for k, v in reversed(self.records["verdict"].items())
                     if (v["route"], v["dataset"]) == (route, dataset)), None)

    def _stale(self, question):
        head = self.records["decision"].get(self.head(question))
        return bool(head) and not all(self.usable(k) for k in head["basis"])

    def _verdict(self, r):
        """路线结论只能引用当前有效的问题结论。程序只拦明显矛盾，不替研究者下结论。"""
        self.get("route", r["route"])
        questions = self.under(r["route"])
        _choice(r["dataset"], self.datasets(questions), "数据集")
        _choice(r["state"], STATES, "路线去向")
        _choice(r["author"], AUTHORS, "决定人")
        for key, what in (("text", "路线结论说明"), ("next", "下一步")):
            _text(r[key], what)
        head = self.verdict_head(r["route"], r["dataset"])
        require(r["supersedes"] == head, f"04 §4：须取代当前路线结论 {head}，不能另立一条")
        if r["state"] in ("pause", "stop"):
            _choice(r["cause"], STOPS, "终止原因")
            require(r["state"] == "pause" or r["cause"] != "technical", "04 §4：技术故障不能说明路线走不通，只能搁置")
        else:
            require(r["cause"] is None, "04 §4：走通和进行中不写终止原因")
        require(type(r["basis"]) is list and len(set(map(str, r["basis"]))) == len(r["basis"]), "04 §4：依据重复")
        found = [self.get("decision", k) for k in r["basis"]]
        for key, v in zip(r["basis"], found):
            require(v["question"] in questions, f"04 §4：{key} 不属于这条路线")
            require(self.head(v["question"]) == key and not self._stale(v["question"]), f"04 §4：{key} 已被取代或待复核，不能充当依据")
            require(r["dataset"] in self.datasets([v["question"]]), f"04 §4：{key} 的问题没有在 {r['dataset']} 上做过")
        outcomes = {v["outcome"] for v in found}
        require(found or r["state"] == "active" or r["state"] == "pause" and r["cause"] in ("technical", "priority"),
                "04 §4：走通、终止和因证据搁置的路线须引用问题结论")
        if r["cause"] in ("refuted", "insufficient"):
            want = dict(refuted="oppose", insufficient="insufficient")[r["cause"]]
            require(want in outcomes, f"04 §4：引用的问题结论里没有 {want}，与终止原因不符")
        if r["state"] == "works":
            stable = any(x["dataset"] == r["dataset"] and x["task"] == PRIMARY and x["result"] == "reached"
                         and x["confirmation"] == goals.REPLICATED for v in found for x in self.ladder(v["question"]))
            require(stable or "support" in outcomes, "04 §4：没有支持的问题结论，也没有稳定复验，不能记为走通")

    def routes(self):
        """每条路线的问题和各数据集上的当前结论。没有结论的给空，由页面显示为进行中。"""
        rows = []
        for key, r in self.records["route"].items():
            current = {}
            for dataset in self.datasets(self.under(key)):
                head = self.verdict_head(key, dataset)
                if head:
                    basis = [self.records["decision"][k] for k in self.records["verdict"][head]["basis"]]
                    moved = any(self.head(v["question"]) != k or self._stale(v["question"])
                                for k, v in zip(self.records["verdict"][head]["basis"], basis))
                    current[dataset] = dict(verdict=head, status="needs_review" if moved else self.records["verdict"][head]["state"])
            rows.append(dict(id=key, origin=r["origin"], title=r["title"], aim=r["aim"], parent=r["parent"],
                             questions=[q for q in self.records["question"] if self.route_of(q) == key], current=current))
        return rows

    def _side(self, side, what):
        fields(side, "execution arm")
        _text(side["arm"], what + "臂")
        execution = self.get("execution", side["execution"])
        require(self.progress[side["execution"]] == "closed", f"03 §4.2：{what}尚未清账，不能登记比较")
        return execution, self.records["design"][execution["design"]]

    def _comparison(self, r):
        _choice(r["reference"], CONTROLS, "对照类型")
        left, design = self._side(r["candidate"], "候选")
        right, other = self._side(r["control"], "对照")
        require(design["role"] == "network", "04 §2：候选必须是神经网络")
        # 强树可以是独立批次，也可以和网络在同一张任务图里训练。同图时用臂名区分。
        inside = r["control"]["execution"] == r["candidate"]["execution"] and r["control"]["arm"].startswith("tree-")
        reuse = isinstance(r["basis"], dict) and r["basis"].get("kind") == "reuse"
        require((r["reference"] == "tree") == (other["role"] == "tree" or inside or reuse), "04 §3：对照类型与对照执行不符")
        require(r["candidate"] != r["control"], "04 §4：候选和对照不能是同一臂")
        for key, what in (("dataset", "数据集"), ("anchor", "窗口"), ("span", "预测期")):
            require(design[key] == other[key], f"04 §3：候选与对照的{what}不同")
        require(sorted(design["seeds"]) == sorted(other["seeds"]), "04 §3：候选与对照的种子不同")
        require(r["task"] in design["tasks"] and r["task"] in other["tasks"], "04 §3：任务不在双方设计内")
        require(type(r["attributable"]) is bool, "04 §4：可归因须为布尔值")
        basis = r["basis"]
        require(type(basis) is dict and basis.get("kind") in ("receipt", "quote", "reuse"), "04 §4：比较须引用回执或原文")
        if reuse:
            # 只能复用已核验的同一棵树，不能把另一个网络臂、文字引述或二次转引当成树。
            fields(basis, "kind original evidence")
            src = self.get("comparison", basis["original"])
            origin = self.get("execution", src["candidate"]["execution"])
            require(src["basis"]["kind"] == "receipt" and src["reference"] == "tree" and self.usable(basis["original"])
                    and r["attributable"] and design["seeds"] == other["seeds"]
                    and src["task"] == r["task"] == PRIMARY and src["control"] == r["control"]
                    and src["candidate"]["arm"] == r["candidate"]["arm"] == "candidate-" + PRIMARY
                    and r["candidate"]["execution"] not in (src["candidate"]["execution"], src["control"]["execution"])
                    and left["evidence"] and basis["evidence"] == right["evidence"] == src["basis"]["evidence"]
                    and right["evidence"] and all(left[k] == right[k] == origin[k] and left[k] for k in ("inputs", "environment"))
                    and self.validity[r["candidate"]["execution"]] == "usable"
                    and any(c["reference"] == "random_init" and c["task"] == PRIMARY and c["candidate"] == r["candidate"]
                            and c["basis"]["kind"] == "receipt" and self.usable(k)
                            for k, c in self.records["comparison"].items())
                    and not any(c["reference"] == "tree" and c["task"] == PRIMARY and c["candidate"] == r["candidate"]
                                for c in self.records["comparison"].values()),
                    "04 §3：复用须指向已有原始强树、同输入环境且候选尚无强树对照")
        elif basis["kind"] == "receipt":
            fields(basis, "kind evidence")
            known = {x["evidence"] for x in (left, right)}
            known |= {s["proof"] for s in self.records["status"].values()
                      if s["execution"] in (r["candidate"]["execution"], r["control"]["execution"])
                      and s["value"] in ("returned", "closed")}
            require(basis["evidence"] is not None and basis["evidence"] in known, "03 §1.1：比较引用的回执不属于这两次执行")
        else:
            fields(basis, "kind path text")
            _text(basis["path"], "原文路径")
            _text(basis["text"], "原文")
            require({left["origin"], right["origin"]} == {"history"}, "04 §4：新结果只能引用回执，不能引用文字")
        for metric in ("auc", "ap"):
            self._effect(r[metric], len(design["seeds"]), basis)
        key = [r[k] for k in ("reference", "task", "candidate", "control")]
        require(all([c[k] for k in ("reference", "task", "candidate", "control")] != key
                    for c in self.records["comparison"].values()), "04 §4：同一比较已登记", "DUPLICATE")

    @staticmethod
    def _effect(effect, seeds, basis):
        fields(effect, "mean deltas")
        mean, deltas = number(effect["mean"], minimum=-1), effect["deltas"]
        if deltas is None:
            # 历史文档只留下均值。读数必须在引述的原文里逐字找到，方向按未知处理。
            require(basis["kind"] == "quote", "04 §4：回执比较必须给出逐种子差值")
            require(any(f"{sign}{abs(mean):.6f}" in basis["text"] for sign in (("−", "-") if mean < 0 else ("+",))),
                    "04 §4：引述的原文里找不到这个读数")
            return
        require(type(deltas) is list and len(deltas) == seeds, "04 §3：逐种子差值缺项或多项")
        for delta in deltas:
            number(delta, minimum=-1)
        require(abs(sum(deltas)/seeds - mean) <= 1e-9, "04 §4：均值与逐种子差值不符")

    def usable(self, key):
        """比较两侧的执行都可用、且可归因，才能充当依据。"""
        c = self.records["comparison"][key]
        return (c["attributable"] and all(self.validity[c[s]["execution"]] == "usable" for s in ("candidate", "control"))
                and (c["basis"]["kind"] != "reuse" or self.usable(c["basis"]["original"])))

    def question_of(self, key):
        side = self.records["comparison"][key]["candidate"]["execution"]
        return self.records["design"][self.records["execution"][side]["design"]]["question"]

    def head(self, question):
        """当前有效的决定。每条新决定必须取代它，所以至多一条。"""
        return next((k for k, v in reversed(self.records["decision"].items()) if v["question"] == question), None)

    def _decision(self, r):
        self.get("question", r["question"])
        _choice(r["outcome"], OUTCOMES, "结论")
        _choice(r["author"], AUTHORS, "决定人")
        for key, what in (("text", "结论说明"), ("scope", "适用范围"), ("next", "下一步")):
            _text(r[key], what)
        require(r["supersedes"] == self.head(r["question"]), f"04 §4：须取代当前决定 {self.head(r['question'])}，不能另立一条")
        require(type(r["basis"]) is list and len(set(map(str, r["basis"]))) == len(r["basis"]), "04 §4：依据重复")
        for key in r["basis"]:
            self.get("comparison", key)
            require(self.question_of(key) == r["question"], f"04 §4：{key} 不属于这个问题")
            require(self.usable(key), f"04 §4：{key} 的证据不可用，不能充当依据")
        found = [self.records["comparison"][k]["auc"] for k in r["basis"]]
        if r["outcome"] in ("support", "oppose"):
            require(found, "04 §4：支持或反对须引用比较")
        # 只核对明显矛盾，不替研究者下结论。只有均值的历史读数按均值方向核对。
        if r["outcome"] == "support":
            require(all(direction(e["deltas"] or [e["mean"]]) == "positive" for e in found), "04 §4：依据里有未提高的比较，不能记为支持")
        if r["outcome"] == "oppose":
            require(any(direction(e["deltas"] or [e["mean"]]) != "positive" for e in found), "04 §4：依据全部提高，不能记为反对")
        if r["goal"] is not None:
            # 目标层级变更由负责人确认（2026-12-25 同意），而且只能确认程序推导出的结果。
            fields(r["goal"], "key task result")
            require(r["author"] == "owner", "00 §4：目标层级只能由负责人确认", "POLICY_BLOCKED")
            derived = {(x["goal"], x["task"]): x["result"] for x in self.ladder(r["question"])}
            require(derived.get((r["goal"]["key"], r["goal"]["task"])) == r["goal"]["result"],
                    "04 §4：与程序推导的目标层级不符")

    def ladder(self, question):
        """逐任务推导 G0–G5。口径取自 rsi.goals：每个窗口都够到才算，缺对照与未达到分开。

        同一窗口有多次执行时取最低的一次，不挑好的。同一研究的重跑不增加批次数。
        不同配方不合并。一个问题下有多份配方时逐份给出。
        均值够到但有种子没够到时，`seeds` 记 mixed，证据强度最多算初步观察，不写成稳定复验。
        """
        groups = {}
        for d in self.records["design"].values():
            if d["question"] == question and d["role"] == "network":
                for task in d["tasks"]:
                    groups.setdefault((d["dataset"], d["recipe"], task), []).append(d)
        rows = []
        for (dataset, recipe, task), designs in groups.items():
            for stage in goals.STAGES:
                if stage.formal:
                    continue   # 最终挑战只由 evaluator/ 判定，这里不给状态。
                found = [(k, c, self._design_of(c)) for k, c in self.records["comparison"].items()
                         if c["reference"] == stage.reference and c["task"] == task and self.usable(k)
                         and self._design_of(c) in designs and self._primary(c)]
                rows.append(dict(goal=stage.key, dataset=dataset, recipe=recipe, task=task,
                                 **self._stage(stage, found, {d["anchor"] for d in designs})))
        return rows

    def _design_of(self, comparison):
        return self.records["design"][self.records["execution"][comparison["candidate"]["execution"]]["design"]]

    @staticmethod
    def _primary(comparison):
        """只看预登记主候选。变体的读数照样登记，但不能事后替换主候选。"""
        return comparison["candidate"]["arm"].startswith("candidate")

    @staticmethod
    def _stage(stage, found, anchors):
        windows = {}
        for _, c, d in found:
            windows[d["anchor"]] = min(windows.get(d["anchor"], 1.0), c["auc"]["mean"])
        missing = sorted(anchors - set(windows))
        row = dict(windows={str(k): v for k, v in sorted(windows.items())}, missing_windows=missing,
                   comparisons=[k for k, _, _ in found], confirmation=None, seeds=None,
                   quoted=any(c["basis"]["kind"] == "quote" for _, c, _ in found))
        if not windows:
            return dict(row, result="missing_control")
        if not all(goals.meets(v, stage) for v in windows.values()):
            return dict(row, result="not_reached")
        if missing:
            return dict(row, result="incomplete")
        # 预测期重叠的窗口只算一个，避免把同一段未来当成两次复验。
        periods, last = 0, None
        for _, d in sorted(((d["anchor"], d) for _, _, d in found), key=lambda x: x[0]):
            if last is None or d["anchor"] - last >= d["span"]:
                periods, last = periods + 1, d["anchor"]
        batches = len({(d["study"], d["anchor"], tuple(d["seeds"])) for _, _, d in found})
        deltas = [c["auc"]["deltas"] for _, c, _ in found]
        # 只有均值的历史引述看不到逐种子方向，按未知处理，同样不能算稳定。
        seeds = "unknown" if None in deltas else "agree" if all(goals.meets(v, stage) for one in deltas for v in one) else "mixed"
        level = goals.confirmation(batches=batches, periods=periods) if seeds == "agree" else goals.OBSERVED
        return dict(row, result="reached", seeds=seeds, confirmation=level)

    def view(self):
        """看板和计划的唯一来源。全部由登记推导，不读任何手填状态。"""
        questions = []
        for key, q in self.records["question"].items():
            designs = {k: d for k, d in self.records["design"].items() if d["question"] == key}
            runs = {k: x for k, x in self.records["execution"].items() if x["design"] in designs}
            pairs = [k for k in self.records["comparison"] if self.question_of(k) == key]
            head = self.head(key)
            decision = self.records["decision"].get(head)
            stale = self._stale(key)
            judged = {k for v in self.records["decision"].values() if v["question"] == key for k in v["basis"]}
            # 有可用结果才谈得上缺对照。在途、中止和还没执行的设计另有状态，不混进来。
            settled = {x["design"] for k, x in runs.items() if self.validity[k] == "usable"}
            absent = [dict(design=k, **need) for k, d in designs.items() if k in settled for need in d["needs"]
                      if not any(self.usable(c) and self._design_of(self.records["comparison"][c]) is d
                                 and all(self.records["comparison"][c][f] == need[f] for f in ("reference", "task"))
                                 for c in pairs)]
            confirmed = {digest(v["goal"]): k for k, v in self.records["decision"].items()
                         if v["question"] == key and v["goal"] and all(self.usable(c) for c in v["basis"])}
            ladder = [dict(x, confirmed_by=confirmed.get(digest(dict(key=x["goal"], task=x["task"], result=x["result"]))))
                      for x in self.ladder(key)]
            questions.append(dict(
                id=key, hypothesis=q["hypothesis"], goal=q["goal"], parent=q["parent"], nodes=self.placed(key)[0],
                status="needs_review" if stale else decision["outcome"] if decision else "open", decision=head,
                designs=list(designs), missing_controls=absent, ladder=ladder,
                undecided=[c for c in pairs if self.usable(c) and c not in judged],
                executions=[dict(id=k, batch=x["batch"], progress=self.progress[k], validity=self.validity[k],
                                 attempt=x["attempt"], rerun=x["rerun"], missing=x["missing"],
                                 cause=self.causes.get(k),
                                 identity="known" if self.identity(x) else "unknown") for k, x in runs.items()]))
        return dict(schema=SCHEMA, scope="train_holdout", registrable=False,
                    counts=dict(Counter(r["kind"] for r in self.rows)), questions=questions, routes=self.routes())


def load(folder):
    """读整条链并逐页重放。任何一页损坏、缺页或违反规则都整体拒绝。"""
    return Registry(snapshot.chain(plain(folder), "研究登记"))


def append(folder, kind, record, *, at=None):
    """核对后独占写入下一页，返回编号。并发写到同一页时报冲突，由调用方重读再试。"""
    book = load(folder)
    _choice(kind, PREFIX, "记录种类")
    body = dict(schema=SCHEMA, kind=kind, id=book.next_id(kind), at=at or snapshot.now(), record=record)
    rows = list(book.rows)
    book.add(body)
    snapshot.append(plain(folder), rows, body)
    return body["id"]


def write(folder, book):
    """把已核对的整份登记写进空目录。逐页调用 append 会每页重放全链，历史导入用不起。"""
    folder = plain(folder)
    require(not any(folder.glob("*.json")), "04 §4：登记目录已有内容")
    rows = []
    for row in book.rows:
        rows.append(snapshot.append(folder, rows, {k: v for k, v in row.items() if k != "previous"}))


def check_quotes(book, code):
    """引述必须在仓库原文里逐字存在。路径只从登记来，不允许离开仓库。"""
    root = plain(code)
    for key, c in book.records["comparison"].items():
        if c["basis"]["kind"] == "quote":
            path = plain(root / c["basis"]["path"])
            require(path.is_relative_to(root) and path.is_file(), f"04 §4：{key} 引用的原文不存在")
            require(c["basis"]["text"] in path.read_text(encoding="utf-8"), f"04 §4：{key} 的引述与原文不符")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--code", type=Path, help="仓库根目录，给出时逐字核对引述")
    args = parser.parse_args(argv)
    try:
        require(args.folder.is_dir(), "04 §4：登记目录不存在")
        book = load(args.folder.absolute())
        if args.code:
            check_quotes(book, args.code.resolve())
    except Blocked as exc:
        parser.exit(1, f"{exc}\n")
    print(json.dumps(book.view(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
