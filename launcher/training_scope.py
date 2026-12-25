"""00§5.3、01§2.1、§8：独立开发分支起草。只接受准备端明示的训练窗口。

签发端不导入研究计划，也不读业务文件。它只核验已绑定的范围摘要与有序窗口。
时间覆盖与实际视图的对账在准备、执行两端完成。没有枚举相邻目录的后备路径。
"""

import re

from launcher import admission, core
from panel_io import taste


LEGACY = "pwm-yambda-v1"
PUBLIC = "pwm-public-v1"
MANIFEST = "m9-public-training-v1"
TRANSFER = taste.TRANSFER_SIZES[1]
LEGACY_ENDS = (11, 13, 15, 17, 19)
#: 只绑定研究身份的附加键，不影响数据、角色或窗口。各环节整体传递，不逐个识别。
BOUND = ("continuation", "tree_reference", "extension", "ticket")


def _check(ok, message):
    if not ok:
        raise core.LaunchError("00§5.3、01§8：" + message)


def _periods(rows):
    return (type(rows) is list and bool(rows)
            and all(type(w) is int and w >= 0 for w in rows)
            and rows == sorted(set(rows)))


def public(scope):
    """旧凭据只认原方案。新方案不接受裸路线名、空摘要或隐式默认窗口。"""
    if scope == LEGACY:
        return False
    required = {"route", "dataset", "task", "train_ends", "evidence_sha256"}
    if type(scope) is dict and "transfer" in scope:
        _check(type(scope.get("train_ends")) is list
               and len(scope["train_ends"]) == 1 and type(scope["train_ends"][0]) is int
               and taste.accepts(scope.get("dataset"), scope["transfer"], scope["train_ends"][0]), "未知迁移范围")
        required.add("transfer")
        if "extension" in scope:
            # 03§4.2：只认编排名称和独立工作量。具体内容由普通代码给出，再由 graph_check 复算。
            extra = scope["extension"]
            _check("tree_reference" not in scope and type(extra) is dict and set(extra) == {"kind", "workload"}
                   and type(extra["kind"]) is str and re.fullmatch("[a-z][a-z0-9_]{0,39}", extra["kind"])
                   and type(extra["workload"]) is str and re.fullmatch("[0-9a-f]{64}", extra["workload"]),
                   "附加训练须绑定名称和独立工作量，且不与纯树混用")
            required.add("extension")
        if "ticket" in scope:
            # 04§4：研究登记票据只附加来历，不改变数据、角色或窗口。
            admission.shape(scope["ticket"])
            required.add("ticket")
        if "tree_reference" in scope:
            _check("continuation" not in scope and type(scope["tree_reference"]) is str
                   and re.fullmatch("[0-9a-f]{64}", scope["tree_reference"]), "独立树要求已安装研究的完整摘要，不能混用续接")
            required.add("tree_reference")
        if "continuation" in scope:
            # 00 §5.3。续接只附加身份，不得替换任何输入字段。
            link = scope["continuation"]
            required.add("continuation")
            decision = type(link) is dict and link.get("schema") == "research-request-v2"
            expected = set("schema budget_id closing parent evidence recipient source".split())
            if decision:
                expected.add("decision")
            _check(type(link) is dict and set(link) == expected
                   and (decision or link["schema"] == "research-request-v1")
                   and type(link["budget_id"]) is str and re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}",link["budget_id"])
                   and all(type(link[k]) is str and re.fullmatch("[0-9a-f]{64}", link[k])
                           for k in expected - {"schema","budget_id"}), "续接请求身份不符")
    _check(type(scope) is dict and set(scope) in (required, required | {"inputs_sha256"})
        and ("inputs_sha256" not in scope or (type(scope["inputs_sha256"]) is str
             and re.fullmatch("[0-9a-f]{64}", scope["inputs_sha256"])))
        and scope["route"] == PUBLIC and scope["task"] == "drop_50"
        and type(scope["dataset"]) is str
        and re.fullmatch("[A-Za-z0-9][A-Za-z0-9_-]{0,79}", scope["dataset"])
        and _periods(scope["train_ends"])
        and type(scope["evidence_sha256"]) is str
        and re.fullmatch("[0-9a-f]{64}", scope["evidence_sha256"]),
        "未知训练范围或窗口清单无效")
    return True


def bound(scope):
    """旧路线没有附加身份。新增键只需登记在 BOUND，派发和核账代码无需逐一识别。"""
    return {k: scope[k] for k in BOUND if k in scope} if isinstance(scope, dict) else {}


def anchors(scope):
    """新清单的目录名只由截止周确定，不能指向其他角色或路径。"""
    _check(public(scope), "旧版须按原排布核对")
    return [f"W{end}" for end in scope["train_ends"]]


def from_evidence(evidence):
    """只在独立的训练清单内解析。缺少开发覆盖资料不能触发格式降级。"""
    if type(evidence) is dict and "transfer" in evidence:
        base = dict(evidence)
        mode = base.pop("transfer")
        scope = dict(from_evidence(base), transfer=mode, evidence_sha256=core.record_digest(evidence))
        end = scope["train_ends"][0]
        _check(public(scope) and base["available_at"] == {str(end): end + 4} and base["history_weeks"] == 12
               and (mode in taste.WEEKLY_MODES or base["training_cutoff"] <= min(taste.DEVELOPMENT["inference"])),
               "迁移仅允许已核验的十二周单窗与已揭晓的四周监督")
        return scope
    _check(type(evidence) is dict and set(evidence) == {
        "schema_version", "dataset", "task", "data_version", "source_sha256", "population_sha256",
        "history_weeks", "complete_weeks", "training_cutoff", "available_at", "negatives_observable",
        "train_ends", "qualified_column"}
        and evidence["schema_version"] == MANIFEST and evidence["negatives_observable"] is True
        and type(evidence["data_version"]) is str and evidence["data_version"].strip()
        and all(type(evidence[k]) is str and re.fullmatch("[0-9a-f]{64}", evidence[k])
                for k in ("source_sha256", "population_sha256"))
        and evidence["qualified_column"] == "c_002",
        "缺少数据、口径、人群或负例可观测性证明")
    scope = dict(route=PUBLIC, dataset=evidence["dataset"], task=evidence["task"],
                 train_ends=evidence["train_ends"], evidence_sha256=core.record_digest(evidence))
    public(scope)
    weeks, reveal = evidence["complete_weeks"], evidence["available_at"]
    ends, cutoff, history = scope["train_ends"], evidence["training_cutoff"], evidence["history_weeks"]
    _check(_periods(weeks) and type(cutoff) is int and weeks[-1] <= cutoff
           and type(history) is int and history >= 4 and history <= len(weeks)
           and type(reveal) is dict and set(reveal) == {str(e) for e in ends},
           "历史、监督截止或逐窗可用期不完整")
    complete = set(weeks)
    for e in ends:
        _check(type(reveal[str(e)]) is int and e + 4 <= reveal[str(e)] <= cutoff
               and complete.issuperset(range(e - history + 1, e + 5)),
               "历史或未来四周缺失，或监督尚不可用")
    _check(max(reveal.values()) == reveal[str(ends[-1])], "历史监督不能晚于末窗训练时点")
    return scope


def validate_rows(scope, catalog):
    """01§8：在打开任何投影前核对整份角色表，禁止截断有多余窗口的新清单。"""
    names = anchors(scope)
    _check(type(catalog) is dict and set(catalog) == {"evidence_sha256", "views"}
           and catalog["evidence_sha256"] == scope["evidence_sha256"]
           and type(catalog["views"]) is list and len(catalog["views"]) == len(names),
           "来源、训练窗数或冻结摘要不符")
    for row, end, name in zip(catalog["views"], scope["train_ends"], names, strict=True):
        _check(type(row) is dict and set(row) == {
            "anchor", "feature_end", "role", "view_sha256", "eval_users_sha256"}
            and type(row["feature_end"]) is int and row["feature_end"] == end and row["anchor"] == name
            and row["role"] == "train" and row["eval_users_sha256"] is None
            and type(row["view_sha256"]) is str and re.fullmatch("[0-9a-f]{64}", row["view_sha256"]),
            "要求按顺序列出每个训练窗，不得包含评测名单、锁定期或其他角色")
    if "inputs_sha256" in scope:
        _check(scope["inputs_sha256"] == core.record_digest([r["view_sha256"] for r in catalog["views"]]),
               "实际训练视图与冻结的输入不同")
    return names


def for_catalog(evidence, catalog):
    """03§4.2：以实际训练视图查重，改来源说明或批名不能把同一工作当成新试验。"""
    scope = from_evidence(evidence)
    validate_rows(scope, catalog)
    return dict(scope, inputs_sha256=core.record_digest([r["view_sha256"] for r in catalog["views"]]))
