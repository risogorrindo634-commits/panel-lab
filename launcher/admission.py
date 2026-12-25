"""负责人指定的独立开发分支。04§3–4、03§4.2：新的迁移研究须先登记，执行端才受理。

研究主机用 `rsi.register ticket` 开出小型票据，由部署端随新批次提交。这里独立核对三件事，任一不符即拒收：

* 票据写明所属问题和设计，且指向本批实际要跑的研究（04§4）；
* 票据列出全部必需对照：每个任务对匹配随机初始化，主任务对同输入强树（04§3）；
* 同一研究已被本站点受理过时，票据必须写明重跑原因（03§4.2）。

票据只说明研究来历，不授予数据、设备或签发权限，也不放宽原有核验。工作量完全相同的训练仍由
`tools/mandate.py` 按原规则拒绝，写了重跑原因也不例外。只在组装和签发新批次时要求票据，
已签发、在途和已清账的批次按原记录复核，不追加要求。
"""
import re

from launcher import core

SCHEMA = "research-ticket-v1"
FIELDS = frozenset("schema question design study needs rerun registry".split())
#: 与 `rsi.registry.RERUNS`、`required` 各写一份。执行端不从普通代码取得放行条件，两处由测试对账。
REASONS = ("replay", "recovery", "stability")
PRIMARY = "drop_50"


def _check(ok, message):
    if not ok:
        raise core.LaunchError("04§4、03§4.2：" + message)


def _named(value, prefix):
    return type(value) is str and re.fullmatch(prefix + r"-[0-9]{4,8}", value)


def _hash(value):
    return type(value) is str and re.fullmatch("[0-9a-f]{64}", value)


def shape(ticket):
    """只核对格式。签发端不加载研究计划，也能拒绝缺编号或夹带字段的票据。"""
    _check(type(ticket) is dict and set(ticket) == FIELDS and ticket["schema"] == SCHEMA, "缺少研究登记票据或字段不符")
    _check(_named(ticket["question"], "Q"), "没有登记问题编号，拒收")
    _check(_named(ticket["design"], "D") and _hash(ticket["study"]) and _hash(ticket["registry"]), "设计编号或摘要不符")
    needs = ticket["needs"]
    _check(type(needs) is list and needs and all(type(n) is list and len(n) == 2 and all(type(v) is str for v in n) for n in needs)
           and len({tuple(n) for n in needs}) == len(needs), "必需对照为空、重复或格式不符")
    rerun = ticket["rerun"]
    _check(rerun is None or type(rerun) is dict and set(rerun) == {"of", "reason", "note"} and _named(rerun["of"], "X")
           and rerun["reason"] in REASONS and type(rerun["note"]) is str and 0 < len(rerun["note"].strip()) <= 600,
           f"重跑须写明对应的执行、说明和原因，原因只认 {REASONS}")
    return ticket


def required(tasks):
    return {("random_init", t) for t in tasks} | ({("tree", PRIMARY)} if PRIMARY in tasks else set())


def match(ticket, study):
    """票据须指向本批冻结的研究，不能拿另一题的编号来跑这一题。"""
    shape(ticket)
    _check(ticket["study"] == core.record_digest(study), "票据登记的研究与本批冻结的研究不同")
    absent = sorted(required(study["data"]["tasks"]) - {tuple(n) for n in ticket["needs"]})
    _check(not absent, f"设计缺少必需的对照 {absent}，拒收")


def _accepted(inbox):
    """同一投递目录下其他批次签收过的研究。签收件由执行端写入，研究主机只读。"""
    from rsi import handoff

    root = inbox.parent
    for child in sorted(root.iterdir()) if root.is_dir() else []:
        if child != inbox and child.is_dir() and (child/"research-accepted.json").exists():
            yield child.name, handoff._input(child, "research-accepted.json")["study"]


def admit(scope, inbox):
    """组装新批次时核对。研究本体和对照在随后重建计划时由 `match` 核对。"""
    _check("ticket" in scope, "新批次须附研究登记票据，用 rsi.register ticket 生成")
    ticket = shape(scope["ticket"])
    if "tree_reference" in scope:
        # 强树批次是网络设计的对照。它的重复由工作量查重拦住。
        _check(ticket["study"] == scope["tree_reference"], "强树批次的票据须来自它所对照的网络设计")
        return
    earlier = [name for name, study in _accepted(inbox) if study == ticket["study"]]
    _check(not earlier or ticket["rerun"], f"该研究已在批次 {earlier} 受理过，须写明重跑原因")
