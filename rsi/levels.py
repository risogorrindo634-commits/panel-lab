"""04 §4、05 §3。分级预登记与规模配对。只分配研究优先级，不提供执行或晋级权限。"""
from math import isclose
from rsi.schema import digest, fields, identifier, number, require

LEVELS = {
    "L0": ("synthetic", ("causal", "mask", "gradient", "finite")),
    "L1": ("pilot", ("learns", "reproducible", "resources")),
    "L2": ("train_holdout", ("paired", "accounted")),
    "L3": ("full", ("multi_seed", "ablation", "accounted")),
    "L4": ("replication", ("time", "task", "dataset", "isolation")),
    "L5": ("independent", ("two_trees", "independent_evaluation", "locked_confirmation")),
}


def register(rows):
    require(isinstance(rows, list) and [r["level"] for r in rows] == list(LEVELS), "04 §4：分级顺序不完整")
    for row in rows:
        fields(row, "level scope dataset tasks anchors seeds epochs seconds trials stop")
        scope, _ = LEVELS[row["level"]]
        require(row["scope"] == scope and isinstance(row["stop"], str) and row["stop"].strip(),
                "04 §4：分级范围或停止条件缺失")
        for key in ("dataset", "tasks", "anchors", "seeds"):
            parts = row[key]
            require(isinstance(parts, list) and parts and len(set(parts)) == len(parts), "04 §4：重复或空分组")
            for part in parts:
                if key in ("dataset", "tasks"):
                    identifier(part)
                else:
                    number(part, integer=True)
        if row["level"] >= "L3":
            require(len(row["seeds"]) >= 3, "04 §4：复验不能用单种子")
        if row["level"] == "L4":
            require(all(len(row[k]) >= 2 for k in ("dataset","tasks","anchors")), "05 §3：未覆盖跨范围复验")
        require(number(row["epochs"], integer=True, minimum=1)
                and number(row["seconds"], integer=True, minimum=1) <= 7200
                and number(row["trials"], integer=True) >= len(row["seeds"]), "03 §4：分级预算不足")
    return dict(schema="research-levels-v1", levels=[dict(plan=row, sha256=digest(row), required=list(LEVELS[row["level"]][1]))
                                                    for row in rows], execution_authorized=False, registrable=False)


def assess(entry, receipt):
    """失败、在途、缺项都停在当前级。L5 只交由原有独立评测与确认流程。"""
    plan = entry["plan"]
    fields(receipt, "plan_sha256 checks trials seconds epochs pending failures")
    checks = LEVELS[plan["level"]][1]
    require(digest(plan) == entry["sha256"] == receipt["plan_sha256"]
            and set(receipt["checks"]) == set(checks)
            and all(type(x) is bool for x in receipt["checks"].values()), "04 §4：分级证据不完整")
    ok = (number(receipt["trials"], integer=True, minimum=1) == plan["trials"]
          and 0 < number(receipt["seconds"]) <= plan["seconds"]
          and number(receipt["epochs"], integer=True) == plan["epochs"]
          and number(receipt["pending"], integer=True) == number(receipt["failures"], integer=True) == 0
          and all(receipt["checks"].values()))
    return dict(consider_next=ok and plan["level"] != "L5", evidence=digest(receipt),
                execution_authorized=False, registrable=False, promoted=False)


def match(rows, axis, tolerance=0.):
    """仅在同任务同种子内匹配实测量。计算预算使用同设备卡时，不能当成 FLOPs。"""
    require(axis in ("parameters", "updates", "card_hours") and number(tolerance) <= .1,
            "04 §4：未知匹配尺度或容差过大")
    pairs = []
    for i, left in enumerate(rows):
        for right in rows[i+1:]:
            if (left["seed"], left["task"], left["device"]) != (right["seed"], right["task"], right["device"]):
                continue
            x, y = number(left[axis]), number(right[axis])
            if x and y and isclose(x, y, rel_tol=tolerance):
                pairs.append(dict(left=left["arm"], right=right["arm"], seed=left["seed"],
                                  task=left["task"], axis=axis, values=[x,y]))
    return pairs


def scaling(history, axis, tolerance=0.):
    """04 §4。跨批按同输入、同设备与实测值找对照。共享的预训练另列，不给接收任务重复摊账。"""
    groups = {}
    for record in history:
        study = record["study"]
        for row in record["scale"]:
            scope = digest([study["data"], row["task"], row["seed"], row["device"]])
            groups.setdefault(scope, []).append(dict(row, arm=record["evidence"]+"/"+row["arm"]))
    return [pair for rows in groups.values() for pair in match(rows, axis, tolerance)]
