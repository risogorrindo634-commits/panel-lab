"""04 §4、05 §3。分级预登记与规模配对。只分配研究优先级，不提供执行或晋级权限。"""
from math import isclose
from rsi import decisions
from rsi.schema import WEEKLY_SECONDS, digest, fields, identifier, number, require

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
                and number(row["seconds"], integer=True, minimum=1) <= WEEKLY_SECONDS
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
            keys = ("seed", "task", "device", "users", "training", "population", "validation",
                    "anchor", "source", "inputs", "evidence", "env", "scope")
            if (not isinstance(left.get("device"), str) or not left["device"].strip()
                    or any(left.get(k) is None or left[k] != right.get(k) for k in keys)):
                continue
            # 04 §4。仅同一上游可约去共享成本。不同快照的接收者必须核对整条依赖链。
            shared = left.get("pretrain_job") and left["pretrain_job"] == right.get("pretrain_job")
            measure = "finetune_updates" if axis == "updates" and shared else axis
            if measure in ("updates", "card_hours") and left["phase"] != right["phase"]:
                continue
            if left["phase"] == right["phase"] == "reuse" and not shared and axis != "parameters":
                if not (left.get("pretrain_job") and right.get("pretrain_job") and
                        left.get("origin_device") and left["origin_device"] == right.get("origin_device")):
                    continue
                measure = "chain_updates" if axis == "updates" else "chain_hours"
                if left.get(measure) is None or right.get(measure) is None:
                    continue
            x, y = number(left[measure]), number(right[measure])
            if x and y and isclose(x, y, rel_tol=tolerance):
                pairs.append(dict(left=left["arm"], right=right["arm"], seed=left["seed"],
                                  task=left["task"], axis=axis, measure=measure, values=[x,y]))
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


def replication(program, plans, history):
    """05 §3。L4 绑定各自独立编译的 L3 图。只查覆盖，不能签发、跨域接续或定案。"""
    from rsi.research import design
    entry, = [r for r in program["levels"] if r["plan"]["level"] == "L4"]
    row = entry["plan"]
    expected = {(dataset, anchor) for dataset in row["dataset"] for anchor in row["anchors"]}
    require(digest(row) == entry["sha256"] and len(plans) == len(expected),
            "05 §3：跨域预登记或子计划数量不符")
    children, coverage = [], []
    total = 0
    reference = None
    for plan in plans:
        frozen = plan["frozen"]
        doc, source = frozen["study"], frozen["source"]
        design(doc)
        data, limits = doc["data"], doc["resources"]
        require(doc["level"] == "L3" and len(data["anchors"]) == 1
                and data["tasks"] == row["tasks"] and doc["seeds"] == row["seeds"]
                and doc["recipe"]["finetune"]["epochs"] == row["epochs"]
                and limits["seconds"] <= row["seconds"] and digest(doc) == frozen["study_sha256"],
                "05 §3：子计划级别、任务、轮次、种子或预算不符")
        cell = data["dataset"], data["anchors"][0]
        require(cell in expected, "05 §3：复验窗口未登记或重复")
        expected.remove(cell)
        mechanism = digest([source, doc["recipe"], doc["factor"], doc["ablation"], doc["feedback"]["metric"],
                            doc.get("variants"), doc.get("matching"), decisions.rule(doc)])
        if reference is None:
            reference = mechanism
        require(mechanism == reference, "05 §3：复验实现、主比较或配方不一致")
        total += limits["trials"]
        children.append(dict(dataset=cell[0], anchor=cell[1], frozen=digest(frozen),
                             study=digest(doc), resources=limits))
        # 不能把多个输入来源拼成一次复验，也不从覆盖率推断迁移成功。
        receipts = [r for r in history if digest(r["study"]) == digest(doc) and r["provenance"]
                    and r["provenance"]["source"] == source]
        require(len(receipts) <= 1, "05 §3：同一子计划有多份回执，须先核对来源")
        record = receipts[0] if receipts else None
        coverage.append(dict(dataset=cell[0], anchor=cell[1],
                             evidence=record["evidence"] if record else None,
                             provenance=record["provenance"] if record else None,
                             complete=bool(record and record["tier"] and record["tier"]["consider_next"])))
    require(not expected and total == row["trials"], "03 §4、05 §3：跨域任务或训练总预算不符")
    children.sort(key=lambda c: (c["dataset"], c["anchor"]))
    return dict(entry=entry, children=children, design=digest([entry["sha256"], children]),
                coverage=coverage, complete=all(c["complete"] for c in coverage),
                registrable=False, execution_authorized=False, promoted=False)


def bind(program, study):
    """04 §4。独立分级表必须与当前问题同一范围。其他级别不会继承本级执行权限。"""
    from rsi.research import registration
    current, = [r for r in program["levels"] if r["plan"]["level"] == study["level"]]
    require(current["sha256"] == registration(study)["sha256"], "04 §4：阶段预登记与实际研究条件不一致")
    return current


def completion(study, trains, rows, enough):
    """仅由已核账的完整图计算开发建议，不接受研究端提交的通过标记。"""
    from rsi.research import registration
    entry = registration(study)
    level = study["level"]
    require(level in ("L2","L3"), "04 §4：该训练内回执不能证明其他级别")
    # 轮次逐节点按完整配方核验，主配方轮数用于分级表。单次预算取最长作业。
    checks = dict(accounted=True)
    if level == "L2":
        checks.update(paired=enough)
    else:
        checks.update(multi_seed=len(study["seeds"]) >= 3, ablation=enough)
    receipt = dict(plan_sha256=entry["sha256"], checks=checks, trials=len(trains),
                   seconds=max(r["hours"] for r in rows)*3600, epochs=entry["plan"]["epochs"],
                   pending=0, failures=0)
    return dict(assess(entry, receipt), receipt=receipt, registration=entry)


def budget_design(study, axis, candidates, tolerance=0.):
    """04 §4。按已核验的试跑留存配对条件，固定下一轮目标，不用早停凑成本。"""
    match([],axis,tolerance)
    pairs = scaling(candidates, axis, tolerance)
    index = {record["evidence"]:record for record in candidates}
    result = []
    for pair in pairs:
        evidence = [part.split("/")[0] for part in (pair["left"],pair["right"])]
        if evidence[0] == evidence[1]:
            continue
        a,b = (index[key]["study"] for key in evidence)
        task = pair["task"]
        if a["data"] != study["data"] or pair["seed"] not in study["seeds"]:
            continue
        if not all(pair[k].partition("/")[2] == "candidate-"+task for k in ("left","right")):
            continue
        if digest(a["recipe"]) == digest(b["recipe"]):
            continue
        result.append(dict(pair=pair, tolerance=tolerance, recipes=[a["recipe"],b["recipe"]],
                           recheck_required=True, execution_authorized=False))
    return result
