"""04 §4、05 §3。从同一研究计划派生分级子图与规模矩阵。只生成待采纳输入，不分配数据权限。"""
from copy import deepcopy
from itertools import product
from math import prod

from rsi import decisions, guard, handoff, inquiry, levels, research
from rsi.schema import digest, fields, number, plain, read, require, save


def plan_cell(template, row, dataset, anchor):
    doc = deepcopy(template)
    data = doc["data"]
    delay, = {time-end for time,end in zip(data["available_at"],data["anchors"],strict=True)}
    require(set(row["tasks"]) <= set(data["tasks"]) and row["epochs"] == doc["recipe"]["finetune"]["epochs"],
            "05 §3：子问题不得引入新任务或静默改变训练量")
    data.update(dataset=dataset, tasks=row["tasks"], anchors=[anchor], available_at=[anchor+delay])
    doc.update(level="L3" if row["level"] == "L4" else row["level"], seeds=row["seeds"])
    doc["resources"]["seconds"] = row["seconds"]
    doc["question"]["stop"] = row["stop"]
    variants = [v for v in doc.get("variants",[]) if v["task"] in row["tasks"]]
    if "rule" in doc["feedback"]:
        require(set(decisions.rule(doc)["tasks"]) <= set(row["tasks"]), "04 §4：不能移除预登记主任务")
    return research.register(doc,variants)


def matrix(code, template, grid):
    """逐个规模复用同一消融，不把不同人群的两个实验冒充同人群配对。"""
    fields(grid,"axes matching max_trials max_card_hours")
    axes = grid["axes"]
    require(type(axes) is dict and axes and template["factor"] not in axes
            and all(isinstance(v,list) and v and len(set(map(digest,v))) == len(v) for v in axes.values())
            and prod(map(len,axes.values())) <= 64, "03 §4：规模轴重复、覆盖主消融或组合超过 64")
    count = 0
    hours = 0
    plans = []
    for values in product(*axes.values()):
        doc = deepcopy(template)
        doc["matching"] = grid["matching"]
        for axis,value in zip(axes,values,strict=True):
            require(axis.count(".") == 1, "04 §4：规模轴格式无效")
            section,key = axis.split(".")
            require(section in ("model","finetune","pretrain") and key in doc["recipe"][section],
                    "04 §4：规模轴未在配方登记")
            old = doc["recipe"][section][key]
            doc["recipe"][section][key] = value
            # 编译器按 AlgorithmSpec 对每个轴及反向取值复查。
            if old != value:
                doc["search"][axis] = [value,old]
        doc = research.register(doc,doc.get("variants",[]))
        count += doc["resources"]["trials"]
        hours += doc["resources"]["card_hours"]
        require(count <= number(grid["max_trials"],integer=True) and hours <= number(grid["max_card_hours"]),
                "03 §4：规模矩阵超过累计预留")
        plans.append(research.compile_plan(code,doc))
    return plans


def progress(plans, history):
    result = []
    for plan in plans:
        frozen = plan["frozen"]
        ids = frozen["study_sha256"]
        matches = [r for r in history if r["provenance"] and r["provenance"]["source"] == frozen["source"]
                   and digest(r["study"]) == ids]
        require(len(matches)<=1, "04 §4：同一子图多份回传")
        record = matches[0] if matches else None
        doc = frozen["study"]
        result.append(dict(study=ids, data=doc["data"], resources=doc["resources"],
                           evidence=record and record["evidence"], primary=record and record["primary"],
                           measurements=record and record["scale"],
                           ready=bool(record and record["tier"]["consider_next"] and record["primary"]["supported"])))
    return result


def advance(code, template, stages, history, checks):
    """L0/L1 只读取独立投递。L2 至 L4 按完整证据逐级推进，L5 只交接材料。"""
    research.compile_plan(code,template)
    key = digest([guard.code_digest(code), template, stages])
    report = dict(design=key, stages=[], execution_authorized=False, registrable=False, promoted=False)
    for entry in stages["levels"]:
        row = entry["plan"]
        level = report["level"] = row["level"]
        item = dict(level=level, registration=entry["sha256"])
        report["stages"].append(item)
        if level in ("L0","L1"):
            if not checks or not (checks/(level+".json")).exists():
                return dict(report,status="await_checks"), []
            handoff._immutable(plain(checks))
            packet = handoff._input(checks, level+".json")
            fields(packet,"design receipt")
            require(packet["design"] == key, "04 §4：分级检查属于不同实现或研究")
            item["result"] = levels.assess(entry,packet["receipt"])
            if not item["result"]["consider_next"]:
                return dict(report,status="hold"), []
            continue
        if level == "L5":
            # 没有独立评测和锁定原件时永远没有正式结论。
            return dict(report,status="await_independent", formal_plan=entry), []
        require(len(row["dataset"])*len(row["anchors"]) <= row["trials"]//len(row["seeds"]),
                "03 §4：跨窗预留不足")
        plans = [research.compile_plan(code,plan_cell(template,row,d,a))
                 for d,a in product(row["dataset"],row["anchors"])]
        require(sum(p["frozen"]["study"]["resources"]["trials"] for p in plans)==row["trials"],
                "03 §4：分级预留与实际任务不符")
        if level == "L4":
            item["replication"] = levels.replication(stages,plans,history)
        item["cells"] = progress(plans,history)
        if any(c["evidence"] and not c["ready"] for c in item["cells"]):
            return dict(report,status="hold"), []
        missing = [p for p,c in zip(plans,item["cells"],strict=True) if not c["evidence"]]
        if missing:
            return dict(report,status="await_research"), missing
    raise AssertionError("04 §4：登记缺少正式阶段")


def run(code, doc, history, events, args):
    guard.disjoint(code,args.out,*([args.checks] if args.checks else []))
    excluded = inquiry.journal(inquiry.agenda(history),events)["excluded"]
    # 有隔离处置时不能把缺失项重排为新训练。须先复核后另行登记。
    if excluded:
        save(args.out/"program.json",dict(status="withdrawn",excluded=excluded,execution_authorized=False))
        return
    if args.program:
        require(args.levels, "04 §4：缺分级登记")
        report, pending = advance(code,doc,levels.register(read(args.levels)["levels"]),history,args.checks)
    else:
        plans = matrix(code,doc,read(args.scaling))
        cells = progress(plans,history)
        pending = [p for p,c in zip(plans,cells,strict=True) if not c["evidence"]]
        report = dict(status="await_research" if pending else "measured", cells=cells,
                      execution_authorized=False,registrable=False,promoted=False)
    for p in pending:
        name = "research_"+p["frozen"]["study_sha256"]+".json"
        save(args.out/name,p["frozen"])
    save(args.out/"program.json",report)
