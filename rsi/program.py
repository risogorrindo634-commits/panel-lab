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
    axes = {key:axes[key] for key in sorted(axes)}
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
                           ready=bool(record and record["tier"]["consider_next"] and record["primary"]["supported"]
                                      and record["primary"]["action"] in ("explore","advance"))))
    return result


def advance(code, template, stages, history, checks, replicas=()):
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
        available = history
        if level == "L4":
            # 外域回执只能补预登记的 L4 单元，不进入本地选题统计或 L2/L3 闸门。
            targets = {p["frozen"]["study_sha256"]:p["frozen"]["source"] for p in plans}
            require(all(targets.get(digest(r["study"])) == r["provenance"]["source"] for r in replicas),
                    "05 §3：外域回传不在本次冻结设计内")
            available = [*history,*replicas]
            item["replication"] = levels.replication(stages,plans,available)
        item["cells"] = progress(plans,available)
        if any(c["primary"] and c["primary"]["action"] == "stop" for c in item["cells"]):
            return dict(report,status="stop"), []
        if any(c["evidence"] and not c["ready"] for c in item["cells"]):
            return dict(report,status="hold"), []
        missing = [p for p,c in zip(plans,item["cells"],strict=True) if not c["evidence"]]
        if missing:
            return dict(report,status="await_research"), missing
    raise AssertionError("04 §4：登记缺少正式阶段")


def verified_replica(inbox, series, local):
    """05 §3。只读、已签收且清账的完整外域投递。投影不能补覆盖率。"""
    from rsi import experience, station
    row = station.inspect(inbox, series)
    require(row and row["status"] == "closed" and row["accepted"], "03 §4.2：复验缺签收或清账")
    record = experience.load(inbox)
    require(row["evidence"] == record["evidence"] and record["study"]["data"] != local,
            "05 §3：复验回传漂移或与本站范围重叠")
    return record


def scaling(code, doc, grid, history):
    plans = matrix(code,doc,grid)
    cells = progress(plans,history)
    pending = [p for p,c in zip(plans,cells,strict=True) if not c["evidence"]]
    # 04 §4。已测失配不能继续分配资源。不同尺度的原始训练损失不参与排序。
    status = "await_research" if pending else "measured"
    if any(c["primary"] and c["primary"]["action"] == "stop" for c in cells):
        status, pending = "stop", []
    elif any(c["evidence"] and not c["ready"] for c in cells):
        status, pending = "hold", []
    else:
        # 先做低成本试验。有正向证据时优先只改一个规模轴，利于分辨贡献。
        measured = [p["frozen"]["study"]["recipe"] for p,c in zip(plans,cells,strict=True) if c["ready"]]
        def priority(plan):
            study = plan["frozen"]["study"]
            changes = min((sum(study["recipe"][section][key] != old[section][key]
                               for section,key in (axis.split(".") for axis in grid["axes"]))
                           for old in measured), default=0)
            return changes, study["resources"]["card_hours"], study["resources"]["trials"]
        pending.sort(key=priority)
    return dict(status=status, design=digest([guard.code_digest(code),doc,grid]), cells=cells,
                execution_authorized=False,registrable=False,promoted=False), pending


def run(code, doc, history, events, args, *, station=False):
    """05 §3。批量和站点共用进度判断。跨域来件只补 L4 覆盖，永远不能改变站点权限。"""
    guard.disjoint(code,args.out,*([args.checks] if args.checks else []))
    excluded = inquiry.journal(inquiry.agenda(history),events)["excluded"]
    if excluded:
        report, pending = dict(status="withdrawn",excluded=excluded,execution_authorized=False), []
    elif args.program:
        require(args.levels, "04 §4：缺分级登记")
        stages = levels.register(read(args.levels)["levels"])
        replicas = []
        for inbox in getattr(args, "replication_inbox", []):
            replicas.append(verified_replica(inbox,args.series,history[-1]["study"]["data"]))
        report, pending = advance(code,doc,stages,history,args.checks,replicas)
    else:
        report, pending = scaling(code,doc,read(args.scaling),history)
    if station and pending:
        parent = history[-1]
        action = parent["primary"]["action"]
        # 只在当前已核验范围内续接。异域图交给独立站点逐一核验，不能在这里换数据。
        other, local = [], []
        for plan in pending:
            study = plan["frozen"]["study"]
            if study["data"] != parent["study"]["data"]:
                other.append(plan)
            else:
                local.append(plan)
        report["separate_scopes"] = [p["frozen"]["study_sha256"] for p in other]
        if action != "explore":
            pending = []
            report["status"] = action
        else:
            # 04 §4。同一就绪阶段的本地子图先全部交给宿主按实际工作量去重。
            # 不越过 advance 的依赖、停止条件或跨域边界。最终每次仍只交接一图。
            pending = local
            if not pending:
                report["status"] = "await_scope"
            for p in other:
                research.save_recipe(code,args.out/"scopes",p["frozen"])
    if not station:
        write_pending(code, args.out, report, pending)
    return report, pending


def write_pending(code, out, report, pending, *, station=False, choice=None):
    """04 §4。批量预编可写多图。站点必须等查重和开发回接完成，只写最终交接的一图。"""
    if station:
        if choice:
            pending = [p for p in pending if p["frozen"]["study_sha256"] == choice]
            require(len(pending) == 1, "04 §4：站点选题与当前就绪子图不符")
        elif pending:
            report["status"] = "hold"
            pending = []
    report["pending"] = [p["frozen"]["study_sha256"] for p in pending]
    for p in pending:
        research.save_recipe(code, out, p["frozen"])
    save(out/"program.json",report)


def candidate(plan, record, design):
    """预登记子图走原宿主的查重、交接、签收与清账，不能统计成自主提出的新题。"""
    frozen = plan["frozen"]
    study = frozen["study"]
    return dict(factor=study["factor"], recipe=study["recipe"], changes=["program"], proposal=study,
                study_sha256=frozen["study_sha256"], parent_study=digest(record["study"]),
                action=record["primary"]["action"], evidence=[record["evidence"]],
                base_evidence=record["evidence"], basis="program", program=design, review=False, retained=[],
                diagnostic_retests=[], score=0,gain=None,instability=None,attempts=0,routine=False,
                execution_authorized=False)
