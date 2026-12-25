"""04 §4、00 §5.3。追加研究记录，重读服务原件。宿主只产生待采纳交接，不持有执行凭据。"""
from pathlib import Path

from rsi import experience, guard, handoff, research, snapshot, station, strategies, trace
from rsi.schema import digest, fields, plain, read, require, save


def restore(memory, archive, folders, journal, *, skip=()):
    """索引只保存位置和摘要。重启不能用研究者写入的副本冒充独立回传。

    `skip` 只给公开页用：还没入库、又没通过核验的新来件单独隔离。已入库的回执出问题仍整体停止。
    """
    state = dict(receipts={}, events=[], notes=[], archives=[], previous=None, sequence=0)
    if memory and plain(memory).exists():
        for n, path in enumerate(sorted(memory.glob("*.json")), 1):
            entry = read(plain(path))
            fields(entry, "body sha256")
            body = entry["body"]
            fields(body, "receipts events notes archives previous sequence decision pending"
                   + (" offer" if "offer" in body else ""))
            expected = body["decision"]["recipient"] or body["decision"]["parent"]
            if "offer" in body:
                require((digest(body["offer"]) if body["offer"] else None) == body["decision"]["recipient"],
                        "04 §4：待签收候选变化")
                expected = body["decision"]["parent"]
            require(path.name == f"{n:08}.json" and entry["sha256"] == digest(body)
                    and digest(body["pending"]) == expected and body["previous"] == state["previous"] and body["sequence"] == n,
                    "04 §4：研究处置链损坏或缺页")
            state = dict(body, previous=entry["sha256"])
    past = snapshot.frozen(plain(memory)) if memory else None
    if past:
        # 04 §4。历史快照只认当时登记的回执，不扫描仍在接收新结果的回传目录，也不接受另行指定的来件。
        require(state["receipts"] == past["receipts"], "04 §4：历史研究记忆与冻结清单不符")
        require(not archive and {str(plain(p)) for p in folders} <= set(past["receipts"]),
                "04 §4：历史快照不接收快照之后的回传")
        state["archives"] = []
    if archive and str(plain(archive)) not in state["archives"]:
        state["archives"].append(str(plain(archive)))
    roots = {plain(p) for p in folders} | {plain(Path(p)) for p in state["receipts"]}
    for path in state["archives"]:
        root = plain(Path(path))
        handoff._immutable(root)
        for child in root.iterdir():
            # 正在执行的批次没有结算回执，不把目录出现当成成功。
            if child.is_dir() and (child/"round-1.json").exists():
                roots.add(plain(child))
            elif child.is_dir() and (child/"feedback.json").exists():
                require(False, "03 §1.1：仅有反馈投影，需要服务只读投递完整 round-1.json")
    require(not {str(plain(Path(p))) for p in skip} & set(state["receipts"]), "03 §1.1：已入库的回执不能跳过核验")
    history = {}
    for path in sorted(roots - {plain(Path(p)) for p in skip}):
        record = experience.load(path)
        key = record["evidence"]
        require(state["receipts"].setdefault(str(path), key) == key,
                "03 §1.1：独立回传与研究索引不一致")
        require(key not in history, "04 §4：同一回执不得多次计票")
        # 03 §4.2。站点账本按中止处理本批。原件和索引保留可追溯，`inquiry.journal` 一律排除。
        stopped = station.phase(path) == "stopped"
        if past:
            require(past["halted"] is not None or not stopped, "04 §4：快照没有记录该批当时是否已中止，无法还原")
            stopped = str(path) in (past["halted"] or [])
        if stopped:
            record["halted"] = True
        history[key] = record
    if journal:
        events = read(journal)["events"]
        old = state["events"]
        require(isinstance(events, list) and events[:len(old)] == old, "04 §4：研究处置记录不得回退或改写")
        state["events"] = events
    # 兼容旧页。仅在精确匹配的独立回传出现后才能将待签收草案当成已执行研究。
    if state.get("offer") and any(digest(r["study"]) == digest(state["offer"]) and not r.get("halted")
                                  for r in history.values()):
        state["pending"] = state["offer"]
    loaded = list(history.values())
    active = [r for r in loaded if not r.get("halted")]
    if active:
        from rsi import strong_control
        for rec in active:
            if rec["study"]["recipe"]["algorithm"]["name"] == "next":
                rec["six_arm"] = strong_control.summarize_observation(rec, history=active)
                rec["strong_control_decision"] = strong_control.research_decision(rec, history=active)
    return state, loaded


def separate(state, memory, out):
    """03 §1。研究索引、提案和独立服务来件不能互相覆盖。"""
    outputs = [plain(out)] + ([plain(memory)] if memory else [])
    guard.disjoint(*outputs)
    for source in [*state["archives"], *state["receipts"]]:
        guard.disjoint(*outputs, plain(Path(source)))


def recall(study, history, usable, excluded, source):
    """不同交付版本只生成待复验线索，绝不计入收益或触发原题自动续接。"""
    rows = []
    for r in history:
        old = r["study"]
        if r["evidence"] in usable or old["recipe"]["algorithm"] != study["recipe"]["algorithm"]:
            continue
        origin = r["provenance"]
        if r.get("halted"):
            reason = "halted"
        elif r["evidence"] in excluded:
            reason = "defect"
        elif not origin:
            reason = "legacy"
        elif origin["source"] != source:
            reason = "version"
        else:
            reason = "scope"
        rows.append(dict(evidence=r["evidence"], reason=reason, factor=old["factor"], scope=old["data"],
                         source=origin and origin["source"], outcome=r["primary"]["action"],
                         retain=r["retain_for_retest"] if reason not in ("defect", "halted") else [],
                         hypothesis=old["question"]["hypothesis"], voting=False))
    return rows


def unmatched(result, parent):
    """本题没有可计票回执时区分原因，不能一律写成还在等结果。"""
    excluded = set(result["journal"]["excluded"])
    own = [r["evidence"] for r in result["feedback"] if digest(r["study"]) == parent]
    if any(key not in excluded for key in own):
        # 实验做过，只是版本、输入或对照组不同。
        return "receipt_not_comparable"
    # 06 §0。本题回执全部被排除（缺陷或批次中止），依据它提出的候选随本轮撤下，须另行复验。
    return "basis_defective" if own else "await_feedback"


def finish(result, state, memory, out, choice=None, *, code=guard.SOURCE):
    """先固化候选，再提交追加记录。交接只接受本次通过预检的候选。"""
    study = result["plan"]["frozen"]["study"]
    parent = digest(study)
    usable = result["usable"]
    history = [r for r in result["feedback"] if r["evidence"] in usable]
    inherited = result.get("inherited")
    if inherited:
        history.extend(r for r in result["feedback"] if r["evidence"] == inherited)
    matches = [r for r in history if digest(r["study"]) == parent]
    action = strategies.disposition(study, history)
    options = result["candidates"]
    if result.get("blocked"):
        status = result["blocked"]
    elif not matches:
        status = unmatched(result, parent)
    elif action in ("stop", "hold"):
        status = action
    elif not options:
        status = "needs_hypothesis"
    else:
        status = "proposed"
    selected = None
    if status == "proposed":
        selected = next((c for c in options if c["study_sha256"] == choice), None) if choice else options[0]
    require(choice is None or selected, "04 §4：所选候选未通过本轮决策或能力核验")
    receipt = matches[0]["evidence"] if matches else None
    record = dict(schema="research-handoff-v1", status=status, parent=parent, evidence=receipt,
                  decision=matches[0]["primary"] if matches else None, used=sorted(usable),
                  retained=selected["retained"] if selected else [],
                  recipient=selected["study_sha256"] if selected else None,
                  source=result["plan"]["frozen"]["source"], scope=study["data"], seeds=study["seeds"],
                  registrable=False, execution_authorized=False, promoted=False)
    if result.get("program_design"):
        record["program_design"] = result["program_design"]
    if "selection" in result:
        record["selection"] = result["selection"]
    if inherited:
        record["inherited"] = inherited
    if selected and selected.get("development_only"):
        # 04 §4。只生成独立开发票据。没有重编、采纳和回接，不能通过 receive。
        record.update(status="needs_implementation", delivery="await_adoption",workload=selected["workload"])
    elif selected:
        # 单独目录保存下一题，绝不替换运行中或已安装的计划。
        plan = research.compile_plan(code, selected["proposal"])
        require(plan["frozen"]["study_sha256"] == record["recipient"]
                and plan["frozen"]["source"] == record["source"], "00 §5：交接期间实现或候选变化")
        record["frozen_sha256"] = digest(plan["frozen"])
        if "station" in result:
            record["delivery"] = "await_acceptance" if selected["installed"] else "await_adoption"
            record["workload"] = selected["workload"]
            research.save_recipe(code, out/"next", plan["frozen"])
        save(out/"next"/"study.json", selected["proposal"])
        save(out/"next"/"next_transfer.json", plan["frozen"])
        save(out/"next"/"matrix.json", plan)
    result["continuation"] = record
    if "station" in result:
        from rsi import development
        development.issue(out, result, state["events"])
    if "analysis" in result and result["analysis"] not in state["notes"]:
        state["notes"].append(result["analysis"])
    result["notes"] = state["notes"]
    save(out/"context.json", result)
    if memory:
        body = dict(state, sequence=state["sequence"]+1, decision=record,
                    pending=study, offer=selected["proposal"] if selected else None)
        save(memory/f'{body["sequence"]:08}.json', dict(body=body, sha256=digest(body)))
    save(out/"handoff.json", record)
    if memory:
        # 04 §4。记忆页和交接都已落盘。追溯记录另存旁路，不改变两者的格式和摘要。
        trace.write(memory, result, record, code=code, archives=state["archives"])
