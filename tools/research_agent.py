"""04 §4。给研究 Agent 的只读上下文、候选与开放分析。没有执行、签名和定案能力。"""
import argparse
from pathlib import Path

from rsi import cycle, development, experience, goals, guard, inquiry, levels, memory, native_windows, priors, research, station, strategies, strong_control
from rsi.schema import REMINDER_SECONDS, canonical, decode, file_hash, plain, digest, fields, read, require, save
from tools import research_benchmark, research_memory, research_records


def knowledge_hash(root):
    """04 §4。固定知识库内容，允许部署时与代码、计划分别安装。"""
    return digest({p.relative_to(root).as_posix():file_hash(plain(p))
                   for p in root.rglob("*") if p.is_file() and p.suffix == ".json"})


def runtime(history):
    """03 §4.1。按可比研究和签名任务列出观测，不用墙钟改写效果、停止条件或晋级。"""
    rows = []
    for result in history:
        for item in result.get("scale", []):
            # 迁移接收方不能再加一次预训练。单卡独立计费含准备，训练循环耗时另列。
            elapsed = item["card_hours"] * 3600
            rows.append(dict(evidence=result["evidence"], job=item["job"], arm=item["arm"], seed=item["seed"],
                             task=item["task"], device=item["device"], updates=item["updates"],
                             wall_seconds=elapsed, pretrain_seconds=item.get("pretrain_seconds"),
                             finetune_seconds=item.get("finetune_seconds"), reminder=elapsed >= REMINDER_SECONDS))
    return dict(reminder_seconds=REMINDER_SECONDS, observations=rows)


def context(code, study, history, reference=None, events=(), *, knowledge=None):
    source = knowledge or code/"doc"/"research"
    library, _ = research_memory.library(code, source=source)
    public = research_benchmark.catalog(source)
    previous = library[-1]
    goal = research_records._proposal(code, previous["key"])["goal"]
    scope = study["data"]
    # 处置先于范围选择。跨窗复核不改变同窗统计、预算、候选生成的资格。
    cases = inquiry.journal(inquiry.agenda(history), events)
    clean = [r for r in history if r["evidence"] not in cases["excluded"]]
    valid = strategies.comparable(code, study, clean, reference)
    source = guard.code_digest(code)
    windows = [r for r in clean if r.get("provenance") and r["provenance"]["source"] == source
               and r["study"]["recipe"]["algorithm"] == study["recipe"]["algorithm"]
               and experience.window_scope(r["study"]["data"]) == experience.window_scope(scope)
               and (r["study"]["data"] != scope or r in valid)]
    best = inquiry.working(study,valid)
    tried = sorted({r["study"]["factor"] for r in valid if r["study"]["data"] == scope
                    and r["study"]["recipe"]["algorithm"] == study["recipe"]["algorithm"]})
    arms, _ = research.design(study)
    task = scope["tasks"][0]
    suffix = "-w"+str(scope["anchors"][0]) if len(scope["anchors"])>1 else ""
    configs = {a:memory.fingerprint(arms[a+"-"+task+suffix]) for a in ("candidate","ablation","random")}
    target = dict(key="proposal", number=previous["number"]+1, proposal=digest(study),
                  direction="target" if study["factor"].startswith("pretrain.") else "time",
                  scope=dict(scope, task=task, seeds=study["seeds"]),
                  design=memory.design("candidate", "random", configs, configs["random"],
                                       [study["factor"]], [("candidate","random"),("candidate","ablation")]))
    gaps = [dict(candidate=r["candidate"], evidence=r["evidence"], phase=r["phase"],
                 anchor=p["anchor"], reference=k, remaining=.2-v["mean_d_auc"])
            for r in public["reports"] if r["dataset"] == scope["dataset"] and r["task"] == task
            for p in r["periods"] for k,v in p["contrasts"].items()]
    # 04 §4：阶段性目标的进度直接从已核验的公开基准报告算，复用上面同一份 reports，
    # 不另开流程、不要求任何人手填强树读数；取不到可靠匹配就按未知报。
    progress = goals.from_reports(public["reports"], dataset=scope["dataset"], tasks=scope["tasks"])
    local = [dict(key=r["key"], direction=r["direction"], outcome=r["outcome"],
                  mechanisms=r["mechanisms"], action=r["action"], evidence=r["evidence"],
                  positive_controls=[p for p in r["pairs"] if p["auc"] == p["ap"] == "+++"])
             for r in library]
    return dict(schema="research-context-v1", goal="用用户历史周期状态预训练，复验下游收益及泛化",
                working_reference=best[0] if len(best)==1 else dict(name=goal["reference"], scope=previous["scope"],
                    source=previous["study"], historical_only=True),
                cohort_references=best, journal=cases, usable=[r["evidence"] for r in valid],
                challenge=dict(threshold=.2, comparison="strictly_greater", references=["same_input","frozen"],
                               gap=gaps or None, available_reports=public["reports"]),
                goals=dict(target=goals.FOCUS, stages=goals.table(), judgement_unchanged=True,
                           tasks={k: dict(tree_source=v, **goals.assess(
                               {"tree": v["delta"]}, judged=bool(v.get("judged"))))
                                  for k, v in progress.items()}),
                hypothesis=study["question"], priors=priors.catalog(), observations=local,
                recall=memory.recall(library, target),
                unresolved=[r["key"] for r in local if r["outcome"] == "insufficient"],
                counterexamples=[r["key"] for r in local if r["outcome"] == "exclude"],
                explored=tried, unexplored=sorted(set(study["search"])-set(tried)),
                matched={k:levels.scaling(valid, k) for k in ("parameters", "updates", "card_hours")},
                transfer_hints=cycle.recall(study, history, {r["evidence"] for r in valid},
                                            cases["excluded"], source),
                feedback=history, runtime=runtime(valid), windows=experience.across_windows(windows),
                six_arm=strong_control.summarize_history(study, valid),
                capabilities=native_windows.discover(code), execution_authorized=False, registrable=False)


def note(value, history):
    fields(value, "evidence hypothesis confounders defects next_test")
    require(any(row["evidence"] == value["evidence"] for row in history)
            and all(isinstance(v,str) and v.strip() for v in value.values()), "04 §4：研究解释缺少证据或反例")
    return dict(status="open", kind="hypothesis", content=value, sha256=digest(value), registrable=False)


def workload(plan, inputs, seeds):
    """03 §4.2。同执行服务按模型实现、实际输入、父配方和种子查重。"""
    from launcher import device_pool, training_scope
    return device_pool.workload(dict(goal=dict(inputs_sha256=inputs, seeds=seeds, route=training_scope.PUBLIC),
                                     pair=plan["pair"], classes=dict(nodes=plan["nodes"])))


def known_workloads(result, chain):
    last = chain["closed"][-1]
    inputs = last["provenance"]["inputs"]
    known = {r["accepted"]["workload"] for r in chain["closed"] if r["accepted"]}
    # 已有站点首批可能没有新格式签收。按当前模型实现保守排重，不改写旧证据。
    for item in result["feedback"]:
        if item["provenance"]["inputs"] == inputs:
            pair, nodes = research.design(item["study"])
            known.add(workload(dict(pair=pair, nodes=nodes), inputs, item["study"]["seeds"]))
    return known


def precheck(code, result, chain):
    inputs = chain["closed"][-1]["provenance"]["inputs"]
    known = known_workloads(result,chain)
    eligible = []
    installed = research.installed_recipes(code)
    for candidate in result["candidates"]:
        study = candidate["proposal"]
        pair, nodes = research.design(study)
        key = workload(dict(pair=pair, nodes=nodes), inputs, study["seeds"])
        if key in known:
            result["rejected"].append(dict(workload=key, reason="03 §4.2：同一输入已登记相同训练"))
            continue
        known.add(key)
        candidate["workload"] = key
        candidate["installed"] = installed.get(candidate["study_sha256"]) == dict(schema=study["schema"], study=study,
            source=result["plan"]["frozen"]["source"], study_sha256=candidate["study_sha256"])
        eligible.append(candidate)
    result["candidates"] = eligible


def checked_request(args, code, chain, knowledge):
    """临派发重读原件、撤销和最新处置。仅输出固定字段，绝不写服务目录或自动改装版本。"""
    from launcher import research_link
    last = chain["closed"][-1]
    plan = research.receive(code, args.submit, memory=args.memory, journal=args.journal)
    frozen = plan["frozen"]
    context = read(args.submit/"context.json")
    hand = context["continuation"]
    require(hand.get("selection") == context.get("selection") and hand.get("selection")
            and hand["selection"]["chosen"] == hand["recipient"]
            and hand["selection"]["journal"] == digest(cycle.restore(args.memory,None,[],args.journal)[0]["events"]),
            "04 §4：选题依据或处置已变动，须重新提案")
    expected = station.request(last, frozen["study_sha256"], frozen["source"], digest(hand["selection"]))
    require(chain == context["station"] and hand["parent"] == expected["parent"]
            and hand["evidence"] == expected["evidence"] and context["knowledge_sha256"] == knowledge_hash(knowledge)
            and any(c["study_sha256"] == hand["recipient"] and c["installed"] for c in context["candidates"])
            and research_link.select(code, hand["recipient"]) == frozen,
            "00 §5.3：上游改变或配方尚未采纳，请按已安装版本重新提案")
    require(station.scan(args.archive, args.series) == chain, "03 §4.2：签收状态改变")
    save(args.out/"request.json", expected)
    # 部署端只读取这一次成功调用的标准输出。等待、撤销和失败不重放旧文件。
    print(canonical(expected).decode("utf-8"))


def prepare(code, study, rounds, out):
    """04 §4。批量预检一条可达的研究路径，不制造胜负、证据或直接授权。"""
    require(1 <= rounds <= 8, "03 §4：请分批生成研究候选")
    axes = {study["factor"]}
    for i in range(rounds):
        extended = inquiry.extend(code, study, [study["factor"]])
        # 先冻结尚未研究的单因素，不预设哪种科研结果会出现。实际选题仍须按独立回传排序。
        def new_axes(rows, rng):
            independent = [r for r in strategies.adaptive(rows, rng)
                           if len(r["changes"]) == 1 and r["factor"] not in axes]
            return independent
        rows = strategies.propose(code, extended, [], parent=study, limit=1, strategy="prepare",
                                  policies={"prepare":new_axes})
        if not rows:
            require(i, "04 §4：没有可预编的独立因素")
            break
        study = decode(canonical(rows[0]["proposal"]))
        axes.add(study["factor"])
        frozen = research.compile_plan(code, study)["frozen"]
        research.save_recipe(code, out, frozen)
        print(i+1, study["factor"], frozen["study_sha256"])


def selected_test(result, selected, *, manual=False):
    """04 §4。记下实际检验的问题。诊断不是已经执行的消融，也不取代冻结主判据。"""
    doc = selected["proposal"]
    diagnosis = result.get("diagnosis")
    fallback = None
    if diagnosis and diagnosis["prioritize_objective"] and doc["factor"] != "pretrain.objective":
        parent = result["plan"]["frozen"]["study"]
        if manual:
            fallback = "人工选题，另保留原诊断"
        elif selected["basis"] == "retest":
            fallback = "先换独立种子核对原题的初始化争议"
        elif result.get("program_design"):
            fallback = "遵守预登记子图和阶段依赖"
        elif parent["factor"] == "pretrain.objective" and selected["action"] == "pivot":
            fallback = "本轮目标已被否定，须转向其他因素"
        else:
            fallback = "按策略与约束选中其他比较，目标诊断仍待检验"
    if selected["basis"] == "retest":
        interpretation = "原配方和主判据固定，按任务复核新种子组与原组的指定比较，分别报告主效应和初始化效应。"
    elif doc["factor"].startswith(("model.", "finetune.")):
        interpretation = "分别报告预训练与随机臂相对各自消融的差值。两者同时改善不能单独归功于预训练。"
    else:
        interpretation = "按冻结判据比较配对消融，另列相对随机初始化的变化和留出探针，不能用探针替代下游结果。"
    return dict(selected=selected["study_sha256"], factor=doc["factor"], comparison=doc["ablation"],
                interpretation=interpretation,
                question=doc["question"]["hypothesis"], counterexample=doc["question"]["counterexample"],
                fallback=fallback, conflicts=selected.get("conflicts",[]))


def select(result, code, chain, settings, events, choice):
    """04 §4。安装只影响能否送审与执行，不改变选题顺序。"""
    precheck(code, result, chain)
    # 优先复验也占一个候选名额，不能因为插入复验而超过上限。
    limit = 1 if result.get("program_design") else settings["limit"]
    options = result["candidates"] = result["candidates"][:limit]
    if not options:
        return choice
    top = options[0]
    manual = choice is not None
    if settings["automatic"]:
        choice = top["study_sha256"]
    if result.get("program_design"):
        settings = dict(settings, automatic=False)
    if top.get("origin"):
        settings = dict(settings, automatic=settings["automatic"] and top["origin"]["kind"] == "automatic"
                        and top["reproduced"])
    chosen = choice or top["study_sha256"]
    selected = next((c for c in options if c["study_sha256"] == chosen),None)
    require(selected, "04 §4：所选候选未通过本轮决策或能力核验")
    ranked = [{k:c[k] for k in ("study_sha256", "workload", "installed", "basis", "base_evidence",
              "factor", "score", "attempts", "review", "gain", "instability", "retained", "diagnostic_retests")}
              for c in options]
    for row, candidate in zip(ranked, options, strict=True):
        if candidate.get("axis_history"):
            row["axis_history"] = candidate["axis_history"]
    result["selection"] = dict(schema="research-selection-v1", policy=settings, ranked=ranked,
        parent=chain["closed"][-1]["evidence"], used=sorted(result["usable"]), journal=digest(events),
        knowledge=result["knowledge_sha256"], source=result["plan"]["frozen"]["source"],
        ticket=top.get("ticket"), origin=top.get("origin"), program=result.get("program_design"), precedents=result.get("precedents",[]), diagnosis=result.get("diagnosis"),
        chosen=chosen, rejected=digest(result["rejected"]), recovery=selected.get("recovery",[]),
        test=selected_test(result,selected,manual=manual))
    if selected.get("basis") == "retest":
        result["selection"]["test"]["cases"] = selected["diagnostic_retests"]
    if "follow_up" in result:
        for row in result["follow_up"]:
            if row["status"] == "proposed" and row["study"] != chosen:
                row["status"] = "pending"
        result["selection"]["follow_up"] = result["follow_up"]
    return choice


def audit_decisions(args, code, chain, knowledge, state, history):
    """从各批当时可见的独立回传重排，实际清账和可用科研证据分列。"""
    closed = chain["closed"]
    excluded = set(inquiry.journal(inquiry.agenda(history),state["events"])["excluded"])
    pages = {}
    if args.memory:
        for path in args.memory.glob("*.json"):
            body = read(path)["body"]
            trace = body["decision"].get("selection")
            if trace:
                pages[digest(trace)] = (trace,body["events"])
    reports = []
    consecutive = 0
    for i, child in enumerate(closed[1:], 1):
        ack = child["accepted"]
        key = ack["request"].get("decision")
        reason = None
        if excluded.intersection(r["evidence"] for r in closed[:i+1]):
            reason = "隔离证据或其后继"
        elif not key or key not in pages:
            reason = "缺原选择记录或旧版请求"
        else:
            trace, events = pages[key]
            policy = trace["policy"]
            if not policy["automatic"]:
                reason = "人工、预登记、开发补题或未复得原自动选择"
            elif events != state["events"][:len(events)] or digest(events) != trace["journal"]:
                reason = "处置历史不一致"
            elif trace["source"] != guard.code_digest(code) or trace["knowledge"] != args.knowledge_sha256:
                reason = "须用当时安装及知识库复算"
            else:
                prefix = dict(chain, closed=closed[:i], continuations=i-1)
                opts = argparse.Namespace(**policy, memory=args.memory, drive=True, choose=None, discover=True, reference=None,
                                          knowledge_sha256=args.knowledge_sha256)
                result, chosen = recommend(opts,code,history[i-1]["study"],history[:i],events,knowledge,prefix)
                if (result.get("blocked") or digest(result.get("selection")) != key or chosen != child["study"]
                        or not any(c["study_sha256"] == chosen and c["workload"] == ack["workload"]
                                   and c["installed"] for c in result["candidates"])):
                    reason = "原始回传重排、选题或工作量不符"
        consecutive = 0 if reason else consecutive+1
        reports.append(dict(study=child["study"], decision=key, issue=reason))
    report = dict(chain, research=reports, autonomous=consecutive, excluded=sorted(excluded),
                  verified=consecutive >= 3)
    save(args.out/"station.json", report)
    require(report["verified"], "04 §4：清账已核对，缺少连续三次可复算且未撤销的自主决策")


def recommend(args, code, doc, history, events, knowledge, chain):
    """04 §4。派发与事后复算调用同一提案入口，不读取后续批次。"""
    if chain:
        last = chain["closed"][-1]
    result = context(code, doc, history, args.reference, events, knowledge=knowledge)
    result["knowledge_sha256"] = knowledge_hash(knowledge)
    inherited = None
    if chain:
        result["station"] = chain
        inherited = next((r for r in history if r["evidence"] == last["evidence"]
                          and r["provenance"]["source"] != guard.code_digest(code)), None)
        # 04 §4。单链后继继承选题依据。撤销祖先后，先隔离其后继，不能只阻止末批。
        if result["journal"]["excluded"]:
            result["blocked"] = "withdrawn"
            inherited = None
        if inherited:
            result["inherited"] = inherited["evidence"]
    result["plan"] = research.compile_plan(code, doc)
    valid = [r for r in history if r["evidence"] in result["usable"]]
    if chain:
        if not inherited and not result.get("blocked"):
            require(last["evidence"] in result["usable"], "04 §4：同版存在多个来源，不能自动选择")
        # 只对实际接收范围计票。异版仅允许沿最后一道原题判据另立假设。
        require(all(all(r["provenance"][k] == last["provenance"][k] for k in ("inputs", "evidence"))
                    for r in valid), "01 §8：训练来源改变")
    active = [c["factor"] for c in result["journal"]["cases"] if c["evidence"] in result["usable"]
              and c["state"] in ("open","retest")
              and c["result"] in ("retain","disputed","counterexample")]
    current = inherited or next((r for r in valid if digest(r["study"]) == digest(doc)),None)
    diagnosis = inquiry.diagnosis(current)
    reviews = inquiry.initialization_review(current, valid)
    result["initialization_review"] = reviews
    result["control_initialization_review"] = inquiry.initialization_review(current, valid, control=True)
    if reviews and current["primary"]["action"] == "explore" and any(r["result"] != "retain" for r in reviews):
        # 最后一组种子的改善不能抹掉前一组的反例。
        diagnosis = dict(diagnosis or dict(evidence=current["evidence"], reason="initialization_dispute"),
                         reviews=reviews,
                         question="分任务复核独立种子组的初始化争议")
    if diagnosis:
        diagnosis["prioritize_objective"] = args.strategy == "adaptive" and strategies.objective_hint(current, diagnosis)
    scheduled = getattr(args, "scheduled", None)
    space = (inquiry.extend(code,doc,result["explored"], history=valid, diagnostic=bool(diagnosis and diagnosis["prioritize_objective"]))
             if not scheduled and not result.get("blocked") and (args.discover or args.drive or current) else doc)
    require(args.scale_by or args.tolerance == 0, "04 §4：须登记匹配尺度")
    if args.scale_by:
        result["pilots"] = levels.budget_design(doc,args.scale_by,valid,args.tolerance)
        space = dict(space,matching=dict(axis=args.scale_by,tolerance=args.tolerance))
    result["rejected"] = []
    past = [r for r in history if r["evidence"] not in result["journal"]["excluded"]]
    hints = inquiry.precedents(current, past) if current and not result.get("blocked") else []
    # 04 §4。首次选题尚无当前研究回传，不能生成有证据的强对照结论。
    decision = None
    if current and current["study"]["recipe"]["algorithm"]["name"] == "next":
        decision = strong_control.research_decision(current, history=valid)
    result.update(precedents=hints, diagnosis=diagnosis,
                  strong_control_decision=decision,
                  historical_axes=sorted({h["factor"] for h in hints
                                          if h["source"] != result["plan"]["frozen"]["source"]}))

    known = known_workloads(result,chain) if chain and not scheduled else set()

    def eligible(study):
        pair, nodes = research.design(study)
        key = workload(dict(pair=pair,nodes=nodes),last["provenance"]["inputs"],study["seeds"])
        if key in known:
            result["rejected"].append(dict(workload=key, reason="03 §4.2：同一输入已登记相同训练"))
            return False
        known.add(key)
        return True

    retry = None
    if not scheduled and current and not result.get("blocked"):
        retry, result["follow_up"] = strategies.follow_up(code,current,history,result["journal"],
                                                         eligible=eligible if chain else None)
        if retry:
            retry.update(diagnosis=diagnosis, precedents=hints)

    if scheduled:
        from rsi import program
        report, pending = scheduled
        result["program_design"] = report.get("design")
        result["program"] = report
        if not pending:
            result["blocked"] = report["status"]
        candidates = [program.candidate(p,history[-1],report["design"]) for p in pending]
        if not chain:
            candidates = candidates[:args.limit]
    elif result.get("blocked"):
        candidates = []
    else:
        candidates = strategies.propose(code, space, valid, strategy=args.strategy, limit=args.limit,
            priorities=active, rejected=result["rejected"], parent=doc, inherited=inherited,
            precedents=hints, diagnosis=diagnosis, eligible=eligible if chain else None, retry=retry)
    result.update(search=space["search"], candidates=candidates)
    result["unexplored"] = sorted(set(space["search"])-set(result["explored"])-set(result["historical_axes"]))

    for row in result.get("follow_up", []):
        if row["status"] == "proposed" and retry not in candidates:
            row["status"] = "pending"
    choice = args.choose
    if chain:
        require(result["knowledge_sha256"] == args.knowledge_sha256, "04 §4：知识库在读取期间变化")
        settings = dict(automatic=args.drive and not args.choose, strategy=args.strategy, limit=args.limit,
                        scale_by=args.scale_by, tolerance=args.tolerance)
        choice = select(result, code, chain, settings, events, choice)
        if getattr(args,"alternative",None):
            require(current and not result.get("blocked") and not scheduled and not args.choose,
                    "04 §4：本轮不允许替代提议")
            previous = cycle.restore(args.memory,None,[],None)[0].get("decision",{})
            request = read(args.alternative)
            trace = result.get("selection")
            proposal = development.alternative(code,request,previous,current,trace)
            # 竞争假设有自己的登记和选择摘要。再次检查实际训练图，不能只换标题。
            result["candidates"] = [proposal]
            choice = select(result,code,chain,dict(settings,automatic=False),events,proposal["study_sha256"])
            require(proposal.get("workload") and proposal["workload"] != trace["ranked"][0]["workload"],
                    "03 §4.2：替代提议与已登记或原推荐的训练相同")
            result["selection"]["alternative"] = dict(selection=request["selection"], reason=request["reason"],
                                                       original=trace["chosen"],
                                                       development_only=proposal["development_only"])
        if scheduled and not result.get("blocked") and not result["candidates"]:
            result["blocked"] = "hold"
        if not result.get("blocked") and not getattr(args, "replay", False) and not getattr(args,"alternative",None):
            # 同一父回传的待办按追加顺序恢复。普通预览和无关交接不能隐式撤销票据。
            issued, pending_ticket, superseded = {}, None, set()
            for path in sorted(args.memory.glob("*.json")):
                hand = read(path)["body"]["decision"]
                if hand.get("evidence") != last["evidence"]:
                    continue
                trace = hand.get("selection", {})
                if hand.get("ticket"):
                    issued[hand["ticket"]] = hand
                    superseded.discard(hand["ticket"])
                    if trace.get("alternative"):
                        pending_ticket = hand["ticket"]
                if pending_ticket and trace.get("supersedes") == pending_ticket:
                    superseded.add(pending_ticket)
                    pending_ticket = None
            adopted = development.recover(code,chain,events,args.knowledge_sha256,history[-1],issued,
                                          superseded=superseded)
            if pending_ticket:
                if args.choose and not adopted and result.get("selection"):
                    result["selection"]["supersedes"] = pending_ticket
                else:
                    require(adopted and adopted["ticket"] == pending_ticket,
                            "04 §4：竞争假设仍待原开发票据采纳，预览或唤醒不能改写交接")
            if adopted:
                require(adopted["program"] == result.get("program_design")
                        and (not scheduled or adopted["study_sha256"] == choice),
                        "04 §4：开发返回不属于当前计划或待执行子图")
                # 即使曾自动选择，也必须用当时的问题与本版策略复得原排名。仅忽略新增安装状态。
                original = issued[adopted["ticket"]].get("selection")
                def science(trace):
                    return dict(trace, ranked=[{k:v for k,v in row.items() if k != "installed"}
                                                for row in trace["ranked"]])
                adopted["reproduced"] = bool(original and result.get("selection")
                                              and science(original) == science(result["selection"]))
                if adopted["reproduced"]:
                    proposal = next(c for c in result["candidates"] if c["study_sha256"] == adopted["study_sha256"])
                    adopted.update(recovery=proposal.get("recovery",[]), conflicts=proposal.get("conflicts",[]))
                result.pop("selection",None)
                result["candidates"] = [adopted]
                choice = select(result, code, chain, settings, events, args.choose)
                if original and original.get("alternative"):
                    result["selection"]["alternative"] = original["alternative"]
    if result.get("selection"):
        result["selected_test"] = result["selection"]["test"]
    elif result["candidates"]:
        chosen = choice or result["candidates"][0]["study_sha256"]
        selected = next((c for c in result["candidates"] if c["study_sha256"] == chosen),None)
        if selected:
            result["selected_test"] = selected_test(result,selected,manual=bool(choice))
    return result, choice


def listen(argv, root):
    """00 §5.3。独立事件只唤醒宿主。事件不得指定路径、配方或待发请求。"""
    import sys
    from rsi.recorded import valid_hash
    for line in sys.stdin.buffer:
        event = decode(line)
        fields(event,"event id")
        require(event["event"] in ("feedback","closing","installed","accepted","journal"),
                "04 §4：未知研究唤醒事件")
        folder = root/valid_hash(event["id"])
        # 重复通知绝不再输出上次的请求。中断后需新事件重读原件。
        if folder.exists():
            continue
        main([*argv, "--out",str(folder)])
        sys.stdout.flush()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code", type=Path)
    parser.add_argument("--knowledge", type=Path)
    parser.add_argument("--knowledge-sha256")
    parser.add_argument("--trust", type=Path)
    parser.add_argument("--series", help="独立站点预算编号，按实际签收和清账恢复")
    parser.add_argument("--develop", type=Path, help="在独立开发目录编译原交接对应的返回件")
    parser.add_argument("--replication-inbox", type=Path, action="append", default=[],
                        help="经独立端签收清账的 L4 外域投递，仅补齐预登记覆盖")
    parser.add_argument("--program", action="store_true", help="依分级预登记和回传输出下一批单窗计划")
    parser.add_argument("--checks", type=Path, help="L0、L1 独立只读检查投递")
    parser.add_argument("--scaling", type=Path, help="固定预算、规模轴和匹配条件")
    parser.add_argument("--prepare", type=int, help="离线预编下一批待采纳配方的最大深度")
    parser.add_argument("--drive", action="store_true", help="按最近清账选题，已安装且再次核对后输出规范请求")
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--submit", type=Path, help="发出复核过的摘要请求，参数为前次提案目录")
    parser.add_argument("--study", type=Path, help="首次必填，后续默认恢复上轮选定的研究")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--feedback", type=Path, action="append", default=[])
    parser.add_argument("--memory", type=Path, help="研究宿主追加索引目录，重启时继续指定同一目录")
    parser.add_argument("--archive", type=Path, help="服务只读回传根目录，每个子目录一轮")
    parser.add_argument("--choose", help="按本轮候选研究摘要选择下一题草案")
    parser.add_argument("--alternative", type=Path, help="引用已落页的自动选择，以独立登记的竞争假设替代")
    parser.add_argument("--note", type=Path)
    parser.add_argument("--journal", type=Path)
    parser.add_argument("--reference", help="选定本版同范围的回执摘要")
    parser.add_argument("--discover", action="store_true")
    parser.add_argument("--scale-by", choices=("parameters","updates","card_hours"))
    parser.add_argument("--tolerance", type=float, default=0.)
    parser.add_argument("--levels", type=Path)
    parser.add_argument("--replica", type=Path, action="append", default=[],
                        help="05 §3：与主研究共同绑定 L4 的单窗 L3 子计划，可重复指定")
    parser.add_argument("--strategy", choices=strategies.STRATEGIES, default="adaptive")
    parser.add_argument("--limit", type=int, default=8)
    parser.add_argument("--outbox", type=Path, help="把开发任务幂等投递到独立开发队列")
    parser.add_argument("--listen",action="store_true",help="从标准输入逐行接收站点唤醒事件")
    args = parser.parse_args(argv)
    require(not args.alternative or (args.drive and args.series and args.memory and not any((
            args.listen,args.choose,args.program,args.scaling,args.submit,args.audit,args.scale_by))),
            "04 §4：竞争假设只在单次站点选题中另行登记")
    if args.listen:
        import sys
        require(args.drive and args.series and args.memory and not args.choose and not args.submit and not args.audit,
                "04 §4：事件驱动只接受自动站点模式")
        command = list(sys.argv[1:] if argv is None else argv)
        command.remove("--listen")
        return listen(command,plain(args.out))
    scheduled = args.program or bool(args.scaling)
    require(not args.replication_inbox or (args.program and args.series and args.drive),
            "05 §3：外域投递只用于站点分级复验")
    require(not args.outbox or args.drive, "04 §4：开发队列只接收站点交接")
    require(not (scheduled and args.series) or
            (args.drive and not args.choose and not args.scale_by and (args.program or not args.levels)),
            "04 §4：站点只按预登记子图驱动，不允许手选或另换匹配轴")
    require(not args.replica or args.levels, "05 §3：跨域复验需要完整分级预登记")
    code = plain(args.code) if args.code else guard.SOURCE
    knowledge = plain(args.knowledge) if args.knowledge else code/"doc"/"research"
    require(not (args.audit or args.submit or args.trust or args.drive) or args.series, "03 §4.2：须指定站点预算")
    require(not args.knowledge_sha256 or args.knowledge_sha256 == knowledge_hash(knowledge),
            "04 §4：知识库版本不符")
    require(sum([args.prepare is not None, bool(args.develop), args.program, bool(args.scaling)]) <= 1
            and (not args.checks or args.program)
            and (not (args.program or args.scaling) or (args.study and not args.replica)),
            "04 §4：研究规划模式冲突或缺少模板")
    if args.develop:
        require(args.study and not (args.series or args.memory or args.archive or args.feedback),
                "00 §5：开发交接只读取任务与已实现的新题")
        guard.disjoint(code, args.out)
        development.build(code,read(args.develop),read(args.study),args.out)
        return
    if args.prepare is not None:
        require(not (args.series or args.feedback or args.archive or args.memory) and args.study,
                "04 §4：离线预编仅接收显式计划，不处理站点证据")
        guard.disjoint(code, args.out)
        prepare(code, read(args.study), args.prepare, args.out)
        return
    chain = None
    if args.series:
        from rsi import handoff
        require(args.archive and args.code and args.knowledge and args.knowledge_sha256 and args.trust
                and not args.feedback and (scheduled or not args.study) and not args.reference and (args.memory or args.audit)
                and sum(map(bool, (args.submit, args.audit, args.drive))) <= 1, "00 §5.3：需要独立站点的代码、可信副本、只读归档和知识版本")
        require(not handoff._external(code, args.trust)["test_only"]
                and code == Path(__file__).resolve().parents[1], "00 §5.3：须从已发布的目标安装运行")
        guard.disjoint(args.trust, args.out, *[p for p in (args.memory,args.outbox) if p])
        guard.disjoint(code, args.archive, knowledge, args.out,
                       *[p for p in (args.memory,args.outbox,args.checks) if p], *args.replication_inbox)
        chain = station.scan(args.archive, args.series, audit=args.audit)
        if chain["status"] != "closed":
            save(args.out/"station.json", chain)
            return
        last = chain["closed"][-1]
        if args.submit:
            checked_request(args, code, chain, knowledge)
            return
    state, history = cycle.restore(args.memory, args.archive, args.feedback, args.journal)
    doc = read(args.study) if args.study else state.get("pending")
    if chain:
        require(state["archives"] == [str(plain(args.archive))]
                and set(state["receipts"].values()) == {r["evidence"] for r in chain["closed"]},
                "03 §4.2：研究索引与同账本归档不一致")
        doc, = (r["study"] for r in history if r["evidence"] == last["evidence"])
    require(isinstance(doc, dict), "04 §4：首次运行须指定研究计划")
    cycle.separate(state, args.memory, args.out)
    if chain:
        records = {r["evidence"]:r for r in history}
        history = [records[r["evidence"]] for r in chain["closed"]]
    if scheduled:
        from rsi import program
        args.scheduled = program.run(code,read(args.study),history,state["events"],args,station=bool(chain))
        if not chain:
            return
    if args.audit:
        audit_decisions(args, code, chain, knowledge, state, history)
        return
    result, choice = recommend(args, code, doc, history, state["events"], knowledge, chain)
    if scheduled:
        program.write_pending(code, args.out, *args.scheduled, station=True, choice=choice)
    if args.note:
        result["analysis"] = note(read(args.note), history)
    if args.levels and not scheduled:
        result["preregistration"] = levels.register(read(args.levels)["levels"])
        if args.replica:
            plans = [result["plan"]] + [research.compile_plan(code, read(path)) for path in args.replica]
            clean = [r for r in history if r["evidence"] not in result["journal"]["excluded"]]
            result["bound"] = levels.replication(result["preregistration"], plans, clean)
        else:
            result["bound"] = levels.bind(result["preregistration"], doc)
    cycle.finish(result, state, args.memory, args.out, choice, code=code)
    if args.outbox and result["continuation"].get("ticket"):
        ticket = read(args.out/"development.json")
        require(digest(ticket["body"]) == result["continuation"]["ticket"] == ticket["sha256"],
                "04 §4：开发交接在投递前变化")
        save(args.outbox/(ticket["sha256"]+".json"),ticket)
    if args.drive and result["continuation"].get("delivery") == "await_acceptance":
        args.submit = args.out
        checked_request(args, code, chain, knowledge)


if __name__ == "__main__":
    main()
