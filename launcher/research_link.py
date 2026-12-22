"""负责人发起的独立开发分支。00 §5.3、03 §4.2。仅选择已随版本发布的冻结图。

宿主只能提议摘要。前批投递位置、账本、实际窗口、安装和允许任务均来自独立部署端。
这里不接收研究者提供的训练内容、路径、签名、设备选择或费用。
"""
from pathlib import Path


def select(code, key):
    from rsi.recorded import valid_hash
    from rsi.schema import read, require
    from rsi import research

    path = code/"recipes"/("research_"+valid_hash(key)+".json")
    if not path.exists():
        path = code/"recipes"/"next_transfer.json"
    frozen = read(path)
    require(frozen.get("schema") == research.V2 and frozen.get("study_sha256") == key,
            "00 §5.3：研究摘要不在当前已安装的 v2 配方中")
    # 交付源码、登记条件和实际配方由原 research_plan.bind 再次核验。
    return frozen


def follow(site, scope, previous, request):
    """部署端以只读上批完整投递和既有清账为准。异版可复核原题，不跨版本合票。"""
    from rsi import experience, handoff
    from rsi.schema import digest, fields, plain, require

    # 04 §4。摘要只用于事后复算，不能替代下方独立复核，不能提升权限。
    decision = request.get("schema") == "research-request-v2"
    fields(request, "schema budget_id closing parent evidence recipient source" + (" decision" if decision else ""))
    if decision:
        from rsi.recorded import valid_hash
        valid_hash(request["decision"])
    inbox = plain(Path(previous))
    handoff._immutable(inbox)
    handoff._immutable(inbox.parent)
    closing = site["closing"]
    require((decision or request["schema"] == "research-request-v1") and "transfer" in scope and closing
            and request["budget_id"] == site["series_id"] and request["closing"] == digest(closing)
            and closing["closed"] is True and closing["pending"] == 0
            and handoff._input(inbox, "closing-"+digest(closing)+".json") == closing,
            "03 §4.2：续接须绑定同账本最近一次清账原件")
    event = handoff._input(inbox, "round-1.json")
    record = experience.analyze(event)
    old = record["study"]
    summary = event["summary"]
    totals = closing["totals"]
    require(event["budget_id"] == site["series_id"] and record["evidence"] == request["evidence"]
            and digest(old) == request["parent"] and record["provenance"]
            and record["provenance"]["inputs"] == scope["inputs_sha256"]
            and record["provenance"]["evidence"] == scope["evidence_sha256"]
            and summary["trials"] == totals["trials"] and summary["hours"] == totals["card_hours"]
            and summary["queries"] == totals["queries"] and record["primary"]["action"] in ("advance","explore","pivot"),
            "04 §4：前批清账、回传来源或研究处置不允许续接")
    frozen = select(Path(site["paths"]["code"]), request["recipient"])
    study = frozen["study"]
    require(frozen["source"] == request["source"] and request["recipient"] != request["parent"]
            and study["data"] == old["data"], "00 §5.3：续接版本、任务或时间范围变化")
    if record["primary"]["action"] == "advance":
        rule = record["primary"]["rule"]
        section, field = old["factor"].split(".")
        require(study["factor"] == old["factor"] and study["recipe"][section][field] == rule["target"]
                and study["ablation"][section][field] == old["recipe"][section][field],
                "04 §4：推进条件不符")
    if record["primary"]["action"] == "pivot":
        require(study["factor"] != old["factor"], "04 §4：否定后不得继续沿原因素推进")
    return dict(scope, continuation=request)


def acknowledge(ctx, book):
    """只有真正登记且首份派单已签名才签收。调度中断重放同一派单时允许幂等投递。"""
    from launcher import dispatch, round_service
    from rsi.schema import digest, read, require

    plan = book["proposal"]
    if "source" not in plan.get("classes", {}) or book["done"] or not getattr(ctx, "device_scope", False):
        return
    graph = book["graph"]
    budget = ctx.budget
    existing = dispatch._message(ctx, "research-accepted")
    if existing:
        require(existing["graph"] == graph["graph_sha256"] and existing["registration"] == book["registration"],
                "03 §4.2：签收与已登记研究不符")
        if not (ctx.paths["inbox"]/"research-accepted.json").exists():
            from launcher import intake
            intake._publish(ctx.paths["inbox"]/"research-accepted.json", existing)
        return
    reservation = next((r for r in book["pending"].values()
                        if (ctx.paths["state"]/("grant-"+r["ticket"]+".json")).exists()), None)
    if not reservation:
        return
    job = reservation["job"]["fingerprint"]
    name = "register-"+graph["graph_sha256"]
    require(reservation["registration"] == book["registration"]
            and digest(read(ctx.paths["state"]/(name+".json"))) == book["registration"]
            and dispatch._message(ctx, name) == dict(graph=graph, proposal=plan, budget=budget)
            and dispatch._message(ctx, "grant-"+reservation["ticket"]) == dict(reservation=reservation, pair=plan["pair"]),
            "03 §4.2：缺少相同图的签名登记或派单")
    message = dict(schema="research-accepted-v1", budget_id=budget["budget_id"],
                   prior={k:budget["prior_"+k] for k in ("rounds","trials","card_hours","queries")},
                   closing=budget["closing_sha256"], authorization=ctx.permit["authorization_sha256"],
                   registration=book["registration"], graph=graph["graph_sha256"],
                   workload=budget["workload_sha256"], study=plan["goal"]["study_sha256"],
                   commit=budget["commit"], source=plan["classes"]["source"],
                   request=plan["goal"].get("continuation"),
                   first_job=job, dispatch=digest(reservation))
    round_service._publish(ctx, "research-accepted", message)



def stopped(ctx, book):
    """03 §4.2。中止只通报状态，不释放预留、不重启或推进研究。"""
    from launcher import round_service
    if (getattr(ctx, "device_scope", False) and book["stop"] and book["stop"] != "space_exhausted"
            and "source" in book.get("proposal", {}).get("classes", {})):
        round_service._publish(ctx, "research-stopped", dict(schema="research-stopped-v1",
            budget_id=ctx.budget["budget_id"], authorization=ctx.permit["authorization_sha256"],
            graph=book["graph"]["graph_sha256"], reason=book["stop"]))
