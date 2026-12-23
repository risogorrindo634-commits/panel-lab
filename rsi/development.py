"""00 §5.2–5.3。开发任务只交换研究内容。宿主只从已采纳安装取回结果，不执行开发目录代码。"""
from rsi import decisions, research
from rsi.schema import digest, fields, read, require, save


def identity(chain, events, knowledge):
    last = chain["closed"][-1]
    return dict(budget=chain["budget_id"], closing=digest(last["closing"]), evidence=last["evidence"],
                parent=last["study"], journal=digest(events), knowledge=knowledge)


def origin(hand):
    """04 §4。自动取回人工题仍属人工选题。无原始选择的开放题归开发方。"""
    trace = hand.get("selection")
    if not trace:
        return dict(kind="developer", selection=None)
    require(trace["chosen"] == hand["recipient"], "04 §4：开发任务和初次选择不一致")
    kind = "automatic" if trace["policy"]["automatic"] else "manual"
    if hand.get("program_design"):
        kind = "program"
    return dict(kind=kind, selection=digest(trace))


def issue(out, result, events):
    """证据和停止条件随问题交给开发 Agent，不包含账号、路径、数据或执行凭据。"""
    hand = result["continuation"]
    if hand.get("delivery") != "await_adoption" and hand["status"] != "needs_hypothesis":
        return
    link = identity(result["station"], events, result["knowledge_sha256"])
    proposal = next((c["proposal"] for c in result.get("candidates",[])
                     if c["study_sha256"] == hand["recipient"]), None)
    diagnosis = result.get("diagnosis")
    if diagnosis and result.get("selected_test"):
        # 开发端要看到最终对照和转向原因，不能照原诊断改回被禁用的因素。
        diagnosis = dict(diagnosis, selected_test=result["selected_test"])
    body = dict(schema="research-development-v2", link=link, action=hand["decision"]["action"],
                origin=origin(hand), proposal=proposal, diagnosis=diagnosis,
                precedents=result.get("precedents",[]), program=result.get("program_design"),
                study=result["plan"]["frozen"]["study"], recipient=hand["recipient"],
                required=["causal", "mask", "gradient", "signals", "controls", "preflight"],
                issues=result["journal"]["cases"], rejected=result["rejected"], execution_authorized=False)
    if hand.get("selection",{}).get("alternative"):
        body["alternative"] = hand["selection"]["alternative"]
    if hand.get("selection",{}).get("recovery"):
        body["recovery"] = hand["selection"]["recovery"]
    hand["ticket"] = digest(body)
    save(out/"development.json", dict(body=body, sha256=hand["ticket"]))


def compatible(old, new, action, program=None, *, recovery=()):
    """交接不提供改变范围、种子以外的控制变量或预登记推进条件的捷径。"""
    require(new["schema"] == research.V2 and old["data"] == new["data"] and (program or new["level"] == old["level"])
            and action in ("advance","explore","pivot"), "04 §4：开发交接范围、级别或处置错误")
    if action == "pivot":
        require(research.respects_pivot(old, new, recovery=recovery), "04 §4：否定后不得沿原轴推进或借接收臂绕过转向")
    if action == "advance":
        section, key = old["factor"].split(".")
        require(new["factor"] == old["factor"] and new["recipe"][section][key] == decisions.rule(old)["target"]
                and new["ablation"][section][key] == old["recipe"][section][key],
                "04 §4：推进必须复现预登记目标")
    research.check_budget_axis(new)


def build(code, ticket, study, out):
    """开发分支在完成实现后编译。输出走原 PR 采纳，禁止复制进运行版本。"""
    body = ticket["body"]
    require(ticket["sha256"] == digest(body) and body["schema"] == "research-development-v2"
            and body["execution_authorized"] is False and digest(body["study"]) == body["link"]["parent"]
            and (body["proposal"] is None or body["proposal"] == study)
            and body["recipient"] in (None,digest(study)), "04 §4：任务或指定配方漂移")
    compatible(body["study"], study, body["action"],body["program"], recovery=body.get("recovery", ()))
    frozen = research.compile_plan(code,study)["frozen"]
    link = body["link"]
    result = dict(schema="research-return-v2", link=link, ticket=ticket["sha256"],
                  origin=body["origin"], program=body["program"],
                  source=frozen["source"], recipient=frozen["study_sha256"], execution_authorized=False)
    research.save_recipe(code, out, frozen)
    save(out/("resume_"+link["evidence"][:12]+".json"),result)


def recover(code, chain, events, knowledge, record, issued, *, superseded=()):
    """只消费当前父回传对应的已安装返回件，旧账、旧处置、不同输入或未采纳配方都不可接续。"""
    key = record["evidence"]
    path = code/"recipes"/("resume_"+key[:12]+".json")
    if not path.exists():
        return None
    result = read(path)
    fields(result, "schema link ticket source recipient execution_authorized origin program")
    from rsi.recorded import valid_hash
    require(valid_hash(result["ticket"]) in issued, "04 §4：开发任务缺少本轮原交接")
    # 04 §4。明确替代的提案仍保留原票据供追溯，迟到的开发返回没有选题资格。
    if result["ticket"] in superseded:
        return None
    recipient = valid_hash(result["recipient"])
    original = issued[result["ticket"]]
    require(original and original["ticket"] == result["ticket"] and result["origin"] == origin(original)
            and original.get("program_design") == result["program"],
            "04 §4：开发返回的选题来源或计划不符")
    require(result["schema"] == "research-return-v2" and result["execution_authorized"] is False
            and result["link"] == identity(chain,events,knowledge), "04 §4：交接已过期或处置变化")
    frozen = research.installed_recipes(code).get(recipient)
    require(frozen, "00 §5.3：开发返回对应的研究未安装")
    study = frozen["study"]
    action = record["primary"]["action"]
    require(original["recipient"] in (None,recipient), "04 §4：开发返回替换指定研究")
    # 采纳时从原始选择页取回回退链，不采信返回方给出的解释。
    recovery = original.get("selection", {}).get("recovery", [])
    compatible(record["study"],study,action,result["program"], recovery=recovery)
    require(frozen == research.compile_plan(code,study)["frozen"] and result["source"] == frozen["source"]
            and digest(study) == recipient, "00 §5.3：已采纳实现或接收配方漂移")
    return dict(factor=study["factor"], recipe=study["recipe"], changes=["development"], proposal=study,
                study_sha256=recipient, parent_study=result["link"]["parent"], action=action,
                evidence=[key], base_evidence=key, basis="adopted", review=True, retained=[],
                diagnostic_retests=[], ticket=result["ticket"], origin=result["origin"],
                program=result["program"], recovery=recovery, score=0, gain=None, instability=None, attempts=1,
                routine=False, execution_authorized=False)


def alternative(code, request, previous, current, trace):
    """04 §4。另立竞争假设，引用已经落页且本轮可复算的选择。不得借此修改旧票据。"""
    fields(request,"selection reason study" + (" development_only" if "development_only" in request else ""))
    pending = request.get("development_only",False)
    require(type(pending) is bool,"04 §4：开发标志须为布尔值")
    require(trace and trace == previous.get("selection") and trace["policy"]["automatic"]
            and request["selection"] == digest(trace) and not trace["program"]
            and previous["recipient"] == trace["chosen"] and previous["evidence"] == current["evidence"]
            and isinstance(request["reason"],str) and request["reason"].strip(),
            "04 §4：替代提议缺少可复算的当前自动选择或研究理由")
    action = current["primary"]["action"]
    parent, study = current["study"], request["study"]
    require(action in ("explore","pivot"), "04 §4：停止、待核验或预登记推进不能另换提议")
    # 尚未实现的算法可以交给独立开发端，但不能伪造编译成功或生成执行请求。
    if pending:
        research.design(study)
    else:
        research.compile_plan(code,study)
    compatible(parent,study,action)
    require(study["seeds"] == parent["seeds"] and study["matching"] == parent.get("matching")
            and study["feedback"]["metric"] == parent["feedback"]["metric"]
            and all(decisions.rule(study)[k] == decisions.rule(parent)[k]
                    for k in ("tasks","aggregation","noninferior"))
            and study["resources"]["seconds"] <= parent["resources"]["seconds"]
            and study["resources"]["cards"] <= parent["resources"]["cards"],
            "04 §4、03 §4：替代提议不得换种子、放宽主判据或扩大单次资源范围")
    return dict(factor=study["factor"],recipe=study["recipe"],changes=["alternative"],proposal=study,
                study_sha256=digest(study),parent_study=digest(parent),action=action,development_only=pending,
                evidence=[current["evidence"]],base_evidence=current["evidence"],basis="alternative",
                review=True,retained=[],diagnostic_retests=[],score=0,gain=None,instability=None,
                attempts=0,routine=False,execution_authorized=False)
