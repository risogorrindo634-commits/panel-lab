"""04 §4。用混合反馈、不同安装和决策来源检验实际选题。"""
import argparse
from copy import deepcopy

import pytest

from tools.env_policy import recipe_relative

from rsi import decisions, inquiry, program, research, schema
from tools import research_agent as agent
from test_research_learning import current, observed
from test_research_agent import ROOT
from test_research_replication import observation


def args_at(tmp_path):
    return argparse.Namespace(memory=tmp_path/"memory", drive=True, choose=None, limit=8,
                              reference=None, strategy="adaptive", discover=True, scale_by=None, tolerance=0.,
                              knowledge_sha256=agent.knowledge_hash(ROOT/"doc/research"))


def replay(args, history, code=ROOT):
    closed = [dict(closing={},study=schema.digest(r["study"]),provenance=r["provenance"],
                   evidence=r["evidence"],accepted=None) for r in history]
    chain = dict(budget_id="synthetic", closed=closed)
    return agent.recommend(args,code,history[-1]["study"],history,[],ROOT/"doc/research",chain)


def test_installed_never_replaces_research_choice(tmp_path):
    doc = current()
    first = observed(doc,True)
    second = observed(schema.read(ROOT/"recipes/transfer/next/tokenizer/research_next_tokenizer_lr3e-4.json")["study"],False)
    for record in (first, second):
        record["provenance"]["source"] = "b"*64
    result, choice = replay(args_at(tmp_path),[first,second])
    top = result["candidates"][0]
    assert choice == top["study_sha256"]
    assert not result["usable"] and top["attempts"] == 0
    assert top["changes"] == ["model.backbone"] and top["recipe"]["finetune"]["lr"] == .0003
    assert top["recipe"]["model"]["tokenizer"] == "piecewise"
    assert first["evidence"] in str(top["precedents"])
    assert second["evidence"] in str(top["precedents"])
    other = deepcopy(first)
    other["provenance"]["inputs"] = "a"*64
    assert not inquiry.precedents(second,[other])


def test_initialization_reverses_question(tmp_path):
    def sample(random):
        def fill(row):
            metric = {"candidate":.75,"ablation":.65,"random":random,"untrained":.6}[row["arm"].split("-")[0]]
            row.update(val_auc=metric,val_ap=metric)
        return observation(current(), configure=fill)
    won, lost = sample(.6), sample(.86)
    assert won["primary"] == lost["primary"]
    yes, key = replay(args_at(tmp_path),[won])
    no, other = replay(args_at(tmp_path),[lost])
    assert key != other
    assert yes["candidates"][0]["factor"] == "model.tokenizer"
    assert no["candidates"][0]["factor"].startswith("pretrain.")
    assert no["candidates"][0]["diagnosis"]["reason"] == "initialization_loss"


def test_stop_dominates_positive_effect():
    doc = current()
    doc["feedback"]["rule"]["success"] = "stop"
    doc = research.register(doc,doc["variants"])
    record = observed(doc,True)
    assert record["primary"]["supported"] and record["primary"]["action"] == "stop"
    cell, = program.progress([research.compile_plan(ROOT,doc)],[record])
    assert not cell["ready"]


def test_three_manual_returns_are_not_autonomous(tmp_path):
    """开发返回可以执行，但三次自动取回人工题不得累计自主证据。仅模拟签收索引。"""
    from rsi import cycle, development
    from test_research_station import install
    code = install(tmp_path)
    args = args_at(tmp_path)
    args.out = tmp_path/"audit"
    state, _ = cycle.restore(None,None,[],None)
    history, closed, ack, doc = [], [], None, current()
    chain = dict(budget_id="synthetic",closed=closed)
    for n in range(4):
        record = observed(doc,True)
        history.append(record)
        closed.append(dict(closing={},study=schema.digest(doc),provenance=record["provenance"],
                           evidence=record["evidence"],accepted=ack))
        if n == 3:
            break
        result, auto = replay(args, history, code)
        manual = deepcopy(args)
        manual.choose = next(c["study_sha256"] for c in result["candidates"]
                             if not c["installed"] and c["study_sha256"] != auto)
        offer = tmp_path/f"offer{n}"
        result, choice = replay(manual,history,code)
        assert not result["selection"]["policy"]["automatic"] and manual.choose == choice
        cycle.finish(result,state,args.memory,offer,choice,code=code)
        state, _ = cycle.restore(args.memory,None,[],None)
        study = schema.read(offer/"next/study.json")
        ticket = schema.read(offer/"development.json")
        development.build(code,ticket,study,code/"recipes")
        result, chosen = replay(args,history,code)
        trace = result["selection"]
        assert chosen == manual.choose and not trace["policy"]["automatic"]
        assert trace["origin"] == ticket["body"]["origin"] and trace["origin"]["kind"] == "manual"
        cycle.finish(result,state,args.memory,tmp_path/f"drive{n}",chosen,code=code)
        state, _ = cycle.restore(args.memory,None,[],None)
        doc = study
        ack = dict(request=dict(decision=schema.digest(trace)),workload=result["candidates"][0]["workload"])
    with pytest.raises(schema.Blocked,match="自主决策"):
        agent.audit_decisions(args,code,chain,ROOT/"doc/research",state,history)
    report = schema.read(args.out/"station.json")
    assert not report["verified"] and report["autonomous"] == 0 and len(report["research"]) == 3


def test_projection_is_offline_only(tmp_path):
    from tools import research_replay
    event = observation(current(), raw_event=True)
    from rsi import experience
    record = experience.analyze(event)
    packet = event["packet"]
    assert research_replay.recover(record,packet) == record
    with pytest.raises(schema.Blocked):
        research_replay.recover(record,dict(packet,card_hours=0))
    with pytest.raises(schema.Blocked):
        research_replay.recover(dict(record,primary={}),packet)


@pytest.mark.parametrize("mode", ["program","scaling","developer"])
def test_program_delivery_and_worker(tmp_path, monkeypatch, mode):
    """合成站点在已授权同窗上串起分级、开发事件、采纳与真实请求构造。"""
    import io
    import sys
    import shutil
    from types import SimpleNamespace
    from rsi import handoff, station, experience, levels
    from experiments.algorithms import worker
    from test_research_station import install
    from test_research_agent import STUDY
    code = install(tmp_path)
    dev = install(tmp_path/"dev")
    knowledge = ROOT/"doc/research"
    archive = tmp_path/"archive"
    parent = current()
    event = observation(parent,raw_event=True)
    schema.save(archive/"start/round-1.json",event)
    record = experience.analyze(event)
    assert record["primary"]["action"] == "explore"
    last = dict(accepted=None,study=schema.digest(parent),provenance=record["provenance"],
                evidence=record["evidence"],closing={"closed":True}, budget_id="synthetic")
    chain = dict(budget_id="synthetic",closed=[last],status="closed")
    monkeypatch.setattr(station,"scan",lambda *a,**kw:chain)
    monkeypatch.setattr(agent,"__file__",str(code/"tools/research_agent.py"))
    monkeypatch.setattr(handoff,"_immutable",lambda p:None)
    monkeypatch.setattr(handoff,"_external",lambda *a:dict(test_only=False))
    boxes = tmp_path/"boxes"
    outputs = tmp_path/"events"
    args = ["--listen","--drive","--archive",archive,"--memory",tmp_path/"memory",
            "--knowledge",knowledge,"--knowledge-sha256",agent.knowledge_hash(knowledge),
            "--code",code,"--trust",tmp_path/"trust","--outbox",boxes,"--out",outputs,
            "--series","synthetic","--study",ROOT/"doc/algorithms/multiscale-study.json"]
    if mode == "developer":
        # 模拟已穷尽合法候选。开发侧以已有实现的另一种算法验证开放问题的编译和回接。
        args = args[:-2]
        monkeypatch.setattr(agent.strategies,"propose",lambda *a,**kw:[])
    elif mode == "program":
        path = ROOT/"doc/algorithms/levels.json"
        stages = levels.register(schema.read(path)["levels"])
        checks = tmp_path/"checks"
        report,_ = program.advance(code,STUDY,stages,[],checks)
        args.extend(["--program","--levels",path,"--checks",checks])
        for entry in stages["levels"][:2]:
            row = entry["plan"]
            data = dict(plan_sha256=entry["sha256"],trials=row["trials"],epochs=row["epochs"],
                        checks=dict.fromkeys(entry["required"],True),seconds=4,pending=0,failures=0)
            schema.save(checks/(row["level"]+".json"),dict(design=report["design"],receipt=data))
    else:
        args.extend(["--scaling",ROOT/"doc/algorithms/scaling.json"])
    def pulse(name):
        key = schema.digest(name)
        line = schema.canonical(dict(event=name,id=key))+b"\n"
        monkeypatch.setattr(sys,"stdin",SimpleNamespace(buffer=io.BytesIO(line*2)))
        agent.main(list(map(str,args)))
        return outputs/key
    initial = pulse("feedback")
    offer = schema.read(initial/"handoff.json")
    assert not (initial/"request.json").exists()
    ticket, = boxes.iterdir()
    kind = "developer" if mode == "developer" else "program"
    assert schema.read(ticket)["body"]["origin"]["kind"] == kind
    if mode == "developer":
        assert offer["status"] == "needs_hypothesis" and not offer["recipient"]
        target = research.register(dict(STUDY,level=parent["level"],seeds=parent["seeds"]))
        assert target["recipe"]["algorithm"] != parent["recipe"]["algorithm"]
    else:
        assert offer["delivery"] == "await_adoption" and len(schema.read(initial/"program.json")["pending"]) == 1
        target = schema.read(ticket)["body"]["proposal"]
    adapter = tmp_path/"adapter"
    adapter.write_text(f"#!{sys.executable}\nimport json,sys\njson.load(sys.stdin)\nprint(json.dumps({target!r}))\n")
    adapter.chmod(0o700)
    work = tmp_path/"work"
    key = worker.consume(boxes,work,adapter,dev)
    assert worker.consume(boxes,work,adapter,dev) is None
    assert schema.read(work/key/"ready.json")["recipient"] == schema.digest(target)
    for file in (work/key/"recipes").glob("*.json"):
        shutil.copyfile(file,code/"recipes"/file.name)
    live = pulse("installed")
    req = schema.read(live/"request.json")
    trace = schema.read(live/"handoff.json")["selection"]
    assert not trace["policy"]["automatic"] and trace["origin"]["kind"] == kind
    assert req["decision"] == schema.digest(trace) and req["recipient"] == schema.digest(target)
    assert len(list((tmp_path/"memory").glob("*.json"))) == 2
    if mode == "developer":
        # 继续用合成归档回传该算法的实测形状，证明下一题采用新证据。
        monkeypatch.undo()
        new = observed(target,True)
        result, key = replay(args_at(tmp_path),[record,new],code)
        assert key and result["selection"]["parent"] == new["evidence"]
        assert result["candidates"][0]["parent_study"] == schema.digest(target)
    tampered = schema.read(ticket)
    tampered["body"]["origin"]["kind"] = "automatic"
    schema.save(ticket,tampered,replace=True)
    with pytest.raises(schema.Blocked,match="身份"):
        worker.consume(boxes,work,adapter,dev)


def test_mechanism_diagnosis_does_not_rewrite_primary():
    record = observed(current(),True)
    original = deepcopy(record["primary"])
    main = record["findings"][0]
    main["behavior_pairs"] = [dict(one_step_error_reduction=-.1) for _ in record["study"]["seeds"]]
    assert inquiry.diagnosis(record)["reason"] == "probe_conflict"
    main["behavior_pairs"] = []
    record["interactions"][0]["val_auc"]["interaction"]["direction"] = "negative"
    assert inquiry.diagnosis(record)["reason"] == "negative_interaction"
    assert original == record["primary"]


def test_event_is_not_a_request(tmp_path,monkeypatch):
    import io
    import sys
    from types import SimpleNamespace
    for invalid in [dict(event="installed",id="../file"),
                    dict(event="feedback",id="a"*64,recipient="b"*64)]:
        monkeypatch.setattr(sys,"stdin",SimpleNamespace(buffer=io.BytesIO(schema.canonical(invalid))))
        with pytest.raises(schema.Blocked):
            agent.listen([],tmp_path)


def test_program_scope_and_stops(tmp_path,monkeypatch):
    from rsi import handoff,levels
    from test_research_agent import STUDY
    stages = levels.register(schema.read(ROOT/"doc/algorithms/levels.json")["levels"])
    checks = tmp_path/"checks"
    monkeypatch.setattr(handoff,"_immutable",lambda p:None)
    for stop in (True,False):
        template = deepcopy(STUDY)
        if stop:
            rule = dict(decisions.rule(template),success="stop",target=None)
            template = research.register(dict(template,feedback=dict(template["feedback"],rule=rule)))
        status,_ = program.advance(ROOT,template,stages,[],None)
        for entry in stages["levels"][:2]:
            row = entry["plan"]
            receipt = dict(plan_sha256=entry["sha256"],trials=row["trials"],epochs=row["epochs"],
                           checks=dict.fromkeys(entry["required"],True),seconds=4,pending=0,failures=0)
            schema.save(checks/(row["level"]+".json"),dict(design=status["design"],receipt=receipt),replace=True)
        _,plans = program.advance(ROOT,template,stages,[],checks)
        records = [observed(plans[0]["frozen"]["study"],True)]
        status,plans = program.advance(ROOT,template,stages,records,checks)
        if stop:
            assert status["level"] == "L2" and status["status"] == "stop" and not plans
            continue
        records.append(observed(plans[0]["frozen"]["study"],True))
        args = argparse.Namespace(program=True,out=tmp_path/"handover",checks=checks,
                                  levels=ROOT/"doc/algorithms/levels.json")
        status,plans = program.run(ROOT,template,records,[],args,station=True)
        assert status["status"] == "await_scope" and not plans
        external = [observed(schema.read(p)["study"],True) for p in (args.out/"scopes").glob("research_*.json")]
        assert len(external) == 4
        with pytest.raises(schema.Blocked,match="冻结设计"):
            program.advance(ROOT,template,stages,records,checks,[records[0]])
        status,plans = program.advance(ROOT,template,stages,records,checks,external)
        assert status["status"] == "await_independent" and not plans
        with pytest.raises(schema.Blocked,match="清账"):
            program.verified_replica(tmp_path, "synthetic",template["data"])


def test_upgrading_does_not_restart_automatic_retest():
    from rsi import strategies

    def mixed(doc):
        def fill(row):
            score = {"ablation":.65, "candidate":.75, "random":.83, "untrained":.6}[row["arm"].split("-")[0]]
            row.update(val_auc=score, val_ap=.62 if score == .83 else score)
        return observation(doc, configure=fill)

    first = mixed(current())
    first["provenance"]["source"] = "b"*64
    retry = strategies.replicate(ROOT,first,[first],inquiry.agenda([first]))
    after = mixed(retry["proposal"])
    assert strategies.replicate(ROOT,after,[after],inquiry.agenda([after]))
    assert strategies.replicate(ROOT,after,[first,after],inquiry.agenda([first,after])) is None


def test_order_limit_and_discrete_neighbors(tmp_path):
    """04 §4。控制完全相同，仅改变键序及已登记工作量。"""
    doc = schema.read(ROOT/"recipes/transfer/next/objective/research_next_objective_lr3e-4.json")["study"]
    record = observed(doc,True)
    args = args_at(tmp_path)
    first, chosen = replay(args,[record])
    reverse = deepcopy(record)
    reverse["study"]["search"] = dict(reversed(list(doc["search"].items())))
    assert schema.digest(reverse) == schema.digest(record)
    again, key = replay(args,[reverse])
    assert key == chosen and again["selection"] == first["selection"]
    assert "sqrt" in first["search"]["model.tokenizer"]
    one, two = first["candidates"][:2]
    chain = dict(closed=[dict(accepted=dict(workload=one["workload"]), evidence=record["evidence"],
                              provenance=record["provenance"],study=schema.digest(doc),closing={})])
    args.limit = 1
    result,key = agent.recommend(args,ROOT,doc,[record],[],ROOT/"doc/research",chain)
    assert key == two["study_sha256"] and len(result["candidates"]) == 1
    assert any(r.get("workload")==one["workload"] for r in result["rejected"])


def test_pivot_uses_random_and_interaction(tmp_path):
    doc = schema.read(ROOT/"recipes/transfer/next/tokenizer/research_next_tokenizer_lr3e-4.json")["study"]
    def run(random):
        def fill(row):
            v = {"candidate":.66,"ablation":.70,"random":random,"untrained":.63}[row["arm"].split("-")[0]]
            row.update(val_auc=v,val_ap=v)
        record = observation(doc,configure=fill)
        assert record["primary"]["action"] == "pivot"
        return replay(args_at(tmp_path),[record])[0]
    gain,loss = run(.5),run(.82)
    assert gain["candidates"][0]["factor"] == "model.backbone"
    assert loss["diagnosis"]["random_beats_ablation"] == doc["data"]["tasks"]
    assert loss["candidates"][0]["factor"] == "pretrain.objective"
    assert all(c["factor"] != doc["factor"] for r in (gain,loss) for c in r["candidates"])


def test_stopped_is_neither_automatic_retest_nor_transfer(tmp_path,monkeypatch):
    from rsi import strategies, handoff
    from tools import algorithm_export

    def mixed(row):
        value = {"candidate":.75,"ablation":.65,"random":.83,"untrained":.6}[row["arm"].split("-")[0]]
        row.update(val_auc=value,val_ap=.62 if value==.83 else value)
    first = observation(current(), configure=mixed)
    retry = strategies.replicate(ROOT,first,[first],inquiry.agenda([first]))
    other = observation(retry["proposal"],configure=mixed)
    other["halted"] = True
    history = [first,other]
    again = strategies.replicate(ROOT,first,history,inquiry.agenda(history))
    assert set(again["proposal"]["seeds"]).isdisjoint(other["study"]["seeds"])
    inbox = tmp_path/"inbox"
    monkeypatch.setattr(handoff,"_immutable",lambda path:None)
    schema.save(inbox/"round-1.json",observation(current(),raw_event=True))
    schema.save(inbox/"research-stopped.json",dict(reason="模拟中止"))
    with pytest.raises(schema.Blocked,match="中止"):
        algorithm_export.export(current(),tmp_path/"export",[inbox])


def test_retest_requires_independent_clean_evidence(tmp_path):
    """04 §4。题目和主比较照旧，第二组胜出不能覆盖第一组的初始化反例。"""
    from rsi import strategies

    def fill(row):
        v = {"candidate":.75,"ablation":.65,"random":.83,"untrained":.6}[row["arm"].split("-")[0]]
        row.update(val_auc=v,val_ap=.62 if v==.83 else v)
    first = observation(current(), configure=fill)
    retry = strategies.replicate(ROOT,first,[first],inquiry.agenda([first]))
    second = observed(retry["proposal"],True)
    history = [first,second]
    result,_ = replay(args_at(tmp_path),history)
    assert second["primary"]["supported"] and first["primary"]["supported"]
    assert result["diagnosis"]["reason"] == "initialization_dispute"
    assert result["candidates"][0]["factor"] == "pretrain.objective"
    for review in result["initialization_review"]:
        assert review["result"] == "disputed" and not review["registrable"]
        assert {c["evidence"] for c in review["comparisons"]} == {r["evidence"] for r in history}
    retained = inquiry.initialization_review(second,[observed(current(),True)])
    assert retained and all(r["result"] == "retain" for r in retained)

    cases = inquiry.agenda(history)
    case = next(c for c in cases if c["evidence"] == second["evidence"])
    issue = dict(case=case["key"], previous=None, action="defect", evidence=second["evidence"], explanation="实现缺陷")
    action = dict(issue, previous=schema.digest(issue), action="retest")
    log = inquiry.journal(cases,[issue,action])
    new = strategies.replicate(ROOT,first,history,log["cases"],excluded=log["excluded"])
    assert set(new["proposal"]["seeds"]).isdisjoint(second["study"]["seeds"])
    for flaw in ("source","population","overlap","halted"):
        wrong = deepcopy(second)
        if flaw == "source":
            wrong["provenance"]["source"] = "c"*64
        elif flaw == "population":
            wrong["scale"][0]["population"] = "e"*64
        elif flaw == "overlap":
            wrong["study"]["seeds"][0] = first["study"]["seeds"][0]
        else:
            wrong["halted"] = True
        assert not inquiry.initialization_review(first,[wrong])
        if flaw != "source":
            assert strategies.replicate(ROOT,first,[first,wrong],inquiry.agenda([first,wrong]))


def test_diagnosis_uses_only_paired_signals():
    record = observed(current(),True)
    main = record["findings"][0]
    for pair in main["behavior_pairs"]:
        pair["error_reduction"].update(V2=-.1,C=.1)
    assert inquiry.diagnosis(record)["probe_details"] == [dict(task=main["task"],signal="V2",issue="probe_loss")]
    del main["behavior_pairs"][0]["error_reduction"]["V2"]
    assert inquiry.diagnosis(record) is None
    failed = observed(current(),False)
    main = failed["findings"][0]
    for pair in main["behavior_pairs"]:
        pair["error_reduction"].update(V1=-.1,C=.1)
    details = inquiry.diagnosis(failed)["probe_details"]
    assert [d for d in details if d["task"] == main["task"]] == [dict(task=main["task"],signal="C",issue="no_transfer")]


def test_repeat_identity_and_disjoint_groups(tmp_path):
    """04 §4。登记原文仍绑定摘要，文案和可选邻域不决定实验是否重做。"""
    def fill(row):
        value = {"candidate":.75,"ablation":.65,"random":.83,"untrained":.6}[row["arm"].split("-")[0]]
        row.update(val_auc=value,val_ap=.62 if value==.83 else value)
    doc = current()
    first = observation(doc,configure=fill)
    other = dict(doc, seeds=[201,202,203], question=dict(doc["question"],hypothesis=doc["question"]["hypothesis"]+" "))
    second = observation(research.register(other,doc["variants"]),configure=fill)
    third = observation(research.register(dict(doc,seeds=[201,202,204]),doc["variants"]),configure=fill)
    args = args_at(tmp_path)
    args.limit = 1
    result,_ = replay(args,[first,second])
    assert len(result["initialization_review"]) == 3
    assert result["candidates"][0]["factor"] == "pretrain.objective"
    groups = inquiry.initialization_review(first,[second,third])
    assert groups and groups == inquiry.initialization_review(first,[third,second])
    assert all(len(r["comparisons"]) == 2 for r in groups)
    for patch in (dict(matching=None),dict(feedback=dict(doc["feedback"],metric="val_ap")),
                  dict(question=dict(doc["question"],stop="改动停止条件"))):
        changed = dict(second,study=dict(second["study"],**patch))
        assert not inquiry.initialization_review(first,[changed])


def test_review_reopens_on_overlap_or_late_defect():
    """04 §4。无效复验可按原件重放，但不能释放待办。"""
    doc = current()
    first = observed(doc,True)
    for seeds in ([*doc["seeds"][:2],203],[201,202,203]):
        second = observed(research.register(dict(doc,seeds=seeds),doc["variants"]),True)
        cases = inquiry.agenda([first,second])
        event = dict(case=cases[0]["key"],previous=None,action="retest",
                     evidence=first["evidence"],explanation="核对初始化")
        review = dict(event,previous=schema.digest(event),action="reviewed",evidence=second["evidence"])
        events = [event,review]
        if not set(seeds).intersection(doc["seeds"]):
            assert inquiry.journal(cases,events)["cases"][0]["state"] == "reviewed"
            events.append(dict(review,case=cases[-1]["key"],previous=schema.digest(review),action="defect"))
        report = inquiry.journal(cases,events)
        assert report["cases"][0]["state"] == "retest"
        assert [t["event"] for t in report["trace"]] == events


def _failed(name,random=.5):
    doc = schema.read(ROOT/"recipes"/recipe_relative(f"research_next_{name}.json"))["study"]
    def fill(row):
        v = {"candidate":.66,"ablation":.70,"random":random,"untrained":.5}[row["arm"].split("-")[0]]
        row.update(val_auc=v,val_ap=v)
        if row["behavior"]:
            row["behavior"]["losses"]["V1"] = .4
    return observation(doc,configure=fill)


@pytest.mark.parametrize("upgraded",[False,True])
def test_recover_control_without_repeating_failed_factor(tmp_path,upgraded):
    history = [_failed("tokenizer_lr3e-4"),_failed("objective_lr3e-4")]
    if upgraded:
        for r in history:
            r["provenance"]["source"] = "b"*64
        history.append(_failed("tokenizer_lr3e-4_3b06008d4c"))
    args = args_at(tmp_path)
    args.limit = 1
    result,key = replay(args,history)
    pick, = result["candidates"]
    from launcher import research_link
    assert pick["installed"] and not pick["conflicts"]
    assert research_link.select(ROOT, key)["study"] == pick["proposal"]
    assert pick["changes"] == ["model.backbone"]
    assert pick["factor"] != history[-1]["study"]["factor"]
    assert pick["recipe"]["model"]["tokenizer"] == "piecewise"
    assert pick["recipe"]["pretrain"]["objective"] == "distribution"
    assert history[0]["evidence"] in str(result["selection"]["recovery"])


def test_diagnosis_follows_selected_experiment(tmp_path):
    args = args_at(tmp_path)
    args.limit = 1
    result,key = replay(args,[_failed("objective_lr3e-4",random=.82)])
    pick, = result["candidates"]
    assert pick["factor"] != "pretrain.objective" and result["diagnosis"]["prioritize_objective"]
    test = result["selection"]["test"]
    assert test["selected"] == key and test["factor"] == pick["factor"]
    assert test["fallback"] and test["question"] == pick["proposal"]["question"]["hypothesis"]
    assert test["comparison"] == pick["proposal"]["ablation"]


def test_station_checks_whole_eligible_stage_before_truncation(tmp_path):
    old = observed(current(),True)
    old["provenance"]["source"] = "b"*64
    args = args_at(tmp_path)
    args.program,args.checks,args.limit = False,None,1
    keys = []
    for i,order in enumerate(([5,2],[2,5],[5])):
        args.out = tmp_path/str(i)
        args.scaling = args.out/"grid.json"
        schema.save(args.scaling,dict(axes={"pretrain.epochs":order},matching=current()["matching"],
                                      max_trials=72,max_card_hours=290))
        args.scheduled = program.run(ROOT,current(),[old],[],args,station=True)
        assert not list(args.out.glob("research_*.json"))
        result,key = replay(args,[old])
        program.write_pending(ROOT,args.out,*args.scheduled,station=True,choice=key)
        report = schema.read(args.out/"program.json")
        assert report == result["program"]
        assert report["pending"] == ([key] if key else [])
        assert [schema.read(p)["study_sha256"] for p in args.out.glob("research_*.json")] == report["pending"]
        if len(order)==1:
            assert report["status"] == "hold"
            assert result["blocked"] == "hold" and not key
            continue
        assert key and result["candidates"][0]["recipe"]["pretrain"]["epochs"] == 2
        assert not result["selection"]["policy"]["automatic"]
        keys.append(key)
    assert keys[0] == keys[1]


@pytest.mark.parametrize("factor,reason", [
    ("finetune.lr", "matched_transfer_gap"),
    ("model.backbone", "transfer_ap_gap"),
])
def test_pivot_selects_matched_objective_after_merge(tmp_path, factor, reason):
    """04 §4。主干的专项诊断要能穿过排序、查重和交接，不能只改变诊断文字。"""
    doc = (current() if factor == "finetune.lr" else
           schema.read(ROOT/"recipes/transfer/next/backbone/research_next_backbone_lr3e-4_1a0524383e.json")["study"])

    def configure(row):
        arm = row["arm"].split("-")[0]
        value = {"candidate":.55, "ablation":.6, "random":.7, "untrained":.65}[arm]
        first = row["arm"] == "candidate-" + doc["data"]["tasks"][0]
        row.update(val_auc=.8 if factor == "model.backbone" and first else value, val_ap=value)

    record = observation(doc, configure=configure)
    assert record["primary"]["action"] == "pivot"
    args = args_at(tmp_path)
    args.limit = 1
    result, key = replay(args, [record])
    chosen, = result["candidates"]
    assert result["diagnosis"]["reason"] == reason
    assert result["diagnosis"]["negative_interaction"]
    assert chosen["factor"] == "pretrain.objective"
    assert "preferred_objective" not in result["diagnosis"]
    assert result["selection"]["test"]["selected"] == key
    assert not result["selected_test"]["fallback"]
    # 站点已做过同工作量时，允许同轴其他目标，换轴时才报告诊断仍待检验。
    chain = dict(closed=[dict(accepted=dict(workload=chosen["workload"]), closing={},
                              provenance=record["provenance"], study=schema.digest(doc),
                              evidence=record["evidence"])])
    other, next_key = agent.recommend(args,ROOT,doc,[record],[],ROOT/"doc/research",chain)
    assert next_key and next_key != key
    test = other["selected_test"]
    assert bool(test["fallback"]) == (test["factor"] != "pretrain.objective")
    assert other["selected_test"]["selected"] == next_key
