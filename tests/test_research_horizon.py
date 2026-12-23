"""04 §4。验证落选后的可检验问题和实际控制组，禁止用固定的赢家摘要验收。"""
from copy import deepcopy

import pytest

from rsi import cycle, inquiry, research, schema, strategies
from tools import research_agent as agent
from test_research_agent import ROOT
from test_research_evidence import args_at, replay
from test_research_learning import current, observed
from test_research_replication import observation


def objective():
    doc = current()
    doc["recipe"]["pretrain"]["objective"] = "huber"
    doc.update(factor="pretrain.objective", ablation={"pretrain":{"objective":"distribution"}},
               search={"pretrain.objective":["huber","distribution","change","window"],
                       "model.tokenizer":["piecewise","sqrt"]})
    return research.register(doc)


def partial(doc):
    """只有一个任务的主比较有可保留的局部收益。"""
    def fill(row):
        score = {"candidate":.75 if row["task"] == "drop_75" else .55,
                 "ablation":.65, "random":.52, "untrained":.5}[row["arm"].split("-")[0]]
        row.update(val_auc=score, val_ap=score)
    return observation(doc, configure=fill)


def test_negative_does_not_close_axis_forever():
    doc = objective()
    fail = observed(doc,False)
    assert fail["primary"]["action"] == "pivot"
    turn, = strategies.propose(ROOT,doc,[fail],limit=1)
    assert "pretrain.objective" not in turn["changes"]
    other = turn["proposal"]
    win = observed(other,True)
    assert win["primary"]["action"] == "explore"
    rows = strategies.propose(ROOT,other,[fail,win])
    assert {"change","window"} <= {c["recipe"]["pretrain"]["objective"] for c in rows}
    assert all(c["recipe"] != doc["recipe"] for c in rows)


@pytest.mark.parametrize("group,name,value",[("pretrain","epochs",2),("model","backbone","factored")])
def test_cost_and_architecture_are_conditions(group,name,value):
    doc = objective()
    fail = observed(doc, False)
    hints = inquiry.precedents(fail,[fail])
    assert strategies.conflicts(doc["recipe"],hints) == [fail["evidence"]]
    other = deepcopy(doc["recipe"])
    other[group][name] = value
    assert not strategies.conflicts(other,hints)
    different = deepcopy(fail)
    different["provenance"]["inputs"] = "b"*64
    assert not inquiry.precedents(fail,[different])


@pytest.mark.parametrize("old",[False,True])
def test_partial_survives_pivot_and_upgrade(tmp_path,old):
    first = partial(objective())
    assert first["primary"]["action"] == "pivot"
    if old:
        first["provenance"]["source"] = "b"*64
    second = observed(current(),True)
    args = args_at(tmp_path)
    args.limit = 2
    result,_ = replay(args,[first,second])
    retries = [r for r in result["candidates"] if r["basis"] == "retest"]
    assert len(retries) == 1
    item, = retries
    assert item["base_evidence"] == first["evidence"]
    assert item["proposal"]["recipe"] == first["study"]["recipe"]
    assert item["proposal"]["ablation"] == first["study"]["ablation"]
    assert set(item["proposal"]["seeds"]).isdisjoint(second["study"]["seeds"])
    assert item["gain"] is None
    assert item["attempts"] == int(not old)
    assert (first["evidence"] in result["usable"]) != old
    assert item["diagnostic_retests"] == [c["key"] for c in result["journal"]["cases"]
        if c["evidence"] == first["evidence"] and c["factor"] == first["study"]["factor"]
        and c["task"] == "drop_75"]
    third = observed(item["proposal"],True)
    completed,_ = replay(args,[first,second,third])
    assert all(c["base_evidence"] != first["evidence"] or c["basis"] != "retest"
               for c in completed["candidates"])


def test_open_alternative_is_separate_and_rechecked(tmp_path):
    args = args_at(tmp_path)
    args.limit = 1
    record = observed(current(),True)
    result,key = replay(args,[record])
    original = deepcopy(result["selection"])
    state = dict(events=[],notes=[],sequence=0,previous=None,archives=[],receipts={})
    cycle.finish(result,state,args.memory,tmp_path/"first",key)
    proposal = objective()
    args.alternative = tmp_path/"alternative.json"
    request = dict(selection=schema.digest(original), reason="检验不同损失在固定主干下的条件效应", study=proposal)
    schema.save(args.alternative,request)
    alternative,chosen = replay(args,[record])
    assert chosen == schema.digest(proposal) and chosen != key
    assert not alternative["selection"]["policy"]["automatic"]
    assert alternative["selection"]["alternative"]["selection"] == schema.digest(original)
    assert schema.read(tmp_path/"first"/"handoff.json")["selection"] == original
    for bad in (dict(request,selection="f"*64),dict(request,study=current())):
        args.alternative = tmp_path/schema.digest(bad)
        schema.save(args.alternative,bad)
        with pytest.raises(schema.Blocked):
            replay(args,[record])


def test_long_search(tmp_path):
    """在同一合成历史上逐轮续题，预先固定反馈序列。换版只改变既往合成回传的版本。"""
    args = args_at(tmp_path)
    args.limit = 1
    doc = objective()
    seen, factors, history = set(), set(), []
    for n in range(24):
        if n in (8,16):
            for r in history[-8:]:
                r["provenance"]["source"] = schema.digest(n)
        record = partial(doc) if n in (3,12,20) else observed(doc,n%4 in (1,2))
        history.append(record)
        factors.add(doc["factor"])
        pair,nodes = research.design(doc)
        work = agent.workload(dict(pair=pair,nodes=nodes),record["provenance"]["inputs"],doc["seeds"])
        assert work not in seen
        seen.add(work)
        result,key = replay(args,history)
        assert key, (n,result["rejected"][:3])
        item, = result["candidates"]
        assert key == schema.digest(item["proposal"]) and item["workload"] not in seen
        assert result["selection"]["parent"] == record["evidence"]
        if record["primary"]["action"] == "pivot":
            assert item["factor"] != doc["factor"]
        doc = item["proposal"]
        assert len(research.design(doc)[0])*len(doc["seeds"]) == doc["resources"]["trials"]
        print(n+1,record["primary"]["action"],item["basis"],doc["factor"],key[:12],flush=True)
    assert {"model.tokenizer","model.backbone","pretrain.objective"} <= factors


def test_requested_older_comparison_and_quarantine(tmp_path):
    old = observed(objective(),True)
    old["provenance"]["source"] = "d"*64
    record = observed(current(),True)
    history = [old,record]
    cases = inquiry.agenda(history)
    issue = dict(case=cases[0]["key"], action="retest", previous=None,
                 evidence=old["evidence"], explanation="复核原任务的消融")
    journal = inquiry.journal(cases,[issue])
    item, report = strategies.follow_up(ROOT,record,history,journal)
    assert item["base_evidence"] == old["evidence"] and report[0]["requested"]
    assert item["proposal"]["recipe"] == old["study"]["recipe"]
    assert not item["gain"] and report[0]["voting"] is False
    for key in ("inputs","evidence","env"):
        other = deepcopy(old)
        other["provenance"][key] = "f"*64
        item, report = strategies.follow_up(ROOT,record,[other,record],journal)
        assert not item and report[0]["status"] == "scope"
    issue["action"] = "defect"
    journal = inquiry.journal(cases,[issue,dict(issue,previous=schema.digest(issue),action="retest")])
    item, report = strategies.follow_up(ROOT,record,history,journal)
    assert not item and report[0]["status"] == "excluded"


def test_unimplemented_alternative_only_goes_to_development(tmp_path):
    from rsi import development

    args = args_at(tmp_path)
    args.limit = 1
    record = observed(current(),True)
    state,_ = cycle.restore(None,None,[],None)
    first,key = replay(args,[record])
    cycle.finish(first,state,args.memory,tmp_path/"initial",key)
    state,_ = cycle.restore(args.memory,None,[],None)
    study = objective()
    study["recipe"]["algorithm"]["name"] = "novel_state"
    study = research.register(study)
    request = dict(reason="检验新的状态编码",selection=schema.digest(first["selection"]),
                   study=study,development_only=True)
    args.alternative = tmp_path/"idea.json"
    schema.save(args.alternative,request)
    result,key = replay(args,[record])
    folder = tmp_path/"fork"
    cycle.finish(result,state,args.memory,folder,key)
    hand = schema.read(folder/"handoff.json")
    assert hand["status"] == "needs_implementation" and hand["delivery"] == "await_adoption"
    assert not hand["execution_authorized"] and not (folder/"next").exists()
    ticket = schema.read(folder/"development.json")
    assert ticket["body"]["proposal"] == study and ticket["body"]["origin"]["kind"] == "manual"
    assert ticket["body"]["alternative"]["selection"] == request["selection"]
    with pytest.raises(schema.Blocked):
        research.receive(ROOT,folder)
    args.alternative = None
    with pytest.raises(schema.Blocked,match="待原开发票据"):
        replay(args,[record])
    for bad in (study,objective()):
        with pytest.raises(schema.Blocked):
            development.build(ROOT,ticket,bad,tmp_path/"unauthorized")


def test_explicit_pivot_and_stop_apply_to_alternatives(tmp_path):
    from rsi import development

    args = args_at(tmp_path)
    args.limit = 1
    parent = current()
    fail = observed(parent,False)
    result,key = replay(args,[fail])
    state,_ = cycle.restore(None,None,[],None)
    cycle.finish(result,state,args.memory,tmp_path/"initial",key)
    trace = result["selection"]
    request = dict(selection=schema.digest(trace),reason="检验第三个学习率",study=parent)
    with pytest.raises(schema.Blocked,match="转向|原轴"):
        development.alternative(ROOT,request,result["continuation"],fail,trace)
    changed = deepcopy(fail)
    changed["primary"]["action"] = "stop"
    with pytest.raises(schema.Blocked,match="停止"):
        development.alternative(ROOT,request,result["continuation"],changed,trace)


def test_conflict_requires_both_sides():
    """旧版 huber 输给 distribution，不能冒充 huber 输给 change。"""
    old = observed(objective(), False)
    old["provenance"]["source"] = "f"*64
    doc = objective()
    doc["recipe"]["pretrain"]["objective"] = "change"
    doc["ablation"] = {"pretrain":{"objective":"window"}}
    doc["search"]["pretrain.objective"] = ["change","window","huber","distribution"]
    doc = research.register(doc)
    win = observed(doc, True)
    hints = inquiry.precedents(win, [old,win])
    rows = strategies.propose(ROOT, doc, [old,win], precedents=hints)
    row = next(x for x in rows if x["recipe"] == old["study"]["recipe"])
    assert row["proposal"]["ablation"] == {"pretrain":{"objective":"change"}}
    assert old["evidence"] not in row["conflicts"]
    assert old["evidence"] in row["related"]
    assert row["attempts"] == 1
    negative, positive = hints
    for hint in (negative,positive):
        won, lost = (win["study"]["recipe"], old["study"]["recipe"])
        if hint["keep"]:
            lost = deepcopy(won)
            lost["pretrain"]["objective"] = "window"
        else:
            won = current()["recipe"]
        assert strategies.conflicts(lost,[hint],control=won) == [hint["evidence"]]
        assert not strategies.conflicts(won,[hint],control=lost)


@pytest.mark.parametrize("left,right,first", [
    ((.01,1),(.20,1),"pretrain.objective"),
    ((.20,1),(.01,1),"model.tokenizer"),
    ((.10,2),(.10,1),"pretrain.objective"),
    ((.10,1),(.10,2),"model.tokenizer"),
])
def test_axis_learning_after_dedup(left,right,first):
    """历史收益与成本须影响未试取值排序，不能成为新配方的实测收益。"""
    def measure(doc, delta, hours):
        def fill(row):
            value = {"candidate":.8, "ablation":.8-delta, "random":.55,
                     "untrained":.5}[row["arm"].split("-")[0]]
            row.update(val_auc=value,val_ap=value)
        return dict(observation(doc,configure=fill), hours=hours)

    doc = current()
    doc.update(factor="model.tokenizer", ablation={"model":{"tokenizer":"sqrt"}},
               search={"model.tokenizer":["piecewise","sqrt","threshold"],
                       "pretrain.objective":["distribution","huber","change"]})
    a = research.register(doc)
    b = research.register(dict(a, factor="pretrain.objective", ablation={"pretrain":{"objective":"huber"}}))
    history = [measure(a,*left),measure(b,*right)]
    hints = inquiry.precedents(history[-1],history)
    rows = strategies.propose(ROOT,b,history,precedents=hints)
    singles = [x for x in rows if len(x["changes"]) == 1]
    assert len(singles) == 2 and all(x["attempts"] == 1 and not x["gain"] for x in singles)
    assert singles[0]["factor"] == first and singles[0]["score"] > singles[1]["score"]
    for row in singles:
        original = next(r for r in history if r["study"]["factor"] == row["factor"])
        assert row["axis_history"]["evidence"] == [original["evidence"]]
        assert row["axis_history"]["hours"] == original["hours"]


@pytest.mark.parametrize("extra", [False,True])
def test_pivot_checks_new_values_in_every_arm(tmp_path,extra):
    from rsi import development

    args = args_at(tmp_path)
    args.limit = 1
    fail = observed(current(),False)
    result,key = replay(args,[fail])
    state,_ = cycle.restore(None,None,[],None)
    cycle.finish(result,state,args.memory,tmp_path/"initial",key)
    trace = result["selection"]
    doc = objective()
    doc["question"].update(hypothesis="检验另一种预训练目标",counterexample="配对收益不一致")
    doc["recipe"]["finetune"]["lr"] = .0001
    valid = research.register(doc)
    request = dict(selection=schema.digest(trace),reason="核验目标",study=valid)
    development.alternative(ROOT,request,result["continuation"],fail,trace)
    doc["recipe"]["finetune"]["lr"] = .0001 if extra else .0006
    arms = [{"task":"drop_50","finetune":{"lr":.0006}}] if extra else []
    study = research.register(doc,arms)
    for pending in (False,True):
        with pytest.raises(schema.Blocked,match="转向|原轴"):
            development.alternative(ROOT,dict(request,study=study,development_only=pending),
                                    result["continuation"],fail,trace)


def test_preview_does_not_displace_pending_alternative(tmp_path):
    args = args_at(tmp_path)
    args.limit = 1
    record = observed(current(),True)
    state,_ = cycle.restore(None,None,[],None)
    first,key = replay(args,[record])
    cycle.finish(first,state,args.memory,tmp_path/"initial",key)
    state,_ = cycle.restore(args.memory,None,[],None)
    study = objective()
    study["recipe"]["algorithm"]["name"] = "novel_state"
    args.alternative = tmp_path/"idea.json"
    schema.save(args.alternative,dict(selection=schema.digest(first["selection"]),reason="检验全新状态编码",
                                      study=research.register(study),development_only=True))
    result,key = replay(args,[record])
    cycle.finish(result,state,args.memory,tmp_path/"fork",key)
    ticket = result["continuation"]["ticket"]
    args.alternative = None
    args.discover = False
    for drive in (False,True):
        args.drive = drive
        state,_ = cycle.restore(args.memory,None,[],None)
        try:
            new,choice = replay(args,[record])
        except schema.Blocked as exc:
            assert "待原开发票据" in str(exc)
        else:
            cycle.finish(new,state,args.memory,tmp_path/str(drive),choice)
            assert not drive, "竞争假设未采纳时自动唤醒不得回到原题"
    assert cycle.restore(args.memory,None,[],None)[0]["decision"]["ticket"] == ticket
    # 只有显式手选可替代待办，选择来源不得记为自动。重新启动后核对处置。
    args.choose = first["selection"]["chosen"]
    manual,chosen = replay(args,[record])
    assert manual["selection"]["supersedes"] == ticket
    assert not manual["selection"]["policy"]["automatic"]
    cycle.finish(manual,state,args.memory,tmp_path/"manual",chosen)
    args.choose = None
    after,chosen = replay(args,[record])
    assert chosen == first["selection"]["chosen"] and "supersedes" not in after["selection"]


def test_late_return_cannot_restore_superseded_choice(tmp_path):
    """手选已替代待办，迟到的旧开发返回不能把下一题切回去。"""
    from rsi import development
    from test_research_station import install
    code = install(tmp_path)
    args = args_at(tmp_path)
    args.limit = 1
    record = observed(current(),True)

    def propose(folder):
        state,_ = cycle.restore(args.memory,None,[],None)
        result,key = replay(args,[record],code)
        cycle.finish(result,state,args.memory,tmp_path/folder,key,code=code)
        return result["selection"]

    auto = propose("initial")
    study = objective()
    args.alternative = tmp_path/"idea.json"
    schema.save(args.alternative,dict(selection=schema.digest(auto),reason="比较训练目标",study=study,
                                      development_only=True))
    proposal = propose("idea")
    ticket = schema.read(tmp_path/"idea"/"development.json")
    args.alternative = None
    args.choose = auto["chosen"]
    assert propose("manual")["supersedes"] == ticket["sha256"]
    development.build(code,ticket,study,code/"recipes")
    args.choose = None
    next_choice = propose("after")
    assert next_choice["chosen"] == auto["chosen"] != proposal["chosen"]
    assert next_choice["ticket"] is None


def test_pivot_recovery_must_follow_original_control(tmp_path):
    """恢复到上一份已观测消融时，开发回接也必须保留同一来源。"""
    from rsi import development
    from test_research_evidence import _failed
    from test_research_station import install

    history = [_failed("tokenizer_lr3e-4"),_failed("objective_lr3e-4")]
    for record in history:
        record["provenance"]["source"] = "b"*64
    history.append(_failed("tokenizer_lr3e-4_3b06008d4c"))
    args = args_at(tmp_path)
    args.limit = 1
    code = install(tmp_path)
    result,key = replay(args,history,code)
    pick, = result["candidates"]
    proposal = pick["proposal"]
    parent = history[-1]["study"]
    path = result["selection"]["recovery"]
    assert not research.respects_pivot(parent,proposal)
    assert research.respects_pivot(parent,proposal,recovery=path)
    assert not research.respects_pivot(parent,proposal,recovery=[dict(path[0],before="unknown")])
    # 隔离副本缺少该图，走完整开发交接。原安装和其他配方均不修改。
    frozen = research.installed_recipes(code)[key]
    for file in (code/"recipes").glob("research_*.json"):
        if schema.read(file) == frozen:
            file.unlink()
            break
    result,key = replay(args,history,code)
    state,_ = cycle.restore(None,None,[],None)
    cycle.finish(result,state,args.memory,tmp_path/"offer",key,code=code)
    ticket = schema.read(tmp_path/"offer"/"development.json")
    assert ticket["body"]["recovery"] == path
    development.build(code,ticket,proposal,code/"recipes")
    after,chosen = replay(args,history,code)
    assert chosen == key and after["selection"]["recovery"] == path
