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
