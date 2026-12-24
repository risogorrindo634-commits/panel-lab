"""04 §4。用相反的合成回传检查实际训练内容，不能靠不同动作名称通过。"""
from copy import deepcopy
from dataclasses import replace
import sys

import pytest

from tools.env_policy import recipe_relative

from rsi import experience, inquiry, levels, research, schema, strategies
from test_research_agent import ROOT, STUDY
from test_research_replication import observation


def current():
    """固定第 50 批回放起点，和历史分词器、目标函数对照保持同一组种子。"""
    return schema.read(ROOT/"recipes/transfer/next/finetune/research_next_finetune_lr3e-4.json")["study"]


def observed(doc, win):
    def configure(row):
        value = {"candidate": .75 if win else .45, "ablation": .65,
                 "random": .62, "untrained": .59}[row["arm"].split("-")[0]]
        row.update(val_auc=value, val_ap=value)
    return observation(doc, configure=configure)


def test_opposite_evidence_changes_actual_recipes():
    doc = current()
    history = [[], []]
    paths = []
    for win in (False, True):
        parent = doc
        chain = []
        for _ in range(3):
            record = observed(parent, win)
            history[win].append(record)
            space = inquiry.extend(ROOT, parent, [r["study"]["factor"] for r in history[win]],
                                   history=history[win])
            choice, = strategies.propose(ROOT, space, history[win], parent=parent, limit=1)
            new = choice["proposal"]
            assert new["recipe"]["finetune"]["lr"] == (.0003 if win else .0001)
            section, key = parent["factor"].split(".")
            if not win:
                assert new["recipe"][section][key] == parent["ablation"][section][key]
                assert choice["base_evidence"] == record["evidence"]
            chain.append(schema.digest(research.design(new)[0]))
            parent = new
        paths.append(chain)
    assert set(paths[0]).isdisjoint(paths[1])


def unequal():
    doc = current()
    doc.update(factor="pretrain.epochs", ablation={"pretrain":{"epochs":2}},
               search={"pretrain.epochs":[5,2]})
    return doc


def test_cost_follows_parent_without_double_charge():
    doc = unequal()
    doc["resources"]["trials"] = research.trial_count(doc)
    doc["registration"] = research.registration(doc)
    def counts(row):
        if row["steps"]:
            row["steps"] = 5 if row["arm"].startswith("candidate") else 2
    record = observation(doc, configure=counts)
    assert len(record["unmatched"]) == 9
    assert not any(f["attributable"] for f in record["findings"] if f["factor"] == doc["factor"])
    assert record["hours"] == pytest.approx(doc["resources"]["trials"]*.2)


def test_conflict_rejected_before_training():
    with pytest.raises(schema.Blocked, match="更新步数"):
        research.register(unequal())


def test_next_probe_and_four_arms():
    from model.catalog import registry
    doc = current()
    assert registry().get(doc["recipe"]["algorithm"]).behavior_probe
    record = observed(doc,True)
    assert len(record["interactions"]) == 3
    first = record["interactions"][0]
    assert first["val_auc"]["random"]["mean"] == pytest.approx(.03)
    assert first["val_auc"]["interaction"]["mean"] == pytest.approx(.07)


def test_signal_contract():
    from model.algorithm import AlgorithmRegistry
    from model.catalog import registry
    from model.config import ConfigError
    base = registry().get(current()["recipe"]["algorithm"])
    for missing in ("signal_keys","totals"):
        with pytest.raises(ConfigError, match="目标"):
            AlgorithmRegistry([replace(base, **{missing:None})])


def test_retest_fresh_seeds_no_loop():
    doc = current()
    first = observed(doc,True)
    cases = inquiry.agenda([first])
    case = cases[0]
    event = dict(case=case["key"],previous=None,action="retest",evidence=case["evidence"],explanation="复核")
    journal = inquiry.journal(cases,[event])
    retry = strategies.replicate(ROOT,first,[first],journal["cases"])
    assert retry["proposal"]["recipe"] == doc["recipe"]
    assert not set(retry["proposal"]["seeds"]).intersection(doc["seeds"])
    after = observed(retry["proposal"], True)
    cases = inquiry.agenda([first,after])
    reviewed = dict(event,previous=schema.digest(event),action="reviewed",evidence=after["evidence"])
    assert inquiry.journal(cases,[event,reviewed])["cases"][0]["state"]=="reviewed"
    assert not strategies.replicate(ROOT,first,[first,after],inquiry.journal(cases,[event])["cases"])
    assert not strategies.replicate(ROOT,observed(doc,False),[first],journal["cases"])


def test_full_program_and_independent_boundary(tmp_path,monkeypatch):
    from rsi import handoff, program
    stages = levels.register(schema.read(ROOT/"doc/algorithms/levels.json")["levels"])
    checks = tmp_path/"checks"
    records = []
    def run():
        return program.advance(ROOT,STUDY,stages,records,checks)
    initial, _ = run()
    assert initial["level"] == "L0"
    for level in ("L0","L1"):
        entry = stages["levels"][int(level[1])]
        row = entry["plan"]
        data = dict(plan_sha256=entry["sha256"],trials=row["trials"],epochs=row["epochs"],
                    checks=dict.fromkeys(entry["required"],True),seconds=4,pending=0,failures=0)
        schema.save(checks/(level+".json"),dict(design=initial["design"],receipt=data))
    with pytest.raises(schema.Blocked):
        run()
    monkeypatch.setattr(handoff,"_immutable",lambda p:None)
    for level,count in (("L2",1),("L3",1),("L4",4)):
        status,pending = run()
        assert status["level"] == level and len(pending) == count
        before = len(records)
        for plan in pending:
            records.append(observation(plan["frozen"]["study"]))
        if level == "L4":
            last = records.pop()
            assert len(run()[1]) == 1
            records.append(last)
        assert len(records) == before+count
    final,pending = run()
    assert not pending and final["status"]=="await_independent" and not final["registrable"]
    records[-1]["primary"]["supported"] = False
    assert run()[0]["status"]=="hold"


def test_scaling_plans(tmp_path,monkeypatch):
    from rsi import program
    from tools import research_agent
    grid = dict(axes={"model.layers":[3,6],"model.context":[8,0],"finetune.label_fraction":[.5]},
                matching=dict(axis="updates",tolerance=0.),max_trials=36,max_card_hours=148)
    schema.save(tmp_path/"axes", grid)
    args = ["agent","--study",str(ROOT/"doc/algorithms/multiscale-study.json"),
            "--scaling",str(tmp_path/"axes"),"--out",str(tmp_path/"out")]
    monkeypatch.setattr(sys,"argv",args)
    research_agent.main()
    cells = schema.read(tmp_path/"out/program.json")["cells"]
    assert len(cells) == len(list((tmp_path/"out").glob("research_*"))) == 4
    for bad in (dict(max_trials=35),dict(max_card_hours=147),dict(axes={"pretrain.horizon":[1]})):
        with pytest.raises(schema.Blocked):
            program.matrix(ROOT,STUDY,dict(grid,**bad))


def test_return_requires_original_issue_and_adoption(tmp_path):
    from rsi import development,guard
    from test_research_station import install
    code = install(tmp_path)
    doc = current()
    record = observed(doc,True)
    last = dict(study=schema.digest(doc),evidence=record["evidence"],closing={"closed":True})
    chain = dict(closed=[last],budget_id="series")
    hand = dict(status="needs_hypothesis",recipient=None,decision=record["primary"])
    result = dict(continuation=hand,station=chain,knowledge_sha256="c"*64,
                  plan=research.compile_plan(code,doc),journal={"cases":[]},rejected=[])
    development.issue(tmp_path,result,[])
    task = schema.read(tmp_path/"development.json")
    new = deepcopy(STUDY)
    new.update(level="L3",seeds=doc["seeds"])
    new = research.register(new)
    delivery = tmp_path/"delivery"
    development.build(code,task,new,delivery)
    issued = {hand["ticket"]:hand}
    args = (code,chain,[],result["knowledge_sha256"],record)
    assert development.recover(*args,issued) is None
    for file in delivery.iterdir():
        schema.save(code/"recipes"/file.name,file.read_bytes())
    assert development.recover(*args,issued)["proposal"] == new
    with pytest.raises(schema.Blocked):
        development.recover(*args,{})
    with pytest.raises(schema.Blocked):
        development.recover(code,chain,[{}],result["knowledge_sha256"],record,issued)
    with pytest.raises(schema.Blocked):
        development.build(code,dict(task,sha256="0"*64),new,delivery)
    assert guard.code_digest(code)==guard.code_digest(ROOT)


def test_next_probe_keeps_training_rng_and_rejects_labels():
    import torch
    from model.config import parse_recipe, ConfigError
    from model.pipeline import Pipeline
    from model.algorithm import Stage
    from test_next_history import PLAN,_batch
    flow = Pipeline.resolve(parse_recipe(current()["recipe"],path=None,tasks=("drop_50",)))
    net = flow.build(PLAN,"test")
    batch = _batch(8,PLAN)._replace(label=None)
    net.mix.fit([batch])
    ctx = flow.context(Stage.PRETRAIN)
    net.eval()
    with torch.no_grad():
        before = torch.get_rng_state()
        terms = flow.spec.behavior_probe(net,batch,ctx)
        assert set(terms) == {"V1","V2","C"}
        assert all(torch.isfinite(loss) and count > 0 for loss,count in terms.values())
        assert torch.equal(before, torch.get_rng_state())
        with pytest.raises(ConfigError):
            flow.spec.behavior_probe(net,batch._replace(label=torch.ones(8)),ctx)


def test_drive_retest_and_choice_provenance(tmp_path, monkeypatch):
    """使用真实提案及处置索引。仅替换隔离安装、档案查账和请求出口。"""
    from rsi import handoff,station
    from tools import research_agent as agent
    from test_research_station import install
    code = install(tmp_path)
    # 模拟该站尚未采纳新版独立种子复验图。
    historical = code/"recipes/transfer/next/finetune/research_next_finetune_lr3e-4.json"
    assert schema.read(historical)["study"] == current()
    # 04 §4：第 52 批从首发移入归档后，旧安装副本也须去掉这张复验图。
    replay = historical.with_name("research_next_finetune_lr3e-4_6837d195c7.json")
    assert schema.read(replay)["study"]["seeds"] == [128, 129, 130]
    replay.unlink()
    historical.replace(code/"recipes/next_transfer.json")
    doc = current()
    def values(row):
        scores = {"candidate":.75, "ablation":.6, "random":.8 if row["seed"]==101 else .55, "untrained":.5}
        score = scores[row["arm"].split("-")[0]]
        row.update(val_auc=score,val_ap=score)
    event = observation(doc,configure=values,raw_event=True)
    record = experience.analyze(event)
    archive = tmp_path/"archive"
    schema.save(archive/"one/round-1.json",event)
    last = dict(accepted=None,study=schema.digest(doc),provenance=record["provenance"],
                evidence=record["evidence"], closing={"closed":True})
    chain = dict(budget_id="synthetic",closed=[last],status="closed")
    monkeypatch.setattr(station,"scan",lambda *a,**kw:chain)
    monkeypatch.setattr(agent,"__file__",str(code/"tools/research_agent.py"))
    monkeypatch.setattr(handoff,"_immutable",lambda path:None)
    monkeypatch.setattr(handoff,"_external",lambda *a:dict(test_only=False))
    knowledge = ROOT/"doc/research"
    def drive(name,*opts):
        out=tmp_path/name
        args=["agent","--drive","--archive",archive,"--memory",tmp_path/"mem","--code",code,
              "--knowledge",knowledge,"--knowledge-sha256",agent.knowledge_hash(knowledge),
              "--trust",tmp_path/"trust","--series","synthetic","--out",out,"--limit","1",*opts]
        monkeypatch.setattr(sys,"argv",list(map(str,args)))
        agent.main()
        return schema.read(out/"handoff.json")
    first=drive("pick")
    assert first["delivery"]=="await_adoption"
    assert first["selection"]["ranked"][0]["basis"]=="retest"
    second=drive("manual","--choose",first["recipient"])
    assert not second["selection"]["policy"]["automatic"]
    assert schema.digest(second["selection"])!=schema.digest(first["selection"])


def test_installed_choices_diverge_over_three_rounds(tmp_path):
    """04 §4。入口、排序、预检和实际安装图都参与，防止只切换动作或提案。"""
    import argparse
    from launcher import research_link
    from tools import research_agent as agent

    knowledge = ROOT/"doc/research"
    args = argparse.Namespace(memory=tmp_path, drive=True, choose=None, limit=8, reference=None,
                              strategy="adaptive", discover=True, knowledge_sha256=agent.knowledge_hash(knowledge),
                              scale_by=None, tolerance=0.)
    paths = []
    for win in (False, True):
        doc = current()
        history, closed, designs = [], [], []
        for _ in range(3):
            record = observed(doc, win)
            history.append(record)
            closed.append(dict(closing={}, study=schema.digest(doc), provenance=record["provenance"],
                               evidence=record["evidence"], accepted=None))
            result, chosen = agent.recommend(args, ROOT, doc, history, [], knowledge,
                                             dict(budget_id="synthetic", closed=closed))
            assert chosen == result["selection"]["chosen"]
            assert any(c["installed"] and c["study_sha256"] == chosen for c in result["candidates"])
            doc = research_link.select(ROOT, chosen)["study"]
            assert doc["recipe"]["finetune"]["lr"] == (.0003 if win else .0001)
            designs.append(schema.digest(research.design(doc)[0]))
        paths.append(designs)
    assert len(set(paths[0] + paths[1])) == 6


def test_recipe_names_and_collisions(tmp_path):
    """00 §5.3。同名新题不覆盖旧题，执行端只接受全摘要。"""
    from launcher import research_link
    folder = tmp_path/"recipes"
    schema.save(folder/"next_transfer.json", schema.read(ROOT/"recipes/next_transfer.json"))
    name = "research_next_tokenizer_lr1e-4.json"
    first = schema.read(ROOT/"recipes"/recipe_relative(name))
    assert research.recipe_name(first) == name
    research.save_recipe(tmp_path, folder, first)
    other = deepcopy(first)
    other["study"]["question"]["hypothesis"] += "（独立复验）"
    other["study_sha256"] = schema.digest(other["study"])
    research.save_recipe(tmp_path, folder, other)
    assert len(list(research.research_files(folder))) == 2
    for frozen in (first, other):
        assert research_link.select(tmp_path, frozen["study_sha256"]) == frozen
    with pytest.raises(schema.Blocked):
        research_link.select(tmp_path, other["study_sha256"][:10])
    schema.save(folder/recipe_relative(name), dict(first, study=other["study"]), replace=True)
    with pytest.raises(schema.Blocked):
        research_link.select(tmp_path, first["study_sha256"])


def test_duplicate_or_misnamed_recipe_is_rejected(tmp_path):
    folder = tmp_path/"recipes"
    schema.save(folder/"next_transfer.json", schema.read(ROOT/"recipes/next_transfer.json"))
    row = schema.read(ROOT/"recipes/transfer/next/objective/research_next_objective_lr3e-4.json")
    short = folder/research.recipe_name(row)
    schema.save(short, row)
    schema.save(folder/research.recipe_name(row, distinct=True), row)
    with pytest.raises(schema.Blocked, match="重复安装"):
        research.installed_recipes(tmp_path)
    short.rename(folder/"research_next_backbone_lr3e-4.json")
    with pytest.raises(schema.Blocked, match="名称"):
        research.installed_recipes(tmp_path)


def test_discovery_independent_of_unrelated_objective():
    """04 §4。已登记的目标不能充当其他合法机制的开关。"""
    doc = current()
    spaces = []
    for extra in ([], ["change"]):
        doc["search"]["pretrain.objective"] = ["distribution", "huber", *extra]
        study = research.register(doc)
        research.compile_plan(ROOT, study)
        space = dict(inquiry.discover(ROOT, study, set()))
        assert "layerwise" in space["finetune.scheduler"]
        assert 0 in space["finetune.freeze_epochs"]
        assert "block4" in space["model.backbone"]
        assert "period_mask" in space["pretrain.objective"]
        spaces.append({k:set(v) for k,v in space.items()})
    assert spaces[0] == spaces[1]


def test_nested_catalog_and_old_flat_installation(tmp_path):
    root = tmp_path / "recipes"
    schema.save(root / "next_transfer.json", schema.read(ROOT / "recipes/next_transfer.json"))
    name = "research_next_tokenizer_lr1e-4.json"
    frozen = schema.read(ROOT / "recipes" / recipe_relative(name))
    schema.save(root / "auto" / name, frozen)
    assert len(research.installed_recipes(tmp_path)) == 1
    research.save_recipe(tmp_path, root, frozen)
    file = root / "transfer/next/tokenizer" / name
    assert schema.read(file) == frozen
    schema.save(root / name, frozen)
    with pytest.raises(schema.Blocked, match="重复安装"):
        research.installed_recipes(tmp_path)
    file.unlink()
    assert research.installed_recipes(tmp_path)[frozen["study_sha256"]] == frozen
    wrong = root / "transfer/next/backbone" / name
    wrong.parent.mkdir()
    (root / name).rename(wrong)
    with pytest.raises(schema.Blocked, match="目录"):
        research.installed_recipes(tmp_path)
