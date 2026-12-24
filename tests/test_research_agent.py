"""04 §4。研究回传、配对反例、策略、规模与分级检查。"""
from copy import deepcopy

import pytest

from rsi import guard, experience, levels, research, schema, strategies
from tools import research_agent
from test_research_protocol import ROOT, STUDY


def packet(study=STUDY):
    doc = deepcopy(study)
    pair, nodes = research.design(doc)
    goal = dict(study_sha256=schema.digest(doc),inputs_sha256="2"*64,evidence_sha256="7"*64)
    proposal = dict(pair=pair, goal=goal, classes=dict(nodes=nodes,study=doc))
    rows = []
    for name, item in nodes.items():
        # 整体弱于随机初始化，但独立移除长视野后还会变差。
        value = {"candidate":.61,"ablation":.56,"random":.66}.get(item["arm"],.6)
        job = schema.digest(name)
        behavior = None if not pair[name]["pretrain"]["enabled"] else dict(counts=dict(V1=8),losses=dict(V1=1-value))
        signals = dict(required=["V1"],counts={"V1":8},missing=[]) if behavior else None
        rows.append(dict(parent=schema.digest(item["parent"]) if item["parent"] else None,
                         epochs=pair[name]["finetune"]["epochs"],training="1"*64,signals=signals,
                         pretrain_seconds=1 if behavior else 0,finetune_seconds=2,job=job,arm=name,role="train",hours=.1,seed=17,task=item["task"],receipt=schema.digest([job]),
                         validation="0"*64,population="1"*64,behavior=behavior,anchor=11,val_auc=value,val_ap=value,
                         parameters=1024,slots=3,users=8,steps=int(behavior is not None),supervised_steps=2,
                         device="synthetic",peak_bytes=1024,seconds=24))
        rows.append(dict(job=schema.digest([name]),arm=name,role="predict",hours=.1,parent=job,
                         receipt=schema.digest([name,job]),task=item["task"]))
    count = len(nodes)
    provenance = dict(source=guard.code_digest(ROOT),env="synthetic",inputs="2"*64,evidence="7"*64,
                      registration=schema.digest(research.registration(doc)))
    body = dict(**goal, provenance=provenance,rows=rows, graph="3"*64, trials=count,predictions=count,queries=0,promoted=False,
                registrable=False,card_hours=.2*count)
    return dict(packet=body,summary=dict(proposal=proposal,feedback=schema.digest(body),graph=body["graph"],
                own_hours=.2*count,own_trials=count),budget_id="synthetic",promoted=False)


def test_negative_still_teaches():
    result = experience.analyze(packet())
    assert result["findings"][1]["val_auc"]["direction"] == "negative"
    assert result["findings"][0]["behavior_pairs"][0]["one_step_error_reduction"] > 0
    assert len(result["retain_for_retest"]) == 3 and not result["registrable"]
    assert result["status"] == "open"
    assert experience.effects([.01,-.02])["direction"] == "mixed"
    context = research_agent.context(ROOT, STUDY, [result])
    assert all(context["matched"].values())
    assert context["explored"] == ["pretrain.horizon"] and context["recall"]["visible"] > 0
    assert context["working_reference"]["name"] == "joint_J" and context["challenge"]["gap"] is None
    with pytest.raises(schema.Blocked):
        experience.across_windows([result,result])
    for axis in ("parameters","updates","card_hours"):
        assert levels.match(result["scale"], axis)
    with pytest.raises(schema.Blocked):
        levels.match(result["scale"],"val_auc")
    entry = dict(hypothesis="四周均值降低噪声",confounders="额外计算",defects="待复核",next_test="等步数",
                 evidence=result["evidence"])
    assert research_agent.note(entry,[result])["status"] == "open"
    with pytest.raises(schema.Blocked):
        research_agent.note(dict(entry,status="settled"),[result])


@pytest.mark.parametrize("change", [dict(hours=-1),dict(seed=18),dict(val_auc=1.1),dict(validation="4"*64),
                                    dict(anchor=10),dict(role="predict"),dict(task="missing"),dict(peak_bytes=None),
                                    dict(steps=0),dict(supervised_steps=9)])
def test_reject_bad_feedback(change):
    event = packet()
    event["packet"]["rows"][0].update(change)
    event["summary"]["feedback"] = schema.digest(event["packet"])
    with pytest.raises(schema.Blocked):
        experience.analyze(event)


@pytest.mark.parametrize("strategy", list(strategies.STRATEGIES))
def test_proposals(strategy):
    item = experience.analyze(packet())
    args = dict(strategy=strategy, limit=3)
    proposals = strategies.propose(ROOT, STUDY, [item], **args)
    assert proposals == strategies.propose(ROOT, STUDY, [item], **args)
    assert len({r["fingerprint"] for r in proposals}) == 3
    for candidate in proposals:
        assert not candidate["execution_authorized"]
        research.compile_plan(ROOT,candidate["proposal"])
    if strategy == "adaptive":
        assert proposals[0]["factor"] != "pretrain.horizon"
    if strategy == "mutation":
        assert all(len(c["diff"])==2 for c in proposals)


def test_tiers():
    plans = schema.read(ROOT/"doc/algorithms/levels.json")["levels"]
    program = levels.register(plans)
    entry = program["levels"][2]
    plan = entry["plan"]
    receipt = dict(plan_sha256=entry["sha256"],checks=dict.fromkeys(entry["required"],True),
                   trials=plan["trials"],epochs=plan["epochs"],seconds=10,pending=0,failures=0)
    assert levels.assess(entry,receipt)["consider_next"]
    assert levels.assess(entry,dict(receipt,seconds=43201))["consider_next"]
    for change in (dict(epochs=1),dict(seconds=0),dict(pending=1),dict(failures=1)):
        assert not levels.assess(entry,dict(receipt,**change))["consider_next"]
    with pytest.raises(schema.Blocked):
        levels.assess(entry,dict(receipt,checks={}))
    with pytest.raises(schema.Blocked):
        levels.register(plans[:-1])


def test_export(tmp_path):
    import subprocess
    import sys
    from tools.algorithm_export import export
    package = tmp_path/"payload"
    manifest = export(STUDY, package)
    assert not (package/"rsi").exists() and not manifest["registrable"]
    assert schema.digest(schema.read(package/"recipe.json")) == manifest["recipe_sha256"]
    for name, checksum in manifest["implementation"].items():
        assert schema.file_hash(package/name) == checksum
    for entry in ("train", "predict"):
        subprocess.run([sys.executable, "-E", "-B", "-m", entry, "--help"], cwd=package, check=True)
    with pytest.raises(schema.Blocked):
        export(STUDY, package)


def test_reject_unobservable_horizon():
    study = deepcopy(STUDY)
    study["search"]["pretrain.horizon"].append(12)
    with pytest.raises(schema.Blocked, match="训练历史"):
        research.compile_plan(ROOT, study)


def test_reverse_variant():
    record = experience.analyze(packet())
    doc = deepcopy(STUDY)
    doc["search"] = {"pretrain.horizon":[4,1],"model.layers":[6,3]}
    combined, = strategies.propose(ROOT, doc, [record], strategy="mutation")
    assert combined["gain"] == pytest.approx(-.05)
    assert combined["evidence"] == [record["evidence"]]


def test_long_training_cost_is_visible_without_veto():
    """03 §4.1。超过估算的签名用量保留，不能抹掉耗时或伪造低成本。"""
    event = packet()
    body = event["packet"]
    body["rows"][0]["hours"] = 48
    body["card_hours"] += 47.9
    event["summary"].update(own_hours=body["card_hours"], feedback=schema.digest(body))
    result = experience.analyze(event)
    runtime = research_agent.context(ROOT, STUDY, [result])["runtime"]
    assert runtime["reminder_seconds"] == 43200
    assert [r["wall_seconds"] for r in runtime["observations"] if r["reminder"]] == [48 * 3600]
    assert result["tier"]["consider_next"]
    body["card_hours"] -= 1
    event["summary"].update(own_hours=body["card_hours"], feedback=schema.digest(body))
    with pytest.raises(schema.Blocked):
        experience.analyze(event)
