"""04 §4、05 §3。用合成回传核对复验、归因和研究范围。"""
from copy import deepcopy
import sys

import pytest

from rsi import experience, inquiry, levels, research, schema
from tools import research_agent
from test_research_agent import ROOT, STUDY, packet
from test_research_revision import refresh


def observation(doc, *, configure=None, raw_event=False):
    """为各窗口和种子分配独立的合成输入、作业与回执。"""
    event = packet(doc)
    body, summary = event["packet"], event["summary"]
    scope = doc["data"]
    inputs = schema.digest(scope)
    body["provenance"]["inputs"] = summary["proposal"]["goal"]["inputs_sha256"] = inputs
    rows = []
    for seed in doc["seeds"]:
        for raw in body["rows"]:
            job = schema.digest([inputs, seed, raw["job"]])
            row = dict(raw, job=job, receipt=schema.digest(job))
            if raw["parent"]:
                row["parent"] = schema.digest([inputs, seed, raw["parent"]])
            if raw["role"] == "train":
                row.update(seed=seed, anchor=scope["anchors"][0], supervised_steps=row["epochs"])
                if configure:
                    configure(row)
            rows.append(row)
    body["rows"] = rows
    body["trials"] = body["predictions"] = summary["own_trials"] = len(rows)//2
    body["card_hours"] = summary["own_hours"] = len(rows)*.1
    record = refresh(event)
    return event if raw_event else record


def test_defect_is_not_rehabilitated_by_retest_or_review():
    original = research.register(STUDY)
    first = observation(original)
    second = observation(research.register(dict(original, seeds=[29])))
    case = inquiry.agenda([first])[0]
    issue = dict(case=case["key"], previous=None, action="defect", evidence=first["evidence"],
                 explanation="上游实现缺陷")
    retest = dict(issue, previous=schema.digest(issue), action="retest")
    review = dict(retest, previous=schema.digest(retest), action="reviewed", evidence=second["evidence"])
    for events in ([issue], [issue, retest], [issue, retest, review]):
        result = research_agent.context(ROOT, original, [first, second], events=events)
        assert result["usable"] == [second["evidence"]]
        assert result["journal"]["excluded"] == [first["evidence"]]
        assert all(w["evidence"] == second["evidence"] for g in result["windows"] for w in g["windows"])
        assert first["evidence"] not in str(result["matched"])


def test_primary_and_component_are_separate():
    event = packet()
    for row in event["packet"]["rows"]:
        if row["role"] == "train":
            value = {"candidate": .6, "ablation": .7, "random": .5}[row["arm"].split("-")[0]]
            row.update(val_auc=value, val_ap=value)
    record = refresh(event)
    assert record["retain_for_retest"] and not record["primary"]["supported"]
    assert record["next_test"] == STUDY["feedback"]["reject"]
    assert not inquiry.working(STUDY, [record])
    positive = observation(STUDY)
    assert positive["next_test"] == STUDY["feedback"]["follow_up"]


def test_finetune_matches_only_shared_updates():
    doc = research.register(dict(STUDY, factor="finetune.lr", ablation={"finetune": {"lr": .0003}},
                                 matching={"axis": "updates", "tolerance": 0.}))
    record = observation(doc)
    assert not record["unmatched"] and record["tier"]["consider_next"]
    rows = [r for r in record["scale"] if r["task"] == "drop_50" and r["phase"] != "random"]
    pair, = levels.match(rows, "updates")
    assert pair["measure"] == "finetune_updates" and pair["values"] == [2, 2]
    assert not levels.match(rows, "card_hours")
    for patch in ({"pretrain_job": None}, {"finetune_updates": 3}, {"validation": "8"*64}):
        assert not levels.match([rows[0], dict(rows[1], **patch)], "updates")
    with pytest.raises(schema.Blocked, match="分段卡时"):
        research.register(dict(doc, matching=dict(axis="card_hours", tolerance=.1)))


def test_ap_across_windows_without_cross_scope_votes():
    base = deepcopy(STUDY)
    base["feedback"]["metric"] = "val_ap"
    study = research.register(base)
    first = observation(study)
    base["data"].update(anchors=[15], available_at=[19])
    other = observation(research.register(base))
    other["findings"][0]["val_ap"]["mean"] = -.02
    result = research_agent.context(ROOT, study, [first, other])
    assert result["usable"] == [first["evidence"]]
    group = result["windows"][0]
    assert group["stability"]["direction"] == "mixed"
    assert [w["anchor"] for w in group["windows"]] == [11, 15]
    assert len({w["provenance"]["inputs"] for w in group["windows"]}) == 2
    other["provenance"]["env"] = "different"
    assert all(len(g["windows"]) == 1 for g in experience.across_windows([first, other]))


def test_l4_joins_only_registered_independent_plans(tmp_path, monkeypatch):
    path = ROOT/"doc/algorithms/levels.json"
    program = levels.register(schema.read(path)["levels"])
    plans, records, args = [], [], []
    for dataset in ("yambda_5b", "vk_lsvd"):
        for anchor in (11, 15):
            raw = deepcopy(STUDY)
            raw["data"].update(dataset=dataset, anchors=[anchor], available_at=[anchor+4],
                               tasks=["drop_50", "drop_days_50"])
            doc = research.register(dict(raw, level="L3", seeds=[17, 29, 43]))
            child = tmp_path/f"{dataset}-{anchor}.json"
            schema.save(child, doc)
            args.extend(["--replica" if plans else "--study", str(child)])
            plans.append(research.compile_plan(ROOT, doc))
            records.append(observation(doc))
    out = tmp_path/"output"
    monkeypatch.setattr(sys, "argv", ["research_agent", *args, "--levels", str(path), "--limit", "1", "--out", str(out)])
    research_agent.main()
    empty = schema.read(out/"context.json")["bound"]
    assert not empty["complete"] and not empty["execution_authorized"]
    bound = levels.replication(program, plans[::-1], records)
    assert bound["design"] == empty["design"] and bound["complete"] and not bound["promoted"]
    assert not levels.replication(program, plans, records[:-1])["complete"]
    for bad in (plans[:-1], plans[:-1]+plans[:1]):
        with pytest.raises(schema.Blocked):
            levels.replication(program, bad, [])
    with pytest.raises(schema.Blocked):
        levels.replication(program, plans, records+records)
    program["levels"][4]["plan"]["trials"] -= 1
    with pytest.raises(schema.Blocked):
        levels.replication(program, plans, [])
