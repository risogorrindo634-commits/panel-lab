"""00 §5.3、04 §4。合入后复核反例，仅使用合成回传和公开配置。"""

from copy import deepcopy

import pytest

from rsi import experience, levels, research, schema, strategies
from test_research_agent import packet, ROOT, STUDY


def test_recheck_combinations_and_real_factor():
    doc = deepcopy(STUDY)
    doc["search"] = {"pretrain.horizon": [4, 1, 9], "model.context": [0, 8], "finetune.lr": [0.0001, 0.0003]}
    research.compile_plan(ROOT, doc)
    rows = strategies.propose(ROOT, doc, [], strategy="local")
    assert len(rows) == 4
    for row in rows:
        assert row["factor"] == row["proposal"]["factor"]
        study = research.compile_plan(ROOT, row["proposal"])
        if row["factor"] == "finetune.lr":
            assert sum(p["pretrain"]["enabled"] for p in study["pair"].values()) == 1
            assert study["nodes"]["ablation-drop_50"]["parent"] == "candidate-drop_50"


def test_missing_device_and_population():
    event = packet()
    for row in event["packet"]["rows"]:
        if row["role"] == "train":
            row["device"] = None
    event["summary"]["feedback"] = schema.digest(event["packet"])
    assert not levels.scaling([experience.analyze(event)], "card_hours")
    a = experience.analyze(packet())
    b = deepcopy(a)
    b["evidence"] = "c" * 64
    for row in b["scale"]:
        row["users"] += 10
    assert all(p["left"].split("/")[0] == p["right"].split("/")[0] for p in levels.scaling([a, b], "parameters"))


def test_expand_windows():
    doc = deepcopy(STUDY)
    doc["data"].update(anchors=[11, 15], available_at=[15, 19])
    doc["resources"].update(trials=18, card_hours=74)
    matrix = research.compile_plan(ROOT, doc)
    assert len(matrix["nodes"]) == 18
    for node in matrix["nodes"].values():
        if node["parent"]:
            assert matrix["nodes"][node["parent"]]["anchor"] == node["anchor"]


def test_bound_level_and_variants():
    doc = research.register(STUDY, [{"task": "drop_75", "finetune": {"strategy": "linear", "freeze_epochs": 2}}])
    plan = research.compile_plan(ROOT, doc)
    assert len(plan["nodes"]) == 11
    assert plan["nodes"]["variant0-drop_75"]["parent"] == "candidate-drop_50"
    assert plan["pair"]["random0-drop_75"]["finetune"]["strategy"] == "linear"
    for key in ("epochs", "lr"):
        changed = deepcopy(doc)
        changed["recipe"]["finetune"][key] *= 2
        with pytest.raises(schema.Blocked):
            research.compile_plan(ROOT, changed)
    with pytest.raises(schema.Blocked):
        research.register(STUDY, [{"task": "other", "finetune": {"lr": 0.1}}])


def refresh(event):
    event["summary"]["feedback"] = schema.digest(event["packet"])
    return experience.analyze(event)


def test_signal_and_inheritance():
    from model.pipeline import Pipeline
    from model.config import parse_recipe

    flow = Pipeline.resolve(parse_recipe(STUDY["recipe"], path=None))
    signals = flow.signals([dict(counts=dict(V1=120, mean=0, C=22))])
    assert signals["missing"] == ["mean"]
    assert flow.signals([dict(counts=dict(V1=120, mean=1, C=22))])["missing"] == []
    event = packet()
    before = refresh(event)
    assert before["tier"]["consider_next"]
    assert all(f["behavior_pairs"] for f in before["findings"] if f["factor"] == STUDY["factor"])
    event["packet"]["rows"][0]["signals"] = signals
    after = refresh(event)
    assert len(after["missing"]) == 3 and not after["retain_for_retest"]
    assert not after["tier"]["consider_next"]
    assert all(f["val_auc"]["direction"] == "insufficient" for f in after["findings"])
    event["packet"]["rows"][0]["signals"]["missing"] = []
    with pytest.raises(schema.Blocked):
        refresh(event)


def test_version_and_parent_binding(tmp_path, monkeypatch):
    from tools import algorithm_export

    event = packet()
    event["summary"]["proposal"]["goal"]["inputs_sha256"] = "9" * 64
    with pytest.raises(schema.Blocked):
        refresh(event)
    event = packet()
    event["packet"]["rows"][2]["parent"] = "a" * 64
    with pytest.raises(schema.Blocked):
        refresh(event)
    event = packet()
    event["packet"]["provenance"]["source"] = "0" * 64
    old = refresh(event)
    assert not strategies.comparable(ROOT, STUDY, [old])
    monkeypatch.setattr(experience, "load", lambda path: old)
    with pytest.raises(schema.Blocked):
        algorithm_export.export(STUDY, tmp_path / "stale", [tmp_path])


def test_budget_and_tier():
    program = levels.register(schema.read(ROOT / "doc/algorithms/levels.json")["levels"])
    levels.bind(program, STUDY)
    changed = deepcopy(STUDY)
    changed["recipe"]["finetune"]["epochs"] = 7
    with pytest.raises(schema.Blocked):
        levels.bind(program, changed)
    doc = research.register(dict(STUDY, matching=dict(axis="parameters", tolerance=0.0)))
    event = packet(doc)
    assert refresh(event)["tier"]["consider_next"]
    event["packet"]["rows"][0]["parameters"] += 1
    result = refresh(event)
    assert result["unmatched"] == [dict(task="drop_50", seed=17)]
    assert not result["tier"]["consider_next"] and not result["findings"][0]["attributable"]
    with pytest.raises(schema.Blocked):
        research.register(dict(STUDY, matching=dict(axis="val_auc", tolerance=0.0)))


def test_agenda_and_discovery():
    from rsi import inquiry

    event = packet()
    for row in event["packet"]["rows"]:
        if row["role"] == "train" and row["arm"].startswith("random-"):
            row.update(val_auc=0.4, val_ap=0.4)
    record = refresh(event)
    assert inquiry.working(STUDY, [record])[0]["source"] == record["evidence"]
    cases = inquiry.agenda([record])
    action = dict(
        case=cases[0]["key"],
        previous=None,
        action="retest",
        evidence=record["evidence"],
        explanation="补充多种子反证",
    )
    assert inquiry.journal(cases, [action])["cases"][0]["state"] == "retest"
    with pytest.raises(schema.Blocked):
        inquiry.journal(cases, [action, dict(action, action="reviewed", previous=schema.digest(action))])
    with pytest.raises(schema.Blocked):
        inquiry.journal(cases, [dict(action, action="settled")])
    expanded = inquiry.extend(ROOT, STUDY, [])
    assert set(expanded["search"]) > set(STUDY["search"])
    research.compile_plan(ROOT, expanded)


def test_combining_evidence_and_legacy_limits():
    from rsi import inquiry

    doc = deepcopy(STUDY)
    doc["recipe"]["pretrain"]["horizon"] = 5
    doc["search"]["pretrain.horizon"] = [5, 1]
    observation = experience.analyze(packet(doc))
    enriched = inquiry.extend(ROOT, STUDY, [], limit=0, history=[observation])
    assert 5 in enriched["search"]["pretrain.horizon"]
    older = packet()
    del older["packet"]["provenance"]
    old = refresh(older)
    assert not old["tier"] and not old["retain_for_retest"]
    assert not strategies.comparable(ROOT, STUDY, [old])
    item = packet(research.register(STUDY))
    del item["packet"]["provenance"]
    with pytest.raises(schema.Blocked):
        refresh(item)


def test_independent_structure_and_initialization():
    doc = deepcopy(STUDY)
    doc.update(factor="model.layers", ablation={"model": {"layers": 3}})
    study = research.register(doc)
    pairs, _ = research.design(study)
    assert len(pairs) == 12
    for task in study["data"]["tasks"]:
        assert pairs["untrained-" + task]["model"] == pairs["ablation-" + task]["model"]
        assert pairs["untrained-" + task]["finetune"]["initialization"] == "random"
    other = deepcopy(study)
    other["variants"].append({"task": "drop_50", "finetune": {"lr": 0.0003}})
    with pytest.raises(schema.Blocked):
        research.design(other)
