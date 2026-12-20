"""04 §4、07 §3.6。检索必须尊重提案时间、条件和命题，兼容旧公开版本。"""

import copy
import json
from pathlib import Path
import sys

import pytest

from rsi import memory, pwm_pilot, schema
from tools import research_memory as research
from tools import research_pages as pages
from tools import research_records as records


CODE = Path(__file__).resolve().parents[1]
SOURCE = CODE / "doc" / "research"


def target(key):
    return next(p for p in research._inputs(SOURCE)[1] if p["key"] == key)


def test_blind_replay_cannot_use_later_records_or_declared_links():
    # 不把预先写入的引用当成检索质量。重放时看不到本批分数，也不据此排序。
    brief = research.preview(CODE, target("weekpair"))
    assert brief["visible"] == 14 and brief["before"] == 15
    hits = {h["key"]: h for h in brief["reminders"]}
    assert {"windows", "volume"} <= hits.keys()
    assert all(not h["match"]["cited"] and h["number"] < 15 for h in hits.values())
    assert hits["volume"]["match"]["components"] == ["pwm_volume_total"]
    assert hits["windows"]["match"]["components"] == ["pwm_delta1", "pwm_level1"]
    assert hits["volume"]["status"] == "transfer"
    assert hits["volume"]["match"]["differences"] == ["contract"]
    assert hits["volume"]["outcome"] == "support" and hits["volume"]["action"] == "pause"
    assert not brief["training_authorized"] and not brief["registrable"]
    assert "weekpair" not in [h["key"] for h in brief["reminders"]]
    assert research.preview(CODE, target("pilot"))["visible"] == 0
    assert research.preview(CODE, target("pilot"))["matches"] == 0


def test_conclusions_conserve_mixed_results_and_frozen_baselines():
    history, anchor = research.library(CODE)
    by_key = {item["key"]: item for item in history}
    assert by_key["refine"]["outcome"] == "exclude"
    week = by_key["weekpair"]
    assert week["outcome"] == "insufficient" and week["action"] == "pause"
    assert len([p for p in week["pairs"] if p["test"]]) == 3
    assert all(item["design"]["primary"] not in item["design"]["components"] for item in history)
    assert all(memory.fingerprint(anchor) not in item["design"]["components"] for item in history)
    for item in history:
        assert all(item["design"]["configs"][key] not in item["design"]["components"]
                   for key in ("joint_E", "joint_J"))
    assert memory.observation([]) == "unknown"
    assert memory.observation([dict(auc="---", ap="--0")]) == "insufficient"


def test_renaming_a_negative_does_not_hide_it_and_new_controls_are_different():
    history, anchor = research.library(CODE)
    negative = next(item for item in history if item["key"] == "refine")
    proposal = records._proposal(CODE, "refine")
    arm = proposal["goal"]["primary"]
    proposal["pair"]["renamed"] = dict(proposal["pair"].pop(arm), name="renamed")
    proposal["goal"]["primary"] = "renamed"
    for pair in proposal["classes"]["contrasts"].values():
        pair[:] = ["renamed" if v == arm else v for v in pair]
    query = dict(key="future", number=100, proposal=schema.digest(proposal), scope=negative["scope"],
                 direction=negative["direction"], design=memory.describe(proposal, anchor))
    brief = memory.recall(history, query, limit=1)
    assert brief["explain_repeat"] and brief["reminders"][0]["status"] == "counterexample"
    assert brief["omitted"] == brief["matches"] - 1
    # 同一原候选改测不同对照，只提醒复核。缩小可复用原命题的范围。
    different = copy.deepcopy(query)
    different["design"]["controls"] = []
    assert not memory.recall(history, different)["explain_repeat"]
    different = copy.deepcopy(query)
    different["design"]["configs"] = {"renamed": query["design"]["primary"]}
    assert not memory.recall(history, different)["explain_repeat"]
    proposal["pair"]["renamed"]["train"]["lr"] = 0.000003
    other = dict(query, design=memory.describe(proposal, anchor))
    assert other["design"]["primary"] != query["design"]["primary"]
    assert not memory.recall(history, other)["explain_repeat"]


@pytest.mark.parametrize("key", ["contract", "dataset", "anchors", "inputs", "split", "task", "seeds", "protocol"])
def test_conditions_do_not_transfer_by_name(key):
    history, _ = research.library(CODE)
    case = next(x for x in history if x["key"] == "refine")
    query = dict(case, number=200, study="f" * 64, proposal="c" * 64, scope=dict(case["scope"], **{key: "changed"}))
    brief = memory.recall([case], query)
    assert not brief["explain_repeat"]
    assert brief["reminders"][0]["match"]["differences"] == [key]
    assert brief["reminders"][0]["status"] == "transfer"


def test_tamper_reorder_duplicate_and_future(tmp_path, monkeypatch):
    cases = json.loads((SOURCE / "memory-cases.json").read_bytes())
    old_read = pages.read
    revised = research.encode(cases[:-1])
    monkeypatch.setattr(pages, "read", lambda p: revised if p.name == "memory-cases.json" else old_read(p))
    with pytest.raises(ValueError, match="摘要不符"):
        research.checked_cases(SOURCE)
    monkeypatch.setattr(research, "CASES_SHA256", pages.digest(revised))
    assert "weekpair" not in research.checked_cases(SOURCE)
    for edit in ("proof", "reverse", "sign", "seed", "extra", "duplicate"):
        items = copy.deepcopy(cases)
        row = items[1][3][0]
        if edit == "proof":
            items[1][1] = "a" * 64
        elif edit == "reverse":
            row[0], row[1] = row[1], row[0]
        elif edit == "sign":
            row[2] = "+?+"
        elif edit == "seed":
            row[2] = "++"
        elif edit == "extra":
            row.append("extra")
        else:
            items.append(items[0])
        revised = research.encode(items)
        monkeypatch.setattr(research, "CASES_SHA256", pages.digest(revised))
        with pytest.raises(ValueError):
            research.checked_cases(SOURCE)


def test_timeline_is_truncated_before_ranking_and_honors_capacity():
    history, _ = research.library(CODE)
    final = next(h for h in history if h["key"] == "weekpair")
    query = dict(final, proposal="e" * 64)
    brief = memory.recall(history, query)
    assert brief == memory.recall(list(reversed(history)), query)
    assert brief == memory.recall(history + [dict(final, number=200, outcome="support")], query)
    assert not memory.recall(history, query)["explain_repeat"]
    with pytest.raises(schema.Blocked, match="重复"):
        memory.recall([history[0], history[0]], query)
    with pytest.raises(schema.Blocked, match="条数"):
        memory.recall(history, query, limit=0)


def test_changed_inputs_are_always_context_not_repeat():
    scope = dict(route="pwm-public-v1", dataset="yambda_5b", task="drop_50", train_ends=list(range(11, 20)),
                 evidence_sha256="2" * 64, inputs_sha256="3" * 64)
    frozen = pwm_pilot.for_training_windows(pwm_pilot.proposal(CODE), scope)
    before = schema.digest(frozen)
    brief = research.proposed(CODE, scope)
    assert brief["proposal"] == before and schema.digest(frozen) == before
    assert "weekpair" in {x["key"] for x in brief["reminders"]}
    assert all(x["status"] == "transfer" for x in brief["reminders"])
    assert not brief["explain_repeat"] and not brief["registrable"] and not brief["training_authorized"]
    assert "换范围须复验" in research.explain(brief)
    for bad in (dict(scope, split="test"), dict(scope, inputs_sha256=None),
                dict(scope, train_ends=[17, 15]), dict(scope, task="other"), dict(scope, train_ends=[True])):
        with pytest.raises(ValueError):
            research.proposed(CODE, bad)


def test_proposal_preview_and_draft_are_separate(monkeypatch, capsys):
    specs = research._inputs(SOURCE)[1]
    data = json.loads((SOURCE / "health-records.json").read_bytes())
    item = data["records"].pop()
    raw = pages.encode(data)
    monkeypatch.setattr(records, "DIGEST", pages.digest(raw))
    read = pages.read
    monkeypatch.setattr(pages, "read", lambda p: raw if p.name == "health-records.json" else read(p))
    monkeypatch.setattr(sys, "argv", ["research_records", "--code", str(CODE), "--next"])
    records.main()
    output = capsys.readouterr()
    assert json.loads(output.out) == records.draft(CODE, target(item["key"]))
    assert f"可见 {len(specs)-1} 轮" in output.err
    assert not json.loads(output.out)["note"]["previous"]


def test_published_memory_links_are_the_same_blind_replay_and_no_metrics():
    links = research.public_map(SOURCE)
    for row in links:
        expected = research.preview(CODE, target(row["key"]))
        assert row.keys() == {"key", "matches", "hits"}
        assert row["matches"] == expected["matches"]
        assert len(row["hits"]) == len(expected["reminders"])
        for hit, old in zip(row["hits"], expected["reminders"], strict=True):
            assert hit.keys() == {"key", "status", "roles", "components", "mechanisms", "pairs"}
            assert hit["key"] == old["key"] and hit["status"] == old["status"]
            assert hit["pairs"] == [[p["a"], p["b"]] for p in old["pairs"]]
    assert not links[0]["hits"]
    assert all(field not in json.dumps(links) for field in ("receipt", "evidence", "decision", "val_auc", "val_ap"))
    prior = research.preview(CODE, target("pilot"))
    assert [p["factor"] for p in prior["priors"]] == ["pwm_state"]
    assert "先验" in research.explain(prior)
    assert not research.preview(CODE, target("weekpair"))["priors"]


def test_rank_does_not_favor_a_pleasant_outcome():
    history, _ = research.library(CODE)
    first = next(x for x in history if x["key"] == "refine")
    target = dict(first, number=100, key="new", proposal="d"*64, study="b"*64)
    # 模拟同范围有更新的复验。即使只给一个提示也得留下能定位原对照的反证。
    success = copy.deepcopy(first)
    success.update(number=first["number"]+1, study="a"*64, key="second", outcome="support")
    for row in success["pairs"]:
        row.update(auc="+++", ap="+++")
    brief = memory.recall([first, success], target, limit=1)
    assert brief["explain_repeat"] and brief["reminders"][0]["key"] == "refine"
    negative = brief["reminders"][0]["pairs"][0]
    assert negative["test"] and negative["auc"] == negative["ap"] == "---"
    assert memory.recall([first, success], target, limit=2)["reminders"][0]["key"] == "second"
    assert "解释" in research.explain(brief)


def test_no_silent_historical_rewrite_and_input_validation(tmp_path, capsys):
    path = tmp_path / "old.json"
    # 旧快照没有后续轮次时，不能把现有索引截短。
    packet = {"schema": 1, "shell": "b"*16, "study": pages.REVIEWED}
    with pytest.raises(ValueError, match="公开快照"):
        path.write_text(json.dumps(dict(packet, private="非法")))
        research.extract(SOURCE, path)
    with pytest.raises(ValueError, match="公开快照"):
        path.write_text(json.dumps(dict(packet, study="e"*64)))
        research.extract(SOURCE, path)
    research.main(["--code", str(CODE), "--key", "weekpair"])
    brief = json.loads(capsys.readouterr().out)
    assert brief["before"] == 15 and brief["target"] == "weekpair"


def test_reference_replay_keeps_neighbor_out_of_retrieval_score(capsys):
    study = research.replay(CODE)
    for replayed in study["cases"]:
        assert set(replayed["matched"]).isdisjoint(replayed["previous_only"])
        assert set(replayed["previous_only"]).isdisjoint(replayed["shown"])
        assert len(replayed["shown"]) <= study["limit"]
    before = [c for c in study["cases"] if c["before"] <= 15]
    assert sum(len(c["cited"]) for c in before) == 15
    assert sum(len(c["matched"]) for c in before) == 6
    assert sum(len(c["previous_only"]) for c in before) == 9
    assert before[-1]["matched"] == ["windows", "volume"]
    research.main(["--code", str(CODE), "--replay", "--text"])
    assert "仅由上轮交接找回" in capsys.readouterr().out


def test_visible_predecessor_only_and_no_gap_fill():
    history, _ = research.library(CODE)
    q = dict(history[2], proposal="f"*64)
    assert memory.recall(history, q)["predecessor"]["key"] == "bridge"
    assert memory.recall([history[0], *history[2:]], q)["predecessor"] is None
    assert not research.preview(CODE, target("pilot"))["predecessor"]
    assert "上轮交接" in research.explain(research.preview(CODE, target("weekpair")))


def test_scope_preview_can_be_bound_to_the_actual_proposal(tmp_path, capsys):
    file = tmp_path.resolve() / "scope.json"
    scope = dict(route="pwm-public-v1", dataset="vk_lsvd", task="drop_50", train_ends=[11, 15],
                 evidence_sha256="2"*64, inputs_sha256="3"*64)
    schema.save(file, scope)
    args = ["--code", str(CODE), "--scope", str(file), "--proposal-sha256"]
    with pytest.raises(ValueError, match="已登记提案"):
        research.main([*args, "0"*64])
    assert not capsys.readouterr().out
    plan = pwm_pilot.for_training_windows(pwm_pilot.proposal(CODE), scope)
    research.main([*args, schema.digest(plan)])
    output = json.loads(capsys.readouterr().out)
    assert output["scope"]["dataset"] == "vk_lsvd"
    assert all("dataset" in hit["match"]["differences"] for hit in output["reminders"])


def _new_window():
    scope = dict(route="pwm-public-v1", dataset="vk_lsvd", task="drop_50", train_ends=[12, 16, 20],
                 evidence_sha256="2"*64, inputs_sha256="3"*64)
    proposal = pwm_pilot.for_training_windows(pwm_pilot.weekpair_proposal(CODE / "recipes"), scope)
    return scope, dict(design="weekpair", primary=proposal["goal"]["primary"], proposal=schema.digest(proposal))


def test_window_recalls_are_distinct_from_use_and_exclude_private_context(tmp_path, capsys):
    scope, spec = _new_window()
    file = tmp_path.resolve() / "scope.json"
    schema.save(file, scope)
    args = ["--code", str(CODE), "--scope", str(file), "--proposal-sha256", spec["proposal"], "--window-note", "--historical-weekpair"]
    research.main(args)
    missing = json.loads(capsys.readouterr().out)
    assert set(missing) == {"visible", "retrieval", "use"} and missing["use"] is None
    research.main([*args, "--no-pairs"])
    unused = json.loads(capsys.readouterr().out)
    assert unused == dict(missing, use=[])
    example = ["weekpair", "pwm_volume_delta1", "pwm_volume_total"]
    research.main([*args, "--use-pair", *example])
    note = json.loads(capsys.readouterr().out)
    assert note == dict(missing, use=[example])
    links = research.window_links(SOURCE, dict(spec, memory=note))
    assert [x["key"] for x in links["hits"]] == ["weekpair", "windows", "volume"]
    assert all(x["status"] == "transfer" for x in links["hits"])
    for name in ("inputs_sha256", "evidence_sha256", "val_auc", "receipt", "scope", "feedback"):
        assert name not in json.dumps([links, note])
    with pytest.raises(ValueError):
        research.main([*args, "--use-pair", *example, "--use-pair", *example])


@pytest.mark.parametrize("bad", ["scope", "future", "different", "other", "unseen", "backwards", "private"])
def test_usage_must_bind_an_actual_recalled_and_retested_pair(bad):
    scope, spec = _new_window()
    spec["memory"] = research.window_note(CODE, scope, spec["proposal"], historical_weekpair=True)
    note = spec["memory"]
    if bad == "scope":
        spec["proposal"] = "0" * 64
    elif bad == "future":
        note["visible"] += 1
    elif bad == "different":
        note["retrieval"] = "1" * 64
    elif bad == "other":
        note["use"] = [["volume", "pwm_volume_total", "pwm_volume_zero"]]
    elif bad == "unseen":
        note["use"] = [["pilot", "pwm_volume_delta1", "pwm_volume_total"]]
    elif bad == "backwards":
        note["use"] = [["weekpair", "pwm_volume_total", "pwm_volume_delta1"]]
    elif bad == "private":
        note["extra"] = "原始反馈"
    with pytest.raises(ValueError):
        research.window_links(SOURCE, spec)
