"""04§3：多窗强树只接收配对的训练汇总，所有反例均为内存合成或临时文件。"""

from copy import deepcopy
import json
from pathlib import Path

import pytest

from rsi import pwm_pilot, window_capacity, window_controls as controls, window_search
from rsi.schema import Blocked, digest

CODE = Path(__file__).resolve().parents[1]


def _source(last=23):
    return dict(dataset="example", data_version="example-1", history_weeks=12,
                training_cutoff=last, complete_weeks=list(range(last+1)), task="drop_50",
                qualified_column="c_002", source_sha256="a"*64, population_sha256="b"*64,
                available_at={str(e): e+4 for e in range(11, last-3)},
                negatives_observable={str(e): True for e in range(11, last-3)})


def _batch(source, name="dense", *, factory=pwm_pilot.weekpair_proposal):
    manifest = (controls.first_manifest(source) if name == "first" else
                controls.prior_manifest(source) if name == "prior" else
                window_capacity.manifest(source) if name == "capacity"
                else window_search.schedules(source)["choices"][name])
    scope = {k: manifest[k] for k in ("dataset", "task", "train_ends")}
    scope.update(route="pwm-public-v1", evidence_sha256=digest(manifest),
                 inputs_sha256=digest(["views", name]))
    plan = pwm_pilot.for_training_windows(factory(CODE/"recipes"), scope)
    rows = [dict(arm=arm, seed=seed, fingerprint=digest(["job", arm, seed, name]),
                 receipt=digest(["receipt", seed, arm, name]), recipe_sha256=digest(cfg),
                 n_train=200, n_val=25, population=digest(["train", name]),
                 holdout_sha256=digest("validation"), val_auc=0.71, val_ap=0.35)
            for arm, cfg in plan["pair"].items() for seed in plan["goal"]["seeds"]]
    packet = dict(schema_version="m9-pwm-pilot-feedback-v1", split="train_holdout", rows=rows,
                  study_sha256=digest(["study", name]), graph_sha256=digest(["graph", name]),
                  registration_sha256=digest(["registered", name]), env_id="test",
                  protected_sha256="d"*64, trials=len(rows), card_hours=2, predictions=0,
                  queries=0, registrable=False, promoted=False, evidence_sha256=digest(manifest),
                  holdout_sha256=digest("validation"))
    item = dict(arms=list(plan["pair"]), graph=packet["graph_sha256"], proposal=plan,
                feedback=digest(packet), own_trials=len(rows), own_hours=2, trials=len(rows),
                hours=2, queries=0)
    return dict(packet=packet, summary=item, budget_id="example", promoted=False)


def _reports(plan, role="same_input"):
    rows = []
    for arm in plan["tree_search"]["grid"]:
        for seed in plan["seeds"]:
            name = arm["arm"] + "_" + str(seed)
            rows.append(dict(arm=arm["arm"], seed=seed, run_id=name, recipe_sha256=arm["recipe_sha256"],
                             record_sha256=digest(name), val_auc=0.65,
                             population_sha256=plan["population_sha256"],
                             validation_sha256=plan["validation_sha256"]))
    return dict(reference=role, inputs_sha256=plan["inputs_sha256"],
                tuning=dict(proposal_sha256=plan["requests"][role], split="train_holdout",
                            anchor_end=plan["tree_search"]["anchor_end"],
                            validation_sha256=plan["validation_sha256"], trials=rows))


@pytest.mark.parametrize("last,windows", [(15, 1), (23, 9), (24, 10)])
def test_controls_use_exact_layout_without_execution(last, windows):
    source = _source(last)
    verified = {k: _batch(source, k) for k in window_search.schedules(source)["choices"]}
    proposals = controls.bind(CODE, source, verified)
    assert set(proposals) == set(controls.plan(CODE, source))
    assert len(proposals["dense"]["anchors"]) == windows
    for name, row in proposals.items():
        assert controls.bind(CODE, source, {name: verified[name]})[name] == row
        assert row["protocol_sha256"] == digest(controls.plan(CODE, source)[name])
        assert row["anchors"] == [f"W{e}" for e in row["train_ends"]]
        assert row["n_train"] == 200 and row["n_val"] == 25
        assert row["requests"]["same_input"] != row["requests"]["frozen"]
        assert row["test_queries"] == row["predictions"] == 0
        assert not any(row[k] for k in ("training_authorized", "registrable", "promoted", "share_authorized"))
        search = row["tree_search"]
        assert search["anchor_end"] == last-4 and not search["early_stop"]
        assert search["trials"] == 24 and search["backend"] == "cpu"
        assert {m["arm"] for m in search["grid"]} == {
            f"{f}_{s}" for f in ("history", "statistics", "qualified", "qualified_statistics")
            for s in (31, 63)}
        for model in search["grid"]:
            assert digest(model["recipe"]) == model["recipe_sha256"]
            assert model["recipe"]["joint"] is (len(row["train_ends"]) > 1)


def test_matching_tree_choice_is_not_a_challenge_verdict():
    source = _source(24)
    verified = {"dense": _batch(source)}
    proposal = controls.bind(CODE, source, verified)["dense"]
    for role in ("same_input", "frozen"):
        report = _reports(proposal, role)
        out = controls.nominate(CODE, source, verified, "dense", report)
        assert out["selection"] == "history_31"
        assert out["reference"] == role and out["state"] == "draft"
        assert not any(out[k] for k in ("training_authorized", "registrable", "promoted", "share_authorized"))
        report["tuning"]["trials"].reverse()
        assert controls.nominate(CODE, source, verified, "dense", report) == out
        report["tuning"]["trials"][0]["val_auc"] = 0.7
        assert controls.nominate(CODE, source, verified, "dense", report)["selection"] == "qualified_statistics_63"


@pytest.mark.parametrize("bad", [
    "views", "population", "holdout", "split", "anchor", "reference", "missing", "alias",
    "seed", "nan", "foreign", "recipe", "extra", "layout", "moved", "changed_data",
])
def test_same_last_week_does_not_let_other_tree_receipts_through(bad):
    source = _source()
    verified = {k: _batch(source, k) for k in ("dense", "recent")}
    pair = controls.bind(CODE, source, verified)
    report = _reports(pair["dense"])
    tuning = report["tuning"]
    rows = tuning["trials"]
    if bad == "views":
        report["inputs_sha256"] = pair["recent"]["inputs_sha256"]
    elif bad == "population":
        for r in rows:
            r["population_sha256"] = pair["recent"]["population_sha256"]
    elif bad == "holdout":
        tuning["validation_sha256"] = "e"*64
        for r in rows:
            r["validation_sha256"] = tuning["validation_sha256"]
    elif bad == "split":
        tuning["split"] = "test"
    elif bad == "anchor":
        tuning["anchor_end"] -= 1
    elif bad == "reference":
        report["reference"] = "frozen"
    elif bad == "missing":
        rows.pop()
    elif bad == "alias":
        rows[-1]["record_sha256"] = verified["dense"]["packet"]["rows"][1]["receipt"]
    elif bad == "seed":
        rows[0]["seed"] = rows[1]["seed"]
    elif bad == "nan":
        rows[-1]["val_auc"] = float("nan")
    elif bad == "foreign":
        rows[0]["record_sha256"] = rows[-1]["record_sha256"]
    elif bad == "recipe":
        rows[1]["recipe_sha256"] = rows[-1]["recipe_sha256"]
    elif bad == "extra":
        tuning["predictions"] = []
    elif bad == "layout":
        report = _reports(pair["recent"])
    elif bad == "moved":
        verified["dense"]["summary"]["proposal"]["goal"]["inputs_sha256"] = "1"*64
    else:
        source["data_version"] = "another"
    with pytest.raises(Blocked):
        controls.nominate(CODE, source, verified, "dense", report)


@pytest.mark.parametrize("bad", ["unverified", "leak", "joint", "held", "train", "labels", "seed", "queries", "aux"])
def test_bad_neural_summary_cannot_claim_a_matched_comparison(bad):
    source = _source()
    raw = _batch(source)
    packet, summary = raw["packet"], raw["summary"]
    if bad == "unverified":
        packet["rows"][0]["n_train"] -= 1
    elif bad == "leak":
        packet["predictions"] = 1
    elif bad == "held":
        packet["rows"][1]["n_val"] += 1
    elif bad == "train":
        packet["rows"][1]["n_train"] += 1
    elif bad == "labels":
        summary["proposal"]["goal"]["labels"] = "test"
    elif bad == "seed":
        summary["proposal"]["goal"]["seeds"] = [43, 17, 29]
    elif bad == "queries":
        summary["queries"] = 1
    else:
        cfg = summary["proposal"]["pair"]["joint_E"]
        if bad == "joint":
            cfg["train"]["joint"] = False
        else:
            cfg["model"]["tasks"] = ["extra"]
        summary["proposal"]["classes"]["recipes"]["joint_E"] = digest(cfg)
        for r in packet["rows"]:
            if r["arm"] == "joint_E":
                r["recipe_sha256"] = digest(cfg)
    if bad != "unverified":
        summary["feedback"] = digest(packet)
    with pytest.raises(Blocked):
        controls.bind(CODE, source, {"dense": raw})


def test_development_draft_does_not_depend_on_high_score_or_change_receipts():
    source = _source()
    raw = _batch(source)
    before = deepcopy(raw)
    planned = controls.plan(CODE, source)
    protocol = controls.bind(CODE, source, {"dense": raw})["dense"]
    assert raw == before
    raw["packet"]["rows"][0]["val_auc"] = 0.01
    raw["summary"]["feedback"] = digest(raw["packet"])
    changed = controls.bind(CODE, source, {"dense": raw})["dense"]
    assert changed["tree_search"] == protocol["tree_search"]
    assert changed["requests"] != protocol["requests"]
    assert changed["protocol_sha256"] == protocol["protocol_sha256"] == digest(planned["dense"])
    with pytest.raises(Blocked):
        controls.bind(CODE, source, {})


def test_cli_only_accepts_complete_train_feedback(tmp_path, capsys):
    def put(name, data):
        path = tmp_path/name
        path.write_text(json.dumps(data))
        return str(path)
    source = _source()
    args = ["--source", put("input", source), "--code", str(CODE)]
    assert controls.main(args) == 0
    assert json.loads(capsys.readouterr().out) == controls.plan(CODE, source)
    args += ["--feedback", put("feedback", {"dense": _batch(source)})]
    assert controls.main(args) == 0
    draft = json.loads(capsys.readouterr().out)["dense"]
    args += ["--reports", put("reports", _reports(draft))]
    assert controls.main(args) == 2
    assert "04§3" in capsys.readouterr().err
    assert controls.main(args+["--layout", "dense"]) == 0
    assert json.loads(capsys.readouterr().out)["selection"] == "history_31"
    assert controls.main(args+["--layout", "recent"]) == 2
    assert "04§3" in capsys.readouterr().err


def test_unimplemented_history_width_is_not_a_window_count_limit():
    with pytest.raises(Blocked, match="十二周"):
        controls.plan(CODE, dict(_source(), history_weeks=10))
    assert len(controls.plan(CODE, _source(36))["dense"]["anchors"]) == 22


@pytest.mark.parametrize("key,value", [("queries", False), ("predictions", 0.0)])
def test_query_count_is_an_integer(key, value):
    source = _source()
    raw = _batch(source)
    raw["packet"][key] = value
    raw["summary"]["feedback"] = digest(raw["packet"])
    with pytest.raises(Blocked):
        controls.bind(CODE, source, {"dense": raw})


def _measurement(source):
    delivery = _batch(source, "capacity")
    summary, packet = delivery["summary"], delivery["packet"]
    for row in packet["rows"]:
        row.update(card_hours=0.25, expected_steps=10)
    packet["card_hours"] = summary["hours"] = summary["own_hours"] = len(packet["rows"]) * 0.25
    summary["feedback"] = digest(packet)
    return {"capacity": delivery}


def test_probing_cost_does_not_change_legal_training_boundary(monkeypatch):
    # 容量核对登记的是周变化方案。末窗两阶段属于另一个问题，不能按当前默认候选重放旧记录。
    monkeypatch.setattr(pwm_pilot, "proposal", lambda code: pwm_pilot.weekpair_proposal(code/"recipes"))
    from adapters import training_export
    from launcher import device_pool, pwm_training, training_scope

    source = dict(_source(24), dataset="vk_lsvd")
    snapshot = deepcopy(source)
    probe = window_capacity.manifest(source)
    joint = window_search.schedules(source)["choices"]["dense"]
    assert source == snapshot
    assert probe == dict(joint, train_ends=[20], available_at={"20": 24})
    assert training_export._check_plan(source, probe) == [20]
    pair = []
    for payload in (probe, joint):
        catalog = dict(evidence_sha256=digest(payload), views=[
            dict(role="train", anchor=f"W{end}", feature_end=end, eval_users_sha256=None,
                 view_sha256=digest([source["dataset"], end])) for end in payload["train_ends"]])
        scope = training_scope.for_catalog(payload, catalog)
        proposed = pwm_training.proposal(CODE, scope=scope)
        pair.append(proposed)
    assert device_pool.plan_family(pair[0]) == device_pool.plan_family(pair[1])
    for arm, recipe in pair[0]["pair"].items():
        original = pair[1]["pair"][arm]
        assert recipe == dict(original, train=dict(original["train"], joint=False))


@pytest.mark.parametrize("last", [15, 16, 17, 18])
def test_existing_single_window_must_not_be_repeated(last):
    with pytest.raises(Blocked, match="已有|现有排布"):
        window_capacity.manifest(_source(last))


def test_single_window_follows_latest_legally_available_end():
    source = _source(24)
    source["negatives_observable"]["20"] = False
    source["available_at"]["18"] = 24
    assert window_capacity.manifest(source)["train_ends"] == [19]
    assert window_capacity.manifest(source)["available_at"] == {"19": 23}


def test_capacity_not_a_fourth_way_to_win_the_search():
    source = _source(24)
    packet = _measurement(source)
    summary = window_capacity.review(CODE, source, packet)
    assert summary["hours"] == 6 and summary["trials"] == 24
    assert summary["expected_steps"] == 10 and summary["slowest_hours"] == 0.25
    assert summary["scenarios"]["dense"] == dict(windows=10, equal_window_hours=2.5, above_two_hours=True)
    assert summary["scenarios"]["recent"]["above_two_hours"] is False
    assert not any(summary[k] for k in ("registrable", "training_authorized", "promoted",
                                        "test_queries", "selection_eligible"))
    assert not {"val_auc", "val_ap", "selected", "next_trial", "predictions", "arms"} & set(summary)
    with pytest.raises(Blocked):
        window_search.deliveries(source, packet)
    with pytest.raises(Blocked):
        window_search.deliveries(source, {"dense": packet["capacity"]})
    with pytest.raises(Blocked):
        window_capacity.review(CODE, source, {"capacity": _batch(source)})
    assert window_search.select(source, {})["next_trial"] == "dense"


@pytest.mark.parametrize("bad", ["over", "missing", "negative", "tamper", "steps", "query", "wrong_source"])
def test_unusable_capacity_feedback_is_rejected(bad):
    source = _source(24)
    verified = _measurement(source)
    record = verified["capacity"]
    packet = record["packet"]
    r = packet["rows"][0]
    if bad == "over":
        r["card_hours"] = 12.01
    elif bad == "missing":
        packet["rows"].pop()
    elif bad == "negative":
        r["card_hours"] = -1
    elif bad == "tamper":
        r["card_hours"] += 0.001
    elif bad == "steps":
        r["expected_steps"] += 1
    elif bad == "query":
        packet["queries"] = 1
    else:
        source["source_sha256"] = "c"*64
    record["summary"]["feedback"] = digest(packet)
    with pytest.raises(Blocked):
        window_capacity.review(CODE, source, verified)


def test_measurement_command(tmp_path, capsys):
    source = tmp_path/"source.json"
    feedback = tmp_path/"measurement.json"
    source.write_text(json.dumps(_source(24)))
    feedback.write_text(json.dumps(_measurement(_source(24))))
    window_capacity.main(["--source", str(source)])
    assert json.loads(capsys.readouterr().out) == window_capacity.manifest(_source(24))
    with pytest.raises(Blocked):
        window_capacity.main(["--source", str(source), "--feedback", str(feedback)])
    window_capacity.main(["--source", str(source), "--code", str(CODE), "--feedback", str(feedback)])
    assert json.loads(capsys.readouterr().out) == window_capacity.review(CODE, _source(24), _measurement(_source(24)))

def _single_inputs():
    source = dict(_source(24), dataset="vk_lsvd")
    batch = _batch(source, "capacity", factory=pwm_pilot.boundary_proposal)
    goal = batch["summary"]["proposal"]["goal"]
    scope = {k: goal[k] for k in ("dataset", "route", "task", "train_ends", "inputs_sha256", "evidence_sha256")}
    return source, scope, {"single_boundary": batch}


def test_single_window_binds_exact_new_question_before_learning(tmp_path, capsys):
    source, scope, verified = _single_inputs()
    registered = controls.single(CODE, source, scope)
    frozen = verified["single_boundary"]["summary"]["proposal"]
    assert registered["proposal_sha256"] == digest(frozen)
    assert registered["train_ends"] == [20] and registered["purpose"] == "single_boundary"
    assert not registered["selection_eligible"] and not registered["training_authorized"]
    plan = controls.single(CODE, source, scope, verified)
    assert plan["primary"] == pwm_pilot.BOUNDARY_MAIN and plan["protocol_sha256"] == digest(registered)
    assert set(plan["requests"]) == {"frozen", "same_input"} and not plan["share_authorized"]
    assert not plan["registrable"] and not plan["promoted"]
    assert all(not row["recipe"]["joint"] for row in plan["tree_search"]["grid"])
    args = ["--code", str(CODE)]
    for k, data in [("source", source), ("single-scope", scope), ("feedback", verified)]:
        file = tmp_path/(k + ".json")
        file.write_text(json.dumps(data))
        args.extend(["--"+k, str(file)])
    assert controls.main(args) == 0
    assert json.loads(capsys.readouterr().out) == plan
    assert controls.main([*args, "--layout", "dense", "--reports", str(file)]) == 2
    with pytest.raises(Blocked):
        window_search.select(source, verified)


@pytest.mark.parametrize("bad", ["capacity", "cost_role", "different_scope", "different_input",
                                "different_design", "missing", "changed_anchor", "score_only"])
def test_cannot_relabel_prior_measurement_or_weaken_controls(bad):
    source, scope, data = _single_inputs()
    entry = data["single_boundary"]
    if bad == "capacity":
        data = {"single_boundary": _measurement(source)["capacity"]}
    elif bad == "cost_role":
        data = {"capacity": entry}
    elif bad == "different_scope":
        scope["evidence_sha256"] = "5"*64
    elif bad == "different_input":
        scope["inputs_sha256"] = "5"*64
    elif bad == "different_design":
        entry["summary"]["proposal"]["goal"]["primary"] = "joint_J"
    elif bad == "missing":
        entry["packet"]["rows"].pop()
        entry["summary"]["feedback"] = digest(entry["packet"])
    elif bad == "changed_anchor":
        scope["train_ends"] = [19]
    elif bad == "score_only":
        data = entry["packet"]
    with pytest.raises(Blocked):
        controls.single(CODE, source, scope, data)


def test_next_single_freezes_five_arms_and_refuses_other_experiments():
    source = dict(_source(23), dataset="yambda_5b")
    packet = _batch(source, "capacity", factory=pwm_pilot.next_supervised_proposal)
    goal = packet["summary"]["proposal"]["goal"]
    scope = {k: goal[k] for k in ("dataset", "route", "task", "train_ends", "inputs_sha256", "evidence_sha256")}
    design = "next_supervised"
    frozen = controls.single(CODE, source, scope, design=design)
    assert frozen["purpose"] == "single_next_supervised" and frozen["train_ends"] == [19]
    assert not frozen["training_authorized"] and not frozen["selection_eligible"]
    bound = controls.single(CODE, source, scope, {frozen["purpose"]: packet}, design=design)
    assert bound["primary"] == pwm_pilot.NEXT_MAIN and bound["protocol_sha256"] == digest(frozen)
    assert not bound["promoted"] and not bound["registrable"]
    assert all(not cfg["recipe"]["joint"] for cfg in bound["tree_search"]["grid"])
    for factory in (pwm_pilot.boundary_proposal, pwm_pilot.weekpair_proposal):
        other = _batch(source, "capacity", factory=factory)
        with pytest.raises(Blocked, match="事前提案"):
            controls.single(CODE, source, scope, {frozen["purpose"]: other}, design=design)
    with pytest.raises(Blocked, match="最晚完整"):
        controls.single(CODE, source, dict(scope, train_ends=[18]), design=design)
    with pytest.raises(Blocked, match="未登记"):
        controls.single(CODE, source, scope, design="unknown_design")


def test_previous_window_uses_only_disjoint_already_observable_supervision():
    source = dict(_source(23), dataset="yambda_5b")
    manifest = controls.prior_manifest(source)
    assert manifest["train_ends"] == [15] and manifest["available_at"] == {"15": 19}
    delayed = dict(source, available_at={**source["available_at"], "15": 20})
    assert controls.prior_manifest(delayed)["train_ends"] == [14]
    with pytest.raises(ValueError, match="没有"):
        controls.prior_manifest(_source(18))
    delivery = _batch(source, "prior", factory=pwm_pilot.next_full_proposal)
    goal = delivery["summary"]["proposal"]["goal"]
    scope = {k: goal[k] for k in ("route", "dataset", "task", "train_ends", "inputs_sha256", "evidence_sha256")}
    frozen = controls.single(CODE, source, scope, design="next_full", prior=True)
    assert frozen["purpose"] == "prior_next_full" and frozen["train_ends"] == [15]
    assert not frozen["selection_eligible"] and not frozen["training_authorized"]
    bound = controls.single(CODE, source, scope, {frozen["purpose"]: delivery}, design="next_full", prior=True)
    assert bound["feedback_sha256"] == digest(delivery["packet"])
    for options in (dict(design="next_full"), dict(design="boundary", prior=True)):
        with pytest.raises(ValueError):
            controls.single(CODE, source, scope, **options)
    with pytest.raises(ValueError):
        controls.single(CODE, source, dict(scope, train_ends=[18]), design="next_full", prior=True)


def test_first_is_not_moved_when_missing_late_or_overlapping():
    source = _source()
    manifest = controls.first_manifest(source)
    assert manifest["train_ends"] == [11] and manifest["available_at"] == {"11": 15}
    assert controls.first_manifest(_source(24))["train_ends"] == [11]
    for broken in (
        _source(22), dict(source, available_at={**source["available_at"], "11": 16}),
        dict(source, negatives_observable={**source["negatives_observable"], "11": False}),
        dict(source, complete_weeks=[w for w in range(24) if w != 1]),
    ):
        with pytest.raises(ValueError, match="01"):
            controls.first_manifest(broken)


def test_first_next_has_own_control_draft_and_disallows_a_different_batch():
    source = dict(_source(), dataset="yambda_5b")
    delivery = _batch(source, "first", factory=pwm_pilot.next_full_proposal)
    goal = delivery["summary"]["proposal"]["goal"]
    scope = {k: goal[k] for k in ("route", "dataset", "task", "train_ends", "inputs_sha256", "evidence_sha256")}
    frozen = controls.single(CODE, source, scope, design="next_full", first=True)
    assert frozen["purpose"] == "first_next_full" and frozen["train_ends"] == [11]
    assert not frozen["selection_eligible"] and not frozen["training_authorized"]
    result = controls.single(CODE, source, scope, {"first_next_full": delivery}, design="next_full", first=True)
    assert result["feedback_sha256"] == digest(delivery["packet"])
    for fields in [dict(prior=True), dict(prior=True, first=True), dict(first=1), {}]:
        with pytest.raises(ValueError):
            controls.single(CODE, source, scope, design="next_full", **fields)
    with pytest.raises(ValueError):
        controls.single(CODE, source, scope, design="next_supervised", first=True)
    for name in ("prior", "capacity"):
        wrong = _batch(source, name, factory=pwm_pilot.next_full_proposal)
        with pytest.raises(ValueError):
            controls.single(CODE, source, scope, {"first_next_full": wrong}, design="next_full", first=True)


def test_first_command_is_explicit_and_never_authorizes(tmp_path, capsys):
    source = dict(_source(), dataset="yambda_5b")
    goal = _batch(source, "first", factory=pwm_pilot.next_full_proposal)["summary"]["proposal"]["goal"]
    scope = {k: goal[k] for k in ("route", "dataset", "task", "train_ends", "inputs_sha256", "evidence_sha256")}
    for filename, data in (("coverage.json", source), ("scope.json", scope)):
        (tmp_path / filename).write_text(json.dumps(data))
    args = ["--first", "--source", str(tmp_path / "coverage.json"), "--code", str(CODE)]
    assert controls.main(args) == 2
    args.extend(["--single-scope", str(tmp_path / "scope.json")])
    assert controls.main(args) == 2
    args.extend(["--single-design", "next_full"])
    assert controls.main(args) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["purpose"] == "first_next_full" and result["test_queries"] == 0
    assert not result["training_authorized"] and not result["registrable"] and not result["promoted"]
    with pytest.raises(SystemExit):
        controls.main(args + ["--prior"])
