"""00§4、§5.3、03§4.2：在合成设备上核对逐批签批、登记、派发、结算和拒绝。"""
from copy import deepcopy
from pathlib import Path
import time

import pytest

from launcher import campaign, core, device_pool, dispatch, intake, mandate, round_service
from rsi import pwm_pilot, schema
from test_independent_service import case
from test_m9_campaign import worker
from test_m9_pool_scheduler import pool
from test_m9_pwm_training import bridge_round, export, nodes, _wave
from tools.mandate import apply


def _record(closing=None, *, tag="v1", initial=False, bridge=False, grouping=False, windows=False, grid=False, history=False, memory=False, match=False, pool=False, axis=False, volume=False, paths=False, contrast=False, refine=False, weekpair=False, rhythm=False, cadence=False, projection=False, weekalign=False, boundary=False, analog=False, query=False, survival=False):
    raw = [dict(host="a", slot="cpu")]
    raw.extend(dict(host=h, slot=i) for h in ("a", "b") for i in range(8))
    root = Path(__file__).resolve().parents[1]
    if initial:
        pair = pwm_pilot.recipes(root/"recipes", initial=True)
        plan = dict(pwm_pilot.outline(pair, initial=True), pair=pair)
    elif bridge:
        plan = pwm_pilot.bridge_proposal(root)
    elif survival:
        plan = pwm_pilot.survival_proposal(root/"recipes")
    elif query:
        plan = pwm_pilot.query_proposal(root/"recipes")
    elif analog:
        plan = pwm_pilot.analog_proposal(root/"recipes")
    elif boundary:
        plan = pwm_pilot.boundary_proposal(root/"recipes")
    elif weekalign:
        plan = pwm_pilot.weekalign_proposal(root/"recipes")
    elif projection:
        plan = pwm_pilot.projection_proposal(root/"recipes")
    elif cadence:
        plan = pwm_pilot.cadence_proposal(root/"recipes")
    elif rhythm:
        plan = pwm_pilot.rhythm_proposal(root/"recipes")
    elif weekpair:
        plan = pwm_pilot.weekpair_proposal(root/"recipes")
    elif refine:
        plan = pwm_pilot.refine_proposal(root/"recipes")
    elif contrast:
        plan = pwm_pilot.contrast_proposal(root/"recipes")
    elif paths:
        plan = pwm_pilot.paths_proposal(root/"recipes")
    elif volume:
        plan = pwm_pilot.volume_proposal(root/"recipes")
    elif axis:
        plan = pwm_pilot.axis_proposal(root/"recipes")
    elif pool:
        plan = pwm_pilot.pool_proposal(root/"recipes")
    elif match:
        plan = pwm_pilot.match_proposal(root/"recipes")
    elif memory:
        plan = pwm_pilot.memory_proposal(root/"recipes")
    elif history:
        plan = pwm_pilot.history_proposal(root/"recipes")
    elif grid:
        plan = pwm_pilot.grid_proposal(root/"recipes")
    elif windows:
        plan = pwm_pilot.window_proposal(root/"recipes")
    elif grouping:
        plan = pwm_pilot.grouping_proposal(root/"recipes")
    else:
        plan = pwm_pilot.proposal(root)
    b = device_pool.accounting("joint", closing, raw)
    b.update(commit="1"*40, spec_sha256="0"*64, goal_sha256=schema.digest(plan["goal"]), classes_sha256=schema.digest(plan["classes"]),
             family_sha256=device_pool.plan_family(plan), workload_sha256=device_pool.workload(plan))
    t = dict(expires=None, catalog_sha256="a"*64, training_only=pwm_pilot.ROUTE, truth_sha256={},
             env_id="b"*64, protected_sha256="c"*64, memory_bytes=2**36, site=dict(seconds=120),
             max_card_hours=device_pool.job_hours(plan, 120), version=tag)
    paths = dict(state=str(Path.cwd()/tag/"joint"))
    for w in raw:
        prefix = Path.cwd()/tag/w["host"]/str(w["slot"])
        w.update(acceptance=str(prefix/"qa"), lease=None if w["slot"] == "cpu" else str(prefix/"lease"),
                 acceptance_sha256=campaign.station_hash(t, w))
    return dict(schema_version="m9-campaign-v2", workers=raw, budget=b, template=t, paths=paths)


def _prior(record, event):
    return dict(authorization=schema.digest(record), generation=schema.digest(event), snapshot="d"*64,
                closed=True, pending=0, totals=dict(rounds=60, trials=1600, card_hours=413.5, queries=0))


def test_authorized_family_includes_new_candidate_but_not_training_change():
    plan = pwm_pilot.proposal(Path(__file__).resolve().parents[1])
    family = device_pool.plan_family(plan)
    updated = deepcopy(plan)
    updated["pair"][pwm_pilot.WEEKPAIR_PARENT]["model"]["pwm"] = "block"
    updated["goal"]["primary"] = pwm_pilot.WEEKPAIR_PARENT
    assert family == device_pool.plan_family(updated)
    assert schema.digest(plan) != schema.digest(updated)
    for key, value in (("seeds", [1, 2, 3]), ("task", "other"), ("labels", "test")):
        other = deepcopy(plan)
        other["goal"][key] = value
        assert family != device_pool.plan_family(other)
    other = deepcopy(plan)
    other["pair"]["joint_E"]["model"]["d_model"] = 42
    assert family != device_pool.plan_family(other)
    for key in ("pwm", "input_layer"):
        other = deepcopy(plan)
        other["pair"][pwm_pilot.WEEKPAIR_PARENT]["model"][key] = "invalid"
        with pytest.raises(core.LaunchError):
            device_pool.plan_family(other)


@pytest.mark.parametrize("change", [
    lambda r: r["workers"][1].update(host="new"),
    lambda r: r["workers"][2].update(slot=15),
    lambda r: r["workers"][0].update(host="new"),
    lambda r: r["budget"].update(family_sha256="f"*64),
    lambda r: r["template"].update(env_id="different"),
    lambda r: r["template"].update(protected_sha256="1"*64),
    lambda r: r["template"].update(catalog_sha256="f"*64),
    lambda r: r["template"].update(memory_bytes=1),
    lambda r: r["template"]["site"].update(seconds=121),
    lambda r: r["budget"].update(prior_trials=10),
    lambda r: r["budget"].update(prior_card_hours=0),
    lambda r: r["budget"].update(closing_sha256="f"*64),
])
def test_advance_protects_roster_scope_and_history(tmp_path, change):
    directory = tmp_path.resolve()/"joint"
    directory.mkdir()
    record = _record(initial=True)
    old = apply(directory, record)
    closing = _prior(record, old)
    amended = _record(closing, tag="v2")
    change(amended)
    with pytest.raises(core.LaunchError):
        apply(directory, amended, closing=closing)
    assert schema.read(directory/"active") == old and not (directory/"2").exists()


@pytest.mark.parametrize("change", [
    lambda r: r["budget"].update(policy="unknown"),
    lambda r: r["budget"].pop("policy"),
    lambda r: r["budget"].update(cards=17),
    lambda r: r["budget"].update(prior_trials=False),
    lambda r: r["budget"].update(prior_card_hours=float("inf")),
    lambda r: r["budget"].update(prior_queries=-1),
    lambda r: r["budget"].update(trials=10000),
    lambda r: r["budget"].update(rounds=None),
    lambda r: r["budget"].update(workload_sha256="7"*64),
    lambda r: r["budget"].update(goal_sha256="4"*64),
    lambda r: r["budget"].update(classes_sha256="5"*64),
    lambda r: r["budget"].update(family_sha256="6"*64),
    lambda r: r["template"].update(expires=4102444800),
    lambda r: r["template"].update(max_card_hours=999),
    lambda r: r["template"].update(truth_sha256={"J1": "a"*64}),
    lambda r: r["template"].update(training_only="test"),
    lambda r: r["template"]["site"].update(seconds=0),
    lambda r: r["workers"][2].update(slot=0),
    lambda r: r["workers"][2].update(slot=True),
    lambda r: r["workers"][3].update(slot="cpu", lease=None),
    lambda r: r["template"].pop("training_only"),
    lambda r: r["workers"][1].update(lease=r["workers"][2]["lease"]),
    lambda r: r.update(workers=r["workers"][:1]),
    lambda r: r.update(schema_version="m9-campaign-v1"),
])
def test_invalid_grant_fails_before_claim(change):
    record = _record()
    campaign.limits(record)
    change(record)
    with pytest.raises((core.LaunchError, schema.Blocked)):
        campaign.limits(record)


def test_unlimited_ledger_does_not_upgrade_old_grant_or_consume_old_proof(tmp_path, monkeypatch):
    from test_m9_mandate import example
    monkeypatch.setattr(intake, "_trusted", lambda p: p.read_bytes())
    path = tmp_path.resolve()/"joint"
    path.mkdir()
    record = _record(initial=True)
    event = apply(path, record)
    closing = _prior(record, event)
    new = _record(closing, tag="v2")
    # 部署端已核实的新批次可以绑定不同的具体配方摘要。工作端仍须复算该批完整清单。
    new["budget"]["classes_sha256"] = "e"*64
    assert mandate.binding(record) == mandate.binding(new)
    with pytest.raises(schema.Blocked):
        campaign.limits(new)
    with pytest.raises(core.LaunchError):
        apply(path, new, closing=dict(closing, pending=1))
    with pytest.raises(core.LaunchError):
        apply(path, new)
    new = _record(closing, tag="v2")
    campaign.limits(new)
    assert apply(path, new, closing=closing)["prior"] == closing["totals"]
    assert mandate.current(path/"active", schema.digest(new), new)
    with pytest.raises(core.LaunchError):
        mandate.current(path/"active", schema.digest(record), record)
    legacy = example()
    legacy["budget"]["budget_id"] = "joint"
    with pytest.raises(core.LaunchError):
        apply(path, legacy, closing=_prior(new, schema.read(path/"active")))
    legacy["template"]["expires"] = None
    assert not intake._valid_time(legacy)
    fresh = tmp_path.resolve()/"other"/"joint"
    fresh.mkdir(parents=True)
    with pytest.raises(core.LaunchError):
        apply(fresh, new)


def _bind_devices(nodes, record, root):
    for node in nodes:
        node.budget = record["budget"]
        node.pin = root/"active"
        node.permit["authorization_sha256"] = schema.digest(record)
        node.device_scope = True
        node.record = dict(node.record, expires=None)
        node.lease_end = time.time()+600


def test_previous_rounds_and_card_hours_do_not_block_new_graph(bridge_round, nodes, tmp_path):
    cpu = nodes[0]
    root = tmp_path.resolve()/"pool"/"joint"
    root.mkdir(parents=True)
    old = _record(initial=True)
    prior = _prior(old, apply(root, old))
    record = _record(prior, tag="v2")
    control = apply(root, record, closing=prior)
    _bind_devices(nodes, record, root)
    for node in nodes[1:]:
        node.lease_end = time.time() + 14 * 3600
    with campaign.ledger(cpu, single=True) as (book, commit):
        commit()
        assert len(_wave(nodes, book, commit)) == 16
        assert len(book["pending"]) == 16 and book["trials"] == 1616
        assert all(12 < r["reserve"] <= 14 + 1/3600 for r in book["pending"].values())
        with pytest.raises(schema.Blocked):
            dispatch._closing(cpu, book, control)
        assert len(_wave(nodes, book, commit)) == 11
        dispatch._tick(cpu, book, commit)
        assert book["stop"] == "space_exhausted" and len(book["done"]) == 27
        assert book["hours"] == pytest.approx(413.77) and book["trials"] == 1627
        assert book["queries"] == 0 and not book["pending"]
        assert campaign.claim(cpu, book) is None
        closing = dispatch._closing(cpu, book, control)
        assert closing["totals"]["rounds"] == 61
        for attempt in (dict(stop="failed"), dict(done={}), dict(evaluating=True), dict(queries=1),
                        dict(hours=0), dict(trials=27)):
            with pytest.raises(schema.Blocked):
                dispatch._closing(cpu, dict(book, **attempt), control)
    assert dispatch._close(cpu)["state"] == "closed"
    with campaign.ledger(cpu) as restored:
        assert restored == book
    packet = schema.read(cpu.paths["inbox"]/"round-1.json")["packet"]
    assert not packet["registrable"] and not packet["promoted"] and len(packet["rows"]) == 27
    assert packet["queries"] == packet["predictions"] == 0


@pytest.fixture
def grouping_round(monkeypatch):
    """04 §4：只在历史回归用例恢复上一版提案。"""
    monkeypatch.setattr(pwm_pilot, "proposal", lambda code: pwm_pilot.grouping_proposal(code/"recipes"))


@pytest.mark.parametrize("online", [12, 16])
def test_grouping_follows_bridge_with_its_own_evidence(grouping_round, nodes, tmp_path, online):
    """合成回执走真实派发、结算和回看。旧图只可结转，改名、夹入旧回执与重复登记都失败。"""
    from experiments.pwm.bridge_review import review

    root = tmp_path.resolve()/"pool"/"joint"
    root.mkdir(parents=True)
    old = _record(bridge=True)
    event = apply(root, old)
    with pytest.raises(schema.Blocked):
        campaign.limits(old)
    prior = _prior(old, event)
    record = _record(prior, tag="grouping")
    assert old["budget"]["family_sha256"] == record["budget"]["family_sha256"]
    assert old["budget"]["workload_sha256"] != record["budget"]["workload_sha256"]
    campaign.limits(record)
    control = apply(root, record, closing=prior)
    cpu = nodes[0]
    _bind_devices(nodes, record, root)
    plan = pwm_pilot.proposal(cpu.paths["code"])
    assert plan == pwm_pilot.grouping_proposal(cpu.paths["code"]/"recipes")
    expected = [(name, s) for name in plan["classes"]["order"] for s in (17, 29, 43)]
    assert len(expected) == 15
    assert [(j["arm"], j["seed"]) for j in cpu.tune["jobs"]] == expected
    assert not cpu.tune["comparisons"]
    with campaign.ledger(cpu, single=True) as (book, commit):
        commit()
        live = nodes[:online+1]
        first = min(15, online)
        assert _wave(live, book, commit) == [k for k, _ in expected[:first]]
        assert len(book["pending"]) == first and book["trials"] == 1600 + first
        with pytest.raises(schema.Blocked):
            dispatch._closing(cpu, book, control)
        if first < len(expected):
            assert _wave(live, book, commit) == [k for k, _ in expected[first:]]
        dispatch._tick(cpu, book, commit)
        assert book["stop"] == "space_exhausted" and not book["pending"]
        assert len(book["done"]) == len(cpu.logs) == 15 and book["trials"] == 1615
        assert book["hours"] == pytest.approx(413.65) and not book["queries"]
        assert campaign.claim(cpu, book) is None
    receipt = dispatch._close(cpu)
    assert receipt["state"] == "closed" and not receipt["training_authorized"]
    closing = dispatch._message(cpu, receipt["receipt"])
    assert closing["totals"]["trials"] == 1615 and closing["totals"]["rounds"] == 61
    with pytest.raises(core.LaunchError, match="禁止换批"):
        apply(root, _record(closing, tag="alias"), closing=closing)
    feedback = schema.read(cpu.paths["inbox"]/"round-1.json")
    assert feedback == dispatch._message(cpu, "round-1")
    result = review(cpu.paths["code"], [feedback], grouping=True)
    assert not result["promoted"] and not result["registrable"] and not result["signature_verified_here"]
    assert result["card_hours"] == pytest.approx(.15) and result["trials"] == 15
    assert set(result["paired"]) == set(plan["classes"]["contrasts"])
    assert result["paired"]["balanced_semantic"]["val_auc"]["per_seed"] == [0, 0, 0]
    with pytest.raises(schema.Blocked, match="计划"):
        review(cpu.paths["code"], [feedback])
    for change in (dict(arm="pwm_base"), dict(parameters=201), dict(seed=43), dict(expected_steps=40)):
        bad = deepcopy(feedback)
        bad["packet"]["rows"][9].update(change)
        bad["summary"]["feedback"] = schema.digest(bad["packet"])
        with pytest.raises(schema.Blocked):
            review(cpu.paths["code"], [bad], grouping=True)


def test_training_remains_lease_bound(nodes, monkeypatch):
    node = nodes[1]
    node.device_scope = True
    node.record = dict(node.record, expires=None)
    assert round_service._alive(node) == 120
    node.lease_end = time.time()+1
    assert not dispatch._available(node)
    node.record["expires"] = time.time()-1
    with pytest.raises(schema.Blocked):
        round_service._alive(node)


def test_discovery_and_mixed_host_assignment(tmp_path, monkeypatch):
    """03§4.2：双机只需各自发现一次，不要求提交物理卡位表。"""
    import subprocess
    from types import SimpleNamespace

    probe = "Total Count : 8\n" + "".join(f" NPU ID : {i}\n Chip Count : 1\n" for i in reversed(range(8)))
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: SimpleNamespace(stdout=probe))
    node = device_pool.discover()
    assert node["slots"] == list(range(8))
    roster = device_pool.workers([dict(node, host="a"), dict(node, host="b")], tmp_path.resolve())
    assert [w["slot"] for w in roster] == ["cpu", *(i for i in range(8) for _ in range(2))]
    assert [w["host"] for w in roster[1:]] == ["a", "b"]*8
    assert len({w["acceptance"] for w in roster}) == len({w["lease"] for w in roster}) == 17
    for invalid in ("", probe+"NPU ID : 9\n", probe.replace("ID : 7", "ID : 6")):
        probe = invalid
        with pytest.raises(core.LaunchError):
            device_pool.discover()
    for nodes in ([], [node, node], [dict(node, slots=[0, 0])], [dict(node, host="../x")],
                  [dict(node, slots=[True])], [dict(node, slots=[])], [dict(node, owner_id=8)]):
        with pytest.raises(core.LaunchError):
            device_pool.workers(nodes, tmp_path.resolve())


def test_device_topology_can_follow_actual_healthy_nodes(tmp_path):
    """03§4.2：前批结清后，下一批可按实际设备数量启动，原账保留。"""
    directory = tmp_path.resolve()/"joint"
    directory.mkdir()
    first = _record(initial=True)
    prior = _prior(first, apply(directory, first))
    new = _record(prior, tag="v2")
    new["workers"] = new["workers"][:3]
    new["budget"]["cards"] = 2
    event = apply(directory, new, closing=prior)
    assert event["prior"] == prior["totals"]
    assert event["authorization"] == schema.digest(new)
    assert event["authorization"] != schema.digest(first)


def test_training_identity_ignores_names_and_text_but_keeps_network_changes(tmp_path, monkeypatch):
    from panel_io import integrity
    plan = pwm_pilot.proposal(Path(__file__).resolve().parents[1])
    monkeypatch.setattr(integrity, "repo_root", lambda: tmp_path)
    (tmp_path/"train.py").write_text("pass\n")
    (tmp_path/"model").mkdir()
    layer = tmp_path/"model"/"net.py"
    layer.write_text('"""模型"""\nx=1\n')
    original = device_pool.workload(plan)
    variant = deepcopy(plan)
    variant["pair"] = {name+"_new": dict(recipe, name=name+"_new")
                       for name, recipe in reversed(list(variant["pair"].items()))}
    variant["goal"]["seeds"].reverse()
    layer.write_text('# 重新排版\n"""新说明"""\n\nx = 1\n')
    assert device_pool.workload(variant) == original
    layer.write_text("x=2\n")
    assert device_pool.workload(variant) != original
    layer.write_text("x=1\n")
    variant["pair"]["alias"] = dict(next(iter(variant["pair"].values())), name="alias")
    with pytest.raises(core.LaunchError, match="重复配方"):
        device_pool.workload(variant)


def test_prior_workload_cannot_be_relabelled_or_revived(tmp_path):
    """03§4.2：跨机器或新增一次中间试验，都不能把同一批改成新任务。"""
    directory = tmp_path.resolve()/"joint"
    directory.mkdir()
    first = _record(initial=True)
    closing = _prior(first, apply(directory, first))
    again = _record(closing, tag="docs", initial=True)
    again["budget"].update(commit="2"*40, spec_sha256="3"*64)
    again["workers"] = again["workers"][:3]
    again["budget"]["cards"] = 2
    with pytest.raises(core.LaunchError, match="禁止换批"):
        apply(directory, again, closing=closing, stage=True)
    assert not (directory/"2").exists()
    second = _record(closing, tag="second")
    staged = apply(directory, second, closing=closing, stage=True)
    assert apply(directory, second, closing=closing) == staged
    prior = _prior(second, staged)
    repeated = _record(prior, tag="repeated", initial=True)
    with pytest.raises(core.LaunchError, match="禁止换批"):
        apply(directory, repeated, closing=prior)
    (directory/"1").unlink()
    with pytest.raises(core.LaunchError, match="历史登记缺失"):
        apply(directory, repeated, closing=prior)
    assert not (directory/"3").exists() and schema.read(directory/"active") == staged


# 03 §4.2：每次增加计划，都从紧邻的上一批承接余额，并保留历次回传的反例。
_FOLLOWUP = {
    "next_supervised": (pwm_pilot.next_supervised_proposal, "survival", 15, pwm_pilot.NEXT_FACTORED, set()),
    "survival": (pwm_pilot.survival_proposal, "query", 15, "pwm_wait_geometric", set()),
    "query": (pwm_pilot.query_proposal, "analog", 15, "pwm_query_mean", set()),
    "analog": (pwm_pilot.analog_proposal, "boundary", 24, "pwm_analog_uniform", {"analog_interaction"}),
    "boundary": (pwm_pilot.boundary_proposal, "weekalign", 24, "pwm_boundary_windows", {"boundary_interaction"}),
    "weekalign": (pwm_pilot.weekalign_proposal, "projection", 24, "pwm_align_all", {"weekalign_interaction"}),
    "projection": (pwm_pilot.projection_proposal, "cadence", 24, "pwm_projection_rotated", {"routing_interaction"}),
    "cadence": (pwm_pilot.cadence_proposal, "rhythm", 24, "pwm_return_bag", {"cadence_interaction"}),
    "rhythm": (pwm_pilot.rhythm_proposal, "weekpair", 24, "pwm_context", {"rhythm_interaction"}),
    "windows": (pwm_pilot.window_proposal, "grouping", 24, "pwm_level1", {"span_interaction"}),
    "grid": (pwm_pilot.grid_proposal, "windows", 18, pwm_pilot.GRID_FIXED, set()),
    "weekpair": (pwm_pilot.weekpair_proposal, "refine", 24, "pwm_volume_level1",
                 {"delta_interaction", "level_interaction", "change_interaction"}),
    "refine": (pwm_pilot.refine_proposal, "contrast", 24, "pwm_refine_global", {"refine_interaction"}),
    "contrast": (pwm_pilot.contrast_proposal, "paths", 24, "pwm_contrast_spaced", {"contrast_interaction"}),
    "paths": (pwm_pilot.paths_proposal, "volume", 24, "pwm_paths_self_point", {"paths_interaction"}),
    "volume": (pwm_pilot.volume_proposal, "axis", 24, "pwm_volume_sorted", {"volume_interaction"}),
    "axis": (pwm_pilot.axis_proposal, "pool", 24, "pwm_pooled", {"axis_interaction"}),
    "pool": (pwm_pilot.pool_proposal, "match", 24, "pwm_scale", {"pool_interaction"}),
    "match": (pwm_pilot.match_proposal, "memory", 24, "pwm_opposite", {"match_interaction"}),
    "memory": (pwm_pilot.memory_proposal, "history", 24, "pwm_uu", set()),
    "history": (pwm_pilot.history_proposal, "grid", 24, "pwm_field0", {"placement_interaction"}),
}


@pytest.fixture(params=_FOLLOWUP)
def followup_round(request, monkeypatch):
    """验收保留旧版计划。只有在复算旧版时才替换入口。"""
    if request.param == "weekpair":
        import test_m9_pwm_training
        base_report = test_m9_pwm_training._report
        # 04 §4：合成场景用 10 和 20 区分两组额外参数，实配方的参数量另用建模算例断言。
        def report(job, ends):
            raw = base_report(job, ends)
            arm = job["arm"]
            if arm in ("pwm_volume_total", "pwm_volume_delta1", "pwm_volume_level1"):
                raw["model"]["n_params"] += 10
            if arm in ("pwm_delta1", "pwm_level1", "pwm_volume_delta1", "pwm_volume_level1"):
                raw["model"]["n_params"] += 20
            return raw
        monkeypatch.setattr(test_m9_pwm_training, "_report", report)
    if request.param == "cadence":
        import test_m9_pwm_training
        base_report = test_m9_pwm_training._report

        def daily_report(job, ends):
            raw = base_report(job, ends)
            if job["arm"] in (pwm_pilot.CADENCE_MAIN, *pwm_pilot.CADENCE_CONTROLS):
                raw["model"]["n_params"] += 7648
            return raw

        monkeypatch.setattr(test_m9_pwm_training, "_report", daily_report)
    if request.param == "projection":
        import test_m9_pwm_training
        base_report = test_m9_pwm_training._report

        def projection_report(job, ends):
            raw = base_report(job, ends)
            if job["arm"] in (pwm_pilot.PROJECTION_MAIN, *pwm_pilot.PROJECTION_CONTROLS):
                raw["model"]["n_params"] += 346 * 64
            return raw

        monkeypatch.setattr(test_m9_pwm_training, "_report", projection_report)
    if request.param == "weekalign":
        import test_m9_pwm_training
        base_report = test_m9_pwm_training._report

        def aligned_report(job, ends):
            raw = base_report(job, ends)
            if job["arm"] in (pwm_pilot.ALIGN_MAIN, *pwm_pilot.ALIGN_CONTROLS):
                raw["model"]["n_params"] += 6848
            return raw

        monkeypatch.setattr(test_m9_pwm_training, "_report", aligned_report)
    if request.param == "analog":
        import test_m9_pwm_training
        base_report = test_m9_pwm_training._report

        def analog_report(job, ends):
            raw = base_report(job, ends)
            if job["arm"] in (pwm_pilot.ANALOG_MAIN, *pwm_pilot.ANALOG_CONTROLS):
                raw["model"]["n_params"] += 9216
            return raw

        monkeypatch.setattr(test_m9_pwm_training, "_report", analog_report)
    if request.param == "query":
        import test_m9_pwm_training
        base_report = test_m9_pwm_training._report

        def query_report(job, ends):
            raw = base_report(job, ends)
            if job["arm"] in (pwm_pilot.QUERY_MAIN, *pwm_pilot.QUERY_CONTROLS):
                raw["model"]["n_params"] += 12352
            return raw

        monkeypatch.setattr(test_m9_pwm_training, "_report", query_report)
    if request.param == "next_supervised":
        import test_m9_pwm_training
        base_report = test_m9_pwm_training._report

        def next_report(job, ends):
            raw = base_report(job, ends)
            if job["arm"] in (pwm_pilot.NEXT_MAIN, pwm_pilot.NEXT_FACTORED):
                raw["model"]["n_params"] = 6789233
            return raw

        monkeypatch.setattr(test_m9_pwm_training, "_report", next_report)
    if request.param != "next_supervised":
        factory = _FOLLOWUP[request.param][0]
        monkeypatch.setattr(pwm_pilot, "proposal", lambda code: factory(code/"recipes"))
    return request.param


@pytest.mark.parametrize("online", [12, 16])
def test_followup_has_new_plan_and_inherits_costs(followup_round, nodes, tmp_path, online):
    """03 §4.2：合成回执走同一结转记录，整批配对，新批次不重开旧图。"""
    from experiments.pwm.bridge_review import review

    root = tmp_path.resolve()/"pool"/"joint"
    root.mkdir(parents=True)
    expected, previous, count, arm, extra = _FOLLOWUP[followup_round]
    prior_flag = {previous: True}
    old = _record(**prior_flag)
    prior = _prior(old, apply(root, old))
    record = _record(prior, tag=followup_round)
    assert old["budget"]["family_sha256"] == record["budget"]["family_sha256"]
    assert old["budget"]["workload_sha256"] != record["budget"]["workload_sha256"]
    with pytest.raises(schema.Blocked):
        campaign.limits(old)
    campaign.limits(record)
    control = apply(root, record, closing=prior)
    cpu = nodes[0]
    _bind_devices(nodes, record, root)
    plan = pwm_pilot.proposal(cpu.paths["code"])
    assert plan == expected(cpu.paths["code"]/"recipes")
    order = [(name, s) for name in plan["classes"]["order"] for s in (17, 29, 43)]
    assert len(order) == count and not cpu.tune["comparisons"]
    assert [(j["arm"], j["seed"]) for j in cpu.tune["jobs"]] == order
    live = nodes[:online+1]
    with campaign.ledger(cpu, single=True) as (book, commit):
        commit()
        assert _wave(live, book, commit) == [a for a, _ in order[:online]]
        with pytest.raises(schema.Blocked):
            dispatch._closing(cpu, book, control)
        assert _wave(live, book, commit) == [a for a, _ in order[online:]]
        dispatch._tick(cpu, book, commit)
        assert book["stop"] == "space_exhausted" and not book["pending"]
        assert len(book["done"]) == len(cpu.logs) == count and book["trials"] == 1600 + count
        assert book["hours"] == pytest.approx(413.5 + count*.01) and not book["queries"]
        assert campaign.claim(cpu, book) is None
    receipt = dispatch._close(cpu)
    assert receipt["state"] == "closed" and not receipt["training_authorized"]
    closing = dispatch._message(cpu, receipt["receipt"])
    assert closing["totals"]["trials"] == 1600 + count and closing["totals"]["rounds"] == 61
    feedback = schema.read(cpu.paths["inbox"]/"round-1.json")
    assert feedback == dispatch._message(cpu, "round-1")
    flag = {followup_round: True}
    result = review(cpu.paths["code"], [feedback], **flag)
    if followup_round in ("weekalign", "boundary", "analog", "query", "survival", "next_supervised"):
        assert result[followup_round + "_decision"]["action"] in ("stop_variant", "keep_control", "replicate")
    assert result["trials"] == count and result["card_hours"] == pytest.approx(count*.01)
    assert set(result["paired"]) == set(plan["classes"]["contrasts"]) | extra
    assert not result["registrable"] and not result["promoted"]
    with pytest.raises(schema.Blocked):
        review(cpu.paths["code"], [feedback], **prior_flag)
    bad = deepcopy(feedback)
    for row in bad["packet"]["rows"]:
        if row["arm"] == arm:
            row["parameters"] += 1
    bad["summary"]["feedback"] = schema.digest(bad["packet"])
    with pytest.raises(schema.Blocked, match="参数量"):
        review(cpu.paths["code"], [bad], **flag)


def test_new_package_can_continue_without_reissuing_old_version():
    # 00 §5.2。两个独立分支用了同一候选号时，不能给第二份实现复用前一次登记。
    prior = dict(policy=device_pool.POLICY, budget_id="b", scheduler="s", family="f",
                 data="input", env="env", site="site", memory=64, route="pwm-public-v1",
                 protected=schema.digest("first"), revision=10)
    different = dict(prior, protected=schema.digest("other"))
    committed = dict(different, revision=11)
    assert not device_pool.continues(prior, different)
    assert device_pool.continues(prior, committed)
    assert device_pool.continues(dict(prior, revision=9), committed)
    assert not device_pool.continues(committed, prior)
    assert not device_pool.continues(prior, dict(committed, family="other"))
    assert not device_pool.continues(prior, dict(committed, protected=prior["protected"]))


def test_long_pending_warns_once_until_lease_deadline(monkeypatch, capsys, tmp_path):
    """03 §4.1–2。派单满十二小时不超时、不重派。不核销失联的租约。"""
    from types import SimpleNamespace
    now = 100000
    monkeypatch.setattr(dispatch.time, "time", lambda: now)
    reservation = dict(job=dict(role="train", backend="npu"), ticket="a", dispatch_until=now-43200+60,
                       deadline=now+3600)
    decision = dict(decision="start", reservation=schema.digest(reservation))
    monkeypatch.setattr(dispatch, "_message", lambda ctx, name: decision if name == "decision-a" else None)
    (tmp_path / "decision-a.json").touch()
    ctx = SimpleNamespace(paths=dict(state=tmp_path))
    book = dict(pending=dict(task=reservation), stop=None)
    dispatch._collect(ctx, book)
    dispatch._collect(ctx, book)
    assert capsys.readouterr().err.count("12 小时") == 1
    assert not book["stop"] and book["pending"]
    now += 3601
    dispatch._collect(ctx, book)
    assert book["stop"] == "unsettled" and book["pending"]


def test_extension_is_signed_bound_and_preserves_original_reservation(pool, monkeypatch):
    """03 §4.2。续租只补本次派单，其他票据不能复用。"""
    _, node, _ = pool
    now = int(time.time())
    r = dict(ticket="a", job=dict(backend="npu", role="train"), seconds=600, deadline=now+900)
    node.lease_end = now+7200
    # 短时设备映射冲突即使有旧的内存值也不能续签。确证恢复后才允许同一派单继续。
    monkeypatch.setattr(campaign, "leased", lambda ctx: False)
    assert dispatch._extend(node, r, now+600) == now+600
    assert dispatch.extension(node, r) == 0
    monkeypatch.setattr(campaign, "leased", lambda ctx: True)
    assert dispatch._extend(node, r, now+600) == now+7200
    assert dispatch.extension(node, r) == 6600
    assert r["seconds"] == 600
    with pytest.raises(schema.Blocked):
        dispatch.extension(node, dict(r, seconds=601))
    assert dispatch._extend(node, r, now-1) == now-1
