"""00 §5.3、03 §5.1。合成服务事件只覆盖编排边界，临时测试签名不表示实际执行或收益。"""
from copy import deepcopy
from pathlib import Path

import pytest

from rsi import handoff, native_rounds as rounds, native_windows as windows, pwm_pilot
from rsi.schema import Blocked, digest, read, save


ROOT = Path(__file__).resolve().parents[1]


def scope(single=False):
    return dict(route="pwm-public-v1", dataset="synthetic", task="drop_50",
                train_ends=[19] if single else list(range(11, 20)),
                evidence_sha256=digest(["e", single]), inputs_sha256=digest(["i", single]))


def step(name, parent=None, when="start", *, single=False):
    return dict(id=name, after=parent, when=when, code=str(ROOT), scope=scope(single),
                hypothesis="两阶段训练能改善排序" if single else "检索后续能改善排序",
                falsification="不及匹配的随机初始化" if single else "打乱键值后不下降")


@pytest.fixture(scope="module")
def program():
    return rounds.campaign([step("transfer", single=True), step("retrieval", "transfer", "stop_variant")])


def graph(card):
    return dict(proposal=card["proposal_sha256"], study=digest(["study", card["scope"]]),
                graph=digest(card["tasks"]), dispatch=[dict(t, fingerprint=digest(t)) for t in card["tasks"]])


def delivery(card, *, improves=False):
    frozen = graph(card)
    proposal = pwm_pilot.public_plan(ROOT, card["scope"])
    rows = []
    for job in frozen["dispatch"]:
        name = job["arm"]
        primary = name == card["primary"]
        value = .76 if improves and primary else .73 if name == pwm_pilot.INITIALIZED else .71 if primary else .72
        rows.append(dict(arm=name, seed=job["seed"], fingerprint=job["fingerprint"],
                         recipe_sha256=job["recipe_sha256"], population=digest("p"),
                         holdout_sha256=digest("h"), order=dict(train=digest(job["seed"]), val=digest("v")),
                         n_train=400, n_val=100, expected_steps=10, parameters=300, peak_bytes=500,
                         val_auc=value, val_ap=value / 2, card_hours=.125, receipt=digest(["r", job])))
    hours = len(rows) / 8
    packet = dict(schema_version="m9-pwm-pilot-feedback-v1", rows=rows, split="train_holdout",
                  holdout_sha256=digest("h"), graph_sha256=frozen["graph"], study_sha256=frozen["study"],
                  registration_sha256=digest("r"), env_id=digest("e"), protected_sha256=digest("p"),
                  evidence_sha256=card["scope"]["evidence_sha256"], trials=len(rows), card_hours=hours,
                  predictions=0, queries=0, registrable=False, promoted=False)
    summary = dict(arms={k: {} for k in card["arms"]}, graph=frozen["graph"], proposal=proposal,
                   feedback=digest(packet), own_trials=len(rows), trials=len(rows), hours=hours,
                   own_hours=hours, queries=0)
    return dict(packet=packet, summary=summary, budget_id="sample", promoted=False)


def submit(inbox, request, phase, payload, status="done"):
    save(inbox / digest(request) / (phase + ".json"), dict(request_sha256=digest(request), phase=phase,
                                                          status=status, payload=payload,
                                                          payload_sha256=digest(payload)))


@pytest.fixture(scope="module")
def paired_program():
    items = []
    for ends in ([11, 15, 19], [16, 17, 18, 19]):
        views = [digest(["v", end]) for end in ends]
        bounds = dict(scope(), train_ends=ends, evidence_sha256=digest(ends), inputs_sha256=digest(views))
        items.append(dict(code=str(ROOT), scope=bounds))
    return rounds.campaign(items, automatic=True)


def _frozen(entry):
    from rsi import study

    card = entry["card"]
    context = digest(["冻结", card["scope"]])
    plan = pwm_pilot.public_plan(ROOT, card["scope"])
    inputs = [dict(view_sha256=digest(["v", end]), task_order=["drop_50"])
              for end in card["scope"]["train_ends"]]
    jobs = []
    for name in plan["classes"]["order"]:
        recipes = {name: plan["classes"]["recipes"][name]}
        jobs.extend(study._training("pwm_train", context, plan["goal"]["seeds"], recipes, {name: inputs}))
    frozen = dict(round_id="paired", max_card_hours=30, proposal_sha256=context, matrix_sha256=None,
                  jobs=jobs, study_sha256=digest([context, jobs]), comparisons=[])
    return plan, dict(frozen, graph_sha256=digest(frozen))


def _settled(entry, frozen):
    result = delivery(entry["card"])
    packet, summary = result["packet"], result["summary"]
    packet.update(study_sha256=frozen["study_sha256"], graph_sha256=frozen["graph_sha256"])
    for job, row in zip(frozen["jobs"], packet["rows"], strict=True):
        row.update(fingerprint=job["fingerprint"], receipt=digest(["收据", job]))
    summary.update(graph=packet["graph_sha256"], feedback=digest(packet))
    return result


@pytest.mark.parametrize("reuse", [True, False])
def test_service_projection_to_next_real_space(paired_program, tmp_path, monkeypatch, reuse):
    monkeypatch.setattr(handoff, "_immutable", lambda _: None)
    inbox, work = tmp_path / "inbox", tmp_path / "work"
    inbox.mkdir()
    first, second = paired_program["rounds"]
    assert first["card"]["primary"] == pwm_pilot.QUERY_MAIN and first["when"] == "start"
    assert second["card"]["primary"] == pwm_pilot.SURVIVAL_MAIN
    assert second["when"] == "alternative" and second["after"] == first["id"]
    outcome = rounds.advance(paired_program, inbox, work)
    parent, previous = None, None
    for entry in (first, second):
        assert entry["dependencies"]["trials"] == 15 and outcome["current"] == entry["id"]
        request = read(work / outcome["request_sha256"] / "request.json")
        base = inbox / digest(request)
        plan, frozen = _frozen(entry)
        event = rounds.service_event(entry, request, parent, plan, frozen)
        assert "view_sha256" not in str(event) and "jobs" not in event["payload"]
        save(base / "graph.json", event)
        assert rounds.advance(paired_program, inbox, work)["state"] == "await_feedback"
        report = _settled(entry, frozen)
        if parent is not None:
            with pytest.raises(Blocked, match="父轮"):
                rounds.service_event(entry, request, None, plan, frozen)
            if reuse:
                report["packet"]["rows"][0]["receipt"] = previous
                report["summary"]["feedback"] = digest(report["packet"])
        previous = report["packet"]["rows"][0]["receipt"]
        event = rounds.service_event(entry, request, parent, plan, frozen, verified=report)
        save(base / "feedback.json", event)
        if entry == second and reuse:
            with pytest.raises(Blocked, match="前轮"):
                rounds.advance(paired_program, inbox, work)
            assert not (work / digest(request) / "decision.json").exists()
            return
        outcome = rounds.advance(paired_program, inbox, work)
        parent = outcome["completed"][entry["id"]]
        assert parent["trials"] == 15 and parent["decision"]["action"] == "stop_variant"
        assert rounds.advance(paired_program, inbox, work) == outcome
    assert outcome["state"] == "complete" and len(outcome["completed"]) == 2
    assert len(list(work.glob("*/request.json"))) == 2 and not outcome["registrable"]


@pytest.mark.parametrize("bad", ["未来", "角色", "顺序", "比较", "另一请求", "拓展字段", "图摘要", "指纹"])
def test_project_only_exact_registered_jobs(paired_program, bad):
    entry = paired_program["rounds"][0]
    request = rounds._request(entry, None)
    plan, frozen = _frozen(entry)
    job = frozen["jobs"][0]
    if bad == "未来":
        job["view_sha256"][0] = digest("future")
    elif bad == "角色":
        job["role"] = "predict"
    elif bad == "顺序":
        frozen["jobs"].reverse()
    elif bad == "比较":
        frozen["comparisons"].append({"task": "drop_50"})
    elif bad == "另一请求":
        request["parent"] = digest("another")
    elif bad == "拓展字段":
        job["extra"] = "不应回传"
    elif bad == "指纹":
        job["fingerprint"] = digest("wrong")
    if bad != "指纹":
        job["fingerprint"] = digest([frozen["proposal_sha256"], {k: v for k, v in job.items() if k != "fingerprint"}])
    frozen["study_sha256"] = digest([frozen["proposal_sha256"], frozen["jobs"]])
    frozen["graph_sha256"] = digest({k: v for k, v in frozen.items() if k != "graph_sha256"})
    if bad == "图摘要":
        frozen["graph_sha256"] = digest("bad")
    with pytest.raises(Blocked):
        rounds.service_event(entry, request, None, plan, frozen)


def test_registered_discovery_and_grid(program):
    one, many = program["rounds"]
    assert one["discovery"]["source"] == many["discovery"]["source"]
    assert {"next@1", "baseline@1"} <= one["discovery"]["algorithms"].keys()
    assert one["discovery"]["routes"]["native-matched"]["algorithm"] == "next@1"
    assert [len(g["arms"]) for g in one["card"]["grids"]] == [2, 2]
    paths = {p["arm"]: p["stages"] for p in one["dependencies"]["pipelines"]}
    assert paths[pwm_pilot.FULL] == ["pretrain", "finetune", "inference"]
    assert paths[pwm_pilot.RANDOM] == ["finetune", "inference"]
    assert one["dependencies"]["trials"] == 18
    assert many["dependencies"]["trials"] == 24
    assert not many["card"]["execution_authorized"]
    grid, = many["card"]["grids"]
    assert len(grid["arms"]) == 6
    for i, trial in enumerate(grid["arms"].values()):
        assert set(trial["changes"]) == ({"model.pwm_analog"} if i else set())
    assert len({x["recipe_sha256"] for x in many["card"]["tasks"]}) == 8


def test_one_batch_only_and_restart(tmp_path, monkeypatch, program):
    inbox, work = tmp_path / "inbox", tmp_path / "work"
    inbox.mkdir()
    with pytest.raises(Blocked):
        rounds.advance(program, inbox, work)
    monkeypatch.setattr(handoff, "_immutable", lambda _: None)
    result = rounds.advance(program, inbox, work)
    assert result["state"] == "await_graph" and result["current"] == "transfer"
    assert len(list(work.glob("*/request.json"))) == 1
    for r in program["rounds"]:
        request = rounds._request(r, result["completed"].get(r["after"]))
        submit(inbox, request, "graph", graph(r["card"]))
        assert rounds.advance(program, inbox, work)["state"] == "await_feedback"
        submit(inbox, request, "feedback", delivery(r["card"]))
        result = rounds.advance(program, inbox, work)
    assert result["state"] == "complete" and not result["promoted"]
    assert [q["trials"] for q in result["completed"].values()] == [18, 24]
    assert rounds.advance(program, inbox, work) == result
    assert len(list(work.glob("*/request.json"))) == 2
    (inbox / digest(request) / "feedback.json").unlink()
    with pytest.raises(Blocked):
        rounds.advance(program, inbox, work)


def test_failure_blocks_descendants(tmp_path, monkeypatch, program):
    monkeypatch.setattr(handoff, "_immutable", lambda _: None)
    inbox, work = tmp_path / "inbox", tmp_path / "work"
    first = rounds._request(program["rounds"][0], None)
    submit(inbox, first, "graph", None, "failed")
    for _ in range(2):
        assert rounds.advance(program, inbox, work)["state"] == "failed"
    assert len(list(work.glob("*/request.json"))) == 1
    path = inbox / digest(first) / "graph.json"
    path.unlink()
    submit(inbox, first, "graph", graph(program["rounds"][0]["card"]))
    with pytest.raises(Blocked):
        rounds.advance(program, inbox, work)


def test_triggers_and_renamed_duplicates(tmp_path, monkeypatch, program):
    monkeypatch.setattr(handoff, "_immutable", lambda _: None)
    first = program["rounds"][0]
    inbox = tmp_path / "inbox"
    request = rounds._request(first, None)
    submit(inbox, request, "graph", graph(first["card"]))
    submit(inbox, request, "feedback", delivery(first["card"], improves=True))
    result = rounds.advance(program, inbox, tmp_path / "work")
    assert result["skipped"] == ["retrieval"]
    assert result["completed"]["transfer"]["decision"]["action"] == "replicate"
    with pytest.raises(Blocked):
        rounds.campaign([step("a"), step("b", "a", "complete")])
    with pytest.raises(Blocked):
        rounds.campaign([step("a", "later", "complete")])


@pytest.mark.parametrize("change", ["unpaired", "scope", "stale", "duplicated", "query", "charge", "order",
                                     "backend", "parameters", "receipt", "steps", "recipe"])
def test_graph_and_feedback_must_match(change, program):
    c = program["rounds"][0]["card"]
    g, feedback = graph(c), delivery(c)
    p, s = feedback["packet"], feedback["summary"]
    rows = p["rows"]
    if change == "unpaired":
        rows.pop()
    elif change == "scope":
        p["evidence_sha256"] = digest("wrong")
    elif change == "stale":
        p["study_sha256"] = digest("old")
    elif change == "duplicated":
        g["dispatch"][0]["fingerprint"] = g["dispatch"][2]["fingerprint"]
    elif change == "query":
        p["queries"] = 1
    elif change == "charge":
        rows[0]["card_hours"] += .1
    elif change == "order":
        rows[1]["order"]["train"] = digest("another")
    elif change == "backend":
        g["dispatch"][2]["backend"] = "cpu"
    elif change == "parameters":
        rows[0]["parameters"] += 1
    elif change == "receipt":
        rows[0]["receipt"] = rows[-1]["receipt"]
    elif change == "steps":
        rows[0]["expected_steps"] += 1
    else:
        g["dispatch"][1]["recipe_sha256"] = digest("unregistered")
    s["feedback"] = digest(p)
    with pytest.raises(Blocked):
        windows.feedback(c, windows.bind(c, g), feedback)


def test_feedback_triggers_next_request_without_restart(program, monkeypatch, tmp_path):
    """真实文件落盘顺序。只替代独立账号和时钟，不替代实验卡、任务核对和决策。"""
    inbox, work = tmp_path / "inbox", tmp_path / "work"
    inbox.mkdir()
    monkeypatch.setattr(handoff, "_immutable", lambda _: None)
    events = []

    def publish(_):
        current = program["rounds"][len(events) // 2]
        candidates = sorted(work.glob("*/request.json"))
        assert len(candidates) == 1 + len(events) // 2
        record, = (p for p in candidates if read(p)["id"] == current["id"])
        request, card = read(record), current["card"]
        phase = "feedback" if len(events) % 2 else "graph"
        pending = record.parent / "dispatch.json"
        if phase == "graph":
            assert not pending.exists()
            reply = graph(card)
        else:
            assert read(pending)["binding_sha256"] == digest(read(record.parent / "bound.json"))
            assert read(pending)["execution_authorized"] is False
            reply = delivery(card)
        events.append((current["id"], phase))
        submit(inbox, request, phase, reply)

    monkeypatch.setattr(rounds.time, "sleep", publish)
    pins = []
    result = rounds.follow(program, inbox, work, wait_seconds=120, validate=lambda: pins.append(1))
    assert result["state"] == "complete" and len(pins) == 5
    assert events == [(key, step) for key in ("transfer", "retrieval") for step in ("graph", "feedback")]
    assert len(list(work.glob("*/dispatch.json"))) == 2
    assert all(not d["registrable"] and d["decision"]["action"] == "stop_variant"
               for d in result["completed"].values())
    assert rounds.follow(program, inbox, work) == result


def test_one_deadline_and_no_out_of_order_feedback(tmp_path, monkeypatch, program):
    inbox, work = tmp_path / "inbox", tmp_path / "work"
    inbox.mkdir()
    monkeypatch.setattr(handoff, "_immutable", lambda _: None)
    clock = [0.]
    monkeypatch.setattr(rounds.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(rounds.time, "sleep", lambda elapsed: clock.__setitem__(0, clock[0] + elapsed))
    state = rounds.follow(program, inbox, work, wait_seconds=7)
    assert state["timed_out"] and state["state"] == "await_graph" and clock[0] == 7.
    entry = program["rounds"][0]
    request = read(work / state["request_sha256"] / "request.json")
    submit(inbox, request, "feedback", delivery(entry["card"]))
    with pytest.raises(Blocked):
        rounds.follow(program, inbox, work)
    assert not list(work.glob("*/dispatch.json"))


def test_all_declared_windows_have_exact_projections(program):
    for factory in (pwm_pilot.analog_proposal, pwm_pilot.query_proposal, pwm_pilot.survival_proposal):
        p = pwm_pilot.for_training_windows(factory(ROOT / "recipes"), scope())
        resolved = windows._inspect(ROOT, "drop_50", p["pair"])
        source = program["rounds"][1]["card"]["source"]
        grids, selected = windows._space(p, resolved, ROOT, source)
        assert set(selected) == set(resolved) - set(pwm_pilot.BASELINES)
        assert selected[p["goal"]["primary"]] == grids[0]["baseline"]
        assert all(c["recipe"]["algorithm"]["name"] == "pwm_window" for c in grids[0]["arms"].values())
        changed = deepcopy(resolved)
        changed[p["goal"]["primary"]]["train"]["epochs"] += 1
        with pytest.raises(Blocked, match="执行配置|登记配方"):
            windows._space(p, changed, ROOT, source)


def test_new_window_declarations_are_not_a_raw_dispatch_permission(program):
    from rsi import native

    batch = program["rounds"][1]
    spec = batch["discovery"]["algorithms"]["pwm_window@1"]
    assert spec["registered_windows"] and not spec["native_service"]
    assert len(batch["discovery"]["window_spaces"]) == 3
    pipes = {p["arm"]: p for p in batch["dependencies"]["pipelines"]}
    assert pipes[pwm_pilot.ANALOG_MAIN]["search_algorithm"] == "pwm_window@1"
    assert pipes[pwm_pilot.ANALOG_MAIN]["algorithm"] == "baseline@1"
    assert pipes["joint_E"]["search_algorithm"] is None
    for extra in (dict(model=dict(pwm_query="groups", pwm_analog="binary")),
                  dict(pretrain=dict(enabled=True)), dict(finetune=dict(objective="focal")),
                  dict(finetune=dict(initialization="upstream"))):
        with pytest.raises(Blocked):
            native.resolve(ROOT, "drop_50", [dict(algorithm=dict(name="pwm_window", version=1), **extra)])


def test_discovery_makes_conditional_graph_and_skips_disproved_repeats(tmp_path, monkeypatch, program):
    """只给版本与合法范围，不告知算法名、路由或执行顺序以外的决策。"""
    monkeypatch.setattr(handoff, "_immutable", lambda _: None)
    offers = [dict(code=str(ROOT), scope=s) for s in (scope(True), scope(), dict(scope(True),
                  inputs_sha256=digest("b"), evidence_sha256=digest("e"), dataset="second"))]
    automatic = rounds.campaign(offers, automatic=True)
    start, switch, confirmation = automatic["rounds"]
    assert all(item["after"] == start["id"] for item in (switch, confirmation))
    assert switch["when"] == "alternative" and confirmation["when"] == "replicate"
    assert start["card"] == program["rounds"][0]["card"]
    for improves, expected in ((True, confirmation), (False, switch)):
        inbox, work = tmp_path / ("in" + str(improves)), tmp_path / ("work" + str(improves))
        request = rounds._request(start, None)
        submit(inbox, request, "graph", graph(start["card"]))
        submit(inbox, request, "feedback", delivery(start["card"], improves=improves))
        outcome = rounds.advance(automatic, inbox, work)
        assert outcome["state"] == "await_graph" and outcome["current"] == expected["id"]
        second = read(work / outcome["request_sha256"] / "request.json")
        assert second["parent"] == digest(outcome["completed"][start["id"]])
        assert len(list(work.glob("*/request.json"))) == 2
    with pytest.raises(Blocked):
        rounds.campaign(offers + [offers[0]], automatic=True)


def test_pipelines_survive_sorted_json(tmp_path, monkeypatch, program):
    path = tmp_path / "plan.json"
    save(path, program)
    reopened = read(path)
    for row in reopened["rounds"]:
        card = row["card"]
        assert list(card["arms"]) != list(dict.fromkeys(t["arm"] for t in card["tasks"]))
        assert windows.dependencies(card, row["discovery"]) == row["dependencies"]
    inbox, work = tmp_path / "accepted", tmp_path / "host"
    inbox.mkdir()
    monkeypatch.setattr(handoff, "_immutable", lambda _: None)
    assert rounds.advance(program, inbox, work) == rounds.advance(reopened, inbox, work)
    assert len(list(work.glob("*/request.json"))) == 1


@pytest.mark.parametrize("change", ["漏种子", "重复", "换种子", "错配方", "退回主机", "漏候选", "多候选", "顺序", "换依赖"])
def test_unmatched_resume_emits_nothing(tmp_path, monkeypatch, program, change):
    bad = deepcopy(program)
    row = bad["rounds"][1]
    tasks = row["card"]["tasks"]
    if change == "漏种子":
        tasks.pop()
    elif change == "重复":
        tasks.append(tasks[-1])
    elif change == "换种子":
        tasks[1]["seed"] = 29.0
    elif change == "错配方":
        tasks[0]["recipe_sha256"] = tasks[3]["recipe_sha256"]
    elif change == "退回主机":
        tasks[0]["backend"] = "cpu"
    elif change == "漏候选":
        del tasks[:3]
    elif change == "多候选":
        tasks[0]["arm"] = "unknown"
    elif change == "顺序":
        tasks[1], tasks[4] = tasks[4], tasks[1]
    else:
        row["dependencies"]["pipelines"].reverse()
    inbox, work = tmp_path / "accepted", tmp_path / "host"
    inbox.mkdir()
    monkeypatch.setattr(handoff, "_immutable", lambda _: None)
    with pytest.raises(Blocked):
        rounds.advance(bad, inbox, work)
    assert not work.exists()


@pytest.fixture(scope="module")
def next_entry():
    bounds = dict(scope(single=True), inputs_sha256=digest([digest(["v", 19])]))
    plan = rounds.campaign([dict(code=str(ROOT), scope=bounds)], automatic=True)
    return plan["rounds"][0]


def _signed_window(tmp_path, monkeypatch, entry, *, change="", failure=False):
    """只替换测试目录不能具备的系统授权身份。消息封装、验签和任务图核对走真实实现。"""
    import os
    from types import SimpleNamespace
    from launcher import device_pool, pwm_training, round_service
    from tools import native_settlement as delivery

    plan, frozen = _frozen(entry)
    result = _settled(entry, frozen)
    packet, item = result["packet"], result["summary"]
    budget = dict(policy=device_pool.POLICY, budget_id=result["budget_id"], prior_trials=19,
                  prior_card_hours=2.75, prior_rounds=1, prior_queries=0)
    paths = dict(state=tmp_path / "state", inbox=tmp_path / "inbox")
    for path in paths.values():
        path.mkdir(parents=True)
    template = dict(training_only=entry["card"]["scope"], truth_sha256={}, study_sha256=packet["study_sha256"],
                    protected_sha256=packet["protected_sha256"], env_id=packet["env_id"])
    record = dict(template=template, schema_version="m9-campaign-v2", budget=budget,
                  paths={k: str(v) for k, v in paths.items()})
    ctx = SimpleNamespace(record=dict(template), original=record, key=tmp_path / "fixture", paths=paths, pin=tmp_path / "active",
                          permit=dict(authorization_sha256=digest(record)))
    ctx.key.write_bytes(os.urandom(32))
    ctx.key.chmod(0o600)
    generation = dict(authorization=digest(record), version=1)
    monkeypatch.setattr(delivery, "read_state", lambda *_: generation)
    costs, done = 0., {}
    for i, row in enumerate(packet["rows"]):
        key = row["fingerprint"]
        log = dict(question_id=key, env_id=template["env_id"], integrity="verified", task="drop_50",
                   seed=row["seed"], devices=1, exit_code=int(failure), role="train",
                   card_hours=row["card_hours"], private="不得带出")
        if i == 0 and change == "种子":
            log["seed"] += 1
        row["receipt"] = digest(log)
        done[key] = dict(receipt=digest(log), cost=log["card_hours"], exit_code=log["exit_code"])
        costs += log["card_hours"]
        if i or change != "漏签":
            round_service._signed(ctx, "settled-" + key, log)
        if change == "签名" and not i:
            path = paths["state"] / ("settled-" + key + ".json")
            path.write_bytes(path.read_bytes().replace(b'"devices":1', b'"devices":2'))
        if failure:
            break
    item.update(arms=pwm_training._lineage(plan, packet["rows"]), trials=budget["prior_trials"] + len(done),
                hours=budget["prior_card_hours"] + costs, feedback=digest(packet))
    book = dict(budget=budget, phase="pwm_train", stop="failed" if failure else "space_exhausted",
                graph=frozen, proposal=plan, pending={}, done=done, history=[] if failure else [item],
                queries=0, trials=item["trials"], hours=item["hours"], round_hours=costs,
                registration=packet["registration_sha256"])
    if change == "在途":
        book["pending"] = {"p": {}}
    elif change == "支出":
        book["round_hours"] -= .1
    elif change == "漏记":
        done.popitem()
    elif change == "结转":
        item["trials"] = book["trials"] = len(done)
    elif change == "归属":
        next(iter(item["arms"].values()))["extra"] = "不得带出"
    elif change == "登记":
        book["registration"] = digest(["其他登记"])
    elif change == "环境":
        packet["env_id"] = digest(["其他环境"])
        item["feedback"] = digest(packet)
    elif change == "范围":
        book["budget"] = dict(budget, budget_id="changed")
    round_service._signed(ctx, "campaign", book)
    if not failure:
        round_service._publish(ctx, "round-1", result)
        if change == "投递":
            path = paths["inbox"] / "round-1.json"
            path.unlink()
            save(path, dict(result, promoted=True))
    return ctx, book, generation, result


@pytest.mark.parametrize("change", ["漏签", "签名", "种子", "支出", "漏记", "结转", "归属", "登记", "范围", "投递", "环境"])
def test_signed_feedback_refuses_mismatch(tmp_path, monkeypatch, next_entry, change):
    from tools import native_settlement

    ctx, *_ = _signed_window(tmp_path, monkeypatch, next_entry, change=change)
    with pytest.raises(Blocked):
        native_settlement.feedback(ctx, next_entry, rounds._request(next_entry, None), None, approval=ctx.original)


def test_signed_feedback_replays_and_advances(tmp_path, monkeypatch, next_entry):
    from tools import native_settlement

    entry = next_entry
    ctx, book, _, result = _signed_window(tmp_path, monkeypatch, entry)
    request = rounds._request(entry, None)
    with pytest.raises(Blocked, match="范围"):
        native_settlement.feedback(ctx, entry, request, None, approval=ctx.record)
    event = native_settlement.feedback(ctx, entry, request, None, approval=ctx.original)
    assert event["payload"] == result and event["status"] == "done" and "不得带出" not in str(event)
    assert native_settlement.feedback(ctx, entry, request, None, approval=ctx.original) == event
    inbox, work = tmp_path / "handoff", tmp_path / "work"
    monkeypatch.setattr(handoff, "_immutable", lambda _: None)
    root = inbox / digest(request)
    save(root / "graph.json", rounds.service_event(entry, request, None, book["proposal"], book["graph"]))
    save(root / "feedback.json", event)
    program = dict(schema="native-rounds-v1", rounds=[entry], execution_authorized=False)
    observed = rounds.advance(program, inbox, work)
    assert observed["state"] == "complete" and observed["completed"][entry["id"]]["trials"] == 18


def test_signed_feedback_waits_for_ledger_and_sealed_failure(tmp_path, monkeypatch, next_entry):
    from launcher import round_service
    from tools import native_settlement

    request = rounds._request(next_entry, None)
    ctx, *_ = _signed_window(tmp_path / "pending", monkeypatch, next_entry, change="在途")
    assert native_settlement.feedback(ctx, next_entry, request, None, approval=ctx.original) is None
    ctx, book, control, _ = _signed_window(tmp_path / "failed", monkeypatch, next_entry, failure=True)
    assert native_settlement.feedback(ctx, next_entry, request, None, approval=ctx.original) is None
    closing = dict(authorization=digest(ctx.original), generation=digest(control), snapshot=digest(book), pending=0,
                   closed=True, totals=dict(rounds=2, trials=20, card_hours=2.875, queries=0))
    round_service._publish(ctx, "closing-" + digest(closing), closing)
    failed = native_settlement.feedback(ctx, next_entry, request, None, approval=ctx.original)
    assert failed["status"] == "failed" and failed["payload"] == closing and "rows" not in str(failed)
    with pytest.raises(Blocked):
        native_settlement.feedback(ctx, next_entry, dict(request, execution_authorized=True), None, approval=ctx.original)
    control["version"] += 1
    with pytest.raises(Blocked, match="不同执行代"):
        native_settlement.feedback(ctx, next_entry, request, None, approval=ctx.original)


def test_signed_feedback_rechecks_generation(tmp_path, monkeypatch, next_entry):
    from tools import native_settlement

    ctx, _, control, _ = _signed_window(tmp_path, monkeypatch, next_entry)
    generations = iter([control, dict(control, version=2)])
    monkeypatch.setattr(native_settlement, "read_state", lambda *_: next(generations))
    with pytest.raises(Blocked, match="执行代"):
        native_settlement.feedback(ctx, next_entry, rounds._request(next_entry, None), None, approval=ctx.original)
