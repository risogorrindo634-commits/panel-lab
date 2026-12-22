"""03 §4.2、04 §4。只用隔离合成数据检查配对、上游回传、派发、结算和停止，不能作为模型成绩。"""
from copy import deepcopy
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from launcher import campaign, core, device_pool, dispatch, history_training, pwm_training, round_jobs, training_scope
from rsi import native_rounds as rounds, native_windows as windows, pwm_pilot as pilot, window_controls
from rsi.schema import Blocked, digest, read, save
from tools import next_review, research_memory, research_pages, system_monitor, window_recall
from tools.mandate import apply
from test_independent_service import case
from test_m9_campaign import worker
from test_m9_device_pool import _bind_devices, _record
from test_m9_pool_scheduler import pool
from test_m9_public_windows import _new_batch, candidate, training_export
from test_m9_pwm_training import _wave, nodes
from test_m9_window_controls import _batch, _source
from test_native_windows import delivery, graph, scope
from test_next_service import _sample_report


ROOT = Path(__file__).resolve().parents[1]


def _register(monkeypatch, bounds):
    """测试只替换研究端的原提案摘要。启动器、回执验证、配对和签名逻辑保持原样。"""
    old = pilot.for_training_windows(pilot.next_full_proposal(ROOT / "recipes"), bounds)
    monkeypatch.setattr(pilot, "RATE_PARENT", digest(old))
    return old


def test_only_reviewed_first_study_is_registered():
    catalog = read(ROOT / "doc" / "research" / "window-studies.json")
    parent, = [s for s in catalog["studies"] if s["key"] == "y11"]
    assert parent["proposal"] == pilot.RATE_PARENT and parent["audit"] and parent["design"] == "next_full"
    assert not parent.get("exclusion")


def test_rate_protocol_and_same_window_have_separate_identities(tmp_path, monkeypatch):
    """04 §4、07 §5.4。测试副本增加同窗问题，不能重用旧成绩或把同一视图算成跨期复验。"""
    source = ROOT / "doc" / "research"
    doc = system_monitor.catalog(source)
    parent, = [record for record in doc["studies"] if record["key"] == "y11"]
    design = next_review.rate_design(ROOT)
    plan = window_recall._proposal(ROOT, scope(single=True), design["key"])
    assert len(window_recall.training_protocol(ROOT, plan, "1.9")["next_rate"]) == 9
    with pytest.raises(ValueError):
        window_recall.training_protocol(ROOT, plan, "1.8")
    plan["pair"][pilot.RATE_FULL]["train"]["lr"] = .0001
    with pytest.raises(ValueError):
        window_recall.training_protocol(ROOT, plan, "1.9")
    # 在隔离副本中移出已登记问题，再检验缺少执行项和借用旧成绩的反例。
    actual, = [s for s in doc["studies"] if s["key"] == "y11lr"]
    assert actual["paired_with"] == parent["key"] and actual["prep"] == parent["prep"]
    assert actual["design"] == design["key"] and design in doc["designs"]
    doc["studies"].remove(actual)
    design = doc["designs"][doc["designs"].index(design)]
    spec = dict(parent, key="synthetic", design=design["key"], primary=design["primary"],
                paired_with=parent["key"], proposal=digest("合成提案"), study=digest("合成任务"), audit=None)
    del spec["time_check_of"], spec["after_failure"]

    def validate():
        raw = research_pages.encode(doc)
        (tmp_path / "window-studies.json").write_bytes(raw)
        monkeypatch.setattr(system_monitor, "CATALOG", research_pages.digest(raw))
        return system_monitor.catalog(tmp_path)

    with pytest.raises(ValueError):
        validate()
    doc["studies"].append(spec)
    assert validate()["studies"][-1] == spec
    for field, value in (("time_check_of", parent["key"]), ("paired_with", "other"),
                         ("proposal", parent["proposal"]), ("audit", parent["audit"]), ("prep", 0)):
        bad = dict(spec, **{field: value})
        doc["studies"][-1] = bad
        with pytest.raises(ValueError):
            validate()
    doc["studies"][-1] = spec
    design["contrasts"][1] = ["LX", "NR"]
    with pytest.raises(ValueError):
        validate()


def test_only_exact_input_matches(monkeypatch):
    bounds = scope(single=True)
    old = _register(monkeypatch, bounds)
    new = pwm_training.proposal(ROOT, scope=bounds)
    assert device_pool.plan_family(old) == device_pool.plan_family(new)
    assert device_pool.workload(old) != device_pool.workload(new)
    assert device_pool.job_hours(new, 7199) == 54
    assert research_memory.window_note(ROOT, bounds, digest(new), [])["use"] == []
    with pytest.raises(ValueError):
        research_memory.window_note(ROOT, bounds, digest(old), [])
    for field, value in [("inputs_sha256", digest("不同视图")), ("dataset", "another"),
                         ("train_ends", [11]), ("evidence_sha256", digest("不同覆盖"))]:
        actual = pwm_training.proposal(ROOT, scope=dict(bounds, **{field: value}))
        assert set(actual["pair"]) == set(old["pair"])
        assert actual["goal"]["primary"] == pilot.FULL
    with pytest.raises(Blocked):
        pwm_training.proposal(ROOT, dict(goal_sha256=digest(old["goal"]),
                                         classes_sha256=digest(old["classes"])), scope=bounds)


def test_three_pairs_are_single_interventions():
    plan = pilot.for_training_windows(pilot.next_rate_proposal(ROOT / "recipes"), scope(single=True))
    base = pilot.next_full_proposal(ROOT / "recipes")
    assert len(plan["pair"]) == 9 and list(plan["pair"]) == plan["classes"]["order"]
    assert {n: plan["pair"][n] for n in base["pair"]} == base["pair"]
    assert history_training.profiles(plan) == {pilot.FULL, pilot.INITIALIZED, pilot.RANDOM, *pilot.RATE_PAIRS}
    assert len({digest(dict(cfg, name="")) for cfg in plan["pair"].values()}) == 9
    for name, old in pilot.RATE_PAIRS.items():
        prior = base["pair"][old]
        assert plan["pair"][name] == dict(prior, name=name, train=dict(prior["train"], lr=.002))


@pytest.mark.parametrize("issue", [
    "改任务", "少反例", "缺原项", "额外臂", "旧问题", "旧组加新臂", "混用阶段", "跨窗", "树", "更换种子",
    "改变输入", "改变历史目标", "另一个学习率", "保留原学习率", "改冻结", "改读序", "改预训练", "改原项", "开放查询",
    "双侧夹带", "布尔学习率", "伪零",
])
def test_no_new_rights_or_partial_pair(issue):
    bounds = scope(single=True)
    plan = pilot.for_training_windows(pilot.next_rate_proposal(ROOT / "recipes"), bounds)
    goal, pair = plan["goal"], plan["pair"]
    cfg = pair[pilot.RATE_FULL]
    if issue == "改任务":
        goal["task"] = "other"
    elif issue == "少反例":
        del pair[pilot.RATE_RANDOM]
    elif issue == "缺原项":
        del pair[pilot.RANDOM]
    elif issue == "额外臂":
        pair["other"] = cfg
    elif issue == "旧问题":
        goal["primary"] = pilot.FULL
    elif issue == "旧组加新臂":
        plan = pilot.for_training_windows(pilot.next_full_proposal(ROOT / "recipes"), bounds)
        plan["pair"][pilot.RATE_FULL] = cfg
    elif issue == "混用阶段":
        pair[pilot.RATE_RANDOM]["train"]["pretrain_epochs"] = 2
    elif issue == "跨窗":
        goal["train_ends"] = [11, 15]
    elif issue == "树":
        cfg["teacher"] = "tree"
    elif issue == "双侧夹带":
        pair[pilot.FULL]["teacher"] = cfg["teacher"] = "tree"
    elif issue == "布尔学习率":
        cfg["train"]["lr"] = True
    elif issue == "伪零":
        goal["test_queries"] = False
    elif issue == "更换种子":
        goal["seeds"] = [17, 29, 45]
    elif issue == "改变输入":
        cfg["model"] = dict(cfg["model"], input_layer="aggregate")
    elif issue == "改原项":
        pair[pilot.FULL]["train"]["lr"] = .002
    elif issue == "开放查询":
        goal["test_queries"] = 1
    else:
        field, value = {"改变历史目标": ("history_aux", 0.), "另一个学习率": ("lr", .003),
                        "保留原学习率": ("lr", .0001), "改冻结": ("freeze_epochs", 0),
                        "改读序": ("stream_order", "global"), "改预训练": ("pretrain_lr", .002)}[issue]
        cfg["train"][field] = value
    with pytest.raises(core.LaunchError):
        device_pool.plan_family(plan)


@pytest.fixture(scope="module")
def enrolled():
    bounds = scope(single=True)
    with pytest.MonkeyPatch.context() as m:
        old = _register(m, bounds)
        entry, = rounds.campaign([dict(code=str(ROOT), scope=bounds)], automatic=True)["rounds"]
        yield old, entry


def test_auto_discovery_to_recorded_tasks(enrolled):
    old, entry = enrolled
    card = entry["card"]
    assert entry["when"] == "start" and entry["discovery"]["algorithms"]["next@1"]["matched_rate"]
    assert card["primary"] == pilot.RATE_FULL and not card["execution_authorized"]
    assert entry["dependencies"]["trials"] == len(card["tasks"]) == 27
    assert len({(r["arm"], r["seed"]) for r in card["tasks"]}) == 27
    assert len(card["grids"]) == 5
    pipelines = {p["arm"]: p for p in entry["dependencies"]["pipelines"]}
    check = next_review._rate_plan(ROOT, old, [dict(card_hours=1., arm=n) for n in old["pair"] for _ in range(3)])
    assert not check["execution_authorized"] and check["trials"] == 27
    spec = dict(proposal=digest(old), audit=digest("合成核验"))
    trace = next_review._rate_lineage(ROOT, spec, card["scope"], check)
    assert trace["parent"] == spec["proposal"] and trace["card"] == digest(card)
    assert trace["proposal"] == card["proposal_sha256"] and trace["audit"] == spec["audit"]
    assert trace["primary"] == pilot.RATE_FULL and not trace["execution_authorized"]
    assert "随机初始化" in trace["falsification"] and "任一个配对种子" in trace["falsification"]
    assert not {"scope", "inputs_sha256", "evidence_sha256"} & set(trace)
    for bad in (None, dict(check, trials=18)):
        with pytest.raises(Blocked):
            next_review._rate_lineage(ROOT, spec, card["scope"], bad)
    with pytest.raises(Blocked):
        next_review._rate_lineage(ROOT, spec, dict(card["scope"], inputs_sha256=digest("换训练视图")), check)
    changed = deepcopy(check)
    changed["grids"][pilot.FULL]["arms"] = check["grids"][pilot.RANDOM]["arms"]
    with pytest.raises(Blocked, match="留出反馈"):
        next_review._rate_lineage(ROOT, spec, card["scope"], changed)
    for name, base in pilot.RATE_PAIRS.items():
        before, after = check["grids"][base]["arms"]
        assert card["arms"][name]["candidate_sha256"] == after
        assert card["arms"][base]["candidate_sha256"] == before
        assert pipelines[name]["stages"] == pipelines[base]["stages"]
        assert ("pretrain" in pipelines[name]["stages"]) == (base != pilot.RANDOM)
        assert pipelines[name]["search_algorithm"] == "next@1"
    assert card["test_queries"] == 0 and not card["promoted"]


def test_discovery_cannot_borrow_new_ability(enrolled, monkeypatch):
    _, entry = enrolled
    card = entry["card"]
    fresh = pilot.public_plan(ROOT, card["scope"])
    effective = {k: v["effective"] for k, v in card["arms"].items()}
    with monkeypatch.context() as m:
        m.setattr(windows, "discover", lambda _: dict(algorithms={"next@1": {}}))
        with pytest.raises(Blocked, match="配对学习率"):
            windows._space(fresh, effective, ROOT, card["source"])
    bad = deepcopy(effective)
    bad[pilot.RATE_INITIALIZED]["train"]["lr"] = .0001
    with pytest.raises(Blocked, match="微调目标"):
        windows._space(fresh, bad, ROOT, card["source"])


@pytest.mark.parametrize("bad", [None, "配对持平", "对照不足", "缺初始化", "旧回传"])
def test_only_both_registered_improvements_continue(enrolled, bad):
    _, entry = enrolled
    card = entry["card"]
    event = delivery(card)
    packet = event["packet"]
    rows = {(r["arm"], r["seed"]): r for r in packet["rows"]}
    for name, original in pilot.RATE_PAIRS.items():
        for seed in (17, 29, 43):
            row = rows[name, seed]
            for metric in ("val_auc", "val_ap"):
                # LI 故意下降。既不能代替主问题，也不会篡改主问题的通过依据。
                row[metric] = rows[original, seed][metric] + (-.01 if name == pilot.RATE_INITIALIZED else .01)
    if bad == "配对持平":
        rows[pilot.RATE_RANDOM, 43]["val_ap"] = rows[pilot.RANDOM, 43]["val_ap"]
    elif bad == "对照不足":
        rows["joint_E", 29]["val_auc"] = .99
    elif bad == "缺初始化":
        packet["rows"].remove(rows[pilot.RATE_INITIALIZED, 43])
    elif bad == "旧回传":
        event["summary"]["proposal"] = enrolled[0]
    event["summary"]["feedback"] = digest(packet)
    binding = windows.bind(card, graph(card))
    if bad in ("缺初始化", "旧回传"):
        with pytest.raises(Blocked):
            windows.feedback(card, binding, event)
        return
    out = windows.feedback(card, binding, event)
    assert out["decision"]["action"] == {None: "replicate", "配对持平": "stop_variant",
                                          "对照不足": "keep_control"}[bad]
    assert not out["decision"]["test_queries"] and not out["execution_authorized"] and not out["promoted"]


def test_tree_draft_binds_exact_first_rate_delivery(monkeypatch):
    source = _source()
    delivery0 = _batch(source, "first", factory=pilot.next_rate_proposal)
    goal = delivery0["summary"]["proposal"]["goal"]
    bounds = {k: goal[k] for k in scope()}
    options = dict(design="next_rate", first=True)
    with pytest.raises(Blocked):
        window_controls.single(ROOT, source, bounds, **options)
    _register(monkeypatch, bounds)
    ticket = window_controls.single(ROOT, source, bounds, {"first_next_rate": delivery0}, **options)
    assert ticket["primary"] == pilot.RATE_FULL and set(ticket["requests"]) == {"frozen", "same_input"}
    assert not ticket["training_authorized"] and not ticket["selection_eligible"] and not ticket["test_queries"]
    with pytest.raises(Blocked):
        window_controls.single(ROOT, source, bounds, design="next_rate")
    with pytest.raises(Blocked):
        window_controls.single(ROOT, source, bounds, {"first_next_full": delivery0}, design="next_full", first=True)


@pytest.fixture
def export(tmp_path, monkeypatch):
    proof = candidate(15)
    source, names, settings = training_export(tmp_path, proof)
    bounds = training_scope.for_catalog(proof, read(Path(source["export"]) / "catalog.json"))
    _register(monkeypatch, bounds)
    return SimpleNamespace(source=source, names=names, options=settings)


def test_synthetic_queue_settles_27_distinct_tasks(nodes, tmp_path, monkeypatch):
    cpu = nodes[0]
    prior = _record()
    root = tmp_path.resolve() / "pair" / prior["budget"]["budget_id"]
    root.mkdir(parents=True)
    batch, close = _new_batch(prior, apply(root, prior), candidate(15), package=14,
                              catalog=cpu.settings["catalog"])
    apply(root, batch, closing=close)
    _bind_devices(nodes, batch, root)
    for node in nodes:
        node.training_scope = batch["template"]["training_only"]
    proposal = pwm_training.proposal(ROOT, scope=cpu.training_scope)
    entry = rounds.prepare(ROOT, cpu.training_scope)
    binding = windows.bind(entry["card"], windows.project(entry["card"], proposal, cpu.tune))

    def inspect(ctx, job):
        name = job["arm"]
        sample = _sample_report(dict(job, arm=pilot.RATE_PAIRS.get(name, name)), proposal["goal"])
        sample["recipe"] = proposal["pair"][name]
        return ctx.logs[job["fingerprint"]], sample

    monkeypatch.setattr(round_jobs, "inspect", inspect)
    with campaign.ledger(cpu, single=True) as (book, commit):
        commit()
        first = _wave(nodes, book, commit)
        assert len(first) == 16 and first.count(pilot.RATE_FULL) == 3
        assert len(_wave(nodes, book, commit)) == 11
        dispatch._tick(cpu, book, commit)
        assert book["stop"] == "space_exhausted" and not book["pending"] and not book["queries"]
        assert len(book["done"]) == 27 and book["trials"] == batch["budget"]["prior_trials"] + 27
    assert dispatch._close(cpu)["state"] == "closed"
    receipt = dispatch._message(cpu, "round-1")
    result = windows.feedback(entry["card"], binding, receipt)
    assert result["trials"] == 27 and result["decision"]["action"] == "stop_variant"
    assert not result["registrable"] and not result["execution_authorized"]


@pytest.mark.parametrize("arm", list(pilot.RATE_PAIRS))
def test_signed_training_and_independent_inference_on_tiny_panel(tmp_path, arm):
    """03 §1.1。三个新臂都走实际启动器和完整配方。合成面板只查阶段、读数、签名与推理。"""
    from panel_io.bridge import YAMBDA_LARGE
    from panel_io.synth import SynthConfig, make_panel
    from panel_io.views import export_view

    # 用桥布局生成 64 人临时合成分片，保留待验配方的整人分片读序。没有真实面板输入。
    cfg = SynthConfig(n_users=64, dataset=YAMBDA_LARGE, anchor="W11", n_numeric=7, n_static_numeric=0,
                      n_enum=0, n_static_enum=0, n_hist=0, tasks=("drop_50",), seed=17, test_share=.25)
    source, train, infer = (tmp_path / name for name in ("source", "train", "infer"))
    make_panel(cfg).write(source)
    export_view(source, train, training=True)
    export_view(source, infer, training=False)
    plan = pilot.for_training_windows(pilot.next_rate_proposal(ROOT / "recipes"),
                                      dict(scope(single=True), train_ends=[11], dataset=cfg.dataset))
    item, spec = plan["pair"][arm], tmp_path / "recipe.json"
    save(spec, item)
    key, registry = tmp_path / "key", tmp_path / "registry"
    key.write_bytes(os.urandom(32))
    key.chmod(0o600)
    common = dict(task="drop_50", registry=registry, key=key, extra_args=["--quiet"])
    model = tmp_path / "model"
    signed = core.launch(core.LaunchRequest(role="train", seed=17, recipe=spec, out=model, panels=[train], **common))
    assert signed["exit_code"] == 0 and core.verify_access_log(model, key.read_bytes(), registry) == signed
    report = read(model / "train_report.json")
    history_training.verify(report, dict(arm=arm), item["train"], plan["goal"])
    assert len(report["epochs"]) == 10 and ("pretraining" in report) == (arm != pilot.RATE_RANDOM)
    assert report["recipe"]["train"]["lr"] == .002
    assert report["epochs"][0]["next_stage"] == dict(frozen=True, auxiliary=None)
    assert all((e["next_stage"]["auxiliary"] is not None) == (arm == pilot.RATE_FULL)
               for e in report["epochs"][1:])
    with pytest.raises(Blocked):
        history_training.verify(report, dict(arm=arm), item["train"], dict(plan["goal"], primary=pilot.FULL))
    with pytest.raises(Blocked):
        history_training.verify(report, dict(arm=arm), dict(item["train"], lr=.0001), plan["goal"])
    for bad in (None, dict(item, name=pilot.RATE_PAIRS[arm]), dict(item, train=dict(item["train"], lr=.0001))):
        with pytest.raises(Blocked, match="学习率干预"):
            history_training.verify(dict(report, recipe=bad), dict(arm=arm), item["train"], plan["goal"])
    out = tmp_path / "predict"
    forecast = core.launch(core.LaunchRequest(role="predict", model=model, panels=[infer], out=out, **common))
    assert forecast["exit_code"] == 0 and core.verify_access_log(out, key.read_bytes(), registry) == forecast
    assert forecast["parents"][0]["run_id"] == signed["run_id"]
    assert {m["reads"] for m in forecast["mounts"]} == {"features", "eval_users:drop_50"}
