"""00§5.3、01§8：训练窗口按覆盖选择，不凭目录猜测。全部样例使用合成材料。"""

from copy import deepcopy
from pathlib import Path
import re
from types import SimpleNamespace

import pytest

import train

from launcher import campaign, core, device_pool, dispatch, freeze, pwm_training, service, training_scope
from panel_io.meta import PanelMeta
from panel_io.synth import SynthConfig, make_panel
from panel_io.views import manifest, view_digest
from rsi import pwm_pilot, schema, window_search
from model.errors import ModelError, TrainError
from rsi.first_round import _grid
from tools.mandate import apply
from train import _check_anchors
from test_m9_device_pool import _bind_devices, _prior, _record
from test_independent_service import case
from test_m9_campaign import worker
from test_m9_pool_scheduler import pool
from test_m9_pwm_training import _wave, nodes


ROOT = Path(__file__).resolve().parents[1]


def coverage(last=23, dataset="new_public"):
    return dict(dataset=dataset, data_version="synthetic-1", history_weeks=12, training_cutoff=last,
                source_sha256="a"*64, population_sha256="b"*64, qualified_column="c_002",
                task="drop_50", complete_weeks=list(range(last+1)),
                available_at={str(w): w+4 for w in range(11, last-3)},
                negatives_observable={str(w): True for w in range(11, last-3)})


def candidate(last=23):
    return window_search.schedules(coverage(last))["choices"]["dense"]


def training_export(base, evidence, *, with_days=False):
    """只生成训练投影，不需要测试库、推理视图、判定窗或锁定资料。"""
    root = base/"export"
    # 01 §5：只有声明完整三路七日序列的合成视图才能检验回访读出。其余小面板保留原状。
    width = 77 if with_days else 8
    counts = {0, 1, 2} | set(range(56, width))
    rows = []
    for end in evidence["train_ends"]:
        name = f"W{end}"
        dataset, task = evidence["dataset"], evidence["task"]
        data = make_panel(SynthConfig(n_users=40, anchor=name, feature_start=end-11, dataset=dataset,
                                     contract_version="1.1", tasks=(task,), n_numeric=width, n_static_numeric=0,
                                     n_static_enum=0, n_enum=0, n_hist=0))
        data.labels = data.labels.loc[data.labels.split == "train"].copy()
        data.eval_users.clear()
        for i in sorted(counts):
            col = f"c_{i:03}"
            data.features[col] = data.features[col].abs()
        meta = dict(contract_version="1.6", schema_version="panel-2", dataset=dataset, anchor=name,
                    period_unit="week", n_periods=12, feature_start=end-11, feature_end=end,
                    static=[], columns=[dict(name=f"c_{i:03}", kind="numeric",
                                             group="周内日序列" if i >= 56 else "有效次数" if i == 2 else "反馈",
                                             transform="log1p" if i in counts else "none") for i in range(width)],
                    tasks=[dict(name=task, label_start=end+1, label_end=end+4, available_at=end+4)])
        data.meta_json = meta
        folder = root/"views"/name
        data.write(folder)
        schema.save(folder/"meta.json", meta, replace=True)
        receipt = dict(role="train", validated=dataset+"/"+name, files=manifest(folder))
        schema.save(folder/"receipt.json", receipt)
        rows.append(dict(anchor=name, feature_end=end, role="train", view_sha256=view_digest(folder),
                         eval_users_sha256=None))
    catalog = dict(evidence_sha256=schema.digest(evidence), views=rows)
    schema.save(root/"catalog.json", catalog)
    schema.save(root/"coverage.json", evidence)
    return (dict(export=str(root), truth=str(base/"isolated"), vault=str(base/"sealed")),
            [v["anchor"] for v in rows], dict(code=ROOT, round_id="synthetic", max_card_hours=42))


def test_program_selects_density_without_changing_last_week():
    plan = window_search.schedules(coverage())
    sets = {k: v["train_ends"] for k, v in plan["choices"].items()}
    assert sets == dict(dense=list(range(11, 20)), disjoint_targets=[11, 15, 19], recent=[16, 17, 18, 19])
    assert not plan["training_authorized"] and not plan["registrable"]
    assert candidate(24)["train_ends"] == list(range(11, 21))
    assert candidate(15)["train_ends"] == [11]
    source = coverage()
    source["available_at"]["19"] += 1
    source["negatives_observable"]["16"] = False
    source["complete_weeks"].remove(0)
    del source["available_at"]["14"], source["negatives_observable"]["14"]
    out = window_search.schedules(source)
    assert out["choices"]["dense"]["train_ends"] == [12, 13, 15, 17, 18]
    assert all(len(out["rejected"][k]) > 2 for k in ("11", "14", "16", "19"))
    with pytest.raises(schema.Blocked):
        window_search.schedules(coverage(14))


@pytest.mark.parametrize("bad", [
    dict(available_at={"11": 15}), dict(negatives_observable=False), dict(complete_weeks=list(range(1, 24))),
    dict(history_weeks=True), dict(training_cutoff=22), dict(train_ends=[11, 11]),
    dict(train_ends=[False]), dict(train_ends=[12, 11]), dict(dataset="../other"),
    dict(qualified_column="c_003"), dict(test_queries=1), dict(source_sha256=""), dict(task="other"),
])
def test_bad_training_evidence(bad):
    with pytest.raises(core.LaunchError):
        training_scope.from_evidence(dict(candidate(), **bad))


@pytest.mark.parametrize("last", [15, 23, 24])
def test_complete_train_only_chain(tmp_path, last):
    evidence = candidate(last)
    scope = training_scope.from_evidence(evidence)
    source, names, settings = training_export(tmp_path, evidence)
    root = tmp_path/"snapshot"
    result = freeze.freeze(source, root, names, settings, training_only=True)
    assert not (root/"truth").exists() and not (root/"vault").exists()
    assert result == freeze.inspect(root, settings, training_only=True)
    catalog = schema.read(root/"catalog.json")
    jobs = pwm_training.build(**settings, views=root/"views", catalog=catalog, evidence=evidence)["jobs"]
    plan = pwm_training.proposal(ROOT, scope=scope)
    assert len(jobs) == len(plan["pair"]) * len(plan["goal"]["seeds"])
    assert plan["goal"]["train_ends"] == evidence["train_ends"]
    assert all(cfg["train"]["joint"] is (last > 15) for cfg in plan["pair"].values())
    assert all(j["role"] == "train" and j["backend"] == "npu" and
               j["view_sha256"] == [r["view_sha256"] for r in catalog["views"]] for j in jobs)
    metas = [PanelMeta.load(root/"views"/name, allow_view=True) for name in names]
    _check_anchors(metas, "drop_50", last > 15)
    with pytest.raises(TrainError, match="01 §2.1"):
        _check_anchors([], "drop_50", False)


@pytest.mark.parametrize("reason", ["角色", "名单", "重排", "冒名", "漏窗", "多窗", "改源"])
def test_reject_before_first_view(tmp_path, monkeypatch, reason):
    source, names, settings = training_export(tmp_path, candidate(16))
    path = Path(source["export"])/"catalog.json"
    catalog = schema.read(path)
    rows = catalog["views"]
    if reason == "角色":
        rows[-1]["role"] = "inference"
    elif reason == "名单":
        rows[-1]["eval_users_sha256"] = "a"*64
    elif reason == "重排":
        rows.reverse()
    elif reason == "冒名":
        rows[1]["anchor"] = "../W12"
    elif reason == "漏窗":
        rows.pop()
    elif reason == "多窗":
        rows.append(rows[0])
    else:
        catalog["evidence_sha256"] = "0"*64
    schema.save(path, catalog, replace=True)
    monkeypatch.setattr(freeze, "verify_view", lambda *a: pytest.fail("01§8：校验前已访问业务文件"))
    with pytest.raises(core.LaunchError):
        freeze.freeze(source, tmp_path/"snapshot", names, settings, training_only=True)


@pytest.mark.parametrize("factory", [pwm_pilot.cadence_proposal, pwm_pilot.weekalign_proposal,
                                     pwm_pilot.analog_proposal])
def test_return_entry_rejects_views_without_seven_daily_counts(tmp_path, factory):
    """01 §5：不把未声明日序列的公开视图降级为周级训练。"""
    evidence = candidate(15)
    source, names, _ = training_export(tmp_path, evidence)
    plan = pwm_pilot.for_training_windows(
        factory(ROOT/"recipes"), training_scope.from_evidence(evidence))
    recipe = tmp_path/"return.json"
    schema.save(recipe, plan["pair"][plan["goal"]["primary"]])
    with pytest.raises(ModelError, match="完整日序列"):
        train.main(["--panel", str(Path(source["export"])/"views"/names[0]), "--recipe", str(recipe),
                    "--seed", "17", "--out", str(tmp_path/"unexpected"), "--task", "drop_50", "--quiet"])


def test_nine_anchors_reach_real_training_entry(tmp_path):
    """实际调用 train，合成数据只验证训练入口、留出和逐窗记账。"""
    evidence = candidate()
    source, names, _ = training_export(tmp_path, evidence, with_days=True)
    plan = pwm_training.proposal(ROOT, scope=training_scope.from_evidence(evidence))
    args = []
    for name in names:
        args.extend(["--panel", str(Path(source["export"])/"views"/name)])
    held = set()
    # 保留日位、减半、片段检索和组查询的回归验证。等待对照须得到同一人群与留出。
    old = pwm_pilot.for_training_windows(pwm_pilot.weekalign_proposal(ROOT/"recipes"),
                                         training_scope.from_evidence(evidence))
    prior = pwm_pilot.for_training_windows(pwm_pilot.boundary_proposal(ROOT/"recipes"),
                                           training_scope.from_evidence(evidence))
    analog = pwm_pilot.for_training_windows(pwm_pilot.analog_proposal(ROOT/"recipes"),
                                            training_scope.from_evidence(evidence))
    query = pwm_pilot.for_training_windows(pwm_pilot.query_proposal(ROOT/"recipes"),
                                           training_scope.from_evidence(evidence))
    survival = pwm_pilot.for_training_windows(pwm_pilot.survival_proposal(ROOT/"recipes"),
                                               training_scope.from_evidence(evidence))
    previous = pwm_pilot.for_training_windows(pwm_pilot.next_supervised_proposal(ROOT/"recipes"),
                                               training_scope.from_evidence(evidence))
    assert plan == analog and plan["goal"]["primary"] == pwm_pilot.ANALOG_MAIN
    for source_plan, arm in [(old, pwm_pilot.ALIGN_MAIN), (prior, pwm_pilot.BOUNDARY_MAIN),
                             (previous, pwm_pilot.NEXT_MAIN), (query, "pwm_query_mean"),
                             (query, pwm_pilot.QUERY_MAIN), (survival, "pwm_wait_geometric"),
                             (survival, pwm_pilot.SURVIVAL_MAIN), (previous, pwm_pilot.NEXT_FACTORED),
                             (plan, "joint_E"), (plan, "joint_J"),
                             (plan, plan["goal"]["primary"])]:
        cfg = deepcopy(source_plan["pair"][arm])
        cfg["train"]["epochs"] = 1
        cfg["train"]["batch_size"] = 32
        path, out = tmp_path/(arm+".json"), tmp_path/arm
        schema.save(path, cfg)
        train.main([*args, "--recipe", str(path), "--seed", "17", "--out", str(out),
                    "--task", "drop_50", "--quiet"])
        report = schema.read(out/"train_report.json")
        assert [r["panel"] for r in report["anchors"]] == [evidence["dataset"]+"/"+name for name in names]
        assert report["training_order"] == ["shard"]*len(names)
        assert all(row.get("split") != "test" for row in report["data_usage"])
        assert report["training_population"]["rows"] == sum(a["n_train"] for a in report["anchors"])
        held.add(report["val_split"]["sha256"])
        if arm in (pwm_pilot.QUERY_MAIN, "pwm_query_mean"):
            # 03 §3、§5.1。对同一冻结配方比较两个入口的真实训练结果，防止默认值或运行路径漂移。
            from tools.algorithms import inspect
            from safetensors.torch import load_file
            wire = inspect(cfg, "drop_50")
            raw = dict(algorithm=dict(name="pwm_window", version=1),
                       model=dict(pwm_query=cfg["model"]["pwm_query"]), finetune=wire["finetune"])
            native = tmp_path / (arm + "-native")
            schema.save(tmp_path / (arm + "-native.json"), raw)
            train.main([*args, "--recipe", str(tmp_path / (arm + "-native.json")), "--seed", "17",
                        "--out", str(native), "--task", "drop_50", "--quiet"])
            second = schema.read(native / "train_report.json")
            for field in ("training_population", "training_order", "anchors", "val_split", "data_usage"):
                assert report[field] == second[field]
            left, right = (load_file(root / "model.safetensors") for root in (out, native))
            assert left.keys() == right.keys()
            for name in left:
                assert left[name].equal(right[name]), name
    # 04§3：四类树读完全相同的视图。这里用小树检查接口，不做算法选优。
    for row in _grid(ROOT/"recipes"):
        if row["recipe"]["leaves"] != 31:
            continue
        cfg = dict(row["recipe"], rounds=2, threads=1, min_data_in_leaf=2)
        path, out = tmp_path/(row["arm"]+".json"), tmp_path/row["arm"]
        schema.save(path, cfg)
        train.main([*args, "--recipe", str(path), "--seed", "17", "--out", str(out),
                    "--task", "drop_50", "--quiet"])
        tree = schema.read(out/"train_report.json")
        assert tree["training_population"] == report["training_population"]
        assert [r["view_sha256"] for r in tree["anchors"]] == [r["view_sha256"] for r in report["anchors"]]
        held.add(tree["val_split"]["sha256"])
    assert len(held) == 1


def test_legacy_approval_cannot_open_other_data():
    scope = training_scope.from_evidence(candidate())
    old = pwm_training.proposal(ROOT)
    b = {k+"_sha256": schema.digest(old[k]) for k in ("goal", "classes")}
    with pytest.raises(schema.Blocked, match="目标"):
        pwm_training.proposal(ROOT, b, scope=scope)
    spec = dict(schema_version=device_pool.INTAKE, template=dict(training_only=scope))
    assert service.training_only(spec)
    for swapped in (training_scope.PUBLIC, dict(scope, data=1), dict(scope, train_ends=[])):
        with pytest.raises(core.LaunchError):
            service.training_only(dict(spec, template=dict(training_only=swapped)))
    with pytest.raises(core.LaunchError):
        service.training_only(dict(spec, schema_version="m9-intake-v2"))


def reports():
    result = {}
    for index, (name, evidence) in enumerate(window_search.schedules(coverage())["choices"].items()):
        arms = [dict(arm=arm, seed=s, recipe_sha256=schema.digest(arm), receipt=schema.digest([name, s, arm]),
                     val_auc=0.6+0.01*index, val_ap=0.4+0.01*index)
                for arm in ("joint_E", "joint_J", "pwm_mean") for s in (17, 29, 43)]
        result[name] = dict(arms=arms, holdout_sha256="a"*64, evidence_sha256=schema.digest(evidence),
                            split="train_holdout", predictions=0, queries=0, promoted=False, registrable=False)
    return result


def test_feedback_promotes_no_incomplete_or_unpaired_result():
    items = reports()
    assert window_search.select(coverage(), {})["next_trial"] == "dense"
    assert window_search.select(coverage(), {"dense": items["dense"]})["selected"] is None
    assert window_search.select(coverage(), items)["selected"] == "disjoint_targets"
    items["disjoint_targets"]["arms"][-1]["val_ap"] = 0.2
    assert window_search.select(coverage(), items)["selected"] == "recent"
    items["recent"]["arms"][0]["val_auc"] = 0.5
    assert window_search.select(coverage(), items)["selected"] == "dense"
    for field, value in (("split", "test"), ("queries", 1), ("holdout_sha256", "e"*64),
                         ("arms", items["recent"]["arms"][:-1]), ("predictions", True)):
        edited = deepcopy(items)
        edited["recent"][field] = value
        with pytest.raises(schema.Blocked):
            window_search.select(coverage(), edited)


def _catalog(evidence):
    return dict(evidence_sha256=schema.digest(evidence), views=[
        dict(role="train", anchor=f"W{e}", feature_end=e, eval_users_sha256=None,
             view_sha256=schema.digest([evidence["dataset"], e])) for e in evidence["train_ends"]])


def _new_batch(previous, event, evidence, *, package=9, catalog=None):
    closing = _prior(previous, event)
    if catalog is None:
        catalog = _catalog(evidence)
    scope = training_scope.for_catalog(evidence, catalog)
    plan = pwm_training.proposal(ROOT, scope=scope)
    record = _record(closing)
    b, t = record["budget"], record["template"]
    b.update(goal_sha256=schema.digest(plan["goal"]), classes_sha256=schema.digest(plan["classes"]),
             family_sha256=device_pool.plan_family(plan), workload_sha256=device_pool.workload(plan))
    # 合成夹具应与签发端一致，按这批的任务数量预留，不能复用其他排布的模型数。
    t.update(training_only=scope, catalog_sha256=schema.digest(catalog), protected_version=str(package),
             protected_sha256=schema.digest(package), max_card_hours=device_pool.job_hours(plan, t["site"]["seconds"]))
    for w in record["workers"]:
        w["acceptance_sha256"] = campaign.station_hash(t, w)
    campaign.limits(record)
    return record, closing


def test_dense_and_disjoint_use_one_ledger_with_no_replays(tmp_path):
    directory = tmp_path.resolve()/"joint"
    directory.mkdir()
    old = _record(initial=True)
    first = apply(directory, old)
    batch, closing = _new_batch(old, first, candidate())
    second = apply(directory, batch, closing=closing)
    assert first["scope"]["family"] == second["scope"]["family"]
    assert second["prior"] == closing["totals"] and second["previous"] == schema.digest(first)
    other = window_search.schedules(coverage())["choices"]["disjoint_targets"]
    next_batch, closing = _new_batch(batch, second, other)
    third = apply(directory, next_batch, closing=closing)
    assert third["scope"]["data"] != second["scope"]["data"]
    assert third["workload_sha256"] != second["workload_sha256"]
    assert third["previous"] == schema.digest(second) and third["seq"] == 3
    new_domain = window_search.schedules(coverage(dataset="another_bridge"))["choices"]["dense"]
    next_domain, closing = _new_batch(next_batch, third, new_domain)
    fourth = apply(directory, next_domain, closing=closing)
    renamed, closing = _new_batch(next_domain, fourth, dict(candidate(), data_version="renamed"))
    with pytest.raises(core.LaunchError, match="同一训练方案"):
        apply(directory, renamed, closing=closing)
    assert schema.read(directory/"active") == fourth and not (directory/"5").exists()
    assert schema.read(directory/"1") == first


@pytest.mark.parametrize("issue", ["环境", "保护包回退", "同号换包", "换类", "改主机", "额度", "清账", "预留", "输入", "计数"])
def test_transition_rejects_unrelated_drift(tmp_path, issue):
    directory = tmp_path.resolve()/"joint"
    directory.mkdir()
    old = _record(initial=True)
    first = apply(directory, old)
    batch, closing = _new_batch(old, first, candidate())
    second = apply(directory, batch, closing=closing)
    record, closing = _new_batch(batch, second, candidate(24), package=8 if issue == "保护包回退" else 9)
    t, b = record["template"], record["budget"]
    if issue == "环境":
        t["env_id"] = "different"
    elif issue == "同号换包":
        t["protected_sha256"] = "7"*64
    elif issue == "换类":
        b["family_sha256"] = "8"*64
    elif issue == "改主机":
        record["workers"][0]["host"] = "other"
    elif issue == "额度":
        t["site"]["seconds"] += 1
    elif issue == "清账":
        closing["generation"] = "9"*64
    elif issue == "预留":
        closing["pending"] = 1
    elif issue == "输入":
        del t["training_only"]["inputs_sha256"]
    elif issue == "计数":
        b["prior_trials"] -= 1
    for w in record["workers"]:
        w["acceptance_sha256"] = campaign.station_hash(t, w)
    with pytest.raises(core.LaunchError):
        apply(directory, record, closing=closing)
    assert schema.read(directory/"active") == second


def test_public_input_bound_at_delivery(monkeypatch):
    evidence = candidate()
    catalog = _catalog(evidence)
    scope = training_scope.for_catalog(evidence, catalog)
    plan = pwm_training.proposal(ROOT, scope=scope)
    monkeypatch.setattr(device_pool, "installed", lambda *_: None)
    release = dict(test_only=False, env_id="c"*64, protected_sha256="d"*64)
    pin = device_pool.release_pin("b"*40, release, catalog, plan, 120)
    assert pin["goal_sha256"] == schema.digest(plan["goal"])
    catalog["views"][-1]["view_sha256"] = "1"*64
    with pytest.raises(core.LaunchError, match="视图"):
        device_pool.release_pin("b"*40, release, catalog, plan, 120)


@pytest.fixture
def export(tmp_path, monkeypatch):
    # 04§4：固定本例的配对家族，避免后续研究换主提案时无意改变历史检验。
    monkeypatch.setattr(pwm_pilot, "proposal", lambda code: pwm_pilot.refine_proposal(code/"recipes"))
    source, names, settings = training_export(tmp_path, candidate())
    return SimpleNamespace(source=source, names=names, options=settings)


def test_public_batch_reaches_paired_feedback(nodes, tmp_path, capsys):
    """03§4.2、04§4：合成双机走登记、领取、挂载请求、核账、已签反馈和下一次选窗。"""
    cpu = nodes[0]
    directory = tmp_path.resolve()/"device"/"joint"
    directory.mkdir(parents=True)
    old = _record()
    record, closing = _new_batch(old, apply(directory, old), candidate(), catalog=cpu.settings["catalog"])
    apply(directory, record, closing=closing)
    _bind_devices(nodes, record, directory)
    for node in nodes:
        node.training_scope = record["template"]["training_only"]
    total = len(cpu.tune["jobs"])
    with campaign.ledger(cpu, single=True) as (book, commit):
        commit()
        assert len(_wave(nodes, book, commit)) == 16
        assert len(_wave(nodes, book, commit)) == total-16
        dispatch._tick(cpu, book, commit)
        assert book["stop"] == "space_exhausted" and not book["pending"]
        assert len(book["done"]) == total and book["trials"] == 1600 + total and not book["queries"]
    closed = dispatch._close(cpu)
    assert closed["state"] == "closed" and not closed["training_authorized"]
    delivery = dispatch._message(cpu, "round-1")
    assert delivery == schema.read(cpu.paths["inbox"]/"round-1.json")
    from experiments.pwm.bridge_review import review
    outcome = review(ROOT, [delivery], training_scope=cpu.training_scope, refine=True)
    assert outcome["trials"] == total and not outcome["registrable"] and not outcome["promoted"]
    with pytest.raises(schema.Blocked):
        review(ROOT, [delivery], refine=True)
    with pytest.raises(schema.Blocked):
        review(ROOT, [delivery], training_scope=dict(cpu.training_scope, inputs_sha256="f"*64), refine=True)
    report = window_search.paired_report(delivery["packet"], delivery["summary"])
    assert len(report["arms"]) == total
    assert window_search.select(coverage(), {"dense": report})["next_trial"] == "disjoint_targets"
    source, feedback = tmp_path/"source.json", tmp_path/"feedback.json"
    schema.save(source, coverage())
    schema.save(feedback, {"dense": delivery})
    capsys.readouterr()
    base_args = ["--source", str(source), "--feedback", str(feedback), "--next"]
    window_search.main(base_args)
    original = capsys.readouterr().out
    assert schema.decode(original.encode()) == window_search.schedules(coverage())["choices"]["disjoint_targets"]
    # 预生成所有合法清单再回传。选择仍由相同的整批验证反馈驱动。
    pending = tmp_path / "pending"
    window_search.main(["--source", str(source), "--prepare-out", str(pending)])
    capsys.readouterr()
    window_search.main(base_args + ["--prepared", str(pending)])
    assert capsys.readouterr().out == original == (pending/"disjoint_targets.json").read_text()
    from rsi.memory import window_record
    memory = tmp_path / "memory.json"
    for _ in range(2):
        window_search.main(base_args + ["--memory-out", str(memory)])
        assert capsys.readouterr().out == original
    note = schema.read(memory)
    assert note == window_record(coverage(), {"dense": delivery})
    assert not note["registrable"] and not note["training_authorized"]
    assert note["decision"]["next_trial"] == "disjoint_targets" and note["decision"]["selected"] is None
    assert not ({"packet", "receipt", "budget_id", "population", "val_auc", "val_ap"} &
                set(re.findall(r'"([a-z_]+)":', memory.read_text())))
    entry, = note["entries"]
    assert entry["trials"] == total and entry["proposal"] == schema.digest(delivery["summary"]["proposal"])
    assert entry["evidence"] == schema.digest(delivery["packet"])
    assert all(len(pair[3]) == len(pair[4]) == 3 for pair in entry["pairs"])
    with pytest.raises(schema.Blocked, match="冻结内容冲突"):
        window_search.main(["--source", str(source), "--memory-out", str(memory)])
    assert schema.read(memory) == note
    with pytest.raises(schema.Blocked):
        window_search.deliveries(coverage(), {"dense": report})
    for issue in ("错图", "缺种子", "换留出", "换窗口", "查询", "晋级", "重放"):
        bad = deepcopy(delivery)
        packet, summary = bad["packet"], bad["summary"]
        if issue == "错图":
            summary["graph"] = "f"*64
        elif issue == "缺种子":
            packet["rows"].pop()
        elif issue == "换留出":
            packet["rows"][0]["holdout_sha256"] = "f"*64
        elif issue == "换窗口":
            summary["proposal"]["goal"]["train_ends"].pop()
        elif issue == "查询":
            packet["queries"] = 1
        elif issue == "晋级":
            bad["promoted"] = True
        else:
            packet["rows"][0]["fingerprint"] = packet["rows"][1]["fingerprint"]
        summary["feedback"] = schema.digest(packet)
        with pytest.raises(schema.Blocked):
            window_search.deliveries(coverage(), {"dense": bad})
        with pytest.raises(schema.Blocked):
            window_record(coverage(), {"dense": bad})


@pytest.mark.parametrize("last", [15, 23, 24])
def test_preparation_reuses_only_identical_files(tmp_path, capsys, last):
    source, out = tmp_path/"source", tmp_path/"out"
    data = coverage(last)
    schema.save(source, data)
    args = ["--source", str(source), "--next"]
    window_search.main(args+["--prepare-out", str(out)])
    launch = capsys.readouterr().out
    before = {p.name: (p.stat().st_mtime_ns, p.read_bytes()) for p in out.iterdir()}
    plans = window_search.schedules(data)
    index = schema.read(out/"index.json")
    assert not index["registrable"] and not index["training_authorized"]
    assert index["order"] == list(plans["choices"])
    assert index["source_sha256"] == schema.digest(data)
    assert len(before) == len(plans["choices"])+1
    for name, plan in plans["choices"].items():
        assert (out/(name+".json")).read_bytes() == schema.canonical(plan)+b"\n"
        assert index["choices"][name] == schema.digest(plan)
    window_search.main(args+["--prepare-out", str(out)])
    assert capsys.readouterr().out == launch
    assert before == {p.name: (p.stat().st_mtime_ns, p.read_bytes()) for p in out.iterdir()}
    window_search.main(args+["--prepared", str(out)])
    assert capsys.readouterr().out == launch == (out/"dense.json").read_text()


@pytest.mark.parametrize("issue", ["source", "population", "dataset", "extra", "swapped", "absent",
                                  "flag", "changed", "symlink", "alias", "incomplete"])
def test_preparation_rejects_stale_or_overwritten_choices(tmp_path, capsys, issue):
    src, dest = tmp_path/"source", tmp_path/"out"
    data = coverage()
    schema.save(src, data)
    args = ["--source", str(src), "--next"]
    window_search.main(args+["--prepare-out", str(dest)])
    capsys.readouterr()
    a, b, index = dest/"dense.json", dest/"recent.json", dest/"index.json"
    if issue == "source":
        schema.save(src, dict(data, source_sha256="c"*64), replace=True)
    if issue == "population":
        schema.save(src, dict(data, population_sha256="e"*64), replace=True)
    if issue == "dataset":
        schema.save(src, dict(data, dataset="other_bridge"), replace=True)
    if issue == "extra":
        schema.save(dest/"extra", {})
    if issue == "swapped":
        a.write_bytes(b.read_bytes())
    if issue == "absent":
        b.unlink()
    if issue == "flag":
        schema.save(index, dict(schema.read(index), training_authorized=True), replace=True)
    if issue == "changed":
        b.write_bytes(b.read_bytes()+b"\n")
    if issue == "symlink":
        tmp = tmp_path/"other"
        b.rename(tmp)
        b.symlink_to(tmp)
    if issue == "alias":
        alias = tmp_path/"alias"
        alias.symlink_to(dest, target_is_directory=True)
        dest = alias
    if issue == "incomplete":
        index.unlink()
    with pytest.raises(schema.Blocked):
        window_search.main(args+["--prepared", str(dest)])
    assert not capsys.readouterr().out
    if issue != "incomplete":
        with pytest.raises(schema.Blocked):
            window_search.main(args+["--prepare-out", str(dest)])
    else:
        window_search.main(args+["--prepare-out", str(dest)])
        assert index.exists()


def test_public_plans_bind_single_transfer_and_multi_window_memory_independently():
    """04 §4：在真正的公开入口核对计划、记忆和训练登记，禁止拿旧版摘要替换新问题。"""
    from tools import research_memory

    single = dict(route="pwm-public-v1", dataset="yambda_5b", task="drop_50",
                  train_ends=[19], evidence_sha256="1"*64, inputs_sha256="2"*64)
    multi = dict(single, train_ends=list(range(11, 20)), evidence_sha256="3"*64, inputs_sha256="4"*64)
    for scope, factory, trials in ((single, pwm_pilot.next_full_proposal, 18),
                                   (multi, pwm_pilot.analog_proposal, 24)):
        plan = pwm_training.proposal(ROOT, scope=scope)
        assert plan == pwm_pilot.for_training_windows(factory(ROOT/"recipes"), scope)
        assert len(plan["pair"]) * len(plan["goal"]["seeds"]) == trials
        original = pwm_pilot.for_training_windows(pwm_pilot.next_supervised_proposal(ROOT/"recipes"), scope)
        assert device_pool.plan_family(original) == device_pool.plan_family(plan)
        assert device_pool.workload(original) != device_pool.workload(plan)
        assert research_memory.proposed(ROOT, scope)["proposal"] == schema.digest(plan)
        assert research_memory.window_note(ROOT, scope, schema.digest(plan), [])["use"] == []
        with pytest.raises(ValueError):
            research_memory.window_note(ROOT, scope, schema.digest(original), [])
        old = dict(goal_sha256=schema.digest(original["goal"]), classes_sha256=schema.digest(original["classes"]))
        with pytest.raises(schema.Blocked, match="摘要|目标"):
            pwm_training.proposal(ROOT, old, scope=scope)
    assert pwm_training.proposal(ROOT) == pwm_pilot.next_supervised_proposal(ROOT/"recipes")
