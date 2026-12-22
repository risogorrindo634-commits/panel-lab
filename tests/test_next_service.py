"""00 §5.2、03 §1.1、§4。独立工作区的执行端适配反例，无真实数据或业务回执。"""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from launcher import campaign, core, device_pool, dispatch, history_training, pwm_training, round_jobs, training_scope
from rsi import pwm_pilot, schema, window_controls
# 全部派发夹具均为隔离合成环境，不运行 NPU 或回传生产服务。
from test_independent_service import case
from test_m9_campaign import worker
from test_m9_device_pool import _bind_devices, _record
from test_m9_pool_scheduler import pool
from test_m9_public_windows import _new_batch, candidate, training_export
from test_m9_pwm_training import _report, _wave, nodes
from test_m9_window_controls import _batch, _source
from tools import research_memory
from tools.mandate import apply


ROOT = Path(__file__).resolve().parents[1]
SCOPE = dict(route="pwm-public-v1", dataset="yambda_5b", task="drop_50", train_ends=[19],
             evidence_sha256="f"*64, inputs_sha256="d"*64)


def _plan():
    return pwm_training.proposal(ROOT, scope=SCOPE)


def test_default_single_window_matches_plan_and_memory():
    plan = _plan()
    expected = pwm_pilot.for_training_windows(pwm_pilot.next_full_proposal(ROOT/"recipes"), SCOPE)
    assert plan == expected and plan["goal"]["primary"] == pwm_pilot.FULL
    assert history_training.profiles(plan) == {pwm_pilot.FULL, pwm_pilot.INITIALIZED, pwm_pilot.RANDOM}
    previous = pwm_pilot.for_training_windows(pwm_pilot.next_supervised_proposal(ROOT/"recipes"), SCOPE)
    assert device_pool.plan_family(previous) == device_pool.plan_family(plan)
    assert device_pool.workload(previous) != device_pool.workload(plan)
    assert device_pool.job_hours(plan, 7199) == 36
    note = research_memory.window_note(ROOT, SCOPE, schema.digest(plan), [])
    assert note["use"] == []
    with pytest.raises(ValueError):
        research_memory.window_note(ROOT, SCOPE, schema.digest(previous), [])
    with pytest.raises(schema.Blocked, match="旧限额"):
        pwm_training.proposal(ROOT, dict(goal_sha256=schema.digest(plan["goal"]),
                                         classes_sha256=schema.digest(plan["classes"])), scope=SCOPE)
    # 原始五窗和其他多窗不获得两阶段执行能力。
    for scope in (training_scope.LEGACY, dict(SCOPE, train_ends=[18, 19])):
        older = pwm_training.proposal(ROOT, scope=scope)
        assert not history_training.profiles(older)
        assert all(not c["train"].get("pretrain_epochs") for c in older["pair"].values())


@pytest.mark.parametrize("issue", [
    "旧路线", "扩大窗口", "改任务", "标签", "新种子", "允许晋级", "测试查询", "冒名", "去对照", "额外组",
    "改读序", "改学习率", "改遮蔽", "改辅助", "换骨干", "改预训练轮数", "改冻结", "额外输入", "隐藏预训练",
])
def test_no_widening_via_new_recipe(issue):
    plan = _plan()
    goal, pair = plan["goal"], plan["pair"]
    fresh = pair[pwm_pilot.FULL]
    if issue == "旧路线":
        goal["route"] = training_scope.LEGACY
    elif issue == "扩大窗口":
        goal["train_ends"] = [18, 19]
    elif issue == "改任务":
        goal["task"] = "other"
    elif issue == "标签":
        goal["labels"] = "test"
    elif issue == "新种子":
        goal["seeds"].append(75)
    elif issue == "允许晋级":
        goal["promoted"] = True
    elif issue == "测试查询":
        goal["test_queries"] = 1
    elif issue == "冒名":
        fresh["name"] = pwm_pilot.NEXT_MAIN
    elif issue == "去对照":
        del pair[pwm_pilot.INITIALIZED]
    elif issue == "额外组":
        pair["more"] = fresh
    elif issue == "改读序":
        fresh["train"]["stream_order"] = "global"
    elif issue == "改学习率":
        fresh["train"]["pretrain_lr"] = .001
    elif issue == "改遮蔽":
        fresh["train"]["mask"] = .5
    elif issue == "改辅助":
        pair[pwm_pilot.INITIALIZED]["train"]["history_aux"] = .1
    elif issue == "换骨干":
        fresh["model"]["pwm"] = "local"
    elif issue == "改预训练轮数":
        fresh["train"]["pretrain_epochs"] = True
    elif issue == "改冻结":
        pair[pwm_pilot.RANDOM]["train"]["freeze_epochs"] = 0
    elif issue == "额外输入":
        fresh["train"]["pretrain_panel"] = "unknown"
    else:
        plan = pwm_pilot.next_supervised_proposal(ROOT/"recipes")
        for row in plan["pair"].values():
            row["train"]["pretrain_epochs"] = 2
    with pytest.raises(core.LaunchError):
        device_pool.plan_family(plan)


def test_exact_single_design_owns_both_control_requests():
    source = dict(_source(23), dataset="yambda_5b")
    delivery = _batch(source, "capacity", factory=pwm_pilot.next_full_proposal)
    goal = delivery["summary"]["proposal"]["goal"]
    scope = {k: goal[k] for k in SCOPE}
    result = window_controls.single(ROOT, source, scope, {"single_next_full": delivery}, design="next_full")
    assert not result["registrable"] and not result["training_authorized"] and not result["selection_eligible"]
    assert result["primary"] == pwm_pilot.FULL and len(set(result["requests"].values())) == 2
    with pytest.raises(schema.Blocked, match="事前提案"):
        window_controls.single(ROOT, source, scope, {"single_next_full": _batch(
            source, "capacity", factory=pwm_pilot.next_supervised_proposal)}, design="next_full")


@pytest.fixture(scope="module")
def report(tmp_path_factory):
    """从真正的 train 入口取得开发报告，测试配方缩小批量和轮次，不伪装为执行回执。"""
    torch = pytest.importorskip("torch")
    import train

    root = tmp_path_factory.mktemp("history")
    source, anchors, _ = training_export(root, candidate(15))
    panel = Path(source["export"])/"views"/anchors[0]
    scope = training_scope.from_evidence(candidate(15))
    plan = pwm_training.proposal(ROOT, scope=scope)
    config = deepcopy(plan["pair"][pwm_pilot.FULL])
    config["train"].update(batch_size=16, epochs=2)
    spec = root/"recipe.json"
    schema.save(spec, config)
    prev = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        train.main(["--task", "drop_50", "--seed", "17", "--panel", str(panel),
                    "--recipe", str(spec), "--out", str(root/"model"), "--quiet"])
    finally:
        torch.set_num_threads(prev)
    actual = schema.read(root/"model"/"train_report.json")
    return actual, dict(arm=pwm_pilot.FULL), config["train"], plan["goal"]


def test_real_history_report_passes(report):
    history_training.verify(*report)


@pytest.mark.parametrize("issue", [
    "读取标签", "未来", "其他窗口", "换用户", "留出混入", "缺轮", "未更新", "分母", "重复", "读序",
    "额外语料", "提前解冻", "微调遮蔽", "丢失辅助", "继承", "修改损失", "空轮", "换截止", "越界分母",
])
def test_bad_history_cannot_reach_feedback(report, issue):
    actual, job, train, goal = deepcopy(report)
    pre = actual["pretraining"]
    first = pre["epochs"][0]
    last = actual["epochs"][-1]["next_stage"]
    if issue == "读取标签":
        actual["data_usage"][-1]["reads"] = "labels:drop_50"
    elif issue == "未来":
        pre["cutoff"] += 1
    elif issue == "其他窗口":
        goal["train_ends"][0] += 1
    elif issue == "换用户":
        pre["sha256"] = "0"*64
    elif issue == "留出混入":
        pre["sha256"] = actual["val_split"]["sha256"]
    elif issue == "缺轮":
        pre["epochs"].pop()
    elif issue == "未更新":
        first["updates"] = 0
    elif issue == "分母":
        first["counts"]["V2"] += 1
    elif issue == "重复":
        pre["epochs"][1]["epoch"] = 1
    elif issue == "读序":
        pre["order"] = "8"*64
    elif issue == "额外语料":
        actual["pretrain_panels"].append("other/W0")
    elif issue == "提前解冻":
        actual["epochs"][0]["next_stage"]["frozen"] = False
    elif issue == "微调遮蔽":
        last["auxiliary"]["counts"]["C"] = 1
    elif issue == "丢失辅助":
        last["auxiliary"] = None
    elif issue == "继承":
        actual["init"] = "hidden"
    elif issue == "修改损失":
        first["loss"] += .1
    elif issue == "空轮":
        first["steps"] = 0
    elif issue == "换截止":
        actual["data_usage"][-1]["cutoff"] += 1
    else:
        first["counts"]["V1"] = 2**30
    with pytest.raises(schema.Blocked):
        history_training.verify(actual, job, train, goal)


def test_history_does_not_enter_capacity_or_mixed_layout_review():
    from rsi import window_capacity

    source = _source(24)
    packet = _batch(source, "capacity", factory=pwm_pilot.next_full_proposal)
    with pytest.raises(schema.Blocked):
        window_capacity.review(ROOT, source, {"capacity": packet})
    job = packet["summary"]["proposal"]["goal"]
    scope = {k: job[k] for k in SCOPE}
    single = pwm_training.proposal(ROOT, scope=scope)
    other = dict(scope, train_ends=[19, 20])
    multi = pwm_training.proposal(ROOT, scope=other)
    prior = pwm_pilot.for_training_windows(pwm_pilot.next_supervised_proposal(ROOT/"recipes"), other)
    assert single["goal"]["primary"] == pwm_pilot.FULL and multi["goal"]["primary"] == pwm_pilot.ANALOG_MAIN
    assert not history_training.profiles(multi)
    assert device_pool.plan_family(single) == device_pool.plan_family(multi) == device_pool.plan_family(prior)
    for key in ("joint_E", "joint_J", pwm_pilot.NEXT_MAIN):
        old = prior["pair"][key]
        assert single["pair"][key] == dict(old, train=dict(old["train"], joint=False))
        if key != pwm_pilot.NEXT_MAIN:
            assert multi["pair"][key] == old


@pytest.fixture
def export(tmp_path):
    source, names, settings = training_export(tmp_path, candidate(15))
    return SimpleNamespace(source=source, names=names, options=settings)


def _sample_report(job, goal):
    """固定小数只测试字段绑定与核账。真实入口产生的报告另由上面的夹具检验。"""
    end, = goal["train_ends"]
    panel = goal["dataset"] + "/W" + str(end)
    report = _report(job, ends=[end])
    report["panels"] = [panel]
    report["anchors"][0]["panel"] = panel
    report["model"]["n_tokens"] = 8
    report["data_usage"] = [dict(dataset=goal["dataset"], panel=panel, use="finetune", reads="labels:drop_50",
                                 split="train", cutoff=end+4),
                            dict(dataset=goal["dataset"], panel=panel, use="norm_stats", reads="features", cutoff=end)]
    if job["arm"] not in history_training.STAGED:
        return report
    for i, row in enumerate(report["epochs"]):
        row["next_stage"] = dict(frozen=i == 0, auxiliary=None)
    if job["arm"] == pwm_pilot.RANDOM:
        return report
    report["model"]["n_params"] += 10
    report["data_usage"].append(dict(report["data_usage"][-1], use="pretrain"))
    order = schema.digest(["pretrain", job["seed"]])
    report["pretrain_panels"] = [panel]
    report["ledger"] = dict(reads=[dict(panel=panel, use="pretrain", split=None, reads="features", n_users=690,
                                       order_fingerprint=order)])
    def terms(masked):
        value = int(masked)
        return dict(steps=2, counts=dict(V1=90, V2=80, C=value*10),
                    losses=dict(V1=1, V2=1, C=value), loss=1.5+.5*value)
    report["pretraining"] = dict(
        panel=panel, cutoff=end, n_train=690, sha256="a"*64, order=order,
        mask_probability=.15, sigma=.75, weights={"V1": 1., "V2": .5, "C": .5},
        epochs=[dict(epoch=i, updates=2, seconds=1, **terms(True)) for i in (1, 2)])
    if job["arm"] == pwm_pilot.FULL:
        for row in report["epochs"][1:]:
            row["next_stage"]["auxiliary"] = terms(False)
    return report


def test_synthetic_two_host_queue_closes_without_extra_budget_or_queries(nodes, tmp_path, monkeypatch):
    from experiments.pwm.bridge_review import review

    cpu = nodes[0]
    root = tmp_path.resolve()/"device"/"joint"
    root.mkdir(parents=True)
    prior = _record()
    batch, closing = _new_batch(prior, apply(root, prior), candidate(15), package=10,
                                catalog=cpu.settings["catalog"])
    apply(root, batch, closing=closing)
    _bind_devices(nodes, batch, root)
    for node in nodes:
        node.training_scope = batch["template"]["training_only"]
    proposal = pwm_training.proposal(ROOT, scope=cpu.training_scope)
    def inspect(ctx, job):
        return ctx.logs[job["fingerprint"]], _sample_report(job, proposal["goal"])
    monkeypatch.setattr(round_jobs, "inspect", inspect)
    with campaign.ledger(cpu, single=True) as (book, commit):
        commit()
        first = _wave(nodes, book, commit)
        assert len(first) == 16 and first.count(pwm_pilot.FULL) == 3
        assert len(_wave(nodes, book, commit)) == 2
        dispatch._tick(cpu, book, commit)
        assert book["stop"] == "space_exhausted" and not book["pending"] and not book["queries"]
        assert len(book["done"]) == 18 and book["trials"] == batch["budget"]["prior_trials"] + 18
    assert dispatch._close(cpu)["state"] == "closed"
    delivery = dispatch._message(cpu, "round-1")
    result = review(ROOT, [delivery], training_scope=cpu.training_scope, next_full=True)
    assert result["trials"] == 18 and not result["registrable"]
    assert set(result["paired"]) == set(proposal["classes"]["contrasts"])
    assert result["next_full_decision"]["training_authorized"] is False
    with pytest.raises(schema.Blocked):
        review(ROOT, [delivery], training_scope=cpu.training_scope, next_supervised=True)
