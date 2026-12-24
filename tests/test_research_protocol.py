"""00 §5.3、04 §4。真实迁移入口复算计划，数据用合成首窗。"""
from copy import deepcopy
from pathlib import Path
import subprocess
import sys
import pytest

from launcher import device_pool, research_plan, transfer_jobs
from rsi import research, schema
from test_yambda_transfer import prepare

ROOT = Path(__file__).resolve().parents[1]
STUDY = schema.read(ROOT/"doc/algorithms/multiscale-study.json")


def test_bind_real_service(tmp_path, monkeypatch):
    ctx, _ = prepare(tmp_path)
    frozen = research.compile_plan(ROOT, STUDY)["frozen"]
    monkeypatch.setattr(transfer_jobs, "_recipe", lambda code: frozen)
    plan = transfer_jobs.proposal(ROOT, ctx.training_scope)
    assert device_pool.plan_family(plan)
    hours = device_pool.job_hours(plan, 7200)
    assert hours == pytest.approx(36.005)
    graph = transfer_jobs.build(ROOT, "research", hours, ctx.paths["views"],
                                schema.read(ctx.paths["views"].parent/"catalog.json"), ctx.training_scope)
    jobs = graph["jobs"]
    assert len(jobs) == 18 and not graph["comparisons"]
    assert jobs[2]["model"] == jobs[4]["model"] == jobs[0]["fingerprint"]
    assert jobs[8]["model"] == jobs[6]["fingerprint"] and not jobs[12]["model"]
    assert device_pool.workload(plan)
    ctx.budget.update(goal_sha256=schema.digest(plan["goal"]), classes_sha256=schema.digest(plan["classes"]))
    ctx.paths["state"].mkdir()

    class Box:
        devices = 0

        def run(self, cmd, req, root):
            assert not req.panels and not req.recipe and not req.model
            return subprocess.run(cmd, cwd=req.out)

    research_plan.preflight(ctx, Box())
    ctx.tune, ctx.pair = graph, plan["pair"]
    ctx.permit["study_sha256"] = graph["study_sha256"]
    for i in (0, 6, 12):
        req = transfer_jobs.request(ctx, jobs[i])
        assert req.task == "drop_50" and req.formal and req.init is None
    frozen["source"] = "0"*64
    with pytest.raises(schema.Blocked):
        transfer_jobs.proposal(ROOT, ctx.training_scope)


@pytest.mark.parametrize("key,change", [
    ("resources", dict(trials=8)), ("resources", dict(seconds=43201)), ("resources", dict(card_hours=2)),
    ("resources", dict(cards=2)), ("stages", dict(inference=[])), ("data", dict(split="test")),
    ("data", dict(available_at=[14])), ("data", dict(granularity="event")),
    ("search", {"model.column_chunks":[2, 1]}),
    ("ablation", dict(finetune=dict(lr=.9))), ("question", dict(counterexample="")),
    ("search", {"model.backbone":["factored","unknown"]}),
])
def test_bad_study(key, change):
    doc = deepcopy(STUDY)
    doc[key].update(change)
    with pytest.raises(schema.Blocked):
        research.compile_plan(ROOT, doc)


def test_unsupported_scope_and_unregistered_algorithm(tmp_path):
    ctx, _ = prepare(tmp_path)
    frozen = research.compile_plan(ROOT, STUDY)["frozen"]
    for change in (dict(level="L5", seeds=[1,2,3], resources=dict(STUDY["resources"], trials=27, card_hours=111)),
                   dict(data=dict(STUDY["data"], dataset="other"))):
        bad = dict(STUDY, **change)
        with pytest.raises(schema.Blocked):
            research_plan.bind(ROOT, ctx.training_scope, dict(frozen, study=bad, study_sha256=schema.digest(bad)),
                               "family", transfer_jobs.TASKS)
    with pytest.raises(ValueError):
        research_plan.check_capabilities([["drop_50", dict(STUDY["recipe"], algorithm=dict(name="fake",version=1))]])


@pytest.mark.parametrize("fanout", [False, True])
def test_signed_research_graph(tmp_path, monkeypatch, fanout):
    """只模拟安装和设备。独立端逐请求实跑，核验访问记录、末轮和配对。"""
    from rsi import experience
    study = deepcopy(STUDY)
    if fanout:
        study["data"]["tasks"] = ["drop_75"]
        study.update(factor="finetune.lr", ablation={"finetune":{"lr":.0003}})
        study = research.register(study, [{"task":"drop_75", "finetune":{"strategy":"linear","freeze_epochs":2}}])
    event = signed_graph(tmp_path, monkeypatch, study)
    rows = event["packet"]["rows"]
    assert len(rows) == (12 if fanout else 18)
    result = experience.analyze(event)
    assert result["tier"]["promoted"] is False
    if fanout:
        assert sum(r["steps"] > 0 for r in rows if r["role"] == "train") == 1
        assert result["findings"][0]["factor"] == "finetune.lr"
        assert len({r["parent"] for r in rows if r["role"]=="train" and r["parent"]}) == 1


def signed_graph(tmp_path, monkeypatch, study, *, inbox=None):
    """复用合成签名图，允许另外在隔离副本验证已安装的交接文件。"""
    from types import SimpleNamespace
    from launcher import core, round_service
    ctx, _ = prepare(tmp_path)
    frozen = research.compile_plan(ROOT, study)["frozen"]
    if inbox:
        assert transfer_jobs._recipe(ROOT) == frozen
    else:
        monkeypatch.setattr(transfer_jobs, "_recipe", lambda code: frozen)
        inbox = tmp_path/"inbox"
    plan = transfer_jobs.proposal(ROOT, ctx.training_scope)
    ctx.tune = transfer_jobs.build(ROOT, "paired", device_pool.job_hours(plan,7200), ctx.paths["views"],
                                  schema.read(ctx.paths["views"].parent/"catalog.json"), ctx.training_scope)
    ctx.pair = plan["pair"]
    ctx.npu = "synthetic-cpu"
    ctx.permit["study_sha256"] = ctx.tune["study_sha256"]
    ctx.budget.update(goal_sha256=schema.digest(plan["goal"]), classes_sha256=schema.digest(plan["classes"]))
    monkeypatch.setattr(core.integrity, "require", lambda *a, **kw: SimpleNamespace(
        status="verified", env=SimpleNamespace(env_id="synthetic-test")))
    inbox.mkdir(parents=True)
    ctx.paths["inbox"] = inbox
    ctx.record["memory_bytes"] = 4096
    ctx.budget.update(budget_id="synthetic", prior_card_hours=0)
    ctx.permit["authorization_sha256"] = schema.digest(ctx.budget)
    registered = dict(graph=ctx.tune, proposal=plan, budget=ctx.budget)
    name = "register-" + ctx.tune["graph_sha256"]
    signature = round_service._signed(ctx, name, registered, exclusive=True)
    with pytest.raises(schema.Blocked, match="禁止重试"):
        round_service._signed(ctx, name, registered, exclusive=True)
    done = {}
    for job in ctx.tune["jobs"]:
        req = transfer_jobs.request(ctx,job)
        req.extra_args = ["--quiet"]
        assert core.launch(req)["exit_code"] == 0
        log = core.verify_access_log(req.out, core.read_key(req.key), req.registry)
        ctx.record["env_id"] = log["env_id"]
        key = job["fingerprint"]
        done[key] = dict(receipt=schema.digest(log), exit_code=0, cost=log["card_hours"])
        round_service._signed(ctx, "settled-"+key, log, exclusive=True)

    # 仅在站点核验设备时模拟单卡。访问签名和测量仍读取原始 CPU 报告。
    def device_report(path):
        data = schema.read(path)
        if path.name in ("predict_report.json", "train_report.json"):
            return dict(data, device="npu", memory=dict(peak_bytes=1024))
        return data

    measure = research_plan.measurements

    def measured(ctx, job, log, plan):
        result = measure(ctx, job, log, plan)
        assert result["parameters"] > 0 and result["peak_bytes"] is None
        assert bool(result["behavior"]) == ctx.pair[job["arm"]]["pretrain"]["enabled"]
        return dict(result, peak_bytes=1024, device="synthetic")

    monkeypatch.setattr(transfer_jobs, "read", device_report)
    monkeypatch.setattr(research_plan, "measurements", measured)
    monkeypatch.setattr(round_service, "_alive", lambda ctx: None)
    hours = sum(r["cost"] for r in done.values())
    book = dict(phase="pwm_train", history=[], pending={}, done=done, graph=ctx.tune, proposal=plan,
                registration=signature, hours=hours, round_hours=hours, queries=0,
                trials=ctx.budget["prior_trials"]+len(done)//2)
    with pytest.raises(schema.Blocked, match="费用"):
        transfer_jobs.publish(ctx, dict(book, hours=hours+1))
    key = next(iter(done))
    receipt = ctx.paths["state"]/("settled-"+key+".json")
    original = schema.read(receipt)
    schema.save(receipt, dict(original, signature="0"*64), replace=True)
    with pytest.raises(schema.Blocked, match="签名"):
        transfer_jobs.publish(ctx, book)
    assert not (inbox/"round-1.json").exists()
    schema.save(receipt, original, replace=True)
    transfer_jobs.publish(ctx, book)
    assert book["stop"] == "space_exhausted"
    return schema.read(inbox/"round-1.json")


def test_concurrency_requires_new_design(tmp_path, monkeypatch):
    single = research.register(STUDY)
    parallel = research.register(single, cards=4)
    assert single["resources"]["cards"] == STUDY["resources"]["cards"] == 1
    assert parallel["resources"] == dict(single["resources"], cards=4)
    assert single["registration"]["design"] != parallel["registration"]["design"]
    assert research.design(parallel) == research.design(single)
    assert research.register(parallel) == parallel
    for invalid in (True, 0, -1, 1.5, single["resources"]["trials"]+1):
        with pytest.raises(schema.Blocked):
            research.register(single, cards=invalid)
    parallel["resources"]["cards"] = 2
    with pytest.raises(schema.Blocked, match="登记后"):
        research.design(parallel)
    argv = ["research", "--code", str(ROOT), "--plan", str(ROOT/"doc/algorithms/multiscale-study.json"),
            "--out", str(tmp_path), "--cards", "4"]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(schema.Blocked, match="重新登记"):
        research.main()
    monkeypatch.setattr(sys, "argv", argv + ["--register"])
    research.main()
    assert schema.read(tmp_path/"study.json") == research.register(STUDY, cards=4)
    assert not schema.read(tmp_path/"matrix.json")["execution_authorized"]


def test_weekly_wall_limit_and_existing_registration(tmp_path, monkeypatch):
    """03 §4.1。放宽单次上限不延长旧计划，训练和独立推理分别预留。"""
    from launcher import core
    assert device_pool.WEEKLY_SECONDS == schema.WEEKLY_SECONDS == 43200
    ctx, _ = prepare(tmp_path)
    study = deepcopy(STUDY)
    for seconds in (7200, 43200):
        study["resources"]["seconds"] = seconds
        doc = research.register(study, study.get("variants", []))
        frozen = research.compile_plan(ROOT, doc)["frozen"]
        monkeypatch.setattr(transfer_jobs, "_recipe", lambda code: frozen)
        plan = transfer_jobs.proposal(ROOT, ctx.training_scope)
        assert device_pool.job_hours(plan, seconds) == pytest.approx(18 * (seconds + 1) / 3600)
        with pytest.raises(core.LaunchError):
            device_pool.job_hours(plan, seconds + 1)
    study["resources"]["seconds"] = 43201
    with pytest.raises(schema.Blocked):
        research.register(study, study.get("variants", []))
