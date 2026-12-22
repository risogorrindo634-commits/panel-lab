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
    ("resources", dict(trials=8)), ("resources", dict(seconds=7201)), ("resources", dict(card_hours=2)),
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


def test_signed_research_graph(tmp_path, monkeypatch):
    """只模拟安装和设备。按独立端的十八个请求实跑，核验每条访问记录、末轮和配对。"""
    from types import SimpleNamespace
    from launcher import core
    from rsi import experience, transfer_flow
    ctx, _ = prepare(tmp_path)
    frozen = research.compile_plan(ROOT, STUDY)["frozen"]
    monkeypatch.setattr(transfer_jobs, "_recipe", lambda code: frozen)
    plan = transfer_jobs.proposal(ROOT, ctx.training_scope)
    ctx.tune = transfer_jobs.build(ROOT, "paired", device_pool.job_hours(plan,7200), ctx.paths["views"],
                                  schema.read(ctx.paths["views"].parent/"catalog.json"), ctx.training_scope)
    ctx.pair = plan["pair"]
    ctx.npu = "synthetic-cpu"
    ctx.permit["study_sha256"] = ctx.tune["study_sha256"]
    ctx.budget.update(goal_sha256=schema.digest(plan["goal"]), classes_sha256=schema.digest(plan["classes"]))
    monkeypatch.setattr(core.integrity, "require", lambda *a, **kw: SimpleNamespace(
        status="verified", env=SimpleNamespace(env_id="synthetic-test")))
    logs = {}
    for job in ctx.tune["jobs"]:
        req = transfer_jobs.request(ctx,job)
        req.extra_args = ["--quiet"]
        assert core.launch(req)["exit_code"] == 0
        log = core.verify_access_log(req.out, core.read_key(req.key), req.registry)
        ctx.record["env_id"] = log["env_id"]
        parent = req.init or req.model
        source = schema.file_hash(parent/"access_log.json") if parent else None
        transfer_flow._verify(req.out, log, dict(task=req.task, role=req.role, seed=req.seed, source_sha256=source,
                             random_init=job["arm"].startswith("random-")), req.recipe, logs.get(job["model"]))
        logs[job["fingerprint"]] = log
        if req.role == "train":
            result = research_plan.measurements(ctx,job,log,plan)
            assert result["parameters"] > 0 and result["peak_bytes"] is None
            assert bool(result["behavior"]) == (req.init is None and not job["arm"].startswith("random-"))
    assert len(logs) == 18
