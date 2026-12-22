"""03 §4、04 §4。用合成首窗核对实际冻结的轮数研究，不能把搜索候选当成已派发任务。"""
from copy import deepcopy
from pathlib import Path

import pytest

from launcher import device_pool, research_plan, transfer_jobs
from rsi import research, schema
from test_yambda_transfer import prepare

ROOT = Path(__file__).resolve().parents[1]


def test_duration_graph(tmp_path):
    frozen = transfer_jobs._recipe(ROOT)
    study = frozen["study"]
    assert research.compile_plan(ROOT, study)["frozen"] == frozen
    ctx, plan = prepare(tmp_path)
    nodes = plan["classes"]["nodes"]
    rows = [(node["task"], research.placeholder(ctx.pair[name])) for name, node in nodes.items()]
    rows.extend((task, recipe) for task in study["data"]["tasks"] for recipe in research.search_recipes(study))
    research_plan.check_capabilities(rows, study["search"])
    assert study["factor"] == "pretrain.epochs" and study["search"]["pretrain.epochs"] == [5, 2, 7]
    assert study["data"]["tasks"] == list(transfer_jobs.TASKS)
    assert plan["goal"]["seeds"] == [17, 29, 43]
    assert plan["goal"]["test_queries"] == 0 and not ctx.tune["comparisons"]
    assert device_pool.job_hours(plan, 7199) == 132
    jobs = ctx.tune["jobs"]
    assert len({j["fingerprint"] for j in jobs}) == len(jobs) == 66
    train = {(j["arm"], j["seed"]): j for j in jobs if j["role"] == "train"}
    assert len(train) == 33
    for job, predict in zip(jobs[::2], jobs[1::2], strict=True):
        name, seed = job["arm"], job["seed"]
        assert predict["role"] == "predict" and predict["model"] == job["fingerprint"]
        assert predict["task_order"] == job["task_order"] == [nodes[name]["task"]]
        recipe = ctx.pair[name]
        assert recipe["finetune"]["epochs"] == 10
        arm = nodes[name]["arm"]
        assert recipe["finetune"]["lr"] == (.0003 if arm in ("variant0", "random0") else .0001)
        if arm.startswith("random"):
            assert job["model"] is None and recipe["finetune"]["initialization"] == "random"
            assert not recipe["pretrain"]["enabled"]
            continue
        origin = "ablation" if arm == "ablation" else "candidate"
        parent = origin + "-drop_50"
        if name == parent:
            assert job["model"] is None and recipe["checkpoint"]["export"]
            assert recipe["pretrain"]["epochs"] == (2 if origin == "ablation" else 5)
        else:
            assert job["model"] == train[parent, seed]["fingerprint"]
            assert not recipe["pretrain"]["enabled"] and recipe["finetune"]["initialization"] == "checkpoint"


def test_duration_registration():
    frozen = transfer_jobs._recipe(ROOT)
    study = deepcopy(frozen["study"])
    study["recipe"]["pretrain"]["epochs"] = 7
    with pytest.raises(schema.Blocked, match="登记后"):
        research.design(study)
    scope = dict(dataset="yambda_5b", train_ends=[11])
    with pytest.raises(schema.Blocked, match="漂移"):
        research_plan.bind(ROOT, scope, dict(frozen, source="0"*64), "family", transfer_jobs.TASKS)
    with pytest.raises(schema.Blocked, match="投影范围"):
        research_plan.bind(ROOT, dict(scope, train_ends=[13]), frozen, "family", transfer_jobs.TASKS)
