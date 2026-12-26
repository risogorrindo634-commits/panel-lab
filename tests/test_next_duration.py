"""03 §4、04 §4。用合成首窗核对实际冻结的轮数研究，不能把搜索候选当成已派发任务。"""
from copy import deepcopy
from pathlib import Path

import pytest

from launcher import device_pool, research_plan, transfer_jobs
from rsi import research, schema
from test_yambda_transfer import prepare

ROOT = Path(__file__).resolve().parents[1]


def test_finetune_duration_pairs(tmp_path, monkeypatch):
    """04 §4。固定微调学习率，只改变训练轮数。每个种子只预训练一次。"""
    from launcher import research_link
    from model.config import parse_recipe
    from model.pipeline import rate
    from rsi import decisions, experience

    frozen = schema.read(ROOT/"recipes/research_next_epochs_lr3e-5.json")
    assert research_link.select(ROOT, frozen["study_sha256"]) == frozen
    study = frozen["study"]
    assert study["data"]["anchors"] == [15] and study["data"]["available_at"] == [19]
    assert study["data"]["tasks"] == list(transfer_jobs.TASKS)
    assert study["seeds"] == [140, 141, 142] and study["matching"] is None
    assert study["search"] == {"finetune.epochs": [4, 10]}
    assert decisions.rule(study)["tasks"] == ["drop_50"]
    assert len(list(experience.comparisons(study))) == 9
    assert research.compile_plan(ROOT, study)["frozen"] == frozen

    # 合成夹具只有 W11。仅在测试里平移窗口，不改变部署时的起始研究。
    smoke = research.compile_plan(ROOT, research.window_replica(study, 11))["frozen"]
    monkeypatch.setattr(transfer_jobs, "_recipe", lambda code: smoke)
    ctx, plan = prepare(tmp_path)
    jobs = ctx.tune["jobs"]
    assert len(jobs) == len({j["fingerprint"] for j in jobs}) == 72
    assert plan["goal"]["test_queries"] == 0 and not ctx.tune["comparisons"]
    train = {(j["arm"], j["seed"]): j for j in jobs if j["role"] == "train"}
    assert len(train) == 36
    primary = "candidate-drop_50"
    for job, predict in zip(jobs[::2], jobs[1::2], strict=True):
        assert predict["role"] == "predict" and predict["model"] == job["fingerprint"]
        arm, seed = job["arm"], job["seed"]
        branch = plan["classes"]["nodes"][arm]["arm"]
        recipe = ctx.pair[arm]
        cfg = parse_recipe(research.placeholder(recipe), path=None, tasks=tuple(job["task_order"]))
        ft = cfg.settings.finetune
        assert ft.epochs == (4 if branch in ("candidate", "random") else 10)
        assert ft.freeze_epochs == 1 and ft.history_aux == 0
        assert [rate(ft, epoch) for epoch in range(1, ft.epochs+1)] == [3e-5]*ft.epochs
        assert recipe["pretrain"]["enabled"] == (arm == primary)
        if arm == primary:
            assert job["model"] is None and recipe["pretrain"]["epochs"] == 10
            assert recipe["pretrain"]["scheduler"] == "warmup_hold_decay"
        elif branch in ("random", "untrained"):
            assert job["model"] is None and ft.initialization == "random"
        else:
            assert job["model"] == train[primary, seed]["fingerprint"]
            assert ft.initialization == "checkpoint"

    # 轮数不等，在相同人群和批量下不能声称更新次数相同。
    bad = dict(study, matching=dict(axis="updates", tolerance=0))
    with pytest.raises(schema.Blocked, match="相等更新步数"):
        research.register(bad)


def test_duration_graph(tmp_path, monkeypatch):
    # 04 §4：用独立旧题复算原研究图，生产配方可继续切换。
    study = schema.read(ROOT/"tests/fixtures/next/duration.json")
    original = research.compile_plan(ROOT, study)["frozen"]
    monkeypatch.setattr(transfer_jobs, "_recipe", lambda code: original)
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


def test_learning_rate_retest(tmp_path, monkeypatch):
    """04 §4。两档学习率共用预训练快照，各自具有相同学习率的随机初始化对照。"""
    # 04 §4：从历史安装索引复核原图，不依赖当前入口所选的研究方向。
    frozen = schema.read(ROOT/"recipes/transfer/next/finetune/research_next_finetune_lr3e-4_6837d195c7.json")
    monkeypatch.setattr(transfer_jobs, "_recipe", lambda code: frozen)
    study = frozen["study"]
    assert research.compile_plan(ROOT, study)["frozen"] == frozen
    assert study["factor"] == "finetune.lr" and not study["variants"]
    assert study["seeds"] == [128, 129, 130] and study["resources"]["cards"] == 16
    assert study["matching"] == {"axis": "updates", "tolerance": 0.}
    assert study["feedback"]["rule"]["tasks"] == study["data"]["tasks"] == list(transfer_jobs.TASKS)
    ctx, plan = prepare(tmp_path)
    jobs = ctx.tune["jobs"]
    assert plan["goal"]["test_queries"] == 0 and not ctx.tune["comparisons"]
    assert len({j["fingerprint"] for j in jobs}) == len(jobs) == 72
    train = {(j["arm"], j["seed"]): j for j in jobs if j["role"] == "train"}
    assert len(train) == 36
    for job, predict in zip(jobs[::2], jobs[1::2], strict=True):
        name, seed = job["arm"], job["seed"]
        assert predict["role"] == "predict" and predict["model"] == job["fingerprint"]
        recipe = ctx.pair[name]
        arm = plan["classes"]["nodes"][name]["arm"]
        assert recipe["finetune"]["lr"] == (.0003 if arm in ("candidate", "random") else .0001)
        assert recipe["finetune"]["epochs"] == 10
        if arm in ("random", "untrained"):
            assert job["model"] is None and recipe["finetune"]["initialization"] == "random"
            assert not recipe["pretrain"]["enabled"]
        elif name == "candidate-drop_50":
            assert job["model"] is None and recipe["pretrain"]["epochs"] == 5
            assert recipe["checkpoint"]["export"]
        else:
            assert job["model"] == train["candidate-drop_50", seed]["fingerprint"]
            assert recipe["finetune"]["initialization"] == "checkpoint"
