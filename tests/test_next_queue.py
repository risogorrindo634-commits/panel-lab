"""04 §4。起始计划要在编译、设备图和研究登记三处表达相同的研究范围。"""
import json
from copy import deepcopy
from pathlib import Path

import pytest

from launcher import graph_check, research_link, research_plan
from panel_io import taste
from rsi import graphs, research, schema

ROOT = Path(__file__).resolve().parents[1]
YAMBDA = ROOT / "recipes/next_transfer.json"
VK = ROOT / "recipes/transfer/next/finetune/research_next_history_aux_lr3e-5_08346cea86.json"


@pytest.mark.parametrize("path,parent,level,tasks,seeds,starts,epochs", [
    (YAMBDA, "research_next_epochs_lr3e-5.json", "L3", ["drop_50"], [140, 141, 142], 9, 84),
    (VK, "transfer/next/finetune/research_next_history_aux_lr3e-5_4015b3b642.json",
     "L2", ["drop_50", "drop_75"], [140], 5, 80),
])
def test_selected_network_workload(path, parent, level, tasks, seeds, starts, epochs):
    """03 §4。只缩小范围，实际任务按父链展开，不能把复用快照算成第二次预训练。"""
    original = schema.read(ROOT/"recipes"/parent)
    frozen = schema.read(path)
    assert research_link.select(ROOT, original["study_sha256"]) == original
    if path == VK:
        assert schema.read(ROOT/"recipes/transfer_starts.json")["vk_lsvd"] == frozen["study_sha256"]
    study = frozen["study"]
    for field in ("recipe", "ablation", "search", "factor", "baseline", "stages"):
        assert study[field] == original["study"][field]
    assert study["data"] == dict(original["study"]["data"], tasks=tasks)
    assert study["level"] == level and study["seeds"] == seeds
    assert study["feedback"]["rule"]["tasks"] == tasks
    data = study["data"]
    dataset = data["dataset"]
    views = taste.TRANSFER_PROFILES[dataset][1]
    scope = dict(dataset=dataset, train_ends=data["anchors"], transfer="preview")
    plan = research_plan.bind(ROOT, scope, frozen, "preview", views)
    hashes = [schema.digest(i) for i in range(2*len(views))]
    jobs = graphs.jobs(plan, "preview", hashes, views)
    graph_check.check(plan, jobs, "preview", hashes, views)
    assert not plan["goal"]["test_queries"] and not plan["goal"]["promoted"]
    report = research.preview(ROOT, path)
    assert report["cpu_tree_trainings"] == 0
    train = [j for j in jobs if j["role"] == "train"]
    count = 4*len(seeds)*len(tasks)
    assert report["network_trainings"] == report["predictions"] == len(train) == len(jobs)//2 == count
    assert report["initially_ready"] == sum(j["model"] is None for j in train) == starts
    assert report["checkpoint_reuses"] == count - starts
    assert report["pretraining_runs"] == len(seeds)
    assert report["pretraining_epochs"] == len(seeds)*10 and report["finetuning_epochs"] == epochs
    assert report["execution_authorized"] is False
    for seed in seeds:
        group = [j for j in train if j["seed"] == seed]
        sources = [j for j in group if plan["pair"][j["arm"]]["pretrain"]["enabled"]]
        assert len(sources) == 1 and sources[0]["arm"] == "candidate-drop_50"
        assert all(j["model"] == sources[0]["fingerprint"] for j in group if j["model"])
        assert {j["arm"] for j in group} == {
            arm+"-"+task for arm in ("candidate", "ablation", "random", "untrained") for task in tasks}
    with pytest.raises(schema.Blocked, match="漏臂"):
        graph_check.check(plan, jobs[:-1], "preview", hashes, views)


def test_g1_preview_uses_the_actual_cpu_grid(monkeypatch, capsys):
    """04 §3。按同一图的实编结果核对预览，树不领卡、不推理、不作为网络训练的父节点。"""
    args = ["rsi.research", "--code", str(ROOT), "--preview", str(YAMBDA), "--attach", "paired_tree"]
    monkeypatch.setattr("sys.argv", args)
    research.main()
    report = json.loads(capsys.readouterr().out)
    frozen = schema.read(YAMBDA)
    data = frozen["study"]["data"]
    tasks = taste.TRANSFER_PROFILES[data["dataset"]][1]
    scope = dict(dataset=data["dataset"], train_ends=data["anchors"], task="drop_50", transfer="preview")
    net = research_plan.bind(ROOT, scope, frozen, "preview", tasks)
    plan = graph_check.merge(net, graphs.extend(ROOT, scope, net, "paired_tree"))
    hashes = [schema.digest(i) for i in range(2*len(tasks))]
    jobs = graphs.jobs(plan, "preview", hashes, tasks)
    graph_check.check(plan, jobs, "preview", hashes, tasks)
    cpu = [j for j in jobs if j["backend"] == "cpu"]
    assert len(cpu) == report["cpu_tree_trainings"] == 24
    assert all(j["role"] == "train" and not j["model"] for j in cpu)
    assert {j["seed"] for j in cpu} == set(report["seeds"])
    assert report["network_trainings"] == report["predictions"] == 12
    assert len(jobs) == 48 and not report["execution_authorized"]
    assert "同输入强树" in frozen["study"]["question"]["hypothesis"]
    with pytest.raises(schema.Blocked, match="配对种子"):
        research.preview(ROOT, VK, attach="paired_tree")
    monkeypatch.setattr("sys.argv", ["rsi.research", "--code", str(ROOT), "--rebind", "--attach", "paired_tree"])
    with pytest.raises(schema.Blocked, match="仅在预览"):
        research.main()


@pytest.mark.parametrize("end", taste.TRANSFER_ENDS)
def test_primary_start_can_still_move_between_windows(end):
    doc = research.window_replica(schema.read(YAMBDA)["study"], end)
    assert research_link.select(ROOT, schema.digest(doc))["study"] == doc
    assert doc["data"]["available_at"] == [end+4] and doc["resources"]["trials"] == 12


def test_pilot_is_not_confirmation():
    """02 §6.1。初筛证据不自动满足复验要求，改级别也不行。"""
    study = schema.read(VK)["study"]
    with pytest.raises(schema.Blocked, match="多种子"):
        research.register(dict(study, level="L3"))
    with pytest.raises(schema.Blocked, match="登记后"):
        research.design(dict(study, seeds=[140, 141, 142]))


def test_preview_does_not_write_or_accept_stale_input(tmp_path, monkeypatch, capsys):
    raw = schema.read(YAMBDA)
    draft = tmp_path/"study.json"
    schema.save(draft, raw["study"])
    args = ["rsi.research", "--code", str(ROOT), "--preview", str(draft)]
    monkeypatch.setattr("sys.argv", args)
    research.main()
    assert json.loads(capsys.readouterr().out) == research.preview(ROOT, YAMBDA)
    for option in (["--out", str(tmp_path/"out")], ["--register"], ["--cards", "1"]):
        monkeypatch.setattr("sys.argv", args+option)
        with pytest.raises(schema.Blocked, match="预览"):
            research.main()
    assert list(tmp_path.iterdir()) == [draft] and schema.read(draft) == raw["study"]
    for key in ("source", "study_sha256"):
        bad = deepcopy(raw)
        bad[key] = "0"*64
        schema.save(draft, bad, replace=True)
        with pytest.raises(schema.Blocked, match="复算结果"):
            research.preview(ROOT, draft)
