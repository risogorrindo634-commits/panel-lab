"""01§8–10：独立合成 VK 周表，覆盖双任务迁移、隔离和来源混用反例。"""
import os

import numpy as np
import pytest

from adapters import panels, transfer_export, vk
from launcher import core, freeze, pwm_training, training_scope, transfer_jobs
from panel_io.hashing import keep_fraction
from panel_io.meta import PanelMeta
from rsi.schema import Blocked, file_hash, read, save
from test_m9_public_windows import ROOT, candidate


def sample(tmp_path, end=20):
    users = [f"u{i:010}" for i in range(5000)]
    users = [u for u in users if panels.split_of(u, "vk") == "train" and keep_fraction(u, .1, "ladder")]
    x = np.zeros((len(users), 25, len(vk.FIELDS)), dtype=np.float32)
    x[:, :, :3] = 8
    x[::2, end+1:, 2] = 0
    x[1::4, end+1:, 2] = 3
    plan = dict(candidate(24), dataset="vk_lsvd", train_ends=[end], available_at={str(end): end+4},
                transfer_percent=10, supervised_percent=1)
    root = tmp_path/"export"
    transfer_export.project([(users, x, None)], plan, dict(name="duration_clusters", max_period=11,
                                                          sha256="1"*64), root)
    frozen = tmp_path/"snapshot"
    frozen.mkdir()
    freeze._build({"export": root, "vault": tmp_path/"absent"}, frozen, [f"W{end}"], training_only=True)
    return frozen, read(frozen/"evidence.json"), read(frozen/"catalog.json")


def test_registered_vk_graph(tmp_path, monkeypatch):
    frozen, data, catalog = sample(tmp_path)
    scope = training_scope.for_catalog(data, catalog)
    graph = pwm_training.build(code=ROOT, round_id="vk", max_card_hours=120, evidence=data,
                               views=frozen/"views", catalog=catalog)
    assert not graph["comparisons"]
    assert {j["task_order"][0] for j in graph["jobs"]} == {"drop_50", "drop_75"}
    assert sum(j["role"] == "train" for j in graph["jobs"]) == 8
    assert sum(j["role"] == "predict" for j in graph["jobs"]) == 8
    assert {j["seed"] for j in graph["jobs"] if j["role"] == "train"} == {140}
    with pytest.raises(Blocked, match="配对种子"):
        transfer_jobs.extended(ROOT, scope, "paired_tree")
    # 04 §3。回放三种子原入口，保留原先的双任务及树网格验收。只切换测试用的索引。
    prior = read(ROOT/"recipes/transfer/next/finetune/research_next_history_aux_lr3e-5_4015b3b642.json")
    index = ROOT/"recipes/transfer_starts.json"
    monkeypatch.setattr(transfer_jobs, "read", lambda p: {"vk_lsvd": prior["study_sha256"]} if p == index else read(p))
    full = pwm_training.build(code=ROOT, round_id="vk-full", max_card_hours=120, evidence=data,
                              views=frozen/"views", catalog=catalog)
    assert not full["comparisons"] and {j["task_order"][0] for j in full["jobs"]} == {"drop_50", "drop_75"}
    assert sum(j["role"] == "train" for j in full["jobs"]) == 24
    # 04§3：同输入强树也要通过实际特征语义校验，不能只证明图上出现了 CPU 节点。
    from gbdt.control import Control
    extra = transfer_jobs.extended(ROOT, scope, "paired_tree")
    plan = pwm_training.proposal(ROOT, scope=extra)
    primary = PanelMeta.load(frozen/"views/W20/drop_50/train", allow_view=True)
    assert len(plan["classes"]["attached"]) == 8
    for arm in plan["classes"]["attached"]:
        Control.parse(plan["pair"][arm]).check_layout(primary, "drop_50")
    with pytest.raises(core.LaunchError):
        training_scope.public(dict(scope, dataset="yambda_5b"))
    with pytest.raises(core.LaunchError):
        training_scope.from_evidence(dict(data, train_ends=[15], available_at={"15": 24}))
    with pytest.raises(Blocked):
        transfer_jobs._inspect(frozen/"views", end=19)
    path = frozen/"views/W20/drop_50/train"
    meta = read(path/"meta.json")
    meta["fitted"][0]["max_period"] = 14
    save(path/"meta.json", meta, replace=True)
    with pytest.raises(ValueError, match="冻结坐标"):
        PanelMeta.load(path, allow_view=True)


def test_vk_transfer_and_inference(tmp_path):
    frozen, data, catalog = sample(tmp_path, 20)
    scope = training_scope.for_catalog(data, catalog)
    assert len(transfer_jobs._inspect(frozen/"views", scope["transfer"], 20, "vk_lsvd")) == 4
    with pytest.raises(core.LaunchError):
        training_scope.from_evidence(dict(data, training_cutoff=23))
    key = tmp_path/"key"
    key.write_bytes(os.urandom(32))
    key.chmod(0o600)
    shared = read(ROOT/"doc/algorithms/recipes/next.json")
    shared["pretrain"]["objective"] = "events"
    shared["model"]["event_token"] = True
    parent = tmp_path/"drop_50"
    for task in ("drop_50", "drop_75"):
        recipe = dict(shared, checkpoint=dict(export=True))
        if task != "drop_50":
            recipe.pop("pretrain")
            recipe.update(finetune=dict(shared["finetune"], initialization="checkpoint"),
                          checkpoint=dict(source_sha256=file_hash(parent/"access_log.json"),
                                          source_task="drop_50", recipient=task))
        cfg = tmp_path/(task+".json")
        save(cfg, recipe)
        root = frozen/"views/W20"/task
        request = dict(task=task, key=key, registry=tmp_path/"registry", extra_args=["--quiet"])
        req = core.LaunchRequest(role="train", panels=[root/"train"], seed=17, out=tmp_path/task,
                                 recipe=cfg, init=None if task == "drop_50" else parent, **request)
        log = core.launch(req)
        assert log["exit_code"] == 0 and core.verify_access_log(req.out, key.read_bytes(), req.registry) == log
        report = read(req.out/"train_report.json")
        assert ("pretraining" in report) == (task == "drop_50")
        pred = core.LaunchRequest(role="predict", panels=[root/"inference"], model=req.out,
                                  out=tmp_path/(task+"-predict"), **request)
        log = core.launch(pred)
        assert log["exit_code"] == 0 and core.verify_access_log(pred.out, key.read_bytes(), pred.registry) == log
        assert not any(m["reads"].startswith("labels") for m in log["mounts"])


@pytest.mark.parametrize("workers", [False, True, 0, -1, 1.5, "2"])
def test_invalid_workers_before_access(workers):
    from panel_io.meta import MetaError
    with pytest.raises(MetaError, match="并行度"):
        transfer_export.prepare(trust=None, inputs=None, source=None, plan=None, output=None, workers=workers)


def test_vk_parallel_matches_sequential(tmp_path):
    """01§9–10。不同并行度必须逐用户、逐周、逐列一致，且冻结坐标相同。"""
    from adapters import training_export
    from test_public_training_export import raw_files

    weeks = raw_files(tmp_path)
    files = {str(i): path for i, path in weeks.items()}
    files.update(items=tmp_path/"items.parquet", users=tmp_path/"users.parquet")
    recorded = dict(dataset="vk_lsvd", complete_weeks=list(weeks))

    def collect(workers):
        scratch = tmp_path/str(workers)
        scratch.mkdir()
        stream, fitted = training_export.training_stream(recorded, files, scratch, workers)
        return list(stream), fitted

    serial, reference = collect(1)
    parallel, fitted = collect(4)
    assert parallel and fitted == reference
    for (ids, x, detail), (other_ids, y, other_detail) in zip(serial, parallel, strict=True):
        assert detail is other_detail is None
        np.testing.assert_array_equal(ids, other_ids)
        np.testing.assert_array_equal(x, y)
