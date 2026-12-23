"""01§8、03§1.1、§4.2：首窗训练内迁移。只使用合成周表。"""
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from adapters import first_round as first, panels, transfer_export
from launcher import core, device_pool, freeze, pwm_training, training_scope, transfer_jobs
from panel_io.hashing import keep_fraction
from rsi import transfer_flow
from rsi.schema import Blocked, digest, file_hash, read
from test_m9_public_windows import candidate

ROOT = Path(__file__).resolve().parents[1]


LEGACY = ROOT / "tests/fixtures/legacy"


@pytest.fixture
def legacy_recipe(monkeypatch):
    """固定早期三任务六节点回归样例，仍由生产解析器检查配方。"""
    reader = transfer_jobs._recipe
    monkeypatch.setattr(transfer_jobs, "_recipe", lambda code: reader(LEGACY))


def example(fraction=.01, lower=0.):
    groups = [[], []]
    for i in range(100000):
        u = f"u{i:010}"
        if panels.split_of(u) == "train" and keep_fraction(u, fraction, "ladder") and not keep_fraction(u, lower, "ladder"):
            g = groups[int(keep_fraction(u, .25, "val_split"))]
            if len(g) < 8:
                g.append(u)
        if min(map(len, groups)) == 8:
            break
    ids = np.array(sorted(groups[0] + groups[1]))
    base = np.zeros((len(ids), 16, len(first.yambda.FIELDS)), dtype=np.float32)
    detail = np.zeros((len(ids), 16, len(first.DETAILS)), dtype=np.float32)
    for group in groups:
        for j, u in enumerate(group):
            i = list(ids).index(u)
            detail[i, :12, 7:14] = 2
            detail[i, 12:, 7:14] = (0, 1, 2, 0)[j % 4]
            if j == 2:
                detail[i, 12:, 7:14] = [15, 0, 0, 0, 0, 0, 0]
            if j == 5:
                detail[i, 12:, 7:14] = [4, 0, 0, 0, 0, 0, 0]
    detail[:, :, :7] = detail[:, :, 7:14]
    base[:, :, :3] = detail[:, :, 7:14].sum(-1, keepdims=True)
    return ids, base, detail


def prepare(tmp_path):
    export = tmp_path / "export"
    evidence = dict(candidate(15), dataset="yambda_5b")
    transfer_export.project([example()], evidence, dict(name="item_context", max_period=11,
                            sha256="1"*64), export)
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    freeze._build({"export": export, "vault": tmp_path/"absent"}, snapshot, ["W11"], training_only=True)
    data, catalog = read(snapshot / "evidence.json"), read(snapshot / "catalog.json")
    scope = training_scope.for_catalog(data, catalog)
    graph = pwm_training.build(code=ROOT, round_id="flow", max_card_hours=12, evidence=data,
                               views=snapshot/"views", catalog=catalog)
    plan = pwm_training.proposal(ROOT, scope=scope)
    key = tmp_path / "key"
    key.write_bytes(os.urandom(32))
    key.chmod(0o600)
    budget = dict(policy=device_pool.POLICY, classes_sha256=digest(plan["classes"]),
                  goal_sha256=digest(plan["goal"]), prior_trials=4, prior_queries=0)
    return SimpleNamespace(paths=dict(code=ROOT, views=snapshot/"views", state=tmp_path/"state"),
                           training_scope=scope, pair=plan["pair"], budget=budget, judge=None, key=key,
                           training_only=True, device_scope=True, tune=graph, record={},
                           permit=dict(study_sha256=graph["study_sha256"])), plan


def test_graph(legacy_recipe, tmp_path):
    ctx, plan = prepare(tmp_path)
    jobs = ctx.tune["jobs"]
    assert len(jobs) == 6 and not ctx.tune["comparisons"]
    assert [j["model"] for j in jobs] == [None, jobs[0]["fingerprint"], jobs[0]["fingerprint"],
                                          jobs[2]["fingerprint"], jobs[0]["fingerprint"], jobs[4]["fingerprint"]]
    assert device_pool.job_hours(plan, 3599) == 6
    assert device_pool.plan_family(plan) == device_pool.plan_family(pwm_training.proposal(
        ROOT, scope={k:v for k,v in ctx.training_scope.items() if k != "transfer"}))
    with pytest.raises(Blocked):
        transfer_jobs.request(ctx, dict(jobs[0], arm="drop_75"))
    with pytest.raises(core.LaunchError):
        training_scope.public(dict(ctx.training_scope, dataset="other"))
    folder = ctx.paths["views"] / "W11" / "drop_50" / "inference"
    (folder/"labels.parquet").touch()
    with pytest.raises(Blocked):
        transfer_jobs._inspect(ctx.paths["views"])


def test_six_launches(legacy_recipe, tmp_path, monkeypatch):
    ctx, plan = prepare(tmp_path)
    # 合成验收只用开发身份。真实请求始终要求外网包和单卡沙箱。
    # 只模拟外网安装状态，不替换签名校验、视图、父记录、模型或预测。
    monkeypatch.setattr(core.integrity, "require", lambda *a, **kw: SimpleNamespace(
        status="verified", env=SimpleNamespace(env_id="synthetic-test")))
    logs = {}
    for job in ctx.tune["jobs"]:
        req = transfer_jobs.request(ctx, job)
        assert req.formal and "--require-npu" in req.extra_args
        req.extra_args = ["--quiet"]
        log = core.launch(req)
        assert log["exit_code"] == 0
        log = core.verify_access_log(req.out, core.read_key(req.key), req.registry)
        parent = req.init or req.model
        source = file_hash(parent / "access_log.json") if parent else None
        transfer_flow._verify(req.out, log, dict(task=req.task, role=req.role, seed=req.seed, source_sha256=source),
                              req.recipe, logs.get(job["model"]))
        logs[job["fingerprint"]] = log
        ctx.record["env_id"] = log["env_id"]
    assert len(logs) == 6


from launcher import campaign, dispatch, round_jobs
from tools.mandate import apply
from test_independent_service import case
from test_m9_campaign import worker
from test_m9_device_pool import _bind_devices, _record
from test_m9_pool_scheduler import pool
from test_m9_public_windows import _new_batch
from test_m9_pwm_training import nodes


@pytest.fixture
def export(tmp_path, request, monkeypatch):
    if getattr(request, "param", False):
        from launcher import research_plan
        from rsi import research
        study = read(ROOT/"doc/algorithms/multiscale-study.json")
        if type(request.param) is int:
            study = research.register(study, cards=request.param)
        frozen = research.compile_plan(ROOT, study)["frozen"]
        monkeypatch.setattr(transfer_jobs, "_recipe", lambda code: frozen)
        monkeypatch.setattr(research_plan, "measurements", lambda *args: {})
    else:
        request.getfixturevalue("legacy_recipe")
    folder = tmp_path / "frozen"
    transfer_export.project([example()], dict(candidate(15), dataset="yambda_5b"),
                            dict(name="item_context", max_period=11, sha256="1"*64), folder)
    return SimpleNamespace(source=dict(export=str(folder), truth=str(tmp_path/"absent1"),
                                       vault=str(tmp_path/"absent2")), names=["W11"],
                           options=dict(code=ROOT, round_id="handoff", max_card_hours=12))


@pytest.mark.parametrize("export,fail", [(False, False), (False, True), (True, False), (True, True),
                                          (2, False), (9, False)], indirect=["export"])
def test_metering(nodes, tmp_path, monkeypatch, fail, export):
    cpu = nodes[0]
    prior = _record()
    root = tmp_path.resolve()/"budget"/prior["budget"]["budget_id"]
    root.mkdir(parents=True)
    batch, closing = _new_batch(prior, apply(root, prior), cpu.settings["evidence"], package=15,
                                catalog=cpu.settings["catalog"])
    apply(root, batch, closing=closing)
    _bind_devices(nodes, batch, root)
    for node in nodes:
        node.training_scope = batch["template"]["training_only"]

    # 此处只验调度与核账。上面的实际启动器用例单独核验模型、签名及每路挂载。
    def execute(ctx, job, seconds):
        key = job["fingerprint"]
        assert key not in ctx.logs
        assert not job["model"] or ctx.logs[job["model"]]["exit_code"] == 0
        ctx.logs[key] = dict(task=job["arm"], role=job["role"], card_hours=.01, exit_code=1 if fail else 0)
        return ctx.logs[key]

    monkeypatch.setattr(round_jobs, "execute", execute)
    monkeypatch.setattr(transfer_jobs, "verify", lambda ctx, job, row: ctx.logs[job["fingerprint"]])
    with campaign.ledger(cpu, single=True) as (book, commit):
        commit()
        total = len(cpu.tune["jobs"])
        cap = book["proposal"]["goal"].get("resources", {}).get("cards", 16)
        waves = []
        while len(cpu.logs) < total:
            ready = sum(job["fingerprint"] not in cpu.logs and
                        (not job["model"] or job["model"] in cpu.logs) for job in cpu.tune["jobs"])
            count = min(cap, ready, len(nodes)-1)
            for node in nodes:
                node.ticket = dispatch._ready(node)
            dispatch._tick(cpu, book, commit)
            sent = 0
            for node in nodes:
                grant = dispatch._message(node, "grant-" + node.ticket)
                if grant:
                    dispatch._execute(node, node.ticket, grant)
                    sent += 1
            assert sent == count > 0
            waves.append(sent)
            if fail:
                break
        dispatch._tick(cpu, book, commit)
        if not fail:
            if total == 6:
                assert waves == [1, 3, 2]
            else:
                # 两个独立预训练源和三个随机初始化对照先发，接收方等来源结算。
                assert waves[0] == min(cap, 5) and sum(waves) == 18
        assert book["trials"] == batch["budget"]["prior_trials"] + (1 if fail else total//2)
        assert not book["pending"] and not book["queries"]
        assert book["hours"] == pytest.approx(batch["budget"]["prior_card_hours"] + (.01 if fail else total*.01))
        assert book["stop"] == ("failed" if fail else "space_exhausted")
    if not fail:
        assert dispatch._close(cpu)["state"] == "closed"
        packet = dispatch._message(cpu, "round-1")["packet"]
        assert packet["trials"] == packet["predictions"] == total//2 and not packet["registrable"]


def test_parent_only_attached_to_finetune(tmp_path):
    from launcher.sandbox import Sandbox
    tool = tmp_path / "tool"
    tool.write_bytes(b"test")
    site = dict(bwrap=str(tool), bwrap_sha256=file_hash(tool), runtime=[], env={}, dev="/dev", proc="/proc")
    sandbox = Sandbox(site, 0, 1, 1)
    req = SimpleNamespace(init=tmp_path / "upstream", role="train", model=None, recipe=None,
                          out=tmp_path / "result", panels=[])
    args = sandbox.command(["python"], req, ROOT)
    i = args.index(str(req.init))
    assert args[i-1:i+2] == ["--ro-bind", str(req.init), str(req.init)]
    req.role = "predict"
    with pytest.raises(core.LaunchError):
        sandbox.command([], req, ROOT)


def test_no_future_features_or_task_aliases(tmp_path):
    import pandas as pd
    ids, base, detail = example()
    for i in range(2):
        transfer_export.project([(ids, base, detail)], dict(candidate(15), dataset="yambda_5b"),
                                dict(name="item_context", max_period=11, sha256="1"*64), tmp_path/str(i))
        base[:, 12:] = base[::-1, 12:].copy()
        detail[:, 12:] = detail[::-1, 12:].copy()
    x = tmp_path / "0/views/W11"
    y = tmp_path / "1/views/W11"
    tasks = transfer_jobs.TASKS
    for task in tasks:
        for role in ("train", "inference"):
            path = Path(task)/role/transfer_jobs.FEATURE
            assert file_hash(x/path) == file_hash(y/path)
    vectors = [tuple(pd.read_parquet(x/task/"train/labels.parquet")[task]) for task in tasks]
    assert len(set(vectors)) == 3


def test_invalid_holdout_and_resealed_roster(legacy_recipe, tmp_path):
    import pandas as pd
    from panel_io.views import manifest
    from rsi.schema import save
    ctx, plan = prepare(tmp_path)
    path = ctx.paths["views"] / "W11/drop_days_50/inference"
    roster = path / "eval_users/drop_days_50.parquet"
    pd.read_parquet(roster).iloc[:-1].to_parquet(roster, index=False)
    save(path/"receipt.json", dict(read(path/"receipt.json"), files=manifest(path)), replace=True)
    with pytest.raises(Blocked, match="应评清单"):
        transfer_jobs._inspect(ctx.paths["views"])
    plan["classes"]["parent_family"] = "0"*64
    with pytest.raises(core.LaunchError):
        device_pool.plan_family(plan)


def test_routine_recipe_does_not_grant_permissions(tmp_path):
    from rsi.schema import save
    from tools.merge_scope import level

    name = "recipes/next_transfer.json"
    assert level(name) == "ordinary"
    path = tmp_path / name
    base = read(LEGACY / name)
    changed = dict(base, seed=29, finetune=dict(base["finetune"], epochs=4, lr=.0004))
    save(path, changed)
    assert transfer_jobs._recipe(tmp_path) == changed
    for bad in (dict(changed, test_queries=1), dict(changed, seed=True),
                dict(changed, finetune=dict(changed["finetune"], val_fraction=.1)),
                dict(changed, pretrain=dict(changed["pretrain"], enabled=False)),
                dict(changed, model=dict(changed["model"], init="outside"))):
        save(path, bad, replace=True)
        with pytest.raises(Blocked):
            transfer_jobs._recipe(tmp_path)


def test_last_epoch_precision(tmp_path):
    """04 §4。非六位小数在迁移报告中必须无损，普通周窗仍用原格式。"""
    from model.loop import EpochMetrics
    from panel_io.meta import PanelMeta
    from train import _epoch_rows

    ctx, _ = prepare(tmp_path)
    meta = PanelMeta.load(ctx.paths["views"] / "W11/drop_50/train", allow_view=True)
    first = EpochMetrics(1, 1., 1., 8, val_auc=1 / 3, val_ap=2 / 7)
    last = EpochMetrics(2, 1., 1., 8, val_auc=2 / 3, val_ap=0.5821428571428571)
    standard = [first.to_json(), last.to_json()]
    assert standard[-1]["val_ap"] != last.val_ap
    values = _epoch_rows([first, last], meta)
    assert values == [standard[0], dict(standard[-1], val_auc=last.val_auc, val_ap=last.val_ap)]
    ordinary = SimpleNamespace(contract_version=meta.contract_version, dataset=meta.dataset, anchor="weekly")
    assert _epoch_rows([first, last], ordinary) == standard
    assert _epoch_rows([EpochMetrics(1, 1., 1., 8)], meta)[0]["val_ap"] is None


@pytest.mark.parametrize("percent", [10, 100])
def test_larger_registered_transfer_population(tmp_path, percent):
    # 01 §8。三个嵌套人群仍先按训练哈希分离，外圈样本不能进入旧档。
    parts = [example(), example(.1, .01), example(1., .1)]
    ids, base, detail = [np.concatenate(a) for a in zip(*parts)]
    order = np.argsort(ids)
    stream = [(ids[order], base[order], detail[order])]
    fitted = dict(name="item_context", max_period=11, sha256="1"*64)
    raw = dict(candidate(15), dataset="yambda_5b")
    export = tmp_path/"export"
    transfer_export.project(stream, dict(raw, transfer_percent=percent), fitted, export)
    evidence, catalog = read(export/"coverage.json"), read(export/"catalog.json")
    scope = training_scope.for_catalog(evidence, catalog)
    mode = scope["transfer"]
    assert mode == transfer_export.layout.TRANSFER_SIZES[percent]
    assert training_scope.public(scope)
    transfer_jobs._inspect(export/"views", mode)
    assert pwm_training.proposal(ROOT, scope=scope)["classes"]["mode"] == mode
    with pytest.raises(Blocked, match="人群"):
        transfer_jobs._inspect(export/"views", training_scope.TRANSFER)
    small = tmp_path/"small"
    transfer_export.project(stream, raw, fitted, small)
    with pytest.raises(Blocked, match="上一档"):
        transfer_jobs._inspect(small/"views", mode)
    with pytest.raises(core.LaunchError):
        training_scope.public(dict(scope, transfer="unknown"))


@pytest.mark.parametrize("value", [True, 1., "10", 0, 11, 101, None])
def test_transfer_size_rejects_unknown(value):
    with pytest.raises(first.MetaError, match="比例"):
        transfer_export._selection({"transfer_percent": value})


@pytest.mark.parametrize("percent", [10, 100])
def test_expand_only_unlabelled_history(tmp_path, percent):
    import pandas as pd
    from panel_io.views import manifest
    from rsi.schema import save

    # 三层训练用户各含 8 名非留出和 8 名留出。扩大历史时外圈留出彻底排除。
    groups = [example(), example(.1, .01), example(1., .1)]
    ids, base, detail = [np.concatenate(a) for a in zip(*groups)]
    order = np.argsort(ids)
    raw = dict(candidate(15), dataset="yambda_5b")
    for name, spec in [("base", raw), ("wide", dict(raw, transfer_percent=percent, supervised_percent=1))]:
        transfer_export.project([(ids[order], base[order], detail[order])], spec,
                                dict(name="item_context", max_period=11, sha256="1"*64), tmp_path/name)
    root = tmp_path/"wide"
    scope = training_scope.for_catalog(read(root/"coverage.json"), read(root/"catalog.json"))
    transfer_jobs._inspect(root/"views", scope["transfer"])
    with pytest.raises(Blocked):
        transfer_jobs._inspect(root/"views", transfer_export.layout.TRANSFER_SIZES[percent])
    for task in transfer_jobs.TASKS:
        direct = tmp_path/"base/views/W11"/task
        wide = root/"views/W11"/task
        for leaf in ("train/labels.parquet", "inference/"+transfer_jobs.FEATURE,
                     f"inference/eval_users/{task}.parquet"):
            assert pd.read_parquet(direct/leaf).equals(pd.read_parquet(wide/leaf))
        roster = pd.read_parquet(wide/"train"/transfer_jobs.FEATURE).user_id.unique()
        outer = set(roster) - set(groups[0][0])
        assert len(outer) == (8 if percent == 10 else 16)
        assert all(not keep_fraction(u, .25, "val_split") for u in outer)
    path = root/"views/W11/drop_50/train"
    labels = pd.read_parquet(path/"labels.parquet")
    labels.loc[0, "user_id"] = sorted(outer)[0]
    labels.to_parquet(path/"labels.parquet", index=False)
    save(path/"receipt.json", dict(read(path/"receipt.json"), files=manifest(path)), replace=True)
    with pytest.raises(Blocked):
        transfer_jobs._inspect(root/"views", scope["transfer"])


@pytest.mark.parametrize("value", [True, 1., "1", 0, 5, 100, None])
def test_supervised_size_is_explicit(value):
    with pytest.raises(first.MetaError, match="监督比例"):
        transfer_export._selection({"transfer_percent": 10, "supervised_percent": value})


@pytest.mark.parametrize("objective", ["distribution", "occurrence", "volume4"])
def test_fixed_labels_broader_history_and_signed_recipient(tmp_path, objective):
    from panel_io.tables import canonical_user_digest
    from rsi.schema import save
    key = tmp_path/"key"
    key.write_bytes(os.urandom(32))
    key.chmod(0o600)
    groups = [example(), example(.1, .01)]
    ids, base, detail = [np.concatenate(a) for a in zip(*groups)]
    order = np.argsort(ids)
    export = tmp_path/"export"
    transfer_export.project([(ids[order], base[order], detail[order])],
                            dict(candidate(15), dataset="yambda_5b", transfer_percent=10, supervised_percent=1),
                            dict(name="item_context", max_period=11, sha256="1"*64), export)
    shared = read(ROOT/"doc/algorithms/recipes/next.json")
    shared["pretrain"]["objective"] = objective
    if objective == "volume4":
        shared["model"]["backbone"] = "factored4"
        shared["finetune"]["history_aux"] = .1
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
        req = core.LaunchRequest(role="train", panels=[export/"views/W11"/task/"train"], seed=17,
                                 task=task, key=key, registry=tmp_path/"registry", out=tmp_path/task,
                                 recipe=cfg, init=None if task == "drop_50" else parent, extra_args=["--quiet"])
        log = core.launch(req)
        assert log["exit_code"] == 0 and core.verify_access_log(req.out, key.read_bytes(), req.registry) == log
        report = read(req.out/"train_report.json")
        assert report["metrics"]["n_train"] == report["metrics"]["n_val"] == 8
        expected = [u for u in ids if not keep_fraction(u, .25, "val_split")]
        assert report["anchors"][0]["sha256"] == canonical_user_digest(set(expected) & set(groups[0][0]))
        if task == "drop_50":
            summary = report["pretraining"]
        else:
            assert "pretraining" not in report and len(log["parents"]) == 1
            summary = report["anchors"][0]["history"]
        assert summary["n_train"] == 16 and summary["sha256"] == canonical_user_digest(expected)
