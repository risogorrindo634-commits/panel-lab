"""负责人指定的独立开发分支。00§5.3、03§1.1、§4.2：训练内迁移验收。

使用同一设备账本、签发和独占调度。每个问题只分发一个已核验训练窗，旧配方单种子，新计划逐种子配对，不产生判定请求。
"""
from copy import deepcopy
from pathlib import Path

from launcher import core, device_pool, graph_check, training_scope
from panel_io import taste
from panel_io.views import view_digest
from rsi import graphs, pwm_pilot, transfer_flow
from rsi.schema import canonical, digest, fields, file_hash, number, plain, read, require, save

TASKS = taste.TRANSFER_TASKS
ROLES = ("train", "inference")
FEATURE = "features/part-00000.parquet"


def _files(task, role):
    return {FEATURE, "meta.json", "receipt.json",
            "labels.parquet" if role == "train" else f"eval_users/{task}.parquet"}


def freeze(export, root, catalog, evidence):
    """只复制固定清单。未检查角色前不遍历或散列推理目录里的未知文件。"""
    from launcher.freeze import _copy

    scope = training_scope.for_catalog(evidence, catalog)
    window, = training_scope.anchors(scope)
    for task in taste.TRANSFER_PROFILES[scope["dataset"]][1]:
        for role in ROLES:
            sub = Path("views") / window / task / role
            src = plain(export / sub)
            expected = _files(task, role)
            require({str(p.relative_to(src)) for p in src.rglob("*") if p.is_file() or p.is_symlink()} == expected,
                    "01§8：迁移投影含未登记文件")
            for name in sorted(expected):
                _copy(src / name, root / sub / name)
    save(root / "catalog.json", catalog)
    save(root / "evidence.json", evidence)
    save(root / "snapshots.json", {})


def _inspect(views, mode=training_scope.TRANSFER, end=11, dataset=taste.YAMBDA_LARGE):
    """独立执行端重验训练、留出、用户顺序、物理特征和坐标。宿主不读取用户数据。"""
    import numpy as np
    import pandas as pd
    from adapters.panels import split_of
    from panel_io.hashing import keep_fraction
    from panel_io.meta import PanelMeta, meta_fingerprint

    require(taste.accepts(dataset, mode, end), "01§8：迁移档位与数据或时点不符")
    domain, tasks = taste.TRANSFER_PROFILES[dataset]
    sampling = taste.WEEKLY_MODES.get(mode, mode)
    percent, supervised = taste.TRANSFER_MODES[sampling]
    anchor = taste.transfer_anchor(mode, end)
    sparse = sampling in taste.SPARSE_SIZES.values()
    paths = [Path(f"W{end}") / t / r for t in tasks for r in ROLES]
    expected = {p / name for p in paths for name in _files(*p.parts[-2:])}
    require({p.relative_to(views) for p in views.rglob("*") if p.is_symlink() or p.is_file()} == expected,
            "01§8：含有未登记的迁移输入")
    fingerprints, hashes, features = set(), [], {}
    holdout = None
    for path in paths:
        task, role = path.parts[-2:]
        base = plain(views / path)
        meta = PanelMeta.load(base, allow_view=True)
        require(taste.is_transfer(meta) and list(meta.tasks) == [task], "01§8：任务投影错位")
        mounts = core.panel_mounts(base, role, task=task)
        require(len(mounts) == 2 and mounts[0]["panel"] == dataset + "/" + anchor and mounts[0]["cutoff"] == end,
                "01§9：训练范围不一致")
        fingerprints.add(meta_fingerprint(meta))
        hashes.append(view_digest(base))
        signature = file_hash(base / FEATURE)
        if role in features:
            require(features[role] == signature, "01§9：同窗特征不一致")
        else:
            features[role] = signature
            data = pd.read_parquet(base / FEATURE)
            ids = data.user_id.iloc[::12].tolist()
            require(ids and ids == sorted(set(ids)) and all(split_of(u, domain) == "train"
                    and keep_fraction(u, percent / 100, "ladder") for u in ids)
                    and data.user_id.tolist() == [u for u in ids for _ in range(12)]
                    and data.period.tolist() == list(range(12)) * len(ids)
                    and list(data) == ["user_id", "period", "present", *(c.name for c in meta.columns)],
                    "01§8：人群或时间轴不符")
            if role == "train":
                # 04 §4。低档投影虽是高档子集，不允许仅改档位冒充扩量。
                require(percent == 1 or any(not keep_fraction(u, percent / 1000, "ladder") for u in ids),
                        "01§8：迁移人群没有超出上一档")
                # 01 §8。用同窗可见计数独立恢复资格，不信任提交的标签名单。
                q = np.expm1(data.c_002.to_numpy(dtype=np.float64).reshape(-1, 12))
                seen = data.present.to_numpy().reshape(-1, 12)
                require(np.isfinite(q).all() and (q >= 0).all() and np.isin(seen, [0, 1]).all()
                        and (np.abs(q[q < 21] - np.rint(q[q < 21])) < 1e-4).all()
                        and (seen == (data.c_000.to_numpy().reshape(-1, 12) > 0)).all()
                        and (q[seen == 0] == 0).all() and seen.any(1).all(),
                        "01§8：历史计数或出席记录异常")
                eligible = np.rint(q[:, -4:]).sum(1) >= 20
                require((not eligible.all()) == sparse, "01§8：低活跃人群与登记档位不符")
                users = [u for u, ok in zip(ids, eligible, strict=True)
                         if ok and keep_fraction(u, supervised / 100, "ladder")]
                labeled = set(users)
                require(all(not keep_fraction(u, .25, "val_split") or u in labeled
                            for u in ids), "01§8：扩量预训练含额外留出用户")
                val = [u for u in users if keep_fraction(u, .25, "val_split")]
                holdout = data[data.user_id.isin(val)].reset_index(drop=True)
            else:
                require(ids == val and data.equals(holdout), "01§8：推理必须为同窗训练内留出")
        if role == "train":
            lab = pd.read_parquet(base / "labels.parquet")
            require(list(lab) == ["user_id", "split", task] and lab.user_id.tolist() == users
                    and (lab.split == "train").all()
                    and all(set(lab.loc[lab.user_id.isin(val) == flag, task]) == {0, 1}
                            for flag in (True, False)), "01§8：本任务训练人群或标签不符")
        else:
            roster = pd.read_parquet(base / "eval_users" / (task + ".parquet"))
            require(list(roster) == ["user_id"] and roster.user_id.tolist() == val,
                    "01§8：应评清单与训练内留出不一致")
    require(len(fingerprints) == 1, "01§9：迁移列或冻结坐标不一致")
    return hashes


def _recipe(code):
    """00§5.2：研究选择在普通配方里。受保护端不能从配方取得路径、权限或计量策略。"""
    recipe = read(code / "recipes" / "next_transfer.json")
    if "schema" in recipe:
        return recipe
    fields(recipe, "hypothesis stop seed model pretrain finetune")
    require(all(type(recipe[k]) is str and recipe[k].strip() for k in ("hypothesis", "stop"))
            and number(recipe["seed"], integer=True) < 2**32, "04§4：缺少假设、停止条件或种子")
    fields(recipe["model"], "column_chunks")
    number(recipe["model"]["column_chunks"], integer=True, minimum=1)
    for name in ("pretrain", "finetune"):
        block = recipe[name]
        fields(block, "epochs batch_size lr weight_decay" + (" freeze_epochs" if name == "finetune" else ""))
        number(block["batch_size"], integer=True, minimum=1)
        epochs = number(block["epochs"], integer=True, minimum=1)
        require(0 < number(block["lr"]) <= 1 and number(block["weight_decay"]) <= 1
                and number(block.get("freeze_epochs", 0), integer=True) <= epochs,
                "03§5：训练配方越界")
    return recipe


def proposal(code, scope, budget=None):
    """04§4：先核验既有研究身份。旧版只验复用，新版从冻结声明派生匹配对照。"""
    require(training_scope.public(scope) and "transfer" in scope
            and "inputs_sha256" in scope, "00§5.3：缺少冻结的迁移范围")
    tasks = taste.TRANSFER_PROFILES[scope["dataset"]][1]
    original = pwm_pilot.public_plan(code, {k: v for k, v in scope.items() if k not in ("transfer", *training_scope.BOUND)})
    if "tree_reference" in scope:
        from launcher import tree_reference
        plan = tree_reference.proposal(code, scope, device_pool.plan_family(original), tasks)
        if budget is not None:
            require(device_pool.active(budget) and budget["goal_sha256"] == digest(plan["goal"])
                    and budget["classes_sha256"] == digest(plan["classes"]), "00§4：树网格与原登记不符")
        return plan
    if "continuation" in scope:
        from launcher import research_link
        link = scope["continuation"]
        recipe = research_link.select(code, link["recipient"])
        require(recipe["source"] == link["source"] and (budget is None or (
                budget["budget_id"] == link["budget_id"] and budget["closing_sha256"] == link["closing"])),
                "03 §4.2：续接交付版本或预算链不符")
    else:
        recipe = _recipe(code)
        if scope["transfer"] in taste.WEEKLY_MODES:
            # 00§5.3。新域首发引用安装包内完整研究身份，不能把其他域的计划改名后运行。
            from launcher import research_link
            starts = read(code / "recipes" / "transfer_starts.json")
            recipe = research_link.select(code, starts.get(scope["dataset"]))
            require(recipe["study"]["data"]["dataset"] == scope["dataset"], "01§8：初始研究与数据来源不符")
        if "schema" in recipe and scope["train_ends"] != recipe["study"]["data"]["anchors"]:
            # 00 §5.3。只有精确平移且已随版本冻结的副本能首发。禁止隐式换时点或训练参数。
            from launcher import research_link
            from rsi import research
            target = research.window_replica(recipe["study"], scope["train_ends"][0])
            recipe = research_link.select(code, digest(target))
    if "schema" in recipe:
        from launcher import research_plan
        plan = research_plan.bind(code, scope, recipe, device_pool.plan_family(original), tasks)
        if "extension" in scope:
            plan = graph_check.merge(plan, graphs.extend(code, dict(scope), deepcopy(plan), scope["extension"]["kind"]))
            require(device_pool.workload(plan, attached=True) == scope["extension"]["workload"],
                    "03§4.2：附加训练与登记的工作量不符")
        if budget is not None:
            require(device_pool.active(budget) and budget["goal_sha256"] == digest(plan["goal"])
                    and budget["classes_sha256"] == digest(plan["classes"]), "00 §4：配对研究登记不符")
        return plan
    require(not {"extension", "ticket"}.intersection(scope) and scope["transfer"] == training_scope.TRANSFER and scope["train_ends"] == [11], "04§4：扩大人群须使用已登记的配对研究")
    ft = recipe["finetune"]
    common = dict(algorithm=dict(name="next", version=1), model=recipe["model"])
    pair = {TASKS[0]: dict(common, pretrain=dict(recipe["pretrain"], enabled=True),
                           checkpoint=dict(export=True), finetune=dict(ft, initialization="pretrained"))}
    for task in TASKS[1:]:
        pair[task] = dict(common, finetune=dict(ft, initialization="checkpoint"),
                          checkpoint=dict(source_task=TASKS[0], recipient=task))
    goal = dict(scope, seeds=[recipe["seed"]], labels="train", test_queries=0, promoted=False,
                hypothesis=recipe["hypothesis"], stop=recipe["stop"])
    classes = dict(recipes={k: digest(v) for k, v in pair.items()}, tasks=list(TASKS),
                   parent_family=device_pool.plan_family(original), mode=training_scope.TRANSFER)
    if budget is not None:
        require(device_pool.active(budget) and budget["goal_sha256"] == digest(goal)
                and budget["classes_sha256"] == digest(classes), "00§4：迁移登记不匹配")
    return dict(goal=goal, pair=pair, classes=classes)


def extended(code, scope, kind):
    """03§4.2：部署端只指定编排名称。工作量由受保护端从实际配方计算，不能手填。"""
    require("transfer" in scope and not {"tree_reference", "extension"}.intersection(scope),
            "04§3：仅可在迁移网络上附加一次训练")
    plan = proposal(code, scope)
    require("nodes" in plan["classes"], "04§4：附加训练要求已登记的配对研究")
    plan = graph_check.merge(plan, graphs.extend(code, dict(scope), deepcopy(plan), kind))
    return dict(scope, extension=dict(kind=kind, workload=device_pool.workload(plan, attached=True)))


def build(code, round_id, hours, views, catalog, scope):
    tasks = taste.TRANSFER_PROFILES[scope["dataset"]][1]
    hashes = _inspect(views, scope["transfer"], scope["train_ends"][0], scope["dataset"])
    require(digest(hashes) == catalog["views"][0]["view_sha256"] and hours > 0,
            "01§10：迁移视图摘要或预留不符")
    plan = proposal(code, scope)
    context = digest([round_id, hours, catalog, plan])
    legacy = not {"nodes", "attached"}.intersection(plan["classes"])
    # 00§5.1：顺序和依赖由普通代码给出。副本交出，返回的图逐项独立复算后才进入登记。
    jobs = _legacy_jobs(plan, context, hashes) if legacy else graphs.jobs(deepcopy(plan), context, list(hashes), tasks)
    graph_check.check(plan, jobs, context, hashes, tasks)
    graph = dict(round_id=round_id, max_card_hours=hours, proposal_sha256=context,
                 study_sha256=digest([context, jobs]), matrix_sha256=None, jobs=jobs, comparisons=[])
    return dict(graph, graph_sha256=digest(graph))


def _legacy_jobs(plan, context, hashes):
    jobs = []
    parent = None
    for i, task in enumerate(TASKS):
        for j, role in enumerate(("train", "predict")):
            job = dict(phase="pwm_train", role=role, arm=task, seed=None if j else plan["goal"]["seeds"][0],
                       backend="npu",
                       recipe_sha256=None if j else digest(plan["pair"][task]), task_order=[task],
                       model=jobs[-1]["fingerprint"] if j else parent, view_sha256=hashes[2*i+j])
            jobs.append(dict(job, fingerprint=digest([context, job])))
        parent = jobs[0]["fingerprint"]
    return jobs


def _registry(ctx, key):
    return plain(ctx.paths["state"] / "registry" / key)


def _parent(ctx, key, dest, *, create):
    """按已登记父任务查原件。每节点独立记账，只复制经验证的签名祖先副本。"""
    parent = plain(ctx.paths["state"] / "outputs" / key)
    registry = _registry(ctx, key)
    log = core.verify_access_log(parent, core.read_key(ctx.key), registry)
    require(log["exit_code"] == 0 and log["question_id"] == key and log["role"] == "train"
            and log["env_id"] == ctx.record["env_id"] and log["integrity"] == "verified",
            "03§1.1：上游任务尚未成功封存")
    for entry in [log, *log["inherited"]]:
        name = core._safe_run_id(entry["run_id"]) + ".json"
        path = plain(registry / core.RUNS_DIR / name)
        copy = plain(dest / core.RUNS_DIR / name)
        if create:
            save(copy, path.read_bytes())
        require(copy.read_bytes() == path.read_bytes(), "03§1.1：父链副本不一致")
    core.verify_record(log, core.read_key(ctx.key), dest)
    return parent, log


def request(ctx, job, *, create=True):
    require(ctx.training_only and ctx.device_scope and ctx.judge is None and device_pool.active(ctx.budget)
            and ctx.tune["study_sha256"] == ctx.permit["study_sha256"]
            and any(canonical(job) == canonical(j) for j in ctx.tune["jobs"])
            and ctx.pair == proposal(ctx.paths["code"], ctx.training_scope, ctx.budget)["pair"],
            "00§5.3：迁移节点不在已核准图内")
    task, key = job["task_order"][0], job["fingerprint"]
    train = job["role"] == "train"
    # 04§3：设备由已登记配方决定。上面已确认任务属于核验过的整图、配方与重新推导的一致。
    tree = graph_check.cpu(ctx.pair[job["arm"]])
    require(job["backend"] == ("cpu" if tree else "npu") and (not tree or (train and not job["model"])),
            "04§3：任务类型与设备不匹配")
    view = plain(ctx.paths["views"] / training_scope.anchors(ctx.training_scope)[0] / task / ("train" if train else "inference"))
    require(view_digest(view) == job["view_sha256"], "01§10：迁移视图摘要不符")
    state = ctx.paths["state"]
    registry = _registry(ctx, key)
    recipe = parent = None
    if job["model"]:
        parent, log = _parent(ctx, job["model"], registry, create=create)
        require(log["task"] == (ctx.pair[job["arm"]]["checkpoint"]["source_task"] if train else task), "03§1.1：上游任务不符")
    if train:
        frozen = ctx.pair[job["arm"]]
        require(digest(frozen) == job["recipe_sha256"], "03§5：迁移配方与登记不符")
        if parent:
            frozen = dict(frozen, checkpoint=dict(frozen["checkpoint"],
                                                  source_sha256=file_hash(parent / core.ACCESS_LOG)))
        recipe = plain(state / "recipes" / (key + ".json"))
        if create:
            save(recipe, frozen)
        require(canonical(read(recipe)) == canonical(frozen), "03§5：迁移配方与上游不符")
    return core.LaunchRequest(role=job["role"], task=task, panels=[view], formal=True,
                              out=state / "outputs" / key, key=ctx.key, registry=registry, seed=job["seed"],
                              recipe=recipe, init=parent if train else None, model=None if train else parent,
                              question_id=key, extra_args=["--quiet"] if tree else ["--quiet", "--require-npu"])


def verify(ctx, job, row, *, success=True):
    """03§4：失败也验签、核对挂载与训练次数。只有成功的节点可以产生下游请求。"""
    req = request(ctx, job, create=False)
    log = core.verify_access_log(req.out, core.read_key(ctx.key), req.registry)
    role = "train" if req.role == "train" else "inference"
    parent = req.init or req.model
    source = file_hash(parent / core.ACCESS_LOG) if parent else None
    tree = graph_check.cpu(ctx.pair[job["arm"]])
    transfer_flow._verify(req.out, log, dict(role=req.role, task=req.task, seed=req.seed, source_sha256=source,
                            tree_control=tree,
                            random_init=not tree and req.role == "train" and ctx.pair[job["arm"]]["finetune"]["initialization"] == "random"),
                          req.recipe, core.load_log(parent) if parent else None)
    require(log["env_id"] == ctx.record["env_id"] and log["integrity"] == "verified"
            and log["question_id"] == req.question_id and log["devices"] == int(not tree)
            and log["mounts"] == core.panel_mounts(req.panels[0], role, task=req.task)
            and row == dict(receipt=digest(log), exit_code=log["exit_code"], cost=log["card_hours"])
            and (log["card_hours"] == 0 and 0 < number(log["wall_seconds"])
                 if tree else 0 < number(log["card_hours"])) and (not success or log["exit_code"] == 0),
            "03§1.1、§4：隔离、签名、用量或结算不符")
    trials = plain(req.registry / core.TRIALS_FILE)
    if role == "train":
        expected = {k: log[k] for k in ("run_id", "question_id", "exit_code", "card_hours", "started_at")}
        require(trials.stat().st_nlink == 1 and len(trials.read_bytes().splitlines()) == 1
                and read(trials) == dict(expected, parent=log["parents"][0]["run_id"] if parent else None),
                "03§4：迁移训练登记缺失或重复")
    else:
        require(not trials.exists(), "03§4：推理含额外训练")
    if log["exit_code"] == 0:
        report = read(req.out / (req.role + "_report.json"))
        require(report["device"].split(":")[0] == job["backend"] and log["self_report"] == (dict(
            checked=True, undeclared=[], not_mounted=[]) if role == "train" else dict(checked=False)), "03§1：设备或自报读取不符")
        if role == "train":
            require((report["memory"]["peak_bytes"] is None if tree else
                     0 < report["memory"]["peak_bytes"] * 10 <= ctx.record["memory_bytes"] * 9)
                    and not report["early_stopping"]["enabled"] and not report["ledger"]["unsafe_read"],
                    "03§4：迁移训练显存或监督边界不符")
        else:
            roster = req.panels[0]
            from panel_io.tables import ParquetSource
            require(Path(report["model"]) == parent and report["eval_users"]["sha256"] == ParquetSource(roster).eval_users_sha256(req.task)
                    and report["n_users"] == len(ParquetSource(req.panels[0]).eval_users(req.task)),
                    "01§8：独立推理名单不完整")
    return log


def publish(ctx, book):
    from launcher import dispatch, pwm_training, round_service
    import math

    pwm_training.check_book(ctx, book)
    graph, done = book["graph"], book["done"]
    registered = dict(graph=graph, proposal=book["proposal"], budget=ctx.budget)
    name = "register-" + graph["graph_sha256"]
    trials, predictions = graph_check.counts(graph["jobs"])
    tree = "tree_reference" in book["proposal"]["goal"]
    require(not book["pending"] and len(done) == len(graph["jobs"]) == trials + predictions and not graph["comparisons"]
            and dispatch._message(ctx, name) == registered
            and digest(read(ctx.paths["state"] / (name + ".json"))) == book["registration"],
            "03§4：迁移登记或结算不完整")
    rows = []
    for job in graph["jobs"]:
        round_service._alive(ctx)
        key = job["fingerprint"]
        log = verify(ctx, job, done[key])
        require(dispatch._message(ctx, "settled-" + key) == log, "03§4：缺迁移结算签名")
        rows.append(dict(task=log["task"], role=log["role"], receipt=digest(log), hours=log["card_hours"]))
        if job["backend"] == "cpu":
            from launcher import tree_reference
            rows[-1].update(tree_reference.measurement(ctx, job, log, book["proposal"]), job=key)
        elif "nodes" in book["proposal"]["classes"]:
            from launcher.research_plan import measurements
            if job["role"] == "train":
                rows[-1].update(measurements(ctx, job, log, book["proposal"]))
            else:
                rows[-1].update(arm=job["arm"], parent=job["model"])
            rows[-1]["job"] = key
    require(abs(math.fsum(r["hours"] for r in rows) - book["round_hours"]) < 1e-8
            and abs(book["hours"] - ctx.budget["prior_card_hours"] - book["round_hours"]) < 1e-8,
            "03§4：训练及推理费用未全部入账")
    packet = dict(graph=graph["graph_sha256"], rows=rows, trials=trials, predictions=predictions, queries=0,
                  card_hours=book["round_hours"], promoted=False, registrable=False)
    if tree:
        packet.update(schema="transfer-tree-report-v1", env=ctx.record["env_id"],
                      study_sha256=book["proposal"]["goal"]["study_sha256"])
    elif "nodes" in book["proposal"]["classes"]:
        from rsi import guard, research
        goal = book["proposal"]["goal"]
        doc = book["proposal"]["classes"]["study"]
        packet["study_sha256"] = goal["study_sha256"]
        packet["provenance"] = dict(source=guard.code_digest(ctx.paths["code"]), env=ctx.record.get("env_id"),
                                    inputs=goal["inputs_sha256"], evidence=goal["evidence_sha256"],
                                    registration=digest(research.registration(doc)))
    item = dict(graph=graph["graph_sha256"], proposal=book["proposal"], feedback=digest(packet),
                own_trials=trials, own_hours=book["round_hours"], trials=book["trials"],
                hours=book["hours"], queries=book["queries"])
    round_service._publish(ctx, "round-1", dict(packet=packet, summary=item,
                           budget_id=ctx.budget["budget_id"], promoted=False))
    book["history"].append(item)
    book["stop"] = "space_exhausted"
