"""负责人指定 G1 研究触发的独立开发分支。04§3、02§7：同窗训练内树对照。

执行端只认本版已冻结网络的摘要，复用其任务、种子、窗口和输入。树不接收网络
权重或预测。只取训练报告里的留出成绩，不将标签已揭晓的窗口用于回溯推理。
"""



def proposal(code, scope, family, tasks):
    from launcher import research_link, research_plan
    from rsi import window_controls
    from rsi.schema import digest, require
    selected = research_link.select(code, scope["tree_reference"])
    base = research_plan.bind(code, scope, selected, family, tasks)
    doc = selected["study"]
    task, seeds = scope["task"], doc["seeds"]
    require(task == "drop_50" and task in doc["data"]["tasks"] and len(set(seeds)) == len(seeds) >= 3
            and doc["recipe"]["finetune"]["val_fraction"] == .25,
            "04§3：需要同窗主任务、配对种子及相同训练内留出")
    search = window_controls._search(code, scope["train_ends"])
    pair = {r["arm"]: r["recipe"] for r in search["grid"]}
    search["trials"] = len(pair) * len(seeds)
    design = dict(schema="transfer-tree-v1", search=search, reference=scope["tree_reference"],
                  task=task, seeds=seeds, inputs=scope["inputs_sha256"])
    goal = dict(scope, seeds=seeds, labels="train", test_queries=0, promoted=False,
                study_sha256=digest(design), hypothesis="同窗主候选在配对种子上追平同输入强树",
                counterexample="主候选平均 AUC 低于同窗入选强树", stop="一次完整网格，固定末轮")
    classes = dict(parent_family=family, tree_search=search, source=base["classes"]["source"],
                   recipes={k: digest(v) for k, v in pair.items()})
    return dict(goal=goal, pair=pair, classes=classes)


def jobs(plan, context, hashes, tasks):
    from rsi.schema import digest
    task = plan["goal"]["task"]
    result = []
    for row in plan["classes"]["tree_search"]["grid"]:
        for seed in plan["goal"]["seeds"]:
            job = dict(phase="pwm_train", role="train", arm=row["arm"], seed=seed, backend="cpu",
                       recipe_sha256=row["recipe_sha256"], task_order=[task], model=None,
                       view_sha256=hashes[2*tasks.index(task)])
            result.append(dict(job, fingerprint=digest([context, job])))
    return result


def capabilities(rows):
    """03§1：仅由无密钥、无业务数据的沙箱加载 CPU 依赖。"""
    import lightgbm
    from gbdt.control import Control
    for task, recipe in rows:
        c = Control.parse(recipe)
        if not lightgbm.__version__ or task != "drop_50" or c.joint or c.val_fraction != .25:
            raise ValueError("04§3：仅支持已验收的单窗 LightGBM 对照")


def measurement(ctx, job, log, plan):
    from rsi import artifact_check
    from rsi.recorded import bounded, valid_hash
    from rsi.schema import digest, file_hash, read, require, number
    name = "train_report.json"
    path = ctx.paths["state"]/"outputs"/job["fingerprint"]/name
    require(file_hash(path) == log["artifacts"][name], "03§1.1：树报告与回执不一致")
    report = read(path)
    end, = plan["goal"]["train_ends"]
    anchor, = report["anchors"]
    view = dict(panel=log["mounts"][0]["panel"], feature_end=end, available_at=end+4)
    artifact_check.check_schedule(report, [view], plan["goal"]["task"], job["seed"])
    metrics, val = report["metrics"], report["val_split"]
    expected = plan["pair"][job["arm"]]
    require(report["estimator"] == "lightgbm" and report["devices"] == 0
            and digest(report["recipe"]) == job["recipe_sha256"] == digest(expected)
            and report["recipe_sha256"] == job["recipe_sha256"]
            and len(report["epochs"]) == report["epochs"][-1]["epoch"] == expected["rounds"]
            and report["epochs"][-1]["val_loss"] == metrics["val_loss"]
            and anchor["panel"] == view["panel"] and anchor["view_sha256"] == job["view_sha256"]
            and anchor["cutoff"] == end+4 and not anchor["auxiliary"]
            and val["fraction"] == expected["val_fraction"] and val["purpose"] == "val_split"
            and val["n_train"] == metrics["n_train"] == anchor["n_train"] and val["n_val"] == metrics["n_val"],
            "02§7：树训练视图、监督行、留出或配方与登记不符")
    return dict(arm=job["arm"], seed=job["seed"], anchor=end, population=valid_hash(anchor["sha256"]),
                validation=valid_hash(val["sha256"]), users=number(val["n_train"], integer=True, minimum=1),
                val_auc=bounded(metrics["val_auc"]), val_ap=bounded(metrics["val_ap"]),
                seconds=number(log["wall_seconds"]), recipe_sha256=job["recipe_sha256"])


def parallel_scope(code, scope):
    """负责人指定的同图对照。先从网络原登记推导工作量，部署方不能手填网格。"""
    from launcher import device_pool, transfer_jobs
    from rsi.schema import require
    require("transfer" in scope and "tree_reference" not in scope and "parallel_tree" not in scope,
            "04§3：仅可在迁移网络上追加一次强树")
    network = transfer_jobs.proposal(code, scope)
    tree = _matched(code, network, transfer_jobs.TASKS)
    return dict(scope, parallel_tree=device_pool.workload(tree))


def _matched(code, network, tasks):
    from rsi.schema import require
    goal = network["goal"]
    require("source" in network["classes"] and "nodes" in network["classes"]
            and network["classes"]["study"]["recipe"]["finetune"].get("label_fraction", 1) == 1,
            "04§3：并行树要求已安装 v2 网络和完整匹配监督行")
    scope = {k: goal[k] for k in ("route", "dataset", "task", "train_ends", "inputs_sha256",
                                  "evidence_sha256", "transfer")}
    return proposal(code, dict(scope, tree_reference=goal["study_sha256"]),
                    network["classes"]["parent_family"], tasks)


def attach(code, plan, tasks):
    from launcher import device_pool
    from rsi.schema import require
    tree = _matched(code, plan, tasks)
    require(plan["goal"]["parallel_tree"] == device_pool.workload(tree)
            and not set(tree["pair"]).intersection(plan["pair"]), "04§3：并行树工作量漂移或臂名冲突")
    plan["classes"]["tree_search"] = tree["classes"]["tree_search"]
    plan["classes"]["recipes"].update(tree["classes"]["recipes"])
    plan["pair"].update(tree["pair"])
