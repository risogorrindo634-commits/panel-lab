"""负责人指定同窗主力 E 对照，独立开发区起草。04§3：只读训练投影，无树选优。"""


def proposal(code, scope, family, tasks, recipe):
    from launcher import research_link, research_plan
    from rsi import incumbent
    from rsi.schema import digest, require

    selected = research_link.select(code, scope["incumbent_reference"])
    base = research_plan.bind(code, scope, selected, family, tasks)
    doc = selected["study"]
    require(scope["task"] == "drop_50" and scope["task"] in doc["data"]["tasks"]
            and doc["recipe"]["finetune"]["val_fraction"] == recipe["train"]["val_fraction"] == .25
            and doc["recipe"]["finetune"].get("label_fraction", 1) == 1
            and len(set(doc["seeds"])) == len(doc["seeds"]) >= 3,
            "04§3：主力单网须配对同窗、同人群、原留出和原种子")
    goal = dict(scope, seeds=doc["seeds"], labels="train", test_queries=0, promoted=False,
                hypothesis="同窗主候选追平主力单网 E", counterexample="配对平均 AUC 低于 E",
                stop="原种子各一次独立训练与推理，只看末轮")
    goal["study_sha256"] = digest(incumbent.design(goal, recipe))
    classes = dict(parent_family=family, source=base["classes"]["source"], recipes={"joint_E": digest(recipe)})
    return dict(goal=goal, pair={"joint_E": recipe}, classes=classes)


def measurement(ctx, job, log, plan):
    """03§1.1：复核签名覆盖的末轮结果和训练窗口。不给研究端投递模型或预测。"""
    from rsi import artifact_check
    from rsi.recorded import bounded, valid_hash
    from rsi.schema import digest, file_hash, read, require, number

    path = ctx.paths["state"]/"outputs"/job["fingerprint"]/"train_report.json"
    require(file_hash(path) == log["artifacts"][path.name], "03§1.1：主力单网报告与回执不一致")
    report = read(path)
    end, = plan["goal"]["train_ends"]
    anchor, = report["anchors"]
    view = dict(panel=log["mounts"][0]["panel"], feature_end=end, available_at=end+4)
    artifact_check.check_schedule(report, [view], plan["goal"]["task"], job["seed"])
    metrics, val = report["metrics"], report["val_split"]
    expected = plan["pair"]["joint_E"]
    last = report["epochs"][-1]
    require(report["recipe_sha256"] == report["recipe"]["sha256"] == job["recipe_sha256"] == digest(expected)
            and all(report["recipe"][g][k] == v for g in ("model", "train") for k, v in expected[g].items())
            and not report.get("pretraining") and not report.get("supervised_subset")
            and len(report["epochs"]) == last["epoch"] == expected["train"]["epochs"]
            and all(metrics[k] == last[k] for k in ("val_auc", "val_ap", "n_train", "n_val"))
            and anchor["panel"] == view["panel"] and anchor["view_sha256"] == job["view_sha256"]
            and anchor["cutoff"] == end+4 and not anchor["auxiliary"]
            and val["fraction"] == expected["train"]["val_fraction"] and val["purpose"] == "val_split"
            and val["n_train"] == metrics["n_train"] == anchor["n_train"] and val["n_val"] == metrics["n_val"],
            "04§3：主力单网视图、留出、配方或末轮不符")
    return dict(seed=job["seed"], anchor=end, population=valid_hash(anchor["sha256"]),
                validation=valid_hash(val["sha256"]), users=number(val["n_train"], integer=True, minimum=1),
                val_auc=bounded(metrics["val_auc"]), val_ap=bounded(metrics["val_ap"]),
                recipe_sha256=job["recipe_sha256"])
