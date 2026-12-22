"""04 §4。只解释冻结的训练内配对判据，不解析自然语言、不授权执行或正式晋级。"""
from rsi.schema import digest, fields, require


def rule(study):
    feedback = study["feedback"]
    if "rule" in feedback:
        return feedback["rule"]
    # 旧图的条件已在 #228 的研究指南预登记。仅识别完整原件，禁止按算法名猜条件。
    if digest(study) == "b4b327a9fa4c4f1f33b94381f7527db645efce429c7915bc79fffb11a3ecc45d":
        return dict(schema="paired-v1", tasks=["drop_50"], aggregation="all_seeds",
                    noninferior="val_ap", success="advance", failure="pivot", target=7)
    return dict(schema="paired-v1", tasks=study["data"]["tasks"], aggregation="all_seeds",
                noninferior=None, success="explore", failure="pivot", target=None)


def validate(study):
    r = rule(study)
    fields(r, "schema tasks aggregation noninferior success failure target")
    tasks = r["tasks"]
    require(r["schema"] == "paired-v1" and isinstance(tasks, list) and tasks
            and all(isinstance(t, str) and t in study["data"]["tasks"] for t in tasks)
            and len(set(tasks)) == len(tasks) and r["aggregation"] in ("all_seeds", "mean")
            and r["noninferior"] in (None, "val_ap", "val_auc")
            and r["noninferior"] != study["feedback"]["metric"]
            and r["success"] in ("advance", "explore", "stop") and r["failure"] in ("pivot", "stop"),
            "04 §4：未知决策规则、主任务或指标条件")
    if r["success"] == "advance":
        choices = study["search"][study["factor"]][1:]
        section, field = study["factor"].split(".")
        require(r["target"] is not None and digest(r["target"]) in {digest(x) for x in choices}
                and digest(r["target"]) != digest(study["ablation"][section][field]),
                "04 §4：下一步取值未在当前因素中预登记")
    else:
        require(r["target"] is None, "04 §4：未指定推进动作时不得携带目标值")


def evaluate(study, findings, complete):
    """主比较固定为候选相对单因素消融。其他任务与局部收益只供诊断。"""
    r = rule(study)
    metric = study["feedback"]["metric"]
    primary = {f["task"]: f for f in findings if f["factor"] == study["factor"]}
    checks = {}
    for task in r["tasks"]:
        row = primary[task]
        main = row[metric]
        improves = main["direction"] == "positive" if r["aggregation"] == "all_seeds" else main["mean"] > 0
        guard = r["noninferior"]
        checks[task] = dict(improves=improves, noninferior=guard is None or row[guard]["mean"] >= 0,
                            attributable=row["attributable"])
    supported = complete and all(all(c.values()) for c in checks.values())
    action = r["success" if supported else "failure"] if complete else "hold"
    return dict(factor=study["factor"], metric=metric, rule=r, checks=checks, action=action,
                supported=supported, directions={t: f[metric]["direction"] for t, f in primary.items()})


def successor(study):
    """新题保留主任务和统计口径，不重复继承上一个问题的数值目标和行动文字。"""
    r = dict(rule(study), success="explore", failure="pivot", target=None)
    return dict(metric=study["feedback"]["metric"], rule=r,
                follow_up="保留本次配对证据并在合法空间检验其他机制",
                reject="停止沿本因素推进，转向其他机制并复核反例")
