"""04 §4、06 §0、07 §3.6。按真实配方和可见范围检索研究证据。

只消费宿主核对过的结构化记录。结论、处置、复验条件各自保留。没有执行权，
不重算评测指标，不把任何文本当成指令，不读训练目录，也不改已冻结的提案。
"""
from __future__ import annotations

from rsi.schema import digest, require


def fingerprint(config):
    """名称和排序不改变训练身份，模型、训练参数及其他配置字段保留。"""
    return digest({k: v for k, v in config.items() if k != "name"})


def describe(plan, anchor):
    """用主候选相对工作结构改变的参数定位机制。常驻基线和骨干不算来源。"""
    goal, pair = plan["goal"], plan["pair"]
    main = goal["primary"]
    require(main in pair and main != goal["reference"] and len(pair) >= 2, "04 §4：没有主候选或对照")
    current, parent = pair[main]["model"], anchor["model"]
    changes = sorted(k for k in set(current) | set(parent)
                     if k not in current or k not in parent or current[k] != parent[k])
    configs = {arm: fingerprint(c) for arm, c in pair.items()}
    # 首轮旧提案只保留主臂和工作对照，不能倒填后续才登记的比较。
    contrasts = plan.get("classes", {}).get("contrasts", {"primary": [main, goal["reference"]]})
    require(all(a in pair and b in pair for a, b in contrasts.values()), "04 §4：对照缺失")
    return design(main, goal["reference"], configs, fingerprint(anchor), changes, contrasts.values())


def design(main, reference, configs, backbone, changes, comparisons):
    """共同使用 E、J 或 N 不能让所有实验互为依据。只比较实际分支组件。"""
    common = {backbone, *(configs[k] for k in ("joint_E", reference) if k in configs)}
    return dict(primary=configs[main], mechanisms=changes,
                controls=sorted({configs[b] for a, b in comparisons if a == main and b in configs}),
                components=sorted(v for k, v in configs.items() if k != main and v not in common),
                configs=configs)


def observation(pairs):
    """与研究评测页共用的命题口径。方向混合不等于反证，暂停也不等于反证。"""
    if not pairs:
        return "unknown"
    if any(row["auc"] == row["ap"] == "---" for row in pairs):
        return "exclude"
    if all(row["auc"] == row["ap"] == "+++" for row in pairs):
        return "support"
    return "insufficient"


def _relation(item, target):
    left, right = item["design"], target["design"]
    matched = sorted(set(right["components"]) & set(left["configs"].values()))
    changed = sorted(set(left["mechanisms"]) & set(right["mechanisms"]))
    same = left["primary"] == right["primary"]
    # 反查该配置曾是主候选还是仅作为消融。不能让一条落选主线抹掉有用的对照。
    earlier = [k for k, v in left["configs"].items() if v == right["primary"]]
    shared = [k for k, v in left["configs"].items() if v in matched]
    declared = item["key"] in target.get("previous", ())
    direction = item.get("direction") is not None and item["direction"] == target.get("direction")
    if not (same or earlier or shared or changed or declared or direction):
        return None
    differences = sorted(k for k in set(item["scope"]) | set(target["scope"])
                         if k not in item["scope"] or k not in target["scope"]
                         or item["scope"][k] != target["scope"][k])
    return dict(same_primary=same, prior_roles=earlier, components=shared, mechanisms=changed,
                cited=declared, direction=direction, differences=differences)


def _ranking(hit):
    # 优先具体配方、对照复用和预先登记的引用。相关性不取决于成绩高低。
    relation = hit["match"]
    return (relation["same_primary"], bool(relation["prior_roles"]), relation["cited"],
            bool(relation["components"]), bool(relation["mechanisms"]), not relation["differences"],
            len(relation["mechanisms"]), len(relation["components"]), hit["number"])


def recall(history, target, *, limit=4):
    """只取目标之前可见的证据。保留反例和条件变化，不把提醒变成自动否决。"""
    require(type(limit) is int and 1 <= limit <= 12, "04 §4：记忆条数须为 1 到 12")
    matches, seen = [], set()
    predecessor = None
    for item in history:
        if item["number"] >= target["number"]:
            continue
        require(item["study"] not in seen and item["study"] != target.get("study"),
                "04 §4：历史中出现重复或当前任务")
        seen.add(item["study"])
        # 连续性与相关性分开记。只保留确实紧邻的上轮，缺中间证据时不跨空档补齐。
        if item["number"] == target["number"]-1:
            require(predecessor is None, "04 §4：上轮证据不唯一")
            predecessor = {k: item[k] for k in ("key", "number", "study", "outcome", "action", "evidence")}
        link = _relation(item, target)
        if link is None:
            continue
        result = item["outcome"]
        status = "transfer" if link["differences"] else "related"
        adverse = set()
        if not link["differences"] and link["same_primary"]:
            # 换对照可以是新问题。只有同一主候选对相同对照的六项全负才提示解释重试。
            design_now = target["design"]
            adverse = {(row["a"], row["b"]) for row in item["pairs"]
                       if row["test"] and row["auc"] == row["ap"] == "---"
                       and item["design"]["configs"][row["a"]] == design_now["primary"]
                       and item["design"]["configs"][row["b"]] in design_now["controls"]
                       and item["design"]["configs"][row["b"]] in design_now["configs"].values()}
            status = "counterexample" if result == "exclude" and adverse else "recheck"
        # 优先返回目标确实复用的对照，包括落选主候选所在轮次里的正向对照。
        relevant = set(link["components"] + link["prior_roles"])
        comparisons = sorted(item["pairs"], key=lambda p: (
            -int((p["a"], p["b"]) in adverse), -int(p["a"] in relevant), -int(p["b"] in relevant),
            -int(p["test"]), p["a"], p["b"]))
        matches.append(dict(key=item["key"], number=item["number"], study=item["study"],
                            evidence=item["evidence"], match=link, status=status, outcome=result,
                            action=item["action"], pairs=comparisons[:3]))
    matches.sort(key=_ranking, reverse=True)
    brief = matches[:limit]
    # 至少留下最强的一条同范围反证，必须能定位到原试验。不会丢弃索引中的其余证据。
    counter = [x for x in matches if x["status"] == "counterexample"]
    if counter and counter[0] not in brief:
        brief[-1] = counter[0]
    return dict(schema="m9-recall-v1", target=target["key"], proposal=target["proposal"],
                scope=target["scope"], before=target["number"], visible=len(seen),
                matches=len(matches), reminders=brief, omitted=len(matches)-len(brief), predecessor=predecessor,
                explain_repeat=bool(counter), training_authorized=False, registrable=False)


def paired_signs(rows, left, right, seeds):
    """02 §8。只比较回传的成对标量，不能用平均值掩盖反例，不重算任何指标。"""
    def signs(metric):
        result = []
        for seed in seeds:
            a, b = rows[left, seed][metric], rows[right, seed][metric]
            result.append("+" if a > b else "-" if a < b else "0")
        return "".join(result)
    return [left, right, signs("val_auc"), signs("val_ap")]


def window_record(source, verified):
    """04 §4。只作外部研究交接。来源必须是调用端已经核验过的整批回传。

    固定保存排布、配方、问题与证据摘要。仅以配对方向描述结构，不能由此自动
    宣称机制成立或转为正式结论。下一排布和胜负直接复用选窗器，不能反向发令。
    """
    from rsi import window_search
    from rsi.schema import TARGET_CONTRACT_SET, identifier

    reports = window_search.deliveries(source, verified)
    plan = window_search.schedules(source)
    decision = window_search.select(source, reports)
    entries = []
    for name in plan["choices"]:
        if name not in verified:
            continue
        packet, summary = verified[name]["packet"], verified[name]["summary"]
        proposal = summary["proposal"]
        goal = proposal["goal"]
        left, right = identifier(goal["primary"]), identifier(goal["reference"])
        seeds = goal["seeds"]
        rows = {(r["arm"], r["seed"]): r for r in reports[name]["arms"]}
        configs = {identifier(k): fingerprint(cfg) for k, cfg in proposal["pair"].items()}
        require(set(seeds) == {s for _, s in rows} and len(seeds) == len(set(seeds))
                and left in configs and right in configs and left != right, "04 §4：主比较和配对种子不符")
        contrasts = proposal["classes"]["contrasts"]
        require(type(contrasts) is dict and contrasts, "04 §4：缺预登记对照")
        signs = []
        for key, comparison in sorted(contrasts.items()):
            require(type(comparison) is list and len(comparison) == 2 and comparison[0] != comparison[1]
                    and all(isinstance(k, str) and k in configs for k in comparison), "04 §4：对照不在冻结配方中")
            signs.append([identifier(key), *paired_signs(rows, *comparison, seeds)])
        entries.append(dict(layout=name, anchors=goal["train_ends"], seeds=seeds, main=left, control=right,
                            proposal=digest(proposal), study=packet["study_sha256"], inputs=goal["inputs_sha256"],
                            evidence=digest(packet), configs=configs, pairs=signs,
                            trials=summary["own_trials"], card_hours=summary["own_hours"]))
    return dict(schema="m9-window-memory-v1", contract=TARGET_CONTRACT_SET, dataset=source["dataset"],
                task=source["task"], source=plan["source_sha256"], holdout_week=plan["holdout_week"],
                split="train_holdout", protocol="last_epoch_train_holdout", entries=entries, decision=decision,
                training_authorized=False, registrable=False)
