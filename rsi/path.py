"""04 §4、07 §5.4。演进路径：每份配方从哪一步来、改了什么。

登记里的设计只有配方摘要，没有前后关系。这里比对研究本体里的配方推出来：新研究的消融臂就是它的出发点，
哪份早先的配方里已经有这一臂，它就从哪里来。研究 Agent 写过 `step` 的，以登记为准。

- 一步是同一数据集上的一份主候选做法，只差默认写法或显存设置的配方算同一份。换窗口、换种子是对同一步的复验，不另算一步。
- 只看配方，不看成绩。这一步有没有用，由看板按登记里的比较和结论显示。
- 与早先每一臂都差得太多的，算新起点，不硬连。
- 配方缺失时写明不知道，不按批次先后或名称相似补猜。
"""
from rsi.registry import PRIMARY
from rsi.schema import digest

#: 除了本次检验的因素，最多还能有几项不同。再多就说不清是从哪里来的。
NEAR = 3
#: 旧配方没有写出的默认值，写出来不算改动。micro_batch 只影响显存，不影响算法。
DEFAULTS = {"model.width": 256, "model.group_size": 0, "model.event_token": False}
IGNORED = ("model.micro_batch",)
SOURCES = ("recipe", "registered", "unknown")


def settings(recipe):
    """配方摊平成 {因素: 取值}。"""
    out = {}

    def walk(tree, head):
        for key, value in tree.items():
            if isinstance(value, dict):
                walk(value, head + key + ".")
            else:
                out[head + key] = value
    walk(recipe, "")
    return {**DEFAULTS, **{k: v for k, v in out.items() if k not in IGNORED}}


def arms(study):
    """一份研究里跑过的做法。名称与比较里的臂名一致，变体只取主任务上的。"""
    main = settings(study["recipe"])
    found = dict(candidate=main, ablation={**main, **_flat(study["ablation"])})
    for i, extra in enumerate(study["variants"]):
        if extra.get("task", PRIMARY) == PRIMARY:
            found[f"variant{i}"] = {**main, **_flat({k: v for k, v in extra.items() if k != "task"})}
    return found


def _flat(tree):
    """只取写明的几项，不补默认值，免得把主候选的取值盖掉。"""
    return {k: v for k, v in settings(tree).items() if k not in DEFAULTS or _has(tree, k)}


def _has(tree, factor):
    for part in factor.split("."):
        if not isinstance(tree, dict) or part not in tree:
            return False
        tree = tree[part]
    return True


def changes(before, after, factor=None):
    """两份做法之间不同的因素。`tested` 表示这一项正是本次检验的因素。"""
    return [dict(factor=k, before=before.get(k), after=after.get(k), tested=k == factor)
            for k in sorted(set(before) | set(after)) if before.get(k) != after.get(k)]


def _nearest(base, older, factor):
    """离出发点最近的一臂。并列时取最早试过它的那一步。"""
    best = None
    for node in older:
        for arm, values in node["arms"].items():
            # 后续步骤的消融臂只是重复了它自己的出发点，不算它走出来的新做法。
            if arm == "ablation" and node["after"]:
                continue
            gap = len(changes(values, base))
            if best is None or gap < best[0]:
                best = (gap, node, arm)
    return best and best[1:] if best and best[0] <= NEAR else None


def steps(designs, known, written=()):
    """按登记顺序给出每一步。`designs` 是网络设计，`written` 是登记过的来历，同一步以最近一条为准。"""
    nodes, where, groups = {}, {}, {}
    written = list(written)
    parents = {s["design"]: s["after"] for s in written}
    for d in designs:
        # 看不到研究本体时退回配方摘要，连摘要都没有的各算一步。
        study = known.get(d["study"])
        raw = (d["dataset"], d["recipe"] or d["id"])
        if raw not in groups:
            key = (d["dataset"], digest(settings(study["recipe"]))) if study else raw
            # 04 §4。归档后才找回的配方可能只差微批量。不能把已登记的前后两步
            # 合成自环再丢弃来历。同一份原配方的换窗、换种子仍跟着它走。
            parent = parents.get(d["id"])
            if parent in where and nodes.get(key) is where[parent]:
                key = (d["dataset"], d["id"])
            groups[raw] = key
        key = groups[raw]
        node = nodes.setdefault(key, dict(id=d["id"], dataset=d["dataset"], question=d["question"], designs=[], study=None))
        node["designs"].append(d["id"])
        node["study"] = node["study"] or known.get(d["study"])
        where[d["id"]] = node
    told = {where[s["design"]]["id"]: s for s in written}
    done = []
    for node in nodes.values():
        study, own = node.pop("study"), told.get(node["id"])
        if own and own["after"] and where[own["after"]] not in done:
            own = None   # 指向自己或更晚的一步会成环。登记入口已经拒绝，这里只防旧记录。
        node.update(after=None, via=None, via_changes=[], changes=[], settings=None, arms=arms(study) if study else {},
                    source="registered" if own else "recipe" if study else "unknown",
                    title=own and own["title"], reason=own and own["reason"], author=own and own["author"], step=own and own["id"])
        if study:
            older = [n for n in done if n["dataset"] == node["dataset"]]
            if own:
                older = [where[own["after"]]] if own["after"] else []
            found = _nearest(node["arms"]["ablation"], older, study["factor"])
            if not found and own and older and older[0]["arms"]:
                found = older[0], "candidate"
            if found:
                last, arm = found
                node.update(after=last["id"], via=arm, via_changes=changes(last["arms"]["candidate"], last["arms"][arm]),
                            changes=changes(last["arms"][arm], node["arms"]["candidate"], study["factor"]))
            node["settings"] = node["arms"]["candidate"]
        if own and own["after"]:
            node["after"] = where[own["after"]]["id"]
        done.append(node)
    return [{k: v for k, v in n.items() if k != "arms"} for n in done]
