"""负责人指定的独立开发分支。00§5.1、03§4.2：任务图由普通编排代码给出，这里只做独立核验。

本模块不导入任何组图代码，也不认识具体的编排名称。普通代码可以提出新增的训练臂、依赖
和 CPU/NPU 分配，但下列约束每次都从冻结配方和视图摘要重新推导，任一不符即拒绝：

* 原研究的目标、配方和节点不可改动，附加部分只能新增臂（04§4）；
* 训练只引用本任务的训练投影，推理只引用无标签投影（01§8）；
* 设备由配方类型决定，父任务必须是同图、同种子、已登记的臂（03§1.1、§4）；
* 指纹、种子、次数逐项复算，不允许漏登、重复或夹带（03§4.2）；
* 主臂和附加臂合在一起逐项查重，只换名称的同一训练不得登记两次（03§4.2）；
* 附加部分按自身工作量跨批查重，设备用量仍受原登记的卡时上限约束（03§4.2）。
"""
from copy import deepcopy

FIELDS = frozenset("phase role arm seed backend recipe_sha256 task_order model view_sha256 fingerprint".split())

#: 登记里由内核写入或读取的键。附加说明不能使用，无论原登记里当前有没有（04§4）。
RESERVED = frozenset("attached controls main mode nodes parent parent_family recipes registration source study tasks".split())


def cpu(recipe):
    """04§3：LightGBM 是唯一的 CPU 训练实现。声明里的设备字段不作依据。"""
    return recipe.get("estimator") == "lightgbm"


def links(plan):
    """每个训练臂的任务与父臂。原节点和附加臂合起来须恰好覆盖全部冻结配方。"""
    from rsi.schema import require

    classes, pair = plan["classes"], plan["pair"]
    main, extra = classes.get("nodes", {}), classes.get("attached", {})
    if not main and not extra:
        # 旧版三任务图没有节点表。首个任务预训练，其余任务只接收它的快照。
        first, *rest = classes["tasks"]
        main = {first: dict(task=first, parent=None), **{t: dict(task=t, parent=first) for t in rest}}
    require(not set(main).intersection(extra) and set(main) | set(extra) == set(pair),
            "03§4.2：存在未登记、重名或缺少配方的训练臂")
    return {**main, **extra}


def identities(plan):
    """03§4.2：每个臂实际训练什么。返回 {臂: 身份}，同一训练只换名称时拒绝。

    身份取任务、配方和父训练的身份，不含臂名、配方名和快照交接字段（是否导出、来源与接收任务），
    这些不改变训练本身。网络配方在预检时须等于生效配置，不能靠省略默认值改头换面。
    种子由全图共用，`check` 按种子逐项展开。跨批查重仍用 `device_pool.workload`，其算法不变。
    """
    from rsi.schema import digest, require

    arms, pair, known = links(plan), plan["pair"], {}

    def identity(name, below=()):
        require(name in arms and name not in below, "03§1.1：父任务未登记或循环依赖")
        if name not in known:
            parent = arms[name]["parent"]
            recipe = {k: v for k, v in pair[name].items() if k not in ("name", "checkpoint")}
            known[name] = digest([arms[name]["task"], recipe,
                                  None if parent is None else identity(parent, (*below, name))])
        return known[name]

    for name in arms:
        identity(name)
    require(len(set(known.values())) == len(known), "03§4.2：主训练与附加训练中存在仅名称不同的重复训练")
    return known


def merge(plan, addition):
    """04§4：附加内容只能新增。原计划以副本传给编排代码，返回值不能覆盖任何既有登记。"""
    from rsi.schema import canonical, digest, fields, identifier, require

    fields(addition, "arms notes")
    arms, notes = addition["arms"], addition["notes"]
    result = deepcopy(plan)
    classes, pair = result["classes"], result["pair"]
    require(type(arms) is dict and arms and type(notes) is dict and "attached" not in classes
            and not set(notes) & (RESERVED | set(classes)),
            "04§4：附加训练为空或试图改写原登记")
    canonical(notes)
    known = {**classes["nodes"], **arms}
    fraction = classes["study"]["recipe"]["finetune"]["val_fraction"]
    attached = {}
    for name, arm in arms.items():
        fields(arm, "task parent recipe")
        recipe, task, parent = arm["recipe"], arm["task"], arm["parent"]
        require(identifier(name) not in pair and type(recipe) is dict
                and task in classes["study"]["data"]["tasks"], "04§4：附加臂重名或任务不在原研究内")
        if cpu(recipe):
            # 04§2：树只作同输入对照，不接收权重，也不能成为其他训练的来源。
            require(parent is None and recipe.get("val_fraction") == fraction,
                    "04§2–3：树对照须独立训练并使用相同留出")
        else:
            checkpoint = recipe.get("checkpoint", {})
            require(recipe["finetune"]["val_fraction"] == fraction
                    # 冻结配方把没有来源写成空字符串，与缺省同义。
                    and (parent is None) == (not checkpoint.get("source_task")), "04§3：附加网络的留出或来源不符")
            if parent is not None:
                source = known.get(parent)
                origin = arms[parent]["recipe"] if parent in arms else pair.get(parent)
                require(source and origin and not cpu(origin) and parent != name
                        and checkpoint["source_task"] == source["task"], "03§1.1：附加网络的父任务未登记")
        attached[name] = dict(task=task, parent=parent)
    pair.update({name: deepcopy(arm["recipe"]) for name, arm in arms.items()})
    classes.update(deepcopy(notes), attached=attached)
    classes["recipes"] = dict(classes["recipes"], **{k: digest(pair[k]) for k in attached})
    identities(result)
    return result


def check(plan, jobs, context, hashes, tasks):
    """01§8、03§4.2：逐项复算任务图。顺序可由编排决定，内容和依赖不可以。"""
    from rsi.schema import digest, require

    goal, arms, pair = plan["goal"], links(plan), plan["pair"]
    identities(plan)
    seeds = goal["seeds"]
    require(goal["labels"] == "train" and goal["test_queries"] == 0 and goal["promoted"] is False
            and len(hashes) == 2*len(tasks) and seeds and len(set(seeds)) == len(seeds)
            and all(type(s) is int for s in seeds), "01§8：只允许登记种子的训练内监督")
    fitted, seen, served = {}, set(), set()
    for job in jobs:
        require(type(job) is dict and set(job) == FIELDS and job["arm"] in arms
                and job["role"] in ("train", "predict"), "03§4.2：任务字段、角色或训练臂未登记")
        arm, key = job["arm"], job["fingerprint"]
        link, recipe, train = arms[arm], pair[arm], job["role"] == "train"
        require(key == digest([context, {k: v for k, v in job.items() if k != "fingerprint"}])
                and key not in seen and job["phase"] == "pwm_train", "03§4.2：任务指纹不符或重复")
        view = hashes[2*tasks.index(link["task"]) + (not train)]
        require(job["task_order"] == [link["task"]] and job["view_sha256"] == view,
                "01§8：任务与已核验投影不符，或推理引用了训练标签")
        require(job["backend"] == ("cpu" if cpu(recipe) else "npu"), "04§3：任务类型与设备不匹配")
        if train:
            seed = job["seed"]
            parent = fitted.get((link["parent"], seed)) if link["parent"] is not None else None
            require(type(seed) is int and seed in seeds and (arm, seed) not in fitted
                    and job["recipe_sha256"] == digest(recipe), "04§4：种子、配方或重复训练不符")
            require(job["model"] == parent and (parent is not None or link["parent"] is None),
                    "03§1.1：父任务缺失、跨种子或尚未登记")
            fitted[arm, seed] = key
        else:
            source = job["model"]
            require(not cpu(recipe) and job["seed"] is None and job["recipe_sha256"] is None
                    and source not in served and source in {fitted.get((arm, s)) for s in seeds} - {None},
                    "03§1.1：推理未绑定本臂唯一的训练产物")
            served.add(source)
        seen.add(key)
    require(set(fitted) == {(arm, s) for arm in arms for s in seeds}
            and served == {key for (arm, _), key in fitted.items() if not cpu(pair[arm])},
            "03§4.2：任务图漏臂、缺种子或缺少独立推理")
    if "resources" in goal:
        main = len(plan["classes"]["nodes"])*len(seeds)
        require(main == goal["resources"]["trials"], "03§4：训练次数与原登记不符")
    return jobs


def counts(jobs):
    """03§4：次数只从已核验的任务图推导，编排代码不能自报。"""
    trials = sum(j["role"] == "train" for j in jobs)
    return trials, len(jobs) - trials
