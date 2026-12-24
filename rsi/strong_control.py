"""04 §4、03 §3、03 §4。充分训练的随机初始化强对照（B 臂）与六臂长期对照体系（A–F）。

本模块不重新实现任何指标计算（02 §8 护栏 3），只读取已由独立服务回传或经真实执行的
`val_auc` / `val_ap` 与实际预算回执，完成三项硬约束：
1. 动态匹配实验编号：严禁硬编码 `random0` / `random3` 等序号，统一按任务、架构摘要、
   预算类型与完整配方摘要动态定位实验，缺失或歧义即拒绝生成比较。
2. 真实预算匹配核验：复用 `rsi/levels.py::match` 与预登记容差，基于实际回执核对
   监督样本遍数、更新步数、设备类型、上游预训练依赖链成本与卡时；共享预训练成本口径显式
   记录（全链或预登记摊销），既不遗漏也不重复计量。预算不匹配或证据不足时保留原始指标，
   但禁止生成等预算收益结论与突破标志。
3. 强制独立复验证据链：禁止通过布尔值直接声明 B 臂复验通过。B 臂须经过真实候选训练、
   选参、冻结配方、互不重叠的独立种子复验与防篡改重验，强制绑定配方摘要、架构摘要、
   任务、窗口、训练与验证人群、种子、执行来源和实际预算。

所有输出均标明 `registrable=False`，不替代正式评测。
"""

from __future__ import annotations

from copy import deepcopy
from math import isclose
from statistics import fmean

from rsi import levels, research
from rsi.recorded import bounded, training_choice, valid_hash
from rsi.schema import Blocked, digest, number, require

SCHEMA = "next-six-arm-control-v2"
SELECTION_SCHEMA = "strong-b-selection-v2"
VERIFICATION_SCHEMA = "strong-b-verification-v1"
LR_GRID = (0.002, 0.001, 0.0003, 0.0001, 0.00003)
EPOCH_GRID = (10, 15, 20)
SCHEDULER_GRID = ("warmup_hold_decay", "cosine", "constant")
WEIGHT_DECAY_GRID = (0.0001, 0.001, 0.01)
DROPOUT_GRID = (0.1, 0.2)
# 04 §4。监督人群只有数千人。沿用预训练方案的大批量时，10 轮仅约 40 次更新，B 臂没有训练充分。
# 第 61 批在同窗用批量 32，作为 B 臂的默认上限。更小的基准批量保持不变。
STRONG_B_BATCH = 32
BATCH_GRID = (32, 128)
# 第 61 批两轮短训为 204 次更新，已认定偏短。候选池里至少一项不少于它，才算搜索过充分训练。
MIN_SUPERVISED_UPDATES = 204
ARCH_KEYS = ("tokenizer", "backbone", "width", "group_size", "event_token", "column_chunks")
BUDGET_TAGS = ("equal_supervision", "equal_total_compute", "extended_supervision")
SHARED_PRETRAIN_MODES = ("full_chain", "amortized")


def _effects(values: list[float]) -> dict:
    from rsi import experience
    return experience.effects(values)


def budget_policy(*, equal_supervision_tolerance: float = 0.0,
                  equal_total_tolerance: float = 0.1,
                  total_axis: str = "card_hours",
                  shared_pretrain_mode: str = "full_chain") -> dict:
    """04 §4。预登记等监督预算与等总计算预算容差，直接复用 `levels.match` 校验容差上限（≤ 0.1）。"""
    require(total_axis in ("card_hours", "updates"), "04 §4：等总计算预算只认 card_hours 或 updates")
    require(shared_pretrain_mode in SHARED_PRETRAIN_MODES,
            f"04 §4：共享预训练成本口径只认 {SHARED_PRETRAIN_MODES}")
    # 复用既有契约校验：未知尺度或容差超过 0.1 直接抛错。
    levels.match([], "updates", equal_supervision_tolerance)
    levels.match([], total_axis, equal_total_tolerance)
    policy = dict(
        # 等监督指看过同样多的监督样本。两臂批量可以不同，更新次数不作为相等条件。
        equal_supervision=dict(axis="supervised_samples", tolerance=float(equal_supervision_tolerance)),
        equal_total_compute=dict(axis=total_axis, tolerance=float(equal_total_tolerance),
                                 shared_pretrain_mode=shared_pretrain_mode),
    )
    policy["policy_sha256"] = digest(policy)
    return policy


DEFAULT_BUDGET_POLICY = budget_policy()


def architecture_identity(model_cfg: dict) -> dict:
    """04 §4。按网络拓扑与输入表示唯一标识架构，禁止跨结构混用 B 臂。"""
    require(isinstance(model_cfg, dict) and "backbone" in model_cfg, "04 §4：缺少模型结构定义")
    spec = {k: model_cfg.get(k) for k in ARCH_KEYS if k in model_cfg}
    width = spec.get("width", 256)
    backbone = spec["backbone"]
    group = spec.get("group_size", 0)
    event = "et1" if spec.get("event_token") else "et0"
    label = f"{width}-{backbone}-g{group}-{event}"
    return dict(label=label, spec=spec, sha256=digest(spec))


def strong_batch(finetune: dict) -> int:
    """04 §4。B 臂默认批量。不继承为预训练方案选的大批量，否则更新次数不足。"""
    return min(number(finetune["batch_size"], integer=True, minimum=1), STRONG_B_BATCH)


def expected_updates(users: int, batch_size: int, epochs: int) -> int:
    """03 §4。与 `rsi/experience.py` 核验回执的口径一致，末批不足也计一次更新。"""
    return (users + batch_size - 1) // batch_size * epochs


def starter_recipe(base_recipe: dict, *, epochs: int = 10, lr: float = 0.002,
                   scheduler: str = "warmup_hold_decay", weight_decay: float = 0.0001,
                   dropout: float | None = None, batch_size: int | None = None) -> dict:
    """04 §4。构造与目标结构严格同构的随机初始化强监督起点（默认 10 轮、lr=0.002、批量不超过 32、不冻结骨干）。"""
    require(base_recipe.get("algorithm") == {"name": "next", "version": 1},
            "04 §4：B 臂强对照只针对已登记的 NEXT v1 结构")
    require(type(epochs) is int and epochs >= 1, "03 §5：B 臂训练轮数须为正整数")
    require(3e-5 <= number(lr) <= 2e-3, "04 §4：B 臂学习率搜索范围限定在 [3e-5, 2e-3]")
    recipe = deepcopy(base_recipe)
    recipe["pretrain"] = {"enabled": False}
    ft = recipe["finetune"]
    ft.update(
        initialization="random",
        epochs=epochs,
        lr=float(lr),
        freeze_epochs=0,
        body_lr_scale=1.0,
        history_aux=0.0,
        scheduler=scheduler,
        weight_decay=float(weight_decay),
    )
    if dropout is not None:
        ft["dropout"] = float(dropout)
    ft["batch_size"] = int(batch_size) if batch_size is not None else strong_batch(ft)
    if "aux_objective" in ft:
        ft["aux_objective"] = "none"
    if "aux_init" in ft:
        ft["aux_init"] = "reinit"
    recipe.pop("checkpoint", None)
    return recipe


def search_candidates(base_recipe: dict, *, equal_supervision_epochs: int | None = None,
                      equal_total_epochs: int | None = None) -> list[dict]:
    """04 §4。围绕起点（10 轮、lr=0.002、不冻结）展开学习率、轮数、调度和正则化搜索。

    注意：10 轮预训练 + 10 轮微调对比 20 轮随机初始化仅作为初始候选设计（initial_design_only=True），
    是否真正满足等监督/等总计算预算必须由实际执行回执经 `verify_budget_match` 核验。
    """
    ft = base_recipe["finetune"]
    pre = base_recipe.get("pretrain") or {}
    sup_epochs = equal_supervision_epochs or max(10, int(ft.get("epochs", 10)))
    tot_epochs = equal_total_epochs or max(sup_epochs, int(pre.get("epochs", 0)) + int(ft.get("epochs", 0)))
    base_sched = ft.get("scheduler", "warmup_hold_decay")
    if base_sched not in SCHEDULER_GRID:
        base_sched = "warmup_hold_decay"
    arch = architecture_identity(base_recipe["model"])
    seen = set()
    rows = []

    def add(name: str, budget_tag: str, **kwargs):
        recipe = starter_recipe(base_recipe, **kwargs)
        key = digest(recipe)
        if key in seen:
            return
        seen.add(key)
        rows.append(dict(name=name, budget_tag=budget_tag, architecture=arch,
                         recipe=recipe, recipe_sha256=key,
                         initial_design_only=True, budget_verified=False))

    # 1. 起点及学习率扫描（等监督预算初始候选，范围 3e-5 至 2e-3）
    for lr in LR_GRID:
        tag = "starter" if lr == 0.002 else f"lr_{lr:g}"
        add(f"b_{tag}_e{sup_epochs}", "equal_supervision",
            epochs=sup_epochs, lr=lr, scheduler=base_sched, weight_decay=0.0001)
    # 2. 调度与正则化扫描（保持等监督预算起点 lr=0.002）
    for sched in SCHEDULER_GRID:
        if sched != base_sched:
            add(f"b_sched_{sched}_e{sup_epochs}", "equal_supervision",
                epochs=sup_epochs, lr=0.002, scheduler=sched, weight_decay=0.0001)
    for wd in WEIGHT_DECAY_GRID:
        if wd != 0.0001:
            add(f"b_wd_{wd:g}_e{sup_epochs}", "equal_supervision",
                epochs=sup_epochs, lr=0.002, scheduler=base_sched, weight_decay=wd)
    for drop in DROPOUT_GRID:
        if drop != ft.get("dropout", 0.1):
            add(f"b_drop_{drop:g}_e{sup_epochs}", "equal_supervision",
                epochs=sup_epochs, lr=0.002, scheduler=base_sched, weight_decay=0.0001, dropout=drop)
    # 批量不改变样本遍数。保留基准批量作对照，由选参结果决定，不预设小批量更好。
    for size in sorted({*BATCH_GRID, int(ft["batch_size"])} - {strong_batch(ft)}):
        add(f"b_bs_{size}_e{sup_epochs}", "equal_supervision",
            epochs=sup_epochs, lr=0.002, scheduler=base_sched, weight_decay=0.0001, batch_size=size)
    # 3. 轮数扩展与等总计算预算初始候选（最终须按实际卡时/步数回执核验）
    for ep in sorted({*EPOCH_GRID, tot_epochs}):
        if ep == sup_epochs:
            continue
        btag = "equal_total_compute" if ep == tot_epochs else "extended_supervision"
        add(f"b_lr2e-3_e{ep}", btag, epochs=ep, lr=0.002, scheduler=base_sched, weight_decay=0.0001)
        if ep == tot_epochs:
            add(f"b_lr3e-4_e{ep}", btag, epochs=ep, lr=0.0003, scheduler=base_sched, weight_decay=0.0001)
            add(f"b_lr1e-4_e{ep}", btag, epochs=ep, lr=0.0001, scheduler=base_sched, weight_decay=0.0001)
    return rows


def search_variants(base_recipe: dict, tasks: list[str], *, equal_total_epochs: int | None = None) -> list[dict]:
    """04 §4。将 B 臂关键初始候选转换为研究图可执行 variants，避免仅生成未执行候选。"""
    ft = base_recipe["finetune"]
    pre = base_recipe.get("pretrain") or {}
    sup_epochs = max(10, int(ft.get("epochs", 10)))
    tot_epochs = equal_total_epochs or max(sup_epochs, int(pre.get("epochs", 0)) + int(ft.get("epochs", 0)))
    # 含起点 (10轮, lr=0.002, 不冻结)、中低 lr 探针、强正则以及等总计算预算初始候选。
    specs = [
        dict(lr=0.002, epochs=sup_epochs, freeze_epochs=0, history_aux=0.0, body_lr_scale=1.0,
             scheduler="warmup_hold_decay", weight_decay=0.0001),
        dict(lr=0.0003, epochs=sup_epochs, freeze_epochs=0, history_aux=0.0, body_lr_scale=1.0,
             scheduler="warmup_hold_decay", weight_decay=0.0001),
        dict(lr=0.0001, epochs=sup_epochs, freeze_epochs=0, history_aux=0.0, body_lr_scale=1.0,
             scheduler="cosine", weight_decay=0.001),
        dict(lr=0.002, epochs=tot_epochs, freeze_epochs=0, history_aux=0.0, body_lr_scale=1.0,
             scheduler="warmup_hold_decay", weight_decay=0.0001),
    ]
    rows = []
    for spec in specs:
        patch = {k: v for k, v in spec.items() if k in ft}
        # 只在与基准不同时登记，已用小批量的研究保持原摘要。
        if strong_batch(ft) != ft["batch_size"]:
            patch["batch_size"] = strong_batch(ft)
        if "aux_objective" in ft:
            patch["aux_objective"] = "none"
        if "aux_init" in ft:
            patch["aux_init"] = "reinit"
        for task in tasks:
            rows.append(dict(task=task, finetune=dict(patch)))
    return rows


# ---------------------------------------------------------------------------
# P1-1：动态实验匹配（禁止硬编码 random0 / random3 等实验序号）
# ---------------------------------------------------------------------------

def resolve_arm(pair: dict[str, dict], nodes: dict[str, dict], *,
                task: str, architecture_sha256: str, recipe_sha256: str,
                budget_tag: str, random_only: bool = True) -> dict:
    """04 §4。按任务、模型架构摘要、预算类型与完整配方摘要动态定位实验臂。

    缺失或存在歧义（多于一个匹配）一律抛出 Blocked，拒绝生成对应比较。
    """
    require(budget_tag in BUDGET_TAGS, f"04 §4：未知预算类型 {budget_tag}")
    valid_hash(architecture_sha256)
    valid_hash(recipe_sha256)
    matches = []
    for arm, recipe in pair.items():
        node = nodes.get(arm)
        if not node or node.get("task") != task:
            continue
        if random_only:
            if recipe.get("pretrain", {}).get("enabled") is not False:
                continue
            if recipe.get("finetune", {}).get("initialization") != "random":
                continue
        if architecture_identity(recipe["model"])["sha256"] != architecture_sha256:
            continue
        if digest(recipe) != recipe_sha256:
            continue
        matches.append(arm)
    require(len(matches) == 1,
            f"04 §4：任务 {task} 预算 {budget_tag} 的 B 臂匹配{'缺失' if not matches else '存在歧义'}（匹配 {len(matches)} 项），拒绝生成比较")
    return dict(
        arm=matches[0],
        task=task,
        budget_tag=budget_tag,
        architecture_sha256=architecture_sha256,
        recipe_sha256=recipe_sha256,
    )


def resolve_study_b_arms(study: dict, *, base_recipe: dict,
                         equal_supervision_recipe: dict,
                         equal_total_recipe: dict,
                         study_name: str | None = None) -> dict:
    """04 §4。动态解析强对照研究中每个任务的等监督与等总计算初始候选臂，兼容任意任务数、顺序与候选排布。"""
    pair, nodes = research.design(study)
    arch = architecture_identity(base_recipe["model"])
    sup_arch = architecture_identity(equal_supervision_recipe["model"])["sha256"]
    tot_arch = architecture_identity(equal_total_recipe["model"])["sha256"]
    require(sup_arch == arch["sha256"] and tot_arch == arch["sha256"],
            "04 §4：等监督或等总计算 B 臂配方与目标模型架构不一致")
    sup_sha = digest(equal_supervision_recipe)
    tot_sha = digest(equal_total_recipe)
    require(sup_sha != tot_sha,
            "04 §4：等监督预算与等总计算预算候选配方摘要相同，存在歧义")
    by_task = {}
    for task in study["data"]["tasks"]:
        sup_match = resolve_arm(pair, nodes, task=task, architecture_sha256=arch["sha256"],
                                recipe_sha256=sup_sha, budget_tag="equal_supervision")
        tot_match = resolve_arm(pair, nodes, task=task, architecture_sha256=arch["sha256"],
                                recipe_sha256=tot_sha, budget_tag="equal_total_compute")
        require(sup_match["arm"] != tot_match["arm"],
                f"04 §4：任务 {task} 的等监督与等总计算预算映射到了同一实验臂 {sup_match['arm']}")
        if study_name:
            sup_match["ref"] = f"{study_name}/{sup_match['arm']}"
            tot_match["ref"] = f"{study_name}/{tot_match['arm']}"
        by_task[task] = dict(equal_supervision=sup_match, equal_total_compute=tot_match)
    return dict(
        study_sha256=digest(study),
        study_name=study_name,
        architecture=arch,
        tasks=list(study["data"]["tasks"]),
        by_task=by_task,
    )


def resolve_reference_arms(study: dict, *, study_name: str | None = None) -> dict:
    """04 §4。按任务动态定位参考研究中的 C/D/E 臂，不硬编码臂编号。"""
    pair, nodes = research.design(study)
    arch = architecture_identity(study["recipe"]["model"])
    ft = study["recipe"]["finetune"]
    by_task = {}
    for task in study["data"]["tasks"]:
        if study["factor"] == "finetune.history_aux" and ft.get("history_aux", 0) > 0:
            c_arm = f"untrained-{task}" if f"untrained-{task}" in pair else f"random-{task}"
            d_arm = f"ablation-{task}"
            e_arm = f"candidate-{task}"
        else:
            has_aux = ft.get("history_aux", 0) > 0 and ft.get("aux_objective", "distribution") != "none"
            c_arm = f"random-{task}"
            d_arm = None if has_aux else f"candidate-{task}"
            e_arm = f"candidate-{task}" if has_aux else None
        entry = {}
        for label, arm in (("C", c_arm), ("D", d_arm), ("E", e_arm)):
            if arm is None:
                entry[label] = None
                continue
            require(arm in pair and nodes[arm]["task"] == task, f"04 §4：参考研究缺少任务 {task} 的 {label} 臂 {arm}")
            item = dict(arm=arm, task=task, architecture_sha256=arch["sha256"], recipe_sha256=digest(pair[arm]))
            if study_name:
                item["ref"] = f"{study_name}/{arm}"
            entry[label] = item
        by_task[task] = entry
    return dict(study_sha256=digest(study), study_name=study_name, architecture=arch,
                tasks=list(study["data"]["tasks"]), by_task=by_task)


# ---------------------------------------------------------------------------
# 执行回执抽取与规范校验
# ---------------------------------------------------------------------------

def _supervised_steps(row: dict) -> int | None:
    val = row.get("finetune_updates")
    if val is None:
        val = row.get("supervised_steps")
    return val


def _supervised_samples(row: dict) -> int | None:
    """04 §4、03 §4。监督样本遍数为用户数乘轮数，须与回执更新次数吻合，不能只凭登记轮数。"""
    users, epochs, batch = (row.get(k) for k in ("users", "finetune_epochs", "finetune_batch"))
    if any(type(v) is not int or v < 1 for v in (users, epochs, batch)):
        return None
    return users * epochs if _supervised_steps(row) == expected_updates(users, batch, epochs) else None


def rows_from_observation(record: dict, *, arm: str, task: str | None = None) -> dict[int, dict]:
    """04 §4。从 `rsi.experience.analyze` 回传中抽取指定实验臂的完整实测与溯源记录。"""
    doc = record["study"]
    pair, nodes = research.design(doc)
    require(arm in pair and arm in nodes, f"04 §4：研究中不存在实验臂 {arm}")
    expected_task = nodes[arm]["task"]
    if task is not None:
        require(expected_task == task, f"04 §4：实验臂 {arm} 属于任务 {expected_task}，与请求的 {task} 不符")
    recipe = pair[arm]
    arch = architecture_identity(recipe["model"])
    recipe_sha = digest(recipe)
    # 统计同批次、同种子下共享同一预训练上游的任务数量，用于共享预训练成本口径审计。
    shared_counts: dict[tuple[str, int], int] = {}
    for row in record["scale"]:
        pj = row.get("pretrain_job")
        if pj:
            shared_counts[(pj, row["seed"])] = shared_counts.get((pj, row["seed"]), 0) + 1
    out: dict[int, dict] = {}
    for row in record["scale"]:
        if row["arm"] != arm:
            continue
        s = row["seed"]
        pj = row.get("pretrain_job")
        out[s] = dict(
            arm=arm,
            seed=s,
            task=row["task"],
            anchor=row["anchor"],
            scope=row["scope"],
            val_auc=row["val_auc"],
            val_ap=row["val_ap"],
            users=row["users"],
            training=row.get("training"),
            population=row["population"],
            validation=row["validation"],
            device=row["device"],
            origin_device=row.get("origin_device"),
            phase=row.get("phase"),
            parent=row.get("parent"),
            pretrain_job=pj,
            shared_pretrain_tasks=shared_counts.get((pj, s), 1) if pj else 0,
            pretrain_updates=row.get("pretrain_updates", 0),
            finetune_updates=row.get("finetune_updates"),
            supervised_steps=row.get("finetune_updates"),
            finetune_epochs=recipe["finetune"]["epochs"],
            finetune_batch=recipe["finetune"]["batch_size"],
            chain_updates=row.get("chain_updates"),
            updates=row.get("updates"),
            card_hours=row.get("card_hours"),
            chain_hours=row.get("chain_hours"),
            pretrain_card_hours=row.get("pretrain_card_hours"),
            seconds=row.get("seconds"),
            pretrain_seconds=row.get("pretrain_seconds"),
            finetune_seconds=row.get("finetune_seconds"),
            receipt=row.get("receipt"),
            job=row.get("job"),
            source=row.get("source"),
            inputs=row.get("inputs"),
            evidence=row.get("evidence"),
            env=row.get("env"),
            architecture_sha256=arch["sha256"],
            recipe_sha256=recipe_sha,
        )
    require(len(out) == len(doc["seeds"]), f"04 §4：实验臂 {arm} 缺少完整种子记录")
    return out


def _validate_receipt_row(row: dict, *, seed: int, label: str, require_card_hours_pos: bool = True) -> dict:
    require(isinstance(row, dict), f"04 §4：{label} 种子 {seed} 缺少执行记录")
    bounded(row["val_auc"])
    bounded(row["val_ap"])
    valid_hash(row.get("receipt"))
    valid_hash(row.get("job"))
    require(isinstance(row.get("task"), str) and row["task"].strip(), f"04 §4：{label} 缺少任务名")
    number(row.get("anchor"), integer=True)
    valid_hash(row.get("scope"))
    valid_hash(row.get("training"))
    valid_hash(row.get("population"))
    valid_hash(row.get("validation"))
    number(row.get("users"), integer=True, minimum=1)
    require(isinstance(row.get("device"), str) and row["device"].strip(), f"04 §4：{label} 缺少设备类型")
    steps = _supervised_steps(row)
    number(steps, integer=True, minimum=1)
    require(_supervised_samples(row) is not None, f"03 §4：{label} 种子 {seed} 的更新次数与用户数、批量和轮数不符")
    ch = number(row.get("card_hours"), minimum=0)
    if require_card_hours_pos:
        require(ch > 0, f"03 §4：{label} 缺少正实测卡时")
    require(number(row.get("seconds")) > 0, f"03 §4：{label} 缺少正实测耗时")
    valid_hash(row.get("source"))
    valid_hash(row.get("inputs"))
    valid_hash(row.get("evidence"))
    require(isinstance(row.get("env"), str) and row["env"].strip(), f"04 §4：{label} 缺少执行环境标识")
    valid_hash(row.get("architecture_sha256"))
    valid_hash(row.get("recipe_sha256"))
    return dict(
        seed=seed,
        task=row["task"],
        anchor=row["anchor"],
        scope=row["scope"],
        val_auc=float(row["val_auc"]),
        val_ap=float(row["val_ap"]),
        users=int(row["users"]),
        training=row["training"],
        population=row["population"],
        validation=row["validation"],
        device=row["device"],
        finetune_updates=int(steps),
        supervised_steps=int(steps),
        finetune_epochs=int(row["finetune_epochs"]),
        finetune_batch=int(row["finetune_batch"]),
        pretrain_updates=int(row.get("pretrain_updates", 0)),
        card_hours=float(ch),
        seconds=float(row["seconds"]),
        receipt=row["receipt"],
        job=row["job"],
        source=row["source"],
        inputs=row["inputs"],
        evidence=row["evidence"],
        env=row["env"],
        architecture_sha256=row["architecture_sha256"],
        recipe_sha256=row["recipe_sha256"],
        phase=row.get("phase", "random"),
    )


# ---------------------------------------------------------------------------
# P1-3：真实候选训练 → 选参 → 冻结配方 → 独立种子复验 → 防篡改重验
# ---------------------------------------------------------------------------

def _check_budget_fields(row: dict, recipe: dict, label: str) -> None:
    ft = recipe["finetune"]
    require((row["finetune_epochs"], row["finetune_batch"]) == (ft["epochs"], ft["batch_size"]),
            f"03 §4：{label} 回执的轮数或批量与冻结配方不一致")


def _trained_enough(updates: dict[str, int]) -> bool:
    """04 §4。至少搜索过一项训练充分的候选。大批量候选若在同一池中胜出，仍是有效选择。"""
    return max(updates.values()) >= MIN_SUPERVISED_UPDATES


def select_candidate(candidate_rows: dict[str, dict[int, dict]], *,
                     candidate_recipes: dict[str, dict],
                     candidates: list[str],
                     selection_seeds: list[int],
                     budget_tag: str = "equal_supervision",
                     expected_architecture: dict | None = None) -> dict:
    """04 §4。仅在独立选参种子上基于真实执行回执选定并冻结 B 臂配方。"""
    require(budget_tag in BUDGET_TAGS, f"04 §4：未知 B 臂预算类型 {budget_tag}")
    require(bool(candidates) and len(set(candidates)) == len(candidates), "04 §4：B 臂候选名称空或重复")
    require(bool(selection_seeds) and len(set(selection_seeds)) == len(selection_seeds),
            "03 §3：B 臂选参种子空或重复")
    arch = None
    context_key = None
    cohorts_by_seed: dict[int, tuple] = {}
    seen_receipts, seen_jobs = set(), set()
    scores: dict[str, dict[int, float]] = {}
    updates: dict[str, int] = {}
    frozen_recipes: dict[str, str] = {}

    for arm in candidates:
        require(arm in candidate_recipes and isinstance(candidate_recipes[arm], dict),
                f"04 §4：B 臂候选 {arm} 缺少完整配方")
        recipe = candidate_recipes[arm]
        require(recipe.get("pretrain", {}).get("enabled") is False
                and recipe.get("finetune", {}).get("initialization") == "random"
                and recipe.get("finetune", {}).get("freeze_epochs", 0) == 0
                and 3e-5 <= number(recipe.get("finetune", {}).get("lr")) <= 2e-3,
                f"04 §4：B 臂候选 {arm} 不满足随机初始化、不冻结且学习率在 [3e-5, 2e-3] 约束")
        cur_arch = architecture_identity(recipe["model"])
        if expected_architecture is not None:
            require(cur_arch["sha256"] == expected_architecture["sha256"],
                    f"04 §4：B 臂候选 {arm} 架构与目标结构不一致")
        if arch is None:
            arch = cur_arch
        else:
            require(cur_arch["sha256"] == arch["sha256"], "04 §4：B 臂候选集内部架构不一致")
        rec_sha = digest(recipe)
        frozen_recipes[arm] = rec_sha
        require(arm in candidate_rows and set(selection_seeds) <= set(candidate_rows[arm]),
                f"04 §4：B 臂候选 {arm} 缺少完整选参种子真实执行记录")
        scores[arm] = {}
        for s in selection_seeds:
            row = _validate_receipt_row(candidate_rows[arm][s], seed=s, label=f"B 臂选参 {arm}")
            require(row["architecture_sha256"] == arch["sha256"],
                    f"04 §4：B 臂候选 {arm} 种子 {s} 架构摘要不匹配")
            require(row["recipe_sha256"] == rec_sha,
                    f"04 §4：B 臂候选 {arm} 种子 {s} 执行配方与登记配方不一致")
            _check_budget_fields(row, recipe, f"B 臂候选 {arm} 种子 {s}")
            updates[arm] = min(updates.get(arm, row["finetune_updates"]), row["finetune_updates"])
            require(row["receipt"] not in seen_receipts and row["job"] not in seen_jobs,
                    f"03 §1.1：B 臂选参回执或作业重复（{arm}, seed={s}）")
            seen_receipts.add(row["receipt"])
            seen_jobs.add(row["job"])
            ctx = (row["task"], row["anchor"], row["scope"], row["source"], row["inputs"], row["env"])
            if context_key is None:
                context_key = ctx
            else:
                require(ctx == context_key, "04 §4：B 臂选参候选跨任务、跨窗口或跨执行来源")
            cohort = (row["training"], row["population"], row["validation"], row["users"])
            if s not in cohorts_by_seed:
                cohorts_by_seed[s] = cohort
            else:
                require(cohort == cohorts_by_seed[s], f"01 §8：B 臂选参种子 {s} 训练/留出人群不一致")
            scores[arm][s] = row["val_auc"]

    require(_trained_enough(updates),
            f"04 §4：B 臂候选最多只有 {max(updates.values())} 次更新，少于 {MIN_SUPERVISED_UPDATES} 次，"
            "不能作为充分训练的强对照，请减小批量或增加轮数")
    chosen = training_choice(scores, candidates=candidates, seeds=selection_seeds)
    ranking = sorted(
        (dict(candidate=a, recipe_sha256=frozen_recipes[a],
              mean_val_auc=fmean(scores[a][s] for s in selection_seeds)) for a in candidates),
        key=lambda r: (-r["mean_val_auc"], candidates.index(r["candidate"])),
    )
    task, anchor, scope, source, inputs, env = context_key
    payload = dict(
        schema=SELECTION_SCHEMA,
        budget_tag=budget_tag,
        selected=chosen,
        selected_recipe=deepcopy(candidate_recipes[chosen]),
        selected_recipe_sha256=frozen_recipes[chosen],
        candidates=list(candidates),
        candidate_recipes=frozen_recipes,
        candidate_updates=updates,
        selection_seeds=list(selection_seeds),
        selection_scores={a: {str(s): scores[a][s] for s in selection_seeds} for a in candidates},
        ranking=ranking,
        architecture=arch,
        task=task,
        anchor=anchor,
        scope=scope,
        provenance=dict(source=source, inputs=inputs, env=env),
        receipts=sorted(seen_receipts),
        jobs=sorted(seen_jobs),
    )
    return dict(payload, selection_sha256=digest(payload))


def _check_selection_integrity(selection: dict) -> dict:
    require(isinstance(selection, dict) and selection.get("schema") == SELECTION_SCHEMA,
            "04 §4：缺少合法的 B 臂选参冻结记录")
    sha = valid_hash(selection.get("selection_sha256"))
    body = {k: v for k, v in selection.items() if k != "selection_sha256"}
    require(digest(body) == sha, "03 §1.1：B 臂选参记录被篡改")
    candidates = selection["candidates"]
    sel_seeds = selection["selection_seeds"]
    require(bool(candidates) and len(set(candidates)) == len(candidates), "04 §4：选参候选非法")
    require(bool(sel_seeds) and len(set(sel_seeds)) == len(sel_seeds), "03 §3：选参种子非法")
    require(set(selection["candidate_updates"]) == set(candidates) and _trained_enough(selection["candidate_updates"]),
            "04 §4：B 臂选参缺少训练充分的候选")
    scores = {a: {s: bounded(selection["selection_scores"][a][str(s)]) for s in sel_seeds} for a in candidates}
    recomputed = training_choice(scores, candidates=candidates, seeds=sel_seeds)
    require(recomputed == selection["selected"], "04 §4：选定 B 臂与选参分数重算结果不一致")
    rec_sha = digest(selection["selected_recipe"])
    require(rec_sha == selection["selected_recipe_sha256"] == selection["candidate_recipes"][recomputed],
            "04 §4：选定 B 臂配方与冻结摘要不一致")
    arch = architecture_identity(selection["selected_recipe"]["model"])
    require(arch == selection["architecture"], "04 §4：选定 B 臂架构摘要不一致")
    return selection


def verify_selection(selection: dict, verification_rows: dict[int, dict], *,
                     verification_seeds: list[int]) -> dict:
    """04 §4、03 §3。用互不重叠的独立种子复验冻结选定的 B 臂配方，强制绑定配方/架构/窗口/人群/来源/预算。"""
    _check_selection_integrity(selection)
    sel_seeds = selection["selection_seeds"]
    require(bool(verification_seeds) and len(set(verification_seeds)) == len(verification_seeds),
            "03 §3：B 臂复验种子空或重复")
    require(set(sel_seeds).isdisjoint(verification_seeds),
            "04 §4：B 臂复验种子与选参种子重叠，禁止事后在同种子选优")
    arch_sha = selection["architecture"]["sha256"]
    rec_sha = selection["selected_recipe_sha256"]
    prov = selection["provenance"]
    sel_receipts = set(selection["receipts"])
    sel_jobs = set(selection["jobs"])
    seen_receipts, seen_jobs = set(), set()
    clean_rows: dict[str, dict] = {}
    aucs, aps, updates, hours, seconds = [], [], [], [], []
    for s in verification_seeds:
        require(s in verification_rows, f"04 §4：B 臂复验缺少种子 {s}")
        row = _validate_receipt_row(verification_rows[s], seed=s, label="B 臂独立复验")
        require(row["architecture_sha256"] == arch_sha,
                "04 §4：B 臂复验架构与选定架构不匹配，禁止跨结构借用对照")
        require(row["recipe_sha256"] == rec_sha,
                "04 §4：B 臂复验配方与选定配方不一致，禁止事后替换配方")
        _check_budget_fields(row, selection["selected_recipe"], f"B 臂复验种子 {s}")
        require(row["task"] == selection["task"],
                "04 §4：B 臂复验任务与选参任务不一致")
        require(row["anchor"] == selection["anchor"] and row["scope"] == selection["scope"],
                "04 §4：B 臂复验窗口与选参窗口不一致，禁止跨窗口借用结果")
        require(row["source"] == prov["source"] and row["inputs"] == prov["inputs"]
                and row["env"] == prov["env"],
                "03 §1.1：B 臂复验执行来源（代码、输入或环境）与选参不一致")
        require(row["receipt"] not in sel_receipts and row["receipt"] not in seen_receipts
                and row["job"] not in sel_jobs and row["job"] not in seen_jobs,
                "03 §1.1：B 臂复验回执与选参回执重复或自重复")
        seen_receipts.add(row["receipt"])
        seen_jobs.add(row["job"])
        clean_rows[str(s)] = row
        aucs.append(row["val_auc"])
        aps.append(row["val_ap"])
        updates.append(row["finetune_updates"])
        hours.append(row["card_hours"])
        seconds.append(row["seconds"])
    payload = dict(
        schema=VERIFICATION_SCHEMA,
        budget_tag=selection["budget_tag"],
        selected=selection["selected"],
        selected_recipe_sha256=rec_sha,
        architecture=selection["architecture"],
        task=selection["task"],
        anchor=selection["anchor"],
        scope=selection["scope"],
        provenance=prov,
        selection=selection,
        selection_seeds=list(sel_seeds),
        verification_seeds=list(verification_seeds),
        verification_rows=clean_rows,
        mean_val_auc=fmean(aucs),
        mean_val_ap=fmean(aps),
        mean_updates=fmean(updates),
        mean_card_hours=fmean(hours),
        mean_seconds=fmean(seconds),
        registrable=False,
    )
    return dict(payload, verification_sha256=digest(payload))


def audit_verification(verification: object, *,
                       expected_architecture: dict,
                       expected_task: str,
                       expected_seeds: list[int],
                       expected_rows: dict[int, dict] | None = None,
                       expected_anchor: int | None = None,
                       expected_scope: str | None = None,
                       expected_provenance: dict | None = None,
                       expected_cohorts: dict[int, dict] | None = None,
                       expected_budget_tag: str | None = None) -> dict:
    """04 §4。防篡改重验 B 臂独立复验证据。严禁接受调用方直接提供的布尔值。"""
    if isinstance(verification, bool):
        raise Blocked("04 §4：禁止通过布尔值直接声明 B 臂独立复验通过")
    if verification is None:
        return dict(valid=False, status="insufficient_evidence",
                    reasons=["缺少 B 臂独立种子复验证据（须经真实候选选参、冻结配方与独立种子复验）"],
                    rows=None)
    require(isinstance(verification, dict) and verification.get("schema") == VERIFICATION_SCHEMA,
            "04 §4：伪造或无效的 B 臂复验证据对象（禁止以 verified 布尔标记替代证据链）")
    sha = valid_hash(verification.get("verification_sha256"))
    body = {k: v for k, v in verification.items() if k != "verification_sha256"}
    require(digest(body) == sha, "03 §1.1：B 臂独立复验证据被篡改")
    selection = _check_selection_integrity(verification["selection"])
    sel_seeds = selection["selection_seeds"]
    ver_seeds = verification["verification_seeds"]
    require(bool(ver_seeds) and len(set(ver_seeds)) == len(ver_seeds), "03 §3：复验种子非法")
    require(set(sel_seeds).isdisjoint(ver_seeds), "04 §4：B 臂复验种子与选参种子重叠")
    require(set(expected_seeds) <= set(ver_seeds),
            "04 §4：B 臂独立复验未覆盖全部待对照种子")
    require(isinstance(expected_architecture, dict) and "sha256" in expected_architecture,
            "04 §4：缺少目标模型架构摘要")
    require(verification["architecture"]["sha256"] == expected_architecture["sha256"]
            == selection["architecture"]["sha256"],
            "04 §4：B 臂架构摘要与目标模型不一致")
    require(verification["selected_recipe_sha256"] == selection["selected_recipe_sha256"],
            "04 §4：复验配方摘要与选定配方不一致")
    require(verification["task"] == expected_task == selection["task"],
            "04 §4：B 臂任务与目标任务不一致")
    if expected_budget_tag is not None:
        require(verification["budget_tag"] == expected_budget_tag == selection["budget_tag"],
                f"04 §4：B 臂预算类型 {verification['budget_tag']} 与要求的 {expected_budget_tag} 不一致")
    if expected_anchor is not None:
        require(verification["anchor"] == expected_anchor == selection["anchor"],
                "04 §4：B 臂复验窗口锚点与待评估研究不一致，禁止跨窗口借用结果")
    if expected_scope is not None:
        require(verification["scope"] == expected_scope == selection["scope"],
                "04 §4：B 臂复验数据范围与待评估研究不一致，禁止跨窗口借用结果")
    if expected_provenance is not None:
        for k in ("source", "inputs", "env"):
            if expected_provenance.get(k) is not None:
                require(verification["provenance"][k] == expected_provenance[k] == selection["provenance"][k],
                        f"03 §1.1：B 臂执行来源 {k} 与待评估研究不一致")

    sel_receipts = set(selection["receipts"])
    sel_jobs = set(selection["jobs"])
    audited_rows: dict[int, dict] = {}
    for s in expected_seeds:
        raw = verification["verification_rows"].get(str(s))
        require(raw is not None, f"04 §4：B 臂复验证据缺少种子 {s}")
        row = _validate_receipt_row(raw, seed=s, label="B 臂复验重核")
        require(row["recipe_sha256"] == selection["selected_recipe_sha256"],
                "04 §4：B 臂复验逐种子配方与选定配方不一致")
        _check_budget_fields(row, selection["selected_recipe"], f"B 臂复验重核种子 {s}")
        require(row["architecture_sha256"] == expected_architecture["sha256"],
                "04 §4：B 臂复验逐种子架构与目标架构不一致")
        require(row["task"] == expected_task, "04 §4：B 臂复验逐种子任务不一致")
        if expected_anchor is not None:
            require(row["anchor"] == expected_anchor, "04 §4：B 臂复验逐种子窗口不一致")
        if expected_scope is not None:
            require(row["scope"] == expected_scope, "04 §4：B 臂复验逐种子范围不一致")
        require(row["receipt"] not in sel_receipts and row["job"] not in sel_jobs,
                "03 §1.1：B 臂复验回执与选参回执重叠")
        if expected_cohorts and s in expected_cohorts:
            coh = expected_cohorts[s]
            for ck in ("training", "population", "validation", "users"):
                if coh.get(ck) is not None:
                    require(row[ck] == coh[ck], f"01 §8：B 臂种子 {s} 的 {ck} 与 E 臂不一致")
        if expected_rows is not None and s in expected_rows:
            ext = expected_rows[s]
            for ek in ("val_auc", "val_ap", "receipt", "recipe_sha256", "architecture_sha256"):
                if ek in ext and ext[ek] is not None:
                    require(ext[ek] == row[ek], f"03 §1.1：传入 B 臂读数与独立复验证据 {ek} 不一致")
        audited_rows[s] = row
    return dict(
        valid=True,
        status="verified",
        reasons=[],
        selected=selection["selected"],
        selected_recipe_sha256=selection["selected_recipe_sha256"],
        selection_sha256=selection["selection_sha256"],
        verification_sha256=sha,
        selection_seeds=list(sel_seeds),
        verification_seeds=list(ver_seeds),
        rows=audited_rows,
    )


# ---------------------------------------------------------------------------
# P1-2：复用 levels.match 的真实预算匹配核验（等监督 & 等总计算）
# ---------------------------------------------------------------------------

def _pair_delta(left_by_seed: dict[int, dict], right_by_seed: dict[int, dict], seeds: list[int]) -> dict:
    """04 §4。按同种子配对计算 ΔAUC 与 ΔAP；缺失任一种子则拒绝凑数。"""
    for s in seeds:
        require(s in left_by_seed and s in right_by_seed, f"04 §4：配对缺少种子 {s}")
        for side in (left_by_seed[s], right_by_seed[s]):
            bounded(side["val_auc"])
            bounded(side["val_ap"])
    return dict(
        val_auc=_effects([left_by_seed[s]["val_auc"] - right_by_seed[s]["val_auc"] for s in seeds]),
        val_ap=_effects([left_by_seed[s]["val_ap"] - right_by_seed[s]["val_ap"] for s in seeds]),
        left_mean_auc=fmean(left_by_seed[s]["val_auc"] for s in seeds),
        right_mean_auc=fmean(right_by_seed[s]["val_auc"] for s in seeds),
        left_mean_ap=fmean(left_by_seed[s]["val_ap"] for s in seeds),
        right_mean_ap=fmean(right_by_seed[s]["val_ap"] for s in seeds),
    )


def _budget_summary(rows_by_seed: dict[int, dict] | None, seeds: list[int]) -> dict | None:
    if not rows_by_seed:
        return None
    sup_steps = [_supervised_steps(rows_by_seed[s]) for s in seeds if _supervised_steps(rows_by_seed[s]) is not None]
    samples = [n for s in seeds if (n := _supervised_samples(rows_by_seed[s])) is not None]
    pre_steps = [rows_by_seed[s].get("pretrain_updates", rows_by_seed[s].get("pretrain_steps", 0)) for s in seeds]
    chain_updates = [rows_by_seed[s].get("chain_updates") for s in seeds if rows_by_seed[s].get("chain_updates") is not None]
    secs = [rows_by_seed[s].get("seconds") for s in seeds if rows_by_seed[s].get("seconds") is not None]
    hours = [rows_by_seed[s].get("card_hours") for s in seeds if rows_by_seed[s].get("card_hours") is not None]
    chain_hours = [rows_by_seed[s].get("chain_hours") for s in seeds if rows_by_seed[s].get("chain_hours") is not None]
    devices = sorted({rows_by_seed[s].get("device") for s in seeds if rows_by_seed[s].get("device")})
    users = sorted({rows_by_seed[s].get("users") for s in seeds if rows_by_seed[s].get("users") is not None})
    return dict(
        devices=devices,
        users=users,
        mean_pretrain_steps=fmean(pre_steps) if pre_steps else 0.0,
        mean_supervised_steps=fmean(sup_steps) if sup_steps else None,
        mean_supervised_samples=fmean(samples) if samples else None,
        mean_total_steps=(fmean(chain_updates) if chain_updates
                          else (fmean(pre_steps) + fmean(sup_steps)) if sup_steps else None),
        mean_seconds=fmean(secs) if secs else None,
        mean_card_hours=fmean(hours) if hours else None,
        mean_chain_hours=fmean(chain_hours) if chain_hours else None,
    )


def _extract_e_total_cost(e_row: dict, *, shared_mode: str) -> tuple[float | None, float | None, dict, str | None]:
    """03 §4、04 §4。核算 E 臂完整预训练依赖链总成本，显式区分共享预训练口径，防止遗漏或重复计量。"""
    phase = e_row.get("phase")
    if phase not in ("joint", "reuse"):
        return None, None, dict(mode=shared_mode, phase=phase), "缺少 E 臂执行阶段（joint/reuse），无法核验预训练依赖链成本"
    device = e_row.get("device")
    origin_device = e_row.get("origin_device")
    sup_steps = _supervised_steps(e_row)
    own_hours = e_row.get("card_hours")
    if not isinstance(device, str) or not device.strip() or sup_steps is None or own_hours is None:
        return None, None, dict(mode=shared_mode, phase=phase), "E 臂缺少设备、监督步数或实测卡时回执"
    if origin_device is not None and origin_device != device:
        return None, None, dict(mode=shared_mode, phase=phase, device=device, origin_device=origin_device), (
            f"预训练上游设备（{origin_device}）与微调设备（{device}）不一致，禁止跨设备汇总总计算预算")
    if phase == "joint":
        pre_steps = e_row.get("pretrain_updates", e_row.get("pretrain_steps"))
        if pre_steps is None or pre_steps <= 0:
            return None, None, dict(mode=shared_mode, phase=phase), "joint 阶段缺少正预训练步数回执"
        ch = e_row.get("chain_hours")
        if ch is not None and abs(float(ch) - float(own_hours)) > 1e-8:
            return None, None, dict(mode=shared_mode, phase=phase, own_hours=own_hours, chain_hours=ch), (
                "joint 阶段 chain_hours 与 card_hours 不一致，疑似重复计量预训练成本")
        total_updates = float(pre_steps) + float(sup_steps)
        if shared_mode == "full_chain":
            return float(own_hours), total_updates, dict(
                mode="full_chain", phase="joint", pretrain_included=True,
                double_counted=False, own_hours=float(own_hours), total_hours=float(own_hours),
                total_updates=total_updates,
            ), None
        # amortized 模式必须持有独立预训练卡时回执，不能用自报秒数拆账（03 §4）。
        pre_hours = e_row.get("pretrain_card_hours")
        n_tasks = e_row.get("shared_pretrain_tasks")
        if pre_hours is None or pre_hours <= 0 or not (isinstance(n_tasks, int) and n_tasks >= 1):
            return None, None, dict(mode="amortized", phase="joint"), (
                "共享预训练摊销口径缺少独立预训练卡时回执或共享任务数（03 §4 禁止用自报微调秒数拆账）")
        ft_hours = float(own_hours) - float(pre_hours)
        if ft_hours < 0:
            return None, None, dict(mode="amortized", phase="joint"), "独立预训练卡时大于总卡时，计量冲突"
        eff_hours = ft_hours + float(pre_hours) / n_tasks
        eff_updates = float(sup_steps) + float(pre_steps) / n_tasks
        return eff_hours, eff_updates, dict(
            mode="amortized", phase="joint", shared_pretrain_tasks=n_tasks,
            pretrain_card_hours=float(pre_hours), amortized_pretrain_hours=float(pre_hours) / n_tasks,
            finetune_hours=ft_hours, total_hours=eff_hours, total_updates=eff_updates,
            pretrain_included=True, double_counted=False,
        ), None

    # phase == "reuse"：必须具备上游预训练作业身份、同设备校验与完整依赖链成本，禁止遗漏预训练开销。
    if not e_row.get("pretrain_job") or not isinstance(origin_device, str) or origin_device != device:
        return None, None, dict(mode=shared_mode, phase="reuse"), (
            "复用预训练快照缺少上游预训练作业标识或同设备上游记录，无法核验完整依赖链成本")
    chain_updates = e_row.get("chain_updates")
    if chain_updates is None or chain_updates <= sup_steps:
        return None, None, dict(mode=shared_mode, phase="reuse"), (
            "复用预训练快照缺少大于微调步数的完整依赖链更新步数（chain_updates），遗漏预训练步数")
    pre_hours = e_row.get("pretrain_card_hours")
    chain_hours = e_row.get("chain_hours")
    if shared_mode == "full_chain":
        if pre_hours is not None:
            if float(pre_hours) <= 0:
                return None, None, dict(mode="full_chain", phase="reuse"), "独立预训练卡时回执非正"
            total_hours = float(own_hours) + float(pre_hours)
            source_kind = "pretrain_card_hours+card_hours"
        elif chain_hours is not None and float(chain_hours) > float(own_hours):
            total_hours = float(chain_hours)
            source_kind = "chain_hours"
        else:
            return None, None, dict(mode="full_chain", phase="reuse"), (
                "复用预训练快照缺少上游预训练卡时（chain_hours 缺失或未大于微调卡时），遗漏预训练成本")
        return total_hours, float(chain_updates), dict(
            mode="full_chain", phase="reuse", pretrain_job=e_row["pretrain_job"],
            shared_pretrain_tasks=e_row.get("shared_pretrain_tasks", 1),
            own_finetune_hours=float(own_hours), total_hours=total_hours,
            total_updates=float(chain_updates), cost_source=source_kind,
            pretrain_included=True, double_counted=False,
        ), None

    # reuse + amortized
    n_tasks = e_row.get("shared_pretrain_tasks")
    if pre_hours is None or float(pre_hours) <= 0 or not (isinstance(n_tasks, int) and n_tasks >= 1):
        return None, None, dict(mode="amortized", phase="reuse"), (
            "复用预训练摊销口径缺少独立预训练卡时回执（pretrain_card_hours）或共享任务数")
    pre_updates = float(chain_updates) - float(sup_steps)
    eff_hours = float(own_hours) + float(pre_hours) / n_tasks
    eff_updates = float(sup_steps) + pre_updates / n_tasks
    return eff_hours, eff_updates, dict(
        mode="amortized", phase="reuse", pretrain_job=e_row["pretrain_job"],
        shared_pretrain_tasks=n_tasks, pretrain_card_hours=float(pre_hours),
        amortized_pretrain_hours=float(pre_hours) / n_tasks, own_finetune_hours=float(own_hours),
        total_hours=eff_hours, total_updates=eff_updates,
        pretrain_included=True, double_counted=False,
    ), None


def verify_budget_match(arm_e: dict[int, dict] | None, arm_b: dict[int, dict] | None, *,
                        seeds: list[int], mode: str, policy: dict = DEFAULT_BUDGET_POLICY) -> dict:
    """04 §4、03 §4。基于实际执行回执核验预算。等监督比样本遍数，等总计算复用 `rsi/levels.py::match`。

    预算不匹配或回执证据不足时绝不伪造通过，清晰区分 `insufficient_evidence` 与 `budget_mismatch`。
    """
    require(mode in ("equal_supervision", "equal_total_compute"), f"04 §4：未知预算核验模式 {mode}")
    cfg = policy[mode]
    axis, tol = cfg["axis"], cfg["tolerance"]
    if mode == "equal_supervision":
        require(axis == "supervised_samples", "04 §4：等监督预算只按监督样本遍数核验")
    levels.match([], "updates" if mode == "equal_supervision" else axis, tol)  # 再次校验容差合法性（≤ 0.1）

    if not arm_e or not arm_b:
        return dict(mode=mode, matched=False, status="insufficient_evidence",
                    tolerance=cfg, reasons=["缺少 E 臂或 B 臂实际执行回执"],
                    per_seed={}, cost_accounting={})

    reasons: list[str] = []
    status = "verified"
    per_seed: dict[int, dict] = {}
    accounting: dict[int, dict] = {}

    def mark(kind: str, msg: str):
        nonlocal status
        if msg not in reasons:
            reasons.append(msg)
        if status == "verified" or kind == "budget_mismatch":
            status = kind

    common_keys = ("task", "anchor", "scope", "training", "population", "validation",
                   "users", "device", "source", "inputs", "env")

    for s in seeds:
        if s not in arm_e or s not in arm_b:
            mark("insufficient_evidence", f"种子 {s} 缺少 E 臂或 B 臂记录")
            continue
        er, br = arm_e[s], arm_b[s]
        missing_fields = []
        for side_name, row in (("E", er), ("B", br)):
            for k in common_keys:
                val = row.get(k)
                if val is None or (isinstance(val, str) and not val.strip()):
                    missing_fields.append(f"{side_name}.{k}")
            if _supervised_steps(row) is None:
                missing_fields.append(f"{side_name}.finetune_updates")
            if row.get("card_hours") is None or float(row["card_hours"]) <= 0:
                missing_fields.append(f"{side_name}.card_hours")
        if missing_fields:
            mark("insufficient_evidence", f"种子 {s} 缺少实际预算核验回执字段：{', '.join(missing_fields[:6])}")
            per_seed[s] = dict(matched=False, status="insufficient_evidence", missing=missing_fields)
            continue

        # 核对设备、样本量、人群、窗口、来源一致性
        mismatch_reasons = []
        if er["device"] != br["device"]:
            mismatch_reasons.append(f"跨设备不可比（E={er['device']} vs B={br['device']}）")
        if er["users"] != br["users"]:
            mismatch_reasons.append(f"监督样本量不一致（E={er['users']} vs B={br['users']}）")
        for k in ("task", "anchor", "scope", "training", "population", "validation", "source", "inputs", "env"):
            if er[k] != br[k]:
                mismatch_reasons.append(f"执行上下文 {k} 不一致")
        if mismatch_reasons:
            for m in mismatch_reasons:
                mark("budget_mismatch", f"种子 {s}：{m}")
            per_seed[s] = dict(matched=False, status="budget_mismatch", reasons=mismatch_reasons)
            continue

        if mode == "equal_supervision":
            e_val, b_val = _supervised_samples(er), _supervised_samples(br)
            if e_val is None or b_val is None:
                mark("insufficient_evidence", f"种子 {s}：更新次数与用户数、批量和轮数不符或缺失，无法核验监督样本遍数")
                per_seed[s] = dict(matched=False, status="insufficient_evidence", reason="监督样本遍数无法核验")
                continue
            # 上面已逐项核对任务、种子、设备、人群和来源，这里只比较两臂看过的监督样本数。
            ok = isclose(e_val, b_val, rel_tol=tol)
            if not ok:
                mark("budget_mismatch",
                     f"种子 {s}：等监督样本遍数不匹配（E={e_val} vs B={b_val}，容差 {tol}）")
            per_seed[s] = dict(matched=ok, axis=axis, tolerance=tol, e_value=e_val, b_value=b_val,
                               e_updates=_supervised_steps(er), b_updates=_supervised_steps(br),
                               ratio=round(b_val / e_val, 6) if e_val else None,
                               device=er["device"], users=er["users"])
        else:
            shared_mode = cfg["shared_pretrain_mode"]
            e_hours, e_updates, acc, err = _extract_e_total_cost(er, shared_mode=shared_mode)
            accounting[s] = acc
            if err is not None:
                kind = "budget_mismatch" if ("跨设备" in err or "不一致" in err or "重复" in err) else "insufficient_evidence"
                mark(kind, f"种子 {s}：{err}")
                per_seed[s] = dict(matched=False, status=kind, reason=err, accounting=acc)
                continue
            b_pre = br.get("pretrain_updates", br.get("pretrain_steps", 0)) or 0
            if b_pre != 0 or br.get("phase", "random") != "random":
                mark("budget_mismatch", f"种子 {s}：B 臂不是纯随机监督运行")
                per_seed[s] = dict(matched=False, status="budget_mismatch", reason="B 臂非随机监督")
                continue
            b_hours = float(br["card_hours"])
            b_updates = float(_supervised_steps(br))
            e_val = e_hours if axis == "card_hours" else e_updates
            b_val = b_hours if axis == "card_hours" else b_updates
            # 复用 levels.match 按 card_hours（或预登记 updates）核验等总计算预算
            norm_e = dict({k: er[k] for k in common_keys}, seed=s, arm="E", phase="equal_total_compute",
                          evidence="budget_pair", updates=e_updates, card_hours=e_hours)
            norm_b = dict({k: br[k] for k in common_keys}, seed=s, arm="B", phase="equal_total_compute",
                          evidence="budget_pair", updates=b_updates, card_hours=b_hours)
            matched_pairs = levels.match([norm_e, norm_b], axis, tol)
            ok = len(matched_pairs) == 1
            if not ok:
                mark("budget_mismatch",
                     f"种子 {s}：等总计算预算（{axis}）不匹配（E={e_val:.6g} vs B={b_val:.6g}，容差 {tol}）")
            per_seed[s] = dict(matched=ok, axis=axis, tolerance=tol,
                               e_card_hours=e_hours, b_card_hours=b_hours,
                               e_total_updates=e_updates, b_total_updates=b_updates,
                               ratio=round(b_val / e_val, 6) if e_val else None,
                               device=er["device"], users=er["users"], accounting=acc)

    all_ok = status == "verified" and len(per_seed) == len(seeds) and all(v.get("matched") for v in per_seed.values())
    return dict(
        mode=mode,
        matched=all_ok,
        status="verified" if all_ok else status,
        tolerance=cfg,
        reasons=reasons,
        per_seed=per_seed,
        cost_accounting=accounting,
    )


# ---------------------------------------------------------------------------
# 六臂汇总、防误判护栏与 RSI 自动分析接入
# ---------------------------------------------------------------------------

def breakthrough_guard(*, arm_c_meta: dict | None,
                       e_minus_b_sup: dict | None,
                       e_minus_b_total: dict | None,
                       b_sup_audit: dict,
                       b_total_audit: dict,
                       sup_budget: dict,
                       total_budget: dict,
                       d_minus_c: dict | None = None,
                       e_minus_c: dict | None = None) -> dict:
    """04 §4。严格核验 B 臂独立复验证据与双预算匹配；证据不足或预算不匹配一律禁止宣称全面突破。"""
    warnings = []
    c_frozen = bool(arm_c_meta and arm_c_meta.get("freeze_epochs", 0) >= arm_c_meta.get("epochs", 1))
    c_short = bool(arm_c_meta and arm_c_meta.get("epochs", 0) <= 2)
    if c_frozen:
        warnings.append("C 臂为全程冻结随机初始化，E−C 或 D−C 显著为正不能单独证明预训练全面突破")
    if c_short:
        warnings.append("C 臂微调轮数过短（≤2 轮），可能高估预训练相对充分监督训练的实际收益")

    b_sup_verified = bool(b_sup_audit.get("valid"))
    b_tot_verified = bool(b_total_audit.get("valid"))
    sup_ok = bool(b_sup_verified and sup_budget.get("matched") and e_minus_b_sup is not None)
    tot_ok = bool(b_tot_verified and total_budget.get("matched") and e_minus_b_total is not None)

    if not b_sup_verified:
        warnings.append("缺少经独立种子复验并重核通过的等监督强对照 B，禁止宣称预训练全面突破")
    elif not sup_budget.get("matched"):
        warnings.append("等监督预算核验未通过（见 budget_comparisons.equal_supervision.reasons），禁止生成等监督收益结论与突破标志")

    if not b_tot_verified:
        warnings.append("缺少经独立种子复验并重核通过的等总计算强对照 B，尚不能确认预训练优于同等总算力监督训练")
    elif not total_budget.get("matched"):
        warnings.append("等总计算预算核验未通过（见 budget_comparisons.equal_total_compute.reasons），禁止生成等总算力收益结论与突破标志")

    beats_sup = bool(sup_ok and e_minus_b_sup["val_auc"]["direction"] == "positive"
                     and e_minus_b_sup["val_ap"]["mean"] >= 0)
    beats_tot = bool(tot_ok and e_minus_b_total["val_auc"]["direction"] == "positive"
                     and e_minus_b_total["val_ap"]["mean"] >= 0)
    if sup_ok and not beats_sup:
        warnings.append("等监督预算下 E−B 未稳定为正（全种子 AUC 提升且 AP 不降），预训练尚未超过充分监督强对照")
    if tot_ok and not beats_tot:
        warnings.append("等总计算预算下 E−B 未稳定为正，预训练的额外预训练算力收益仍待验证")

    claimable = bool(sup_ok and tot_ok and beats_sup and beats_tot)
    return dict(
        pretraining_breakthrough_claimable=claimable,
        c_frozen=c_frozen,
        c_undertrained=c_short,
        b_equal_supervision_verified=b_sup_verified,
        b_equal_total_compute_verified=b_tot_verified,
        equal_supervision_budget_matched=bool(sup_budget.get("matched")),
        equal_total_compute_budget_matched=bool(total_budget.get("matched")),
        equal_supervision_beats_b=beats_sup,
        equal_total_compute_beats_b=beats_tot,
        d_minus_c_positive=bool(d_minus_c and d_minus_c["val_auc"]["direction"] == "positive"),
        e_minus_c_positive=bool(e_minus_c and e_minus_c["val_auc"]["direction"] == "positive"),
        warnings=warnings,
    )


def six_arm_report(*, task: str, seeds: list[int], architecture: dict,
                   arms: dict[str, dict[int, dict] | None],
                   arm_b_total: dict[int, dict] | None = None,
                   b_verification: dict | None = None,
                   b_total_verification: dict | None = None,
                   policy: dict = DEFAULT_BUDGET_POLICY,
                   arm_c_meta: dict | None = None,
                   expected_anchor: int | None = None,
                   expected_scope: str | None = None,
                   expected_provenance: dict | None = None) -> dict:
    """04 §4。按六臂体系（A–F）汇总五项核心指标与双预算对照。

    严禁通过布尔参数声明 B 臂复验通过；`b_verification` 与 `b_total_verification` 必须为
    经 `select_candidate` + `verify_selection` 生成的防篡改证据对象，在此重新核验。
    预算不匹配或缺少必要证据时保留 `raw_metrics`，但禁止输出对应等预算收益结论与突破标志。
    """
    require(bool(seeds) and len(set(seeds)) == len(seeds), "03 §3：六臂对照种子空或重复")
    require(isinstance(architecture, dict) and isinstance(architecture.get("sha256"), str),
            "04 §4：缺少合法的模型架构摘要")
    valid_hash(architecture["sha256"])
    for key in ("B", "C", "D", "E"):
        if key in arms and arms[key] is not None:
            for s in seeds:
                row = arms[key].get(s, {})
                if "architecture_sha256" in row:
                    require(row["architecture_sha256"] == architecture["sha256"],
                            f"04 §4：{key} 臂架构与目标结构不一致")
    if arm_b_total is not None:
        for s in seeds:
            row = arm_b_total.get(s, {})
            if "architecture_sha256" in row:
                require(row["architecture_sha256"] == architecture["sha256"],
                        "04 §4：等总计算预算 B 臂架构与目标结构不一致")

    # 从 E 臂抽取人群、窗口与来源作为锚定基准，防止 B 臂跨窗、跨人群或跨来源借用结果。
    arm_e = arms.get("E")
    e_anchor, e_scope, e_prov, e_cohorts = expected_anchor, expected_scope, expected_provenance, None
    if arm_e is not None:
        e_cohorts = {}
        for s in seeds:
            if s in arm_e:
                er = arm_e[s]
                if e_anchor is None and er.get("anchor") is not None:
                    e_anchor = er["anchor"]
                if e_scope is None and er.get("scope") is not None:
                    e_scope = er["scope"]
                if e_prov is None and any(er.get(k) is not None for k in ("source", "inputs", "env")):
                    e_prov = {k: er.get(k) for k in ("source", "inputs", "env")}
                e_cohorts[s] = {k: er.get(k) for k in ("training", "population", "validation", "users")}

    # P1-3：强制重验 B 臂独立种子复验证据（禁止布尔值，篡改/跨窗/换配方/架构不匹配直接拒绝）。
    b_sup_audit = audit_verification(
        b_verification,
        expected_architecture=architecture,
        expected_task=task,
        expected_seeds=seeds,
        expected_rows=arms.get("B"),
        expected_anchor=e_anchor,
        expected_scope=e_scope,
        expected_provenance=e_prov,
        expected_cohorts=e_cohorts,
        expected_budget_tag="equal_supervision",
    )
    b_tot_audit = audit_verification(
        b_total_verification,
        expected_architecture=architecture,
        expected_task=task,
        expected_seeds=seeds,
        expected_rows=arm_b_total,
        expected_anchor=e_anchor,
        expected_scope=e_scope,
        expected_provenance=e_prov,
        expected_cohorts=e_cohorts,
        expected_budget_tag="equal_total_compute",
    )
    arm_b_effective = b_sup_audit["rows"] if b_sup_audit["valid"] else arms.get("B")
    arm_b_tot_effective = b_tot_audit["rows"] if b_tot_audit["valid"] else arm_b_total

    def maybe(left: dict[int, dict] | None, right: dict[int, dict] | None) -> dict | None:
        if left is None or right is None:
            return None
        return _pair_delta(left, right, seeds)

    raw_d_c = maybe(arms.get("D"), arms.get("C"))
    raw_e_d = maybe(arm_e, arms.get("D"))
    raw_e_b_sup = maybe(arm_e, arm_b_effective)
    raw_e_b_tot = maybe(arm_e, arm_b_tot_effective)
    raw_e_a = maybe(arm_e, arms.get("A"))
    raw_e_f = maybe(arm_e, arms.get("F"))
    raw_e_c = maybe(arm_e, arms.get("C"))

    # P1-2：基于实际执行回执复用 levels.match 核验等监督预算与等总计算预算。
    sup_budget = verify_budget_match(arm_e, arm_b_effective, seeds=seeds, mode="equal_supervision", policy=policy)
    tot_budget = verify_budget_match(arm_e, arm_b_tot_effective, seeds=seeds, mode="equal_total_compute", policy=policy)

    # 仅当「独立复验通过」且「实际预算核验通过」时，才允许生成对应的等预算收益结论。
    e_b_sup_conclusion = raw_e_b_sup if (b_sup_audit["valid"] and sup_budget["matched"]) else None
    e_b_tot_conclusion = raw_e_b_tot if (b_tot_audit["valid"] and tot_budget["matched"]) else None

    def budget_block(raw_delta, conclusion, audit, check, arm_b_rows):
        if not audit["valid"]:
            status = audit["status"]
            reasons = list(audit["reasons"]) + list(check["reasons"])
        elif not check["matched"]:
            status = check["status"]
            reasons = list(check["reasons"])
        else:
            status = "verified"
            reasons = []
        return dict(
            status=status,
            matched=bool(check["matched"]),
            b_verified=bool(audit["valid"]),
            conclusion_blocked=conclusion is None,
            reasons=reasons,
            tolerance=check["tolerance"],
            raw_metrics=raw_delta,
            contrast=conclusion,
            arm_e=_budget_summary(arm_e, seeds),
            arm_b=_budget_summary(arm_b_rows, seeds),
            per_seed_checks=check["per_seed"],
            cost_accounting=check["cost_accounting"],
            verification_evidence=(dict(
                selected=audit["selected"],
                selected_recipe_sha256=audit["selected_recipe_sha256"],
                selection_sha256=audit["selection_sha256"],
                verification_sha256=audit["verification_sha256"],
                selection_seeds=audit["selection_seeds"],
                verification_seeds=audit["verification_seeds"],
            ) if audit["valid"] else None),
        )

    budgets = dict(
        equal_supervision=budget_block(raw_e_b_sup, e_b_sup_conclusion, b_sup_audit, sup_budget, arm_b_effective),
        equal_total_compute=budget_block(raw_e_b_tot, e_b_tot_conclusion, b_tot_audit, tot_budget, arm_b_tot_effective),
    )

    contrasts = {
        "D-C": raw_d_c,             # 纯预训练权重贡献
        "E-D": raw_e_d,             # 微调辅助学习贡献
        "E-B": e_b_sup_conclusion,  # 仅在独立复验与等监督预算核验均通过时输出
        "E-A": raw_e_a,             # 相对主力神经网络的收益
        "E-F": raw_e_f,             # 相对同输入强树的收益
    }
    raw_contrasts = {
        "D-C": raw_d_c,
        "E-D": raw_e_d,
        "E-B": raw_e_b_sup,
        "E-B-total": raw_e_b_tot,
        "E-A": raw_e_a,
        "E-F": raw_e_f,
    }
    guard = breakthrough_guard(
        arm_c_meta=arm_c_meta,
        e_minus_b_sup=e_b_sup_conclusion,
        e_minus_b_total=e_b_tot_conclusion,
        b_sup_audit=b_sup_audit,
        b_total_audit=b_tot_audit,
        sup_budget=sup_budget,
        total_budget=tot_budget,
        d_minus_c=raw_d_c,
        e_minus_c=raw_e_c,
    )
    missing_evidence = []
    for k in ("D-C", "E-D", "E-B", "E-A", "E-F"):
        if contrasts[k] is None:
            missing_evidence.append(k)
    if e_b_tot_conclusion is None:
        missing_evidence.append("E-B-total")
    present_arms = sorted(k for k, v in dict(arms, B=arm_b_effective).items() if v is not None)
    return dict(
        schema=SCHEMA,
        task=task,
        seeds=list(seeds),
        anchor=e_anchor,
        scope=e_scope,
        provenance=e_prov,
        architecture=architecture,
        present_arms=present_arms,
        contrasts=contrasts,
        raw_contrasts=raw_contrasts,
        diagnostic_e_minus_c=raw_e_c,
        budget_policy=policy,
        budget_comparisons=budgets,
        missing_evidence=missing_evidence,
        guard=guard,
        registrable=False,
        promoted=False,
    )


def _same_input_tree_rows(record: dict, task: str) -> dict[int, dict] | None:
    """从同图并行的 `same_input` 强树结果中构造 F 臂（若有逐种子行则取逐种子，否则返回 None）。"""
    si = record.get("same_input")
    if not si or si.get("task") != task:
        return None
    tree_rows = si.get("selected_rows")
    if not tree_rows:
        return None
    return {int(s): dict(row) for s, row in tree_rows.items()}


def from_observation(record: dict, *, task: str,
                     arm_a: dict[int, dict] | None = None,
                     arm_b: dict[int, dict] | None = None,
                     arm_b_total: dict[int, dict] | None = None,
                     arm_f: dict[int, dict] | None = None,
                     b_verification: dict | None = None,
                     b_total_verification: dict | None = None,
                     policy: dict = DEFAULT_BUDGET_POLICY) -> dict:
    """04 §4。从 `rsi.experience.analyze` 回传抽取完整溯源的 C/D/E（及同图 F）并生成六臂 A–F 对照。"""
    doc = record["study"]
    seeds = doc["seeds"]
    arch = architecture_identity(doc["recipe"]["model"])
    ref_arms = resolve_reference_arms(doc)["by_task"][task]

    def load_arm(label: str) -> dict[int, dict] | None:
        item = ref_arms.get(label)
        if item is None:
            return None
        return rows_from_observation(record, arm=item["arm"], task=task)

    ft = doc["recipe"]["finetune"]
    c_ft = dict(ft, history_aux=0.0) if (doc["factor"] == "finetune.history_aux" and ft.get("history_aux", 0) > 0) else ft
    f_rows = arm_f if arm_f is not None else _same_input_tree_rows(record, task)
    arms = {
        "A": arm_a,
        "B": arm_b,
        "C": load_arm("C"),
        "D": load_arm("D"),
        "E": load_arm("E"),
        "F": f_rows,
    }
    anchor = doc["data"]["anchors"][0] if len(doc["data"]["anchors"]) == 1 else None
    return six_arm_report(
        task=task,
        seeds=seeds,
        architecture=arch,
        arms=arms,
        arm_b_total=arm_b_total,
        b_verification=b_verification,
        b_total_verification=b_total_verification,
        policy=policy,
        arm_c_meta=dict(epochs=c_ft.get("epochs", 0), freeze_epochs=c_ft.get("freeze_epochs", 0)),
        expected_anchor=anchor,
        expected_scope=digest(doc["data"]),
        expected_provenance=record.get("provenance"),
    )


# ---------------------------------------------------------------------------
# P1-3 闭环：基于研究历史与独立回传的 B 臂自动识别、选参、复验安排与关联
# ---------------------------------------------------------------------------

VERIFICATION_PLAN_SCHEMA = "strong-b-verification-plan-v1"


def _is_strong_b_recipe(recipe: dict, *, arch_sha: str) -> bool:
    """判断已登记实验臂是否为符合 B 臂约束的同架构随机初始化强监督候选。"""
    if not isinstance(recipe, dict):
        return False
    if recipe.get("algorithm") != {"name": "next", "version": 1}:
        return False
    if recipe.get("pretrain", {}).get("enabled") is not False:
        return False
    ft = recipe.get("finetune", {})
    if ft.get("initialization") != "random":
        return False
    if ft.get("freeze_epochs", 0) != 0:
        return False
    if float(ft.get("history_aux", 0.0)) != 0.0:
        return False
    if ft.get("aux_objective", "none") not in (None, "none"):
        return False
    lr = ft.get("lr")
    if not isinstance(lr, (int, float)) or isinstance(lr, bool) or not (3e-5 <= float(lr) <= 2e-3):
        return False
    try:
        return architecture_identity(recipe["model"])["sha256"] == arch_sha
    except Blocked:
        return False


def _classify_b_budget(recipe: dict, *, target_recipe: dict) -> str | None:
    """按目标轮数将 B 臂候选划分到等监督初始池或等总计算初始池（最终预算仍须经实际回执核验）。"""
    sup_epochs = max(10, int(target_recipe["finetune"]["epochs"]))
    ep = int(recipe["finetune"]["epochs"])
    if ep == sup_epochs:
        return "equal_supervision"
    if ep > sup_epochs:
        return "equal_total_compute"
    return None


def _matching_history_records(record: dict, history: list[dict]) -> list[dict]:
    """筛出与目标研究同窗口、同数据范围、同代码/输入/环境来源的已核验独立回传。"""
    doc = record["study"]
    prov = record.get("provenance")
    if not prov or len(doc["data"]["anchors"]) != 1:
        return []
    anchor = doc["data"]["anchors"][0]
    scope = digest(doc["data"])
    algo = doc["recipe"]["algorithm"]
    seen_ev = set()
    matched = []
    for rec in [*history, record]:
        if not isinstance(rec, dict) or not rec.get("provenance"):
            continue
        ev = rec.get("evidence")
        if ev is not None:
            if ev in seen_ev:
                continue
            seen_ev.add(ev)
        r_prov = rec["provenance"]
        if any(r_prov.get(k) != prov.get(k) for k in ("source", "inputs", "env")):
            continue
        r_doc = rec.get("study") or {}
        r_data = r_doc.get("data") or {}
        if r_doc.get("recipe", {}).get("algorithm") != algo:
            continue
        if r_data.get("anchors") != [anchor] or digest(r_data) != scope:
            continue
        matched.append(rec)
    return matched


def discover_b_candidates(record: dict, history: list[dict], *, task: str) -> dict:
    """04 §4。自动从研究历史与独立回传中识别同架构、同窗、同来源的 B 臂候选池与独立复验池。"""
    doc = record["study"]
    arch = architecture_identity(doc["recipe"]["model"])
    target_seeds = list(doc["seeds"])
    target_seed_set = set(target_seeds)
    records = _matching_history_records(record, history)

    selection_pools: dict[str, dict[tuple[int, ...], dict]] = {
        "equal_supervision": {},
        "equal_total_compute": {},
    }
    verification_records: list[dict] = []

    for rec in records:
        r_doc = rec["study"]
        if task not in r_doc["data"]["tasks"]:
            continue
        r_seeds = list(r_doc["seeds"])
        r_seed_set = set(r_seeds)
        if target_seed_set <= r_seed_set:
            verification_records.append(rec)
        if not r_seed_set.isdisjoint(target_seed_set):
            continue
        pair, nodes = research.design(r_doc)
        seed_key = tuple(r_seeds)
        for arm, recipe in pair.items():
            if nodes[arm]["task"] != task:
                continue
            if not _is_strong_b_recipe(recipe, arch_sha=arch["sha256"]):
                continue
            btag = _classify_b_budget(recipe, target_recipe=doc["recipe"])
            if btag is None:
                continue
            rec_sha = digest(recipe)
            pool = selection_pools[btag].setdefault(seed_key, dict(seeds=r_seeds, candidates={}))
            if rec_sha in pool["candidates"]:
                continue
            try:
                rows = rows_from_observation(rec, arm=arm, task=task)
            except Blocked:
                continue
            pool["candidates"][rec_sha] = dict(
                name=f"{arm}@{rec_sha[:10]}",
                arm=arm,
                recipe=recipe,
                recipe_sha256=rec_sha,
                rows=rows,
                evidence=rec.get("evidence"),
            )

    chosen_pools: dict[str, dict | None] = {}
    for btag, by_seeds in selection_pools.items():
        if not by_seeds:
            chosen_pools[btag] = None
            continue
        # 先取训练充分的选参池，避免候选更多但更新不足的批次挡住它。再比候选数和选参种子数。
        def rank(key):
            entries = by_seeds[key]["candidates"].values()
            steps = [min(_supervised_steps(row) or 0 for row in e["rows"].values()) for e in entries]
            return max(steps) >= MIN_SUPERVISED_UPDATES, len(entries), len(key)
        best_key = max(by_seeds, key=rank)
        chosen_pools[btag] = by_seeds[best_key]

    return dict(
        task=task,
        architecture=arch,
        target_seeds=target_seeds,
        selection_pools=chosen_pools,
        verification_records=verification_records,
    )


def plan_b_verification(selection: dict, *, verification_seeds: list[int],
                        target_study: dict | None = None) -> dict:
    """04 §4。基于冻结的 B 臂选参结果生成互不重叠种子的独立复验安排。"""
    _check_selection_integrity(selection)
    require(bool(verification_seeds) and len(set(verification_seeds)) == len(verification_seeds),
            "03 §3：独立复验种子空或重复")
    require(set(selection["selection_seeds"]).isdisjoint(verification_seeds),
            "04 §4：独立复验种子与选参种子重叠，拒绝安排复验")
    if target_study is not None:
        t_arch = architecture_identity(target_study["recipe"]["model"])
        require(t_arch["sha256"] == selection["architecture"]["sha256"],
                "04 §4：复验目标研究架构与选定 B 臂不一致")
        require(selection["task"] in target_study["data"]["tasks"],
                "04 §4：选定 B 臂任务不在目标研究任务清单中")
        require(target_study["data"]["anchors"] == [selection["anchor"]]
                and digest(target_study["data"]) == selection["scope"],
                "04 §4：复验目标研究窗口与选参窗口不一致")
    sel_ft = selection["selected_recipe"]["finetune"]
    ft_patch = {k: deepcopy(v) for k, v in sel_ft.items() if k != "initialization"}
    if target_study is not None:
        base_ft_keys = set(target_study["recipe"]["finetune"])
        ft_patch = {k: v for k, v in ft_patch.items() if k in base_ft_keys}
    plan = dict(
        schema=VERIFICATION_PLAN_SCHEMA,
        budget_tag=selection["budget_tag"],
        task=selection["task"],
        anchor=selection["anchor"],
        scope=selection["scope"],
        architecture=selection["architecture"],
        provenance=selection["provenance"],
        selected=selection["selected"],
        selected_recipe=deepcopy(selection["selected_recipe"]),
        selected_recipe_sha256=selection["selected_recipe_sha256"],
        selection_sha256=selection["selection_sha256"],
        selection_seeds=list(selection["selection_seeds"]),
        verification_seeds=list(verification_seeds),
        variant=dict(task=selection["task"], finetune=ft_patch),
        status="pending_verification",
        execution_authorized=False,
        registrable=False,
    )
    return dict(plan, plan_sha256=digest(plan))


def build_verification_study(target_study: dict, plans: list[dict], *,
                             cards: int | None = None) -> dict:
    """04 §4。将冻结的独立复验安排直接编译为可登记、可执行的 v2 研究图，保证每个选定 B 配方均可唯一解析。"""
    require(bool(plans), "04 §4：缺少待安排的 B 臂独立复验计划")
    t_arch = architecture_identity(target_study["recipe"]["model"])
    t_scope = digest(target_study["data"])
    t_anchor, = target_study["data"]["anchors"]
    ver_seeds = list(target_study["seeds"])

    base_doc = deepcopy(target_study)
    # 独立复验图用 finetune.lr 作为承载轴，确保兼容旧/新配方且允许附加 variants。
    ft = base_doc["recipe"]["finetune"]
    lr0 = ft["lr"]
    alt_lr = 0.0001 if lr0 != 0.0001 else 0.0003
    base_doc["factor"] = "finetune.lr"
    base_doc["ablation"] = {"finetune": {"lr": alt_lr}}
    base_doc["search"] = {"finetune.lr": [lr0, alt_lr]}
    base_doc["matching"] = None
    base_doc["question"] = dict(
        hypothesis="用互不重叠的独立种子复验已冻结选定的随机初始化强对照 B 臂配方",
        direction="increase",
        counterexample="独立种子复验中 B 臂配方或预算与冻结选参不一致",
        stop="按冻结配方与独立复验种子完成训练并签回回执，禁止事后替换配方。",
    )
    # 若基础图 random/untrained 臂已包含某个选定配方，不重复添加变体；否则逐项加入 variants。
    probe = research.register(base_doc, (), cards=cards or base_doc["resources"]["cards"])
    probe_pair, probe_nodes = research.design(probe)
    existing = {(probe_nodes[a]["task"], digest(r)) for a, r in probe_pair.items()
                if r.get("pretrain", {}).get("enabled") is False
                and r.get("finetune", {}).get("initialization") == "random"}

    variants = []
    seen_variants = set(existing)
    for plan in plans:
        require(plan.get("schema") == VERIFICATION_PLAN_SCHEMA, "04 §4：无效的 B 臂复验计划")
        require(plan["architecture"]["sha256"] == t_arch["sha256"]
                and plan["anchor"] == t_anchor and plan["scope"] == t_scope
                and plan["verification_seeds"] == ver_seeds
                and set(plan["selection_seeds"]).isdisjoint(ver_seeds),
                "04 §4：复验计划与目标研究的架构、窗口或独立种子不匹配")
        key = (plan["task"], plan["selected_recipe_sha256"])
        if key not in seen_variants:
            seen_variants.add(key)
            variants.append(deepcopy(plan["variant"]))

    n_cards = cards if cards is not None else min(16, max(1, len(base_doc["data"]["tasks"]) * len(ver_seeds)))
    study = research.register(base_doc, variants, cards=n_cards)
    # 编译后立即反向核验：每个冻结计划都必须在复验图中唯一解析到对应 random 臂。
    pair, nodes = research.design(study)
    for plan in plans:
        resolve_arm(
            pair, nodes, task=plan["task"],
            architecture_sha256=plan["architecture"]["sha256"],
            recipe_sha256=plan["selected_recipe_sha256"],
            budget_tag=plan["budget_tag"],
        )
    return study


def resolve_b_pipeline_from_history(record: dict, history: list[dict], *, task: str) -> dict:
    """04 §4。自动完成 B 臂候选识别 → 选参冻结 → 独立种子复验安排/回传匹配 → 复验证据绑定。"""
    discovered = discover_b_candidates(record, history, task=task)
    target_seeds = discovered["target_seeds"]
    arch = discovered["architecture"]
    ver_records = discovered["verification_records"]

    stages = {}
    pending_plans = []
    for btag in ("equal_supervision", "equal_total_compute"):
        pool = discovered["selection_pools"][btag]
        if not pool or not pool["candidates"]:
            stages[btag] = dict(
                status="missing_selection",
                selection=None,
                verification=None,
                verification_plan=None,
                reason=f"研究历史中缺少与目标种子互斥的 {btag} B 臂候选训练回传",
            )
            continue

        entries = list(pool["candidates"].values())
        cand_names = [e["name"] for e in entries]
        cand_recipes = {e["name"]: e["recipe"] for e in entries}
        cand_rows = {e["name"]: e["rows"] for e in entries}
        try:
            selection = select_candidate(
                cand_rows, candidate_recipes=cand_recipes, candidates=cand_names,
                selection_seeds=pool["seeds"], budget_tag=btag, expected_architecture=arch,
            )
        except Blocked as exc:
            stages[btag] = dict(
                status="selection_rejected",
                selection=None,
                verification=None,
                verification_plan=None,
                reason=str(exc),
            )
            continue

        plan = plan_b_verification(selection, verification_seeds=target_seeds, target_study=record["study"])
        # 在同窗、同来源、覆盖目标种子的独立回传中动态匹配冻结选定配方。
        matched_runs = []
        for vrec in ver_records:
            pair, nodes = research.design(vrec["study"])
            try:
                resolved = resolve_arm(
                    pair, nodes, task=task, architecture_sha256=arch["sha256"],
                    recipe_sha256=selection["selected_recipe_sha256"], budget_tag=btag,
                )
            except Blocked:
                continue
            try:
                all_rows = rows_from_observation(vrec, arm=resolved["arm"], task=task)
                rows = {s: all_rows[s] for s in target_seeds}
            except (Blocked, KeyError):
                continue
            matched_runs.append((vrec.get("evidence"), resolved, rows))

        if not matched_runs:
            pending_plans.append(plan)
            stages[btag] = dict(
                status="pending_verification",
                selection=selection,
                verification=None,
                verification_plan=plan,
                reason=f"已完成 {btag} B 臂选参并冻结配方，等待独立种子 {target_seeds} 复验回传",
            )
            continue

        # 多份回传若回执不同视为歧义，拒绝自动选用。
        receipt_sigs = {digest({str(s): rows[s]["receipt"] for s in target_seeds}) for _, _, rows in matched_runs}
        if len(receipt_sigs) > 1:
            stages[btag] = dict(
                status="ambiguous_verification",
                selection=selection,
                verification=None,
                verification_plan=plan,
                reason=f"存在多份冲突的 {btag} B 臂独立复验回执，拒绝自动关联",
            )
            continue

        _, resolved, ver_rows = matched_runs[0]
        try:
            verification = verify_selection(selection, ver_rows, verification_seeds=target_seeds)
        except Blocked as exc:
            stages[btag] = dict(
                status="verification_rejected",
                selection=selection,
                verification=None,
                verification_plan=plan,
                reason=str(exc),
            )
            continue

        stages[btag] = dict(
            status="verified",
            selection=selection,
            verification=verification,
            verification_plan=None,
            matched_arm=resolved["arm"],
            reason=None,
        )

    return dict(
        task=task,
        architecture=arch,
        equal_supervision=stages["equal_supervision"],
        equal_total_compute=stages["equal_total_compute"],
        pending_plans=pending_plans,
    )


def summarize_observation(record: dict, *,
                          history: list[dict] | tuple[dict, ...] = (),
                          external_controls: dict[str, dict] | None = None,
                          policy: dict = DEFAULT_BUDGET_POLICY) -> dict:
    """04 §4。供 `rsi/experience.py` 与 RSI 自动分析调用，自动关联历史 B 臂复验证据并生成六臂追踪汇总。"""
    doc = record["study"]
    tasks = doc["data"]["tasks"]
    hist_list = list(history) if history else []
    by_task = {}
    pending_verifications = []
    for task in tasks:
        ext = dict((external_controls or {}).get(task, {}))
        pipeline = resolve_b_pipeline_from_history(record, hist_list, task=task)
        if ext.get("b_verification") is None and pipeline["equal_supervision"]["verification"] is not None:
            ext["b_verification"] = pipeline["equal_supervision"]["verification"]
        if ext.get("b_total_verification") is None and pipeline["equal_total_compute"]["verification"] is not None:
            ext["b_total_verification"] = pipeline["equal_total_compute"]["verification"]
        pending_verifications.extend(pipeline["pending_plans"])
        rep = from_observation(
            record,
            task=task,
            arm_a=ext.get("arm_a"),
            arm_b=ext.get("arm_b"),
            arm_b_total=ext.get("arm_b_total"),
            arm_f=ext.get("arm_f"),
            b_verification=ext.get("b_verification"),
            b_total_verification=ext.get("b_total_verification"),
            policy=policy,
        )
        rep["b_pipeline"] = dict(
            equal_supervision=dict(
                status=pipeline["equal_supervision"]["status"],
                selection_sha256=(pipeline["equal_supervision"]["selection"]["selection_sha256"]
                                  if pipeline["equal_supervision"]["selection"] else None),
                verification_sha256=(pipeline["equal_supervision"]["verification"]["verification_sha256"]
                                     if pipeline["equal_supervision"]["verification"] else None),
                matched_arm=pipeline["equal_supervision"].get("matched_arm"),
                reason=pipeline["equal_supervision"].get("reason"),
            ),
            equal_total_compute=dict(
                status=pipeline["equal_total_compute"]["status"],
                selection_sha256=(pipeline["equal_total_compute"]["selection"]["selection_sha256"]
                                  if pipeline["equal_total_compute"]["selection"] else None),
                verification_sha256=(pipeline["equal_total_compute"]["verification"]["verification_sha256"]
                                     if pipeline["equal_total_compute"]["verification"] else None),
                matched_arm=pipeline["equal_total_compute"].get("matched_arm"),
                reason=pipeline["equal_total_compute"].get("reason"),
            ),
        )
        by_task[task] = rep
    all_claimable = bool(by_task) and all(r["guard"]["pretraining_breakthrough_claimable"] for r in by_task.values())
    missing = sorted({m for r in by_task.values() for m in r["missing_evidence"]})
    return dict(
        schema=SCHEMA,
        study_sha256=digest(doc),
        architecture=architecture_identity(doc["recipe"]["model"]),
        tasks=by_task,
        tracked_contrasts=["D-C", "E-D", "E-B", "E-A", "E-F"],
        missing_evidence=missing,
        pending_b_verifications=pending_verifications,
        pretraining_breakthrough_claimable=all_claimable,
        status="verified" if all_claimable else "insufficient_evidence",
        registrable=False,
        promoted=False,
    )


def research_decision(record: dict, *,
                      history: list[dict] | tuple[dict, ...] = (),
                      external_controls: dict[str, dict] | None = None,
                      policy: dict = DEFAULT_BUDGET_POLICY) -> dict:
    """04 §4。将六臂对照与自动关联的 B 臂独立复验接入 RSI 研究决策：追踪 D−C/E−D/E−B/E−A/E−F 并门控突破声明。"""
    use_cached = (not history and external_controls is None and policy is DEFAULT_BUDGET_POLICY
                  and isinstance(record.get("six_arm"), dict))
    summary = (record["six_arm"] if use_cached
               else summarize_observation(record, history=history, external_controls=external_controls, policy=policy))
    primary = record["primary"]
    tasks = summary["tasks"]
    tracked = {}
    blockers = []
    for task, rep in tasks.items():
        tracked[task] = {
            k: (dict(direction=v["val_auc"]["direction"], mean_d_auc=v["val_auc"]["mean"],
                     mean_d_ap=v["val_ap"]["mean"]) if v is not None else None)
            for k, v in rep["contrasts"].items()
        }
        if not rep["guard"]["pretraining_breakthrough_claimable"]:
            for w in rep["guard"]["warnings"]:
                msg = f"{task}: {w}"
                if msg not in blockers:
                    blockers.append(msg)
    claimable = summary["pretraining_breakthrough_claimable"]
    if not claimable:
        verdict = "insufficient_evidence" if summary["missing_evidence"] else "not_exceeding_strong_control"
    else:
        verdict = "strong_control_exceeded"
    return dict(
        schema="next-strong-control-decision-v1",
        primary_action=primary["action"],
        primary_supported=primary["supported"],
        pretraining_breakthrough_claimable=claimable,
        verdict=verdict,
        tracked_contrasts=tracked,
        missing_evidence=summary["missing_evidence"],
        pending_b_verifications=summary.get("pending_b_verifications", []),
        blockers=blockers,
        registrable=False,
        promoted=False,
    )


def summarize_history(study: dict, history: list[dict]) -> dict | None:
    """04 §4。供 `tools/research_agent.py` 自动跨越完整可比研究历史完成 B 臂闭环与六臂追踪。"""
    if study.get("recipe", {}).get("algorithm", {}).get("name") != "next":
        return None
    arch = architecture_identity(study["recipe"]["model"])
    matching = [r for r in history if r.get("study", {}).get("recipe", {}).get("algorithm", {}).get("name") == "next"]
    if not matching:
        return dict(
            schema=SCHEMA,
            architecture=arch,
            tracked_contrasts=["D-C", "E-D", "E-B", "E-A", "E-F"],
            latest_evidence=None,
            status="insufficient_evidence",
            missing_evidence=["D-C", "E-D", "E-B", "E-A", "E-F", "E-B-total"],
            pending_b_verifications=[],
            pretraining_breakthrough_claimable=False,
            tasks={},
            decision=None,
            registrable=False,
        )
    latest = next((r for r in reversed(matching) if digest(r["study"]) == digest(study)), matching[-1])
    six = summarize_observation(latest, history=matching)
    dec = research_decision(latest, history=matching)
    return dict(
        schema=SCHEMA,
        architecture=six["architecture"],
        tracked_contrasts=six["tracked_contrasts"],
        latest_evidence=latest.get("evidence"),
        status=six["status"],
        missing_evidence=six["missing_evidence"],
        pending_b_verifications=six["pending_b_verifications"],
        pretraining_breakthrough_claimable=six["pretraining_breakthrough_claimable"],
        tasks=six["tasks"],
        decision=dec,
        registrable=False,
    )


