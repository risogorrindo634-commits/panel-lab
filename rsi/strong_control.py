"""04 §4、03 §3。充分训练的随机初始化强对照（B 臂）与六臂长期对照体系（A–F）。

本模块不重新实现任何指标计算（02 §8 护栏 3），只读取已由训练报告或独立服务回传的
`val_auc` / `val_ap` 及预算统计，按架构匹配、独立种子复验与双预算口径汇总五项核心差值：
D−C、E−D、E−B、E−A、E−F。所有输出均标明 `registrable=False`，不替代正式评测。
"""

from __future__ import annotations

from copy import deepcopy
from statistics import fmean

from rsi import experience
from rsi.recorded import bounded, training_choice
from rsi.schema import digest, number, require

SCHEMA = "next-six-arm-control-v1"
LR_GRID = (0.002, 0.001, 0.0003, 0.0001, 0.00003)
EPOCH_GRID = (10, 15, 20)
SCHEDULER_GRID = ("warmup_hold_decay", "cosine", "constant")
WEIGHT_DECAY_GRID = (0.0001, 0.001, 0.01)
DROPOUT_GRID = (0.1, 0.2)
ARCH_KEYS = ("tokenizer", "backbone", "width", "group_size", "event_token", "column_chunks")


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


def starter_recipe(base_recipe: dict, *, epochs: int = 10, lr: float = 0.002,
                   scheduler: str = "warmup_hold_decay", weight_decay: float = 0.0001,
                   dropout: float | None = None, batch_size: int | None = None) -> dict:
    """04 §4。构造与目标结构严格同构的随机初始化强监督起点（默认 10 轮、lr=0.002、不冻结骨干）。"""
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
    if batch_size is not None:
        ft["batch_size"] = int(batch_size)
    if "aux_objective" in ft:
        ft["aux_objective"] = "none"
    if "aux_init" in ft:
        ft["aux_init"] = "reinit"
    recipe.pop("checkpoint", None)
    return recipe


def search_candidates(base_recipe: dict, *, equal_supervision_epochs: int | None = None,
                      equal_total_epochs: int | None = None) -> list[dict]:
    """04 §4。围绕起点（10 轮、lr=0.002、不冻结）展开学习率、轮数、调度和正则化搜索。

    显式标注等监督预算（equal_supervision）与等总计算预算（equal_total_compute）两类候选。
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
                         recipe=recipe, recipe_sha256=key))

    # 1. 起点及学习率扫描（等监督预算，范围 3e-5 至 2e-3）
    for lr in LR_GRID:
        tag = "starter" if lr == 0.002 else f"lr_{lr:g}"
        add(f"b_{tag}_e{sup_epochs}", "equal_supervision",
            epochs=sup_epochs, lr=lr, scheduler=base_sched, weight_decay=0.0001)
    # 2. 调度与正则化扫描（保持等监督预算起点 lr=0.002 / 0.0003）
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
    # 3. 轮数扩展与等总计算预算候选（覆盖 pretrain + finetune 总训练量）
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
    """04 §4。将 B 臂关键候选转换为研究图可执行 variants，避免仅生成未执行候选。"""
    ft = base_recipe["finetune"]
    pre = base_recipe.get("pretrain") or {}
    sup_epochs = max(10, int(ft.get("epochs", 10)))
    tot_epochs = equal_total_epochs or max(sup_epochs, int(pre.get("epochs", 0)) + int(ft.get("epochs", 0)))
    # 含起点 (10轮, lr=0.002, 不冻结)、中低 lr 探针、强正则以及等总计算预算变体。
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
        if "aux_objective" in ft:
            patch["aux_objective"] = "none"
        if "aux_init" in ft:
            patch["aux_init"] = "reinit"
        for task in tasks:
            rows.append(dict(task=task, finetune=dict(patch)))
    return rows


def select_candidate(selection_scores: dict[str, dict[int, float]], *, candidates: list[str],
                     selection_seeds: list[int]) -> dict:
    """04 §4。仅在独立选参种子上按固定顺序选定 B 臂配方，禁止在复验种子上事后挑优。"""
    require(bool(candidates) and len(set(candidates)) == len(candidates), "04 §4：B 臂候选名称空或重复")
    require(bool(selection_seeds) and len(set(selection_seeds)) == len(selection_seeds),
            "03 §3：B 臂选参种子空或重复")
    for arm in candidates:
        require(arm in selection_scores and set(selection_seeds) <= set(selection_scores[arm]),
                f"04 §4：B 臂候选 {arm} 缺少完整选参种子读数")
        for s in selection_seeds:
            bounded(selection_scores[arm][s])
    chosen = training_choice(selection_scores, candidates=candidates, seeds=selection_seeds)
    ranking = sorted(
        (dict(candidate=a, mean_val_auc=fmean(selection_scores[a][s] for s in selection_seeds)) for a in candidates),
        key=lambda r: (-r["mean_val_auc"], candidates.index(r["candidate"])),
    )
    return dict(selected=chosen, selection_seeds=list(selection_seeds), ranking=ranking)


def verify_selection(selection: dict, verification_rows: dict[int, dict], *,
                     verification_seeds: list[int], expected_arch_sha256: str,
                     expected_recipe_sha256: str) -> dict:
    """04 §4、03 §3。用互不重叠的独立种子复验已选定的 B 臂配方，拒绝重叠种子或架构错配。"""
    sel_seeds = selection["selection_seeds"]
    require(bool(verification_seeds) and len(set(verification_seeds)) == len(verification_seeds),
            "03 §3：B 臂复验种子空或重复")
    require(set(sel_seeds).isdisjoint(verification_seeds),
            "04 §4：B 臂复验种子与选参种子重叠，禁止事后在同种子选优")
    aucs, aps, updates, seconds = [], [], [], []
    for s in verification_seeds:
        require(s in verification_rows, f"04 §4：B 臂复验缺少种子 {s}")
        row = verification_rows[s]
        require(row.get("architecture_sha256") == expected_arch_sha256,
                "04 §4：B 臂架构与待评估预训练模型不匹配，禁止跨结构借用对照")
        require(row.get("recipe_sha256") == expected_recipe_sha256,
                "04 §4：B 臂复验配方与选定配方不一致，禁止事后替换配方")
        aucs.append(bounded(row["val_auc"]))
        aps.append(bounded(row["val_ap"]))
        if "supervised_steps" in row:
            updates.append(number(row["supervised_steps"], integer=True, minimum=1))
        if "seconds" in row:
            seconds.append(number(row["seconds"], minimum=0))
    return dict(
        selected=selection["selected"],
        selection_seeds=list(sel_seeds),
        verification_seeds=list(verification_seeds),
        architecture_sha256=expected_arch_sha256,
        recipe_sha256=expected_recipe_sha256,
        verified=True,
        mean_val_auc=fmean(aucs),
        mean_val_ap=fmean(aps),
        per_seed={s: dict(val_auc=verification_rows[s]["val_auc"], val_ap=verification_rows[s]["val_ap"])
                  for s in verification_seeds},
        mean_updates=fmean(updates) if updates else None,
        mean_seconds=fmean(seconds) if seconds else None,
        registrable=False,
    )


def _pair_delta(left_by_seed: dict[int, dict], right_by_seed: dict[int, dict], seeds: list[int]) -> dict:
    """04 §4。按同种子配对计算 ΔAUC 与 ΔAP；缺失任一种子则拒绝凑数。"""
    for s in seeds:
        require(s in left_by_seed and s in right_by_seed, f"04 §4：配对缺少种子 {s}")
        for side in (left_by_seed[s], right_by_seed[s]):
            bounded(side["val_auc"])
            bounded(side["val_ap"])
    return dict(
        val_auc=experience.effects([left_by_seed[s]["val_auc"] - right_by_seed[s]["val_auc"] for s in seeds]),
        val_ap=experience.effects([left_by_seed[s]["val_ap"] - right_by_seed[s]["val_ap"] for s in seeds]),
        left_mean_auc=fmean(left_by_seed[s]["val_auc"] for s in seeds),
        right_mean_auc=fmean(right_by_seed[s]["val_auc"] for s in seeds),
        left_mean_ap=fmean(left_by_seed[s]["val_ap"] for s in seeds),
        right_mean_ap=fmean(right_by_seed[s]["val_ap"] for s in seeds),
    )


def _budget_summary(rows_by_seed: dict[int, dict] | None, seeds: list[int]) -> dict | None:
    if not rows_by_seed:
        return None
    sup_steps = [rows_by_seed[s].get("supervised_steps") for s in seeds if rows_by_seed[s].get("supervised_steps") is not None]
    pre_steps = [rows_by_seed[s].get("pretrain_steps", 0) for s in seeds]
    secs = [rows_by_seed[s].get("seconds") for s in seeds if rows_by_seed[s].get("seconds") is not None]
    hours = [rows_by_seed[s].get("card_hours") for s in seeds if rows_by_seed[s].get("card_hours") is not None]
    return dict(
        mean_pretrain_steps=fmean(pre_steps) if pre_steps else 0.0,
        mean_supervised_steps=fmean(sup_steps) if sup_steps else None,
        mean_total_steps=(fmean(pre_steps) + fmean(sup_steps)) if sup_steps else None,
        mean_seconds=fmean(secs) if secs else None,
        mean_card_hours=fmean(hours) if hours else None,
    )


def breakthrough_guard(*, arm_c_meta: dict | None, e_minus_b_sup: dict | None,
                       e_minus_b_total: dict | None, b_verified: bool,
                       d_minus_c: dict | None = None, e_minus_c: dict | None = None) -> dict:
    """04 §4。防止仅凭全冻结或短微调随机对照的收益，高估或误判预训练取得全面突破。"""
    warnings = []
    c_frozen = bool(arm_c_meta and arm_c_meta.get("freeze_epochs", 0) >= arm_c_meta.get("epochs", 1))
    c_short = bool(arm_c_meta and arm_c_meta.get("epochs", 0) <= 2)
    if c_frozen:
        warnings.append("C 臂为全程冻结随机初始化，E−C 或 D−C 显著为正不能单独证明预训练全面突破")
    if c_short:
        warnings.append("C 臂微调轮数过短（≤2 轮），可能高估预训练相对充分监督训练的实际收益")
    if not b_verified or e_minus_b_sup is None:
        warnings.append("缺少架构匹配且经独立种子复验的充分监督强对照 B（E−B 缺失），禁止宣称预训练全面突破")
        return dict(
            pretraining_breakthrough_claimable=False,
            c_frozen=c_frozen,
            c_undertrained=c_short,
            b_verified=b_verified,
            equal_supervision_beats_b=False,
            equal_total_compute_beats_b=False,
            warnings=warnings,
        )
    beats_sup = e_minus_b_sup["val_auc"]["direction"] == "positive" and e_minus_b_sup["val_ap"]["mean"] >= 0
    beats_tot = bool(e_minus_b_total
                     and e_minus_b_total["val_auc"]["direction"] == "positive"
                     and e_minus_b_total["val_ap"]["mean"] >= 0)
    if not beats_sup:
        warnings.append("等监督预算下 E−B 未稳定为正（全种子 AUC 提升且 AP 不降），预训练尚未超过充分监督强对照")
    if e_minus_b_total is None:
        warnings.append("缺少等总计算预算下的 B 臂对照，尚不能确认预训练优于同等总算力监督训练")
    elif not beats_tot:
        warnings.append("等总计算预算下 E−B 未稳定为正，预训练的额外预训练算力收益仍待验证")
    claimable = bool(b_verified and beats_sup and (beats_tot if e_minus_b_total is not None else False))
    return dict(
        pretraining_breakthrough_claimable=claimable,
        c_frozen=c_frozen,
        c_undertrained=c_short,
        b_verified=b_verified,
        equal_supervision_beats_b=beats_sup,
        equal_total_compute_beats_b=beats_tot,
        d_minus_c_positive=bool(d_minus_c and d_minus_c["val_auc"]["direction"] == "positive"),
        e_minus_c_positive=bool(e_minus_c and e_minus_c["val_auc"]["direction"] == "positive"),
        warnings=warnings,
    )


def six_arm_report(*, task: str, seeds: list[int], architecture: dict,
                   arms: dict[str, dict[int, dict]],
                   arm_b_total: dict[int, dict] | None = None,
                   b_verified: bool = False,
                   arm_c_meta: dict | None = None) -> dict:
    """04 §4。按六臂体系（A–F）汇总五项核心指标与双预算对照。

    arms 键集合为 {"A", "B", "C", "D", "E", "F"} 的子集，每臂映射 seed -> {val_auc, val_ap, ...}。
    要求 B/C/D/E 的架构摘要一致，缺臂显式留空，绝不借用或猜测。
    """
    require(bool(seeds) and len(set(seeds)) == len(seeds), "03 §3：六臂对照种子空或重复")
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

    def maybe(left: str, right: str) -> dict | None:
        if arms.get(left) is None or arms.get(right) is None:
            return None
        return _pair_delta(arms[left], arms[right], seeds)

    contrasts = {
        "D-C": maybe("D", "C"),  # 纯预训练权重贡献
        "E-D": maybe("E", "D"),  # 微调辅助学习贡献
        "E-B": maybe("E", "B"),  # 相对充分监督训练的最终收益（等监督预算）
        "E-A": maybe("E", "A"),  # 相对主力神经网络的收益
        "E-F": maybe("E", "F"),  # 相对同输入强树的收益
    }
    e_minus_c = maybe("E", "C")
    e_minus_b_total = (_pair_delta(arms["E"], arm_b_total, seeds)
                       if arms.get("E") is not None and arm_b_total is not None else None)
    budgets = dict(
        equal_supervision=dict(
            contrast=contrasts["E-B"],
            arm_e=_budget_summary(arms.get("E"), seeds),
            arm_b=_budget_summary(arms.get("B"), seeds),
        ),
        equal_total_compute=dict(
            contrast=e_minus_b_total,
            arm_e=_budget_summary(arms.get("E"), seeds),
            arm_b=_budget_summary(arm_b_total, seeds),
        ),
    )
    guard = breakthrough_guard(
        arm_c_meta=arm_c_meta,
        e_minus_b_sup=contrasts["E-B"],
        e_minus_b_total=e_minus_b_total,
        b_verified=b_verified,
        d_minus_c=contrasts["D-C"],
        e_minus_c=e_minus_c,
    )
    return dict(
        schema=SCHEMA,
        task=task,
        seeds=list(seeds),
        architecture=architecture,
        present_arms=sorted(k for k, v in arms.items() if v is not None),
        contrasts=contrasts,
        diagnostic_e_minus_c=e_minus_c,
        budget_comparisons=budgets,
        guard=guard,
        registrable=False,
        promoted=False,
    )


def from_observation(record: dict, *, task: str, arm_a: dict[int, dict] | None = None,
                     arm_b: dict[int, dict] | None = None,
                     arm_b_total: dict[int, dict] | None = None,
                     arm_f: dict[int, dict] | None = None,
                     b_verified: bool = False) -> dict:
    """04 §4。直接从 rsi.experience.analyze 回传观测抽取 C/D/E 臂并并入六臂 A–F 对照。

    当研究因素为 `finetune.history_aux`（如完整参考方案）时：
    - E 臂 = `candidate-<task>`（预训练 + 开启辅助）
    - D 臂 = `ablation-<task>`（预训练 + 关闭辅助）
    - C 臂 = `untrained-<task>`（随机初始化 + 匹配关闭辅助微调配方）
    否则 E/D 按 `history_aux > 0` 归位，C 臂取 `random-<task>`。
    """
    doc = record["study"]
    seeds = doc["seeds"]
    arch = architecture_identity(doc["recipe"]["model"])
    by_arm: dict[str, dict[int, dict]] = {}
    for row in record["scale"]:
        if row["task"] != task:
            continue
        by_arm.setdefault(row["arm"], {})[row["seed"]] = dict(
            val_auc=row["val_auc"],
            val_ap=row["val_ap"],
            pretrain_steps=row.get("pretrain_updates", 0),
            supervised_steps=row.get("finetune_updates"),
            seconds=row.get("seconds"),
            card_hours=row.get("card_hours"),
            architecture_sha256=arch["sha256"],
        )
    ft = doc["recipe"]["finetune"]
    arms: dict[str, dict[int, dict] | None] = {"A": arm_a, "B": arm_b, "F": arm_f}
    if doc["factor"] == "finetune.history_aux" and ft.get("history_aux", 0) > 0:
        arms["E"] = by_arm.get("candidate-" + task)
        arms["D"] = by_arm.get("ablation-" + task)
        arms["C"] = by_arm.get("untrained-" + task) or by_arm.get("random-" + task)
        c_ft = dict(ft, history_aux=0.0)
    else:
        has_aux = ft.get("history_aux", 0) > 0 and ft.get("aux_objective", "distribution") != "none"
        arms["E" if has_aux else "D"] = by_arm.get("candidate-" + task)
        arms["C"] = by_arm.get("random-" + task)
        c_ft = ft
    return six_arm_report(
        task=task,
        seeds=seeds,
        architecture=arch,
        arms=arms,
        arm_b_total=arm_b_total,
        b_verified=b_verified,
        arm_c_meta=dict(epochs=c_ft.get("epochs", 0), freeze_epochs=c_ft.get("freeze_epochs", 0)),
    )

