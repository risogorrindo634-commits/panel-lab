"""04 §4。由已登记的同窗 NEXT 问题派生正向单因素、完整参考方案、反向消融与强监督对照。仅编译，不申请设备或签发回执。"""
import argparse
from copy import deepcopy
from pathlib import Path

from rsi import decisions, guard, research, strong_control, window_controls
from rsi.schema import digest, require, save


def full_reference_recipe(parent, micro=4):
    """04 §4。独立完整参考方案：512 宽 × 8 层 × 8 头、每 8 列一组、联合块因果、事件槽、
    V1+0.5V2+E1+0.5MCM（15% 遮蔽）、10 轮预训练（1e-4, 2048）、10 轮微调（3e-5, 1024）、
    首轮冻结、解冻双辅助（0.1, both, inherit）、Warmup+Hold+Decay。
    """
    ref = deepcopy(parent["recipe"])
    ref["model"].update(width=512, backbone="block8", group_size=8, event_token=True, micro_batch=micro)
    ref["pretrain"].update(objective="events", mask_ratio=.15, epochs=10, lr=.0001,
                           batch_size=2048, scheduler="warmup_hold_decay")
    ref["finetune"].update(epochs=10, lr=.00003, batch_size=1024, freeze_epochs=1,
                           history_aux=.1, aux_objective="both", aux_init="inherit",
                           body_lr_scale=1., scheduler="warmup_hold_decay")
    return ref


def preflight_reference(recipe, *, n_numeric=346, n_periods=12, limit_gb=(32, 64)):
    """03 §4.1。基于纯张量模型估算完整参考方案在预训练与微调批量下的 FP32 显存峰值。"""
    from model.columns import ColumnPlan
    from model.config import parse_recipe
    from model.next_batch import estimate
    from model.pipeline import Pipeline

    parsed = parse_recipe(recipe, path=None, tasks=("drop_50",))
    flow = Pipeline.resolve(parsed)
    plan = ColumnPlan(numeric=tuple(f"c_{i:03d}" for i in range(n_numeric)),
                      groups=tuple(f"g{i}" for i in range(10)),
                      numeric_group_ids=tuple(i % 10 for i in range(n_numeric)),
                      n_periods=n_periods)
    model = flow.build(plan, "preflight")
    micro = getattr(flow.settings.model, "micro_batch", 0)
    pre = estimate(model, flow.settings.pretrain.batch_size, micro) if flow.settings.pretrain else None
    ft = estimate(model, flow.settings.finetune.batch_size, micro)
    peak = max(x["estimated_train_bytes"] for x in (pre, ft) if x is not None)
    fits = {f"{gb}GiB": peak <= int(.9 * gb * (1024**3)) for gb in limit_gb}
    return dict(n_numeric=n_numeric, n_periods=n_periods, parameters=sum(p.numel() for p in model.parameters()),
                pretrain=pre, finetune=ft, peak_estimated_bytes=peak, fits_90pct=fits)


def designs(parent, seeds, micro=4):
    """冻结候选与匹配消融。保留既有正向探索，并补齐完整参考方案、反向消融、四臂微调辅助与 B 臂强对照。"""
    require(parent["recipe"]["algorithm"] == {"name": "next", "version": 1}
            and parent["data"]["dataset"] == "yambda_5b" and parent["data"]["history"] == 12
            and parent["data"]["unit"] == "week" and len(parent["data"]["anchors"]) == 1
            and type(micro) is int and micro > 0, "04 §4：需要已登记的单窗十二周 NEXT 和正切片大小")
    research.design(parent)
    base = deepcopy(parent["recipe"])
    base["model"].update(width=256, group_size=0, event_token=False, micro_batch=micro, backbone="block")
    base["pretrain"].update(objective="distribution", epochs=5)
    base["finetune"].update(epochs=2, freeze_epochs=1, history_aux=0., lr=.0003,
                            body_lr_scale=1., scheduler="constant")
    tasks = parent["data"]["tasks"]

    def compare(axis, value, reference, *, start=base, alternatives=(), variants=(), hypothesis=None, matching=None):
        section, field = axis.split(".")
        recipe = deepcopy(start)
        recipe[section][field] = value
        question = dict(hypothesis=hypothesis or f"仅将 {axis} 从 {reference} 改为 {value} 可提高末轮留出 AUC",
                        direction="increase", counterexample="有任务未通过配对方向或 AP 非劣条件",
                        stop="固定末轮，按登记任务逐一配对，反例保留，信号不足不归因。")
        # 改变训练量不宣称等步数。其余因素按执行回传复核更新数。
        scale = field in ("epochs", "batch_size")
        use_match = None if (scale or variants) else (matching if matching is not None else dict(axis="updates", tolerance=0.))
        doc = dict(parent, question=question, seeds=seeds, recipe=recipe, factor=axis,
                   ablation={section: {field: reference}}, search={axis: [value, reference, *alternatives]},
                   feedback=decisions.successor(parent), matching=use_match)
        return research.register(doc, variants, cards=min(16, 3*len(tasks)*len(seeds)))

    # -------------------- 既有正向单因素探索（保持原命名与完全兼容） --------------------
    yield "aux", compare("finetune.history_aux", .1, 0.)
    variants = [dict(task=t, finetune=dict(lr=.002, epochs=10, freeze_epochs=0)) for t in tasks]
    yield "rate", compare("finetune.lr", .0001, .0003, alternatives=(.00003, .001, .002), variants=variants)
    for key, a, b in (("scheduler", "layerwise", "constant"), ("body_lr_scale", .2, 1.),
                      ("freeze_epochs", 0, 1), ("batch_size", 1024, base["finetune"]["batch_size"])):
        yield key, compare("finetune."+key, a, b)
    long = deepcopy(base)
    long["finetune"]["epochs"] = 10
    yield "progressive", compare("finetune.scheduler", "progressive", "layerwise", start=long)
    for value in (2, 10):
        yield f"epochs-{value}", compare("pretrain.epochs", value, 5)
    yield "pre-batch", compare("pretrain.batch_size", 2048, base["pretrain"]["batch_size"])
    yield "pre-rate", compare("pretrain.lr", .0001, .0003)
    # 横向每次只换粒度，纵向只改深度或宽度。相同单元可由不同边到达。
    for width, body in ((256, "block"), (256, "block8"), (512, "block8")):
        point = deepcopy(base)
        point["model"].update(width=width, backbone=body)
        for size in (8, 16, 32, 4) if body == "block" else (8, 16):
            yield f"group-{width}-{body}-{size}", compare("model.group_size", size, 0, start=point)
        for size in (0, 8, 16):
            point["model"]["group_size"] = size
            if body == "block8":
                change = ("model.width", 512, 256) if width == 512 else ("model.backbone", "block8", "block")
                yield f"capacity-{width}-{size}", compare(*change, start=point)
    yield "attention", compare("model.backbone", "factored", "block")
    yield "token", compare("model.event_token", True, False)
    for objective in ("events", "shift4", "occurrence", "volume4", "period_mask", "balanced", "group_mask", "block_mask"):
        yield objective, compare("pretrain.objective", objective, "distribution")
    event = deepcopy(base)
    event["pretrain"]["objective"] = "events"
    yield "event-interaction", compare("model.event_token", True, False, start=event)
    # 保留原 256d 训练调度参考点，兼容既有回归。
    reference = deepcopy(base)
    reference["pretrain"].update(lr=.0001, epochs=10, batch_size=2048, scheduler="warmup_hold_decay")
    reference["finetune"].update(lr=.00003, epochs=10, batch_size=1024, scheduler="warmup_hold_decay")
    yield "reference", compare("finetune.history_aux", .1, 0., start=reference)

    # -------------------- P1-1：独立完整参考方案与反向消融 --------------------
    full_ref = full_reference_recipe(parent, micro=micro)
    yield "full-reference", compare(
        "finetune.history_aux", .1, 0., start=full_ref,
        hypothesis="完整参考方案（512×8、每8列分组、事件Token、V1+0.5V2+E1+0.5MCM、10+10轮 Warmup+Hold+Decay）解冻保留双辅助 0.1 相对关闭辅助与随机对照提升留出 AUC")
    # 反向消融：分别剥离模型容量（宽度/深度）、字段粒度、事件 Token、事件预测 E1、遮蔽重建 MCM 与辅助损失
    yield "reverse-width", compare(
        "model.width", 512, 256, start=full_ref,
        hypothesis="反向消融模型宽度：在完整参考方案上保留 512 宽相对退回 256 宽可提高末轮留出 AUC")
    yield "reverse-depth", compare(
        "model.backbone", "block8", "block", start=full_ref,
        hypothesis="反向消融网络深度：在完整参考方案上保留 8 层相对退回 6 层可提高末轮留出 AUC")
    yield "reverse-group-semantic", compare(
        "model.group_size", 8, 0, start=full_ref, alternatives=(16, 4),
        hypothesis="反向消融字段粒度：在完整参考方案上保留每 8 列分组相对退回语义组可提高末轮留出 AUC")
    yield "reverse-group-16", compare(
        "model.group_size", 8, 16, start=full_ref, alternatives=(0, 4),
        hypothesis="反向消融字段粒度：在完整参考方案上保留每 8 列分组相对 16 列分组可提高末轮留出 AUC")
    yield "reverse-event-token", compare(
        "model.event_token", True, False, start=full_ref,
        hypothesis="反向消融行为事件 Token：在完整参考方案上保留事件 Token 相对关闭可提高末轮留出 AUC")
    # 反向剥离 E1 时微调关闭事件辅助继承冲突：固定微调为数值分布辅助，仅变预训练是否包含 E1。
    rev_e1_base = deepcopy(full_ref)
    rev_e1_base["finetune"].update(aux_objective="distribution")
    yield "reverse-event-prediction", compare(
        "pretrain.objective", "events", "distribution", start=rev_e1_base,
        hypothesis="反向消融事件预测 E1：在完整参考方案上保留预训练 E1 相对仅保留 V1+0.5V2+0.5MCM 可提高末轮留出 AUC")
    yield "reverse-mcm", compare(
        "pretrain.objective", "events", "events_no_reconstruction", start=full_ref,
        hypothesis="反向消融遮蔽重建 MCM：在完整参考方案上保留 0.5MCM 相对仅保留 V1+0.5V2+E1 可提高末轮留出 AUC")

    # -------------------- P1-2：微调四臂辅助矩阵（A/B/C/D）与辅助头初始化策略 --------------------
    yield "aux-b-value", compare(
        "finetune.aux_objective", "distribution", "none", start=full_ref, alternatives=("events", "both"),
        hypothesis="微调辅助对照 B 对 A：仅开启数值分布辅助相对关闭全部辅助可提高末轮留出 AUC")
    yield "aux-c-events", compare(
        "finetune.aux_objective", "events", "none", start=full_ref, alternatives=("distribution", "both"),
        hypothesis="微调辅助对照 C 对 A：仅开启行为事件辅助相对关闭全部辅助可提高末轮留出 AUC")
    yield "aux-d-both", compare(
        "finetune.aux_objective", "both", "none", start=full_ref, alternatives=("distribution", "events"),
        hypothesis="微调辅助对照 D 对 A：同时开启数值分布与行为事件辅助相对关闭全部辅助可提高末轮留出 AUC")
    yield "aux-d-vs-b", compare(
        "finetune.aux_objective", "both", "distribution", start=full_ref, alternatives=("events", "none"),
        hypothesis="微调辅助增量 D 对 B：在数值分布辅助上叠加行为事件辅助可提高末轮留出 AUC")
    yield "aux-d-vs-c", compare(
        "finetune.aux_objective", "both", "events", start=full_ref, alternatives=("distribution", "none"),
        hypothesis="微调辅助增量 D 对 C：在行为事件辅助上叠加数值分布辅助可提高末轮留出 AUC")
    for tag, mode in (("both", "both"), ("events", "events"), ("value", "distribution")):
        init_base = deepcopy(full_ref)
        init_base["finetune"]["aux_objective"] = mode
        yield f"aux-init-{tag}", compare(
            "finetune.aux_init", "inherit", "reinit", start=init_base,
            hypothesis=f"辅助头初始化策略（{mode}）：继承预训练辅助头权重相对同种子重初始化可提高末轮留出 AUC")

    # -------------------- P1-3：按结构匹配的充分训练随机初始化强对照 B（可执行节点） --------------------
    # 每个关键结构分别构建可执行 B 臂搜索（起点 10 轮、lr=0.002、不冻结 + lr/调度/正则 + 等总算力 20 轮）。
    yield "strong-b-256-block-g0", compare(
        "finetune.lr", .0001, .0003, start=base, alternatives=(.00003, .001, .002),
        variants=strong_control.search_variants(base, tasks, equal_total_epochs=15),
        hypothesis="256×6 语义组结构上补齐充分优化的随机初始化强对照 B（起点 10 轮 lr=0.002 无冻结及等总算力对照）")
    g8_base = deepcopy(base)
    g8_base["model"]["group_size"] = 8
    yield "strong-b-256-block-g8", compare(
        "finetune.lr", .0001, .0003, start=g8_base, alternatives=(.00003, .001, .002),
        variants=strong_control.search_variants(g8_base, tasks, equal_total_epochs=15),
        hypothesis="256×6 每 8 列分组结构上补齐充分优化的随机初始化强对照 B（起点 10 轮 lr=0.002 无冻结及等总算力对照）")
    yield "strong-b-full-reference", compare(
        "finetune.lr", .00003, .0001, start=full_ref, alternatives=(.0003, .001, .002),
        variants=strong_control.search_variants(full_ref, tasks, equal_total_epochs=20),
        hypothesis="完整参考方案（512×8 每 8 列+事件槽）上补齐充分优化的随机初始化强对照 B（等监督 10 轮与等总算力 20 轮）")


def compile_set(code, parent, out, seeds, micro, selected=()):
    from launcher.research_plan import check_capabilities
    guard.disjoint(code, out)
    cases = dict(designs(parent, seeds, micro))
    require(not out.exists() and set(selected or ()) <= cases.keys(), "04 §4：目录已存在或未知研究问题")
    result = {}
    compiled = {}
    for name in selected or cases:
        doc = cases[name]
        graph = research.compile_plan(code, doc)
        check_capabilities([(node["task"], research.placeholder(graph["pair"][key]))
                            for key, node in graph["nodes"].items()], doc["search"])
        frozen = graph["frozen"]
        research.save_recipe(code, out, frozen)
        compiled[name] = doc
        result[name] = dict(study=frozen["study_sha256"], factor=doc["factor"], trials=len(graph["trials"]))
    full_ref = full_reference_recipe(parent, micro=micro)
    preflight = preflight_reference(full_ref)
    grid = window_controls._search(code, parent["data"]["anchors"])
    grid["trials"] = len(grid["grid"]) * len(seeds)
    strong_grids = {
        strong_control.architecture_identity(full_ref["model"])["label"]: [
            dict(name=c["name"], budget_tag=c["budget_tag"], recipe_sha256=c["recipe_sha256"],
                 initial_design_only=c["initial_design_only"])
            for c in strong_control.search_candidates(full_ref)
        ],
    }
    # P1-1：禁止硬编码 random0/random3，按任务、架构摘要、预算类型和完整配方摘要动态匹配全部强对照臂。
    base_256 = deepcopy(parent["recipe"])
    base_256["model"].update(width=256, group_size=0, event_token=False, micro_batch=micro, backbone="block")
    base_256["pretrain"].update(objective="distribution", epochs=5)
    base_256["finetune"].update(epochs=2, freeze_epochs=1, history_aux=0., lr=.0003,
                                body_lr_scale=1., scheduler="constant")
    g8_256 = deepcopy(base_256)
    g8_256["model"]["group_size"] = 8
    strong_b_arms = {}
    for name, ref_recipe, tot_epochs in (
        ("strong-b-256-block-g0", base_256, 15),
        ("strong-b-256-block-g8", g8_256, 15),
        ("strong-b-full-reference", full_ref, 20),
    ):
        if name not in compiled:
            continue
        sup_epochs = max(10, int(ref_recipe["finetune"]["epochs"]))
        sup_recipe = strong_control.starter_recipe(ref_recipe, epochs=sup_epochs, lr=0.002,
                                                   scheduler="warmup_hold_decay", weight_decay=0.0001)
        tot_recipe = strong_control.starter_recipe(ref_recipe, epochs=tot_epochs, lr=0.002,
                                                   scheduler="warmup_hold_decay", weight_decay=0.0001)
        strong_b_arms[name] = strong_control.resolve_study_b_arms(
            compiled[name], base_recipe=ref_recipe,
            equal_supervision_recipe=sup_recipe, equal_total_recipe=tot_recipe,
            study_name=name,
        )
    ref_arms = (strong_control.resolve_reference_arms(compiled["full-reference"], study_name="full-reference")
                if "full-reference" in compiled else None)
    b_full = strong_b_arms.get("strong-b-full-reference")
    stages_by_task = {}
    for task in parent["data"]["tasks"]:
        ref_t = ref_arms["by_task"][task] if ref_arms else {}
        b_t = b_full["by_task"][task] if b_full else {}
        stages_by_task[task] = dict(
            A="joint_E",
            B=b_t["equal_supervision"]["ref"] if "equal_supervision" in b_t else None,
            B_total=b_t["equal_total_compute"]["ref"] if "equal_total_compute" in b_t else None,
            B_recipe_sha256=b_t["equal_supervision"]["recipe_sha256"] if "equal_supervision" in b_t else None,
            B_total_recipe_sha256=b_t["equal_total_compute"]["recipe_sha256"] if "equal_total_compute" in b_t else None,
            C=ref_t["C"]["ref"] if ref_t.get("C") else None,
            D=ref_t["D"]["ref"] if ref_t.get("D") else None,
            E=ref_t["E"]["ref"] if ref_t.get("E") else None,
            F="tree_reference" if task == "drop_50" else None,
        )
    primary_task = parent["data"]["tasks"][0]
    save(out/"index.json", dict(
        parent=digest(parent), source=guard.code_digest(code), cases=result, seeds=seeds,
        independent_tracks=["full-reference"],
        preflight=preflight,
        budget_policy=strong_control.DEFAULT_BUDGET_POLICY,
        stages=stages_by_task[primary_task],
        stages_by_task=stages_by_task,
        strong_b_arms=strong_b_arms,
        tracked_contrasts=["D-C", "E-D", "E-B", "E-A", "E-F"],
        strong_b_grids=strong_grids,
        tree=dict(reference=result.get("full-reference", result.get("aux", {})).get("study"), task="drop_50", grid=grid),
        execution_authorized=False, registrable=False))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--code", required=True, type=Path)
    p.add_argument("--parent", required=True)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--seeds", type=int, required=True, nargs="+")
    p.add_argument("--micro", type=int, default=4)
    p.add_argument("--only", nargs="+")
    args = p.parse_args()
    code = args.code.resolve()
    study = research.installed_recipes(code)[args.parent]["study"]
    compile_set(code, study, args.out.resolve(), args.seeds, args.micro, args.only)


if __name__ == "__main__":
    main()
