"""`train` 入口（契约 03 §1）。

    train --panel <anchor_dir> [--panel <anchor_dir> ...] --task <name> --out <dir>
          --seed <int> [--pretrain-panel <anchor_dir> ...] [--init <model_dir>]
          [--devices <n>] [--recipe <file>] [--device-cache-mib <MiB>]

读写范围（03 §1）：业务文件只从 `--panel` / `--pretrain-panel` / `--init` / `--recipe`
读，产物只写 `--out`，输入路径一律只读，不读环境变量里的数据路径，不写死任何目录。

**这个文件里没有构造 `PanelReader` 的路径。** 所有读取都经过 `UsageLedger`，于是
`data_usage`（03 §1）不可能填错——拿不到账本就拿不到读取器。`tests/test_usage_ledger.py`
里有一条静态扫描在守这件事：它扫 `train.py`、`predict.py` 和 `model/`，一旦出现
`PanelReader(` 就报错。

默认单锚点、单任务。联合配方按锚点对齐主辅任务，只验证最晚锚点的主任务。
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Sequence

import numpy as np

from ledger.usage import UsageLedger
from model.config import (
    CONFIG_FILE,
    TRAIN_REPORT_FILE,
    ConfigError,
    model_payload,
    parse_recipe,
    recipe_payload,
)
from model.errors import TrainError
from model.backend import resolve_device, train_epochs
from panel_io.tables import canonical_user_digest
from panel_io.taste import is_transfer
from panel_io.bridge import training_order
from panel_io.hashing import SALTS
from panel_io.integrity import TARGET_CONTRACT_SET
from panel_io.meta import PanelMeta, meta_fingerprint
from panel_io.reader import UserFilter, training_population
from panel_io.validate import validate_source
from panel_io.views import verify_view, view_digest


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="train", description="在面板上训练（契约 03 §1）")
    p.add_argument(
        "--panel",
        type=Path,
        action="append",
        required=True,
        metavar="ANCHOR_DIR",
        help="带该任务标签的面板，用于监督训练；可重复",
    )
    p.add_argument("--task", required=True, help="任务名")
    p.add_argument("--out", type=Path, required=True, help="产物目录，只写这里")
    p.add_argument("--seed", type=int, required=True, help="种子；读取顺序由它决定（03 §3）")
    p.add_argument(
        "--pretrain-panel",
        type=Path,
        action="append",
        default=None,
        metavar="ANCHOR_DIR",
        help="只读特征的面板，可以没有标签，用于预训练或拟合统计量；可重复",
    )
    p.add_argument("--init", type=Path, default=None, metavar="MODEL_DIR", help="从已有模型继续训练")
    p.add_argument("--require-npu", action="store_true", help="未取得昇腾设备时立即停止")
    p.add_argument(
        "--device-cache-mib", type=int, default=0, metavar="MiB",
        help="训练和验证张量合计缓存上限（MiB）。默认 0 关闭，不包括模型和计算工作区",
    )
    p.add_argument("--devices", type=int, default=1, help="卡数；M3 只支持 1")
    p.add_argument("--recipe", type=Path, default=None, help="recipe 文件（JSON）")
    p.add_argument(
        "--unsafe-read",
        action="store_true",
        help="允许绕过账本读数据（方案 风险 1）。打开就在 train_report.json 里盖戳，"
        "这一次的结果不得用于晋级。M3 的 train 自己没有绕过账本的读取路径，"
        "它是留给适配器调试和临时看数据的（M5 起）",
    )
    p.add_argument("--quiet", action="store_true", help="不打印进度")
    return p


def _validate_panels(metas: Sequence[tuple[PanelMeta, Path]], ledger: UsageLedger) -> list[dict[str, Any]]:
    """每个面板先过一遍 01 §10 的校验。不符合 01 的输入直接报错（03 §5）。"""
    report: list[dict[str, Any]] = []
    for meta, path in metas:
        prepared = verify_view(path, meta.panel_id, "train")
        violations = [] if prepared else validate_source(meta, ledger.source_of(meta))
        if violations:
            lines = "\n".join(f"  - {v.rule}：{v.detail}" for v in violations[:10])
            raise TrainError(
                f"面板 {meta.panel_id}（{path}）有 {len(violations)} 条违规，不训练：\n{lines}"
            )
        report.append({"panel": meta.panel_id, "path": str(path), "violations": 0,
                       "panel_contract_version": meta.contract_version, "prepared_view": prepared})
    return report


def _check_anchors(metas, task, joint):
    """01 §3、§9：相同列名不足以证明统计量、标签窗口和拟合坐标系相同。"""
    # 01 §2 表格中的 1–6 是内部容量规划。桥数据允许密集训练锚点，见 01 §2.1。
    if not metas or (len(metas) > 1) != joint:
        raise TrainError("01 §2.1：单锚点配方只接受一个面板，多锚点配方至少需要两个面板")
    if not joint:
        return
    ends = [m.feature_end for m in metas]
    if ends != sorted(set(ends)):
        raise TrainError("01 §3：训练锚点必须按特征截止期严格递增")

    def signature(m):
        spec = m.tasks[task]
        return (m.dataset, meta_fingerprint(m), m.fitted, m.backfilled, m.split_source,
                spec.label_start - m.feature_end, spec.label_end - m.feature_end)

    last = metas[-1]
    if any(signature(m) != signature(last) for m in metas[:-1]):
        raise TrainError("01 §3、§9：联合锚点的数据域、特征或主任务口径不一致")
    if any(m.tasks[task].available_at > last.tasks[task].available_at for m in metas):
        raise TrainError("01 §9：历史面板的主任务晚于最末锚点的训练截止期")


def _supervised(args, panels, ledger, validated, settings, *, auxiliary=(), column_chunks=1,
                ordinal=False, first_week=False, shuffle=True):
    """04 §3：树和单网共用主标签、训练人群与留出规则。树按分片顺序构造外存矩阵。"""
    metas = [meta for meta, _ in panels]
    primary = metas[-1]
    # 2. 监督训练：读标签，截止期 = 该任务的 available_at（01 §9）。
    #    split 只能是 'train'——账本对 'test' 直接抛错（01 §8 规则 2）。
    #    验证集按 user_id 的确定性哈希从 train 里切（01 §8 规则 2 允许），用 val_split
    #    这个盐，不与低资源阶梯共用（方案 审视（三））。
    val_filter = UserFilter(fraction=settings.val_fraction, purpose="val_split")
    train_filter = UserFilter(
        fraction=settings.val_fraction, purpose="val_split", complement=True
    )
    readers, norm_readers, summaries = [], [], []
    common = dict(batch_size=settings.batch_size, column_chunks=column_chunks)
    for i, meta in enumerate(metas):
        reader = ledger.open_labels(
            meta, task=args.task, use="finetune", split="train", auxiliary=auxiliary,
            user_filter=train_filter, seed=args.seed + i, shuffle=shuffle,
            stream_order=training_order(meta, settings.stream_order) if shuffle else "default", **common,
        )
        if not reader.n_users:
            raise TrainError(f"01 §8：面板 {meta.panel_id} 的训练人群切完验证集之后是空的")
        if ordinal:
            from model.ordinal import POSITIONS
            reader.check_label_order(POSITIONS)
        if first_week:
            from model.repertoire_layout import check_week_order
            check_week_order(reader)
        readers.append(reader)
        # 只从本窗已过账本的主任务用户中拟合统计量，不能拿跨窗并集补进本窗。
        fitting = UserFilter(eligible=reader.selected_users)
        norm_readers.append(ledger.open_features(
            meta, "norm_stats", user_filter=fitting, seed=args.seed, **common,
        ))
        summaries.append(dict(panel=meta.panel_id, n_train=reader.n_users,
                              cutoff=meta.tasks[args.task].available_at,
                              sha256=canonical_user_digest(reader.selected_users),
                              auxiliary=list(reader.auxiliary)))
        if validated[i]["prepared_view"]:
            summaries[-1]["view_sha256"] = view_digest(panels[i][1])
    if any(not any(name in r.auxiliary for r in readers) for name in auxiliary):
        raise TrainError("01 §9：辅助任务在所有锚点均缺失或未到可用期")
    val_reader = ledger.open_labels(
        primary, task=args.task, use="finetune", split="train",
        user_filter=val_filter, seed=args.seed, **common,
    )
    unique_users = frozenset().union(*(r.selected_users for r in readers))
    if unique_users & val_reader.selected_users:
        raise TrainError("01 §8：锚点间出现训练与验证用户交叉")

    population = training_population(readers)
    return readers, norm_readers, summaries, val_reader, unique_users, population


def _stage_training(stack, out, readers, norm_readers, validation, *, npu):
    """03 §1、§3：只并行不同窗的特征解码与暂存，全部成功后按原序拟合和训练。"""
    stages = []
    for reader, stats in zip(readers, norm_readers, strict=True):
        if reader.stream_order == "default":
            continue
        # 01 §8：仅末窗附带独立的验证用户。打开标签与登记都已经在主线程完成。
        held = validation if reader is readers[-1] and validation.n_users else None
        stages.append(reader.stage_training(out, stats=stats, validation=held))
    if not npu or len(stages) < 2:
        for ctx in stages:
            stack.enter_context(ctx)
        return

    from concurrent.futures import ThreadPoolExecutor

    # 03 §4.1：每窗独立的临时文件仍只在 --out。并行暂存最多同时解码五个分片，
    # 不缓存整窗。每个线程独占一份退出栈，防止另一窗出错时提前关闭在途文件。
    holders = [stack.enter_context(ExitStack()) for _ in stages]
    with ThreadPoolExecutor(max_workers=min(5, len(stages))) as pool:
        futures = [pool.submit(holder.enter_context, ctx)
                   for holder, ctx in zip(holders, stages, strict=True)]
        for future in futures:
            future.result()


def _epoch_rows(history, primary):
    """04 §4。只调整报告精度，不改变验证值、训练流程或末轮选择。"""
    rows = [epoch.to_json() for epoch in history]
    # 同窗迁移逐值核对汇总和末轮。常规周窗仍按原协议核对六位小数。
    if is_transfer(primary):
        last = history[-1]
        rows[-1].update(val_auc=last.val_auc, val_ap=last.val_ap)
    return rows


def _register(args, ledger):
    """第一步：登记面板并核对任务名（03 §1）。"""
    # 1. 登记面板。只有登记过的面板才读得到（03 §1：只从显式传入的参数读取）。
    panels: list[tuple[PanelMeta, Path]] = []
    for path in args.panel:
        panels.append((ledger.register(path, role="--panel"), Path(path)))
    pretrain: list[tuple[PanelMeta, Path]] = []
    for path in args.pretrain_panel or []:
        pretrain.append((ledger.register(path, role="--pretrain-panel"), Path(path)))

    for meta, path in panels:
        if args.task not in meta.tasks:
            raise TrainError(
                f"面板 {meta.panel_id}（{path}）没有任务 {args.task!r}；"
                f" 有的是 {sorted(meta.tasks)}"
            )
    return panels, pretrain


def _train_trees(args, panels, ledger, payload, started):
    """04 §2：树对照走独立后端，不加载 torch。"""
    from gbdt.control import Control, train_control

    control = Control.parse(payload)
    control.check_request(args, panels)
    _check_anchors([m for m, _ in panels], args.task, control.joint)
    validated = _validate_panels(panels, ledger)
    readers, features, anchors, val, _, population = _supervised(
        args, panels, ledger, validated, control, shuffle=False,
    )
    return train_control(
        args, control, readers, features, val, ledger, anchors, population, validated,
        contract=TARGET_CONTRACT_SET, started=started,
    )


def _prepare(args, payload, panels, pretrain, ledger):
    """第二步：解析配方，核对来源、设备与阶段约束，之后固定种子。不读任何标签。"""
    from model.adapter import check_training
    from model.loop import seed_everything
    from model.pipeline import Pipeline
    if args.init is not None and (args.init / CONFIG_FILE).is_file() and "estimator" in model_payload(args.init):
        raise TrainError("04 §2：单网不得继承树对照，训练和推理须隔离树产物")
    validated = _validate_panels(panels + pretrain, ledger)
    recipe = parse_recipe(payload, path=args.recipe, tasks=(args.task,))
    flow = Pipeline.resolve(recipe)
    settings = flow.settings
    checkpoint = settings.checkpoint
    from_checkpoint = settings.finetune.initialization == "checkpoint"
    if not settings.legacy and (args.init is not None) != (settings.finetune.initialization in ("upstream", "checkpoint")):
        raise TrainError("03 §1：初始化来源与 --init 不一致")
    device = resolve_device(args.devices)
    if args.require_npu and device.type != "npu":
        raise TrainError("03 §3：本次要求昇腾设备，禁止自动回退到其他设备")
    seed_everything(args.seed)

    metas = [meta for meta, _ in panels]
    _check_anchors(metas, args.task, recipe.train.joint)
    check_training(metas, recipe.model, initialize=args.init is not None)
    primary = metas[-1]
    auxiliary = recipe.model.tasks[1:]

    if pretrain:
        raise TrainError("03 §1、01 §9：NEXT 仅接受同一训练窗的历史，尚未实现外部预训练面板")
    staged = settings.staged or settings.pretrain is not None
    if staged and len(metas) != 1:
        raise TrainError("00 §5.3：同窗学习禁止跨窗共享")
    if staged and set(primary.tasks) != {args.task}:
        raise TrainError("01 §8、03 §1.1：NEXT 两阶段仅接受只挂载主任务标签的训练视图")
    # 01 §6、§8。只有已核实全周覆盖和原始计数定义的视图允许解释沉默周。
    from model.algorithm_config import aux_mode
    events = getattr(settings.model, "event_token", False)
    absence_cont = getattr(settings.model, "absence_state", "off") == "continuous"
    needs_coverage = (
        events
        or absence_cont
        or (settings.pretrain and settings.pretrain.objective in (
            "occurrence", "volume4", "events", "events_no_reconstruction", "shift4", "decay4", "decay4_all"
        ))
        or aux_mode(settings.finetune) in ("events", "both")
    )
    if needs_coverage and not (is_transfer(primary) and validated[0]["prepared_view"]):
        raise TrainError("01 §8：动态目标必须绑定完整周覆盖的迁移训练视图")
    if checkpoint and not validated[0]["prepared_view"]:
        raise TrainError("03 §1.1：共享快照要求经过核验的训练视图")
    if staged and ((args.init is not None and not from_checkpoint) or args.unsafe_read):
        raise TrainError("01 §8–9、03 §1：NEXT 同窗微调拒绝外部权重和非常规读取")
    return SimpleNamespace(recipe=recipe, flow=flow, settings=settings, checkpoint=checkpoint,
                           from_checkpoint=from_checkpoint, device=device, metas=metas, primary=primary,
                           auxiliary=auxiliary, staged=staged, validated=validated)


def _open_data(args, panels, ledger, run):
    """第三步：经账本打开监督、归一化与验证读取器，并按需抽少样本、登记同窗历史流。"""
    from model.joint import AnchorBatches
    recipe = run.recipe
    settings = run.settings
    primary = run.primary
    auxiliary = run.auxiliary
    validated = run.validated
    readers, norm_readers, summaries, val_reader, unique_users, population = _supervised(
        args, panels, ledger, validated, recipe.train, auxiliary=auxiliary,
        column_chunks=recipe.model.column_chunks, ordinal=recipe.model.ordinal != "off",
        first_week=recipe.model.first_week != "off",
    )
    train_reader = AnchorBatches(readers, args.seed) if recipe.train.joint else readers[0]
    # 01 §8。少样本指监督更新所用标签量。拟合和预训练仍用完整训练人群，
    # 留出不变。使用独立附加盐，避免来源已经按 ladder 抽样导致再次抽样失效。
    fraction = getattr(settings.finetune, "label_fraction", 1.)
    subset = None
    if fraction < 1:
        if len(readers) != 1 or auxiliary or recipe.train.stream_order != "default":
            raise TrainError("04 §4：少样本只支持单窗主任务")
        ladder = UserFilter(fraction=fraction, extra_salt="sft-v1")
        eligible = frozenset(u for u in unique_users if ladder.keep(u))
        train_reader = ledger.open_labels(
            primary, task=args.task, use="finetune", split="train", seed=args.seed, shuffle=True,
            user_filter=UserFilter(eligible=eligible, fraction=recipe.train.val_fraction,
                                   purpose="val_split", complement=True),
            batch_size=recipe.train.batch_size, column_chunks=recipe.model.column_chunks)
        if not train_reader.n_users or not train_reader.selected_users <= unique_users:
            raise TrainError("01 §8：少样本训练人群为空或越界")
        subset = dict(fraction=fraction, users=train_reader.n_users, salt="sft-v1",
                      sha256=canonical_user_digest(train_reader.selected_users))
        subset["population"] = training_population([train_reader])
    # 01 §8–9、03 §1。同窗同人，仅复用已登记训练窗的可见历史；从不外接预训练语料。
    # 不把带标签的批次去掉标签后充当预训练流。预训练单独登记 features 及截止期。
    history_reader = None
    expanded = is_transfer(primary) and primary.anchor.startswith(("U", "V"))
    if expanded and (not validated[0]["prepared_view"] or not settings.staged or recipe.train.val_fraction != .25):
        raise TrainError("01 §8：扩量只接受固定留出的同窗训练投影")
    eligible = UserFilter(eligible=unique_users)
    if expanded and (settings.pretrain or run.from_checkpoint):
        # 01 §8。签名快照接收方也经账本重建无标签人群摘要。分箱和归一化仍只用监督训练用户。
        eligible = UserFilter(fraction=.25, purpose="val_split", complement=True)
        if run.from_checkpoint:
            roster = ledger.open_features(primary, "pretrain", user_filter=eligible)
            if not unique_users < roster.selected_users or roster.selected_users & val_reader.selected_users:
                raise TrainError("01 §8：接收侧无法复核扩量人群")
            summaries[0]["history"] = dict(sha256=canonical_user_digest(roster.selected_users), n_train=roster.n_users)
    if settings.pretrain:
        history_reader = ledger.open_features(
            primary, "pretrain", user_filter=eligible, seed=args.seed,
            shuffle=True, batch_size=settings.pretrain.batch_size, column_chunks=recipe.model.column_chunks,
        )
        users = history_reader.selected_users
        if (not (unique_users < users if expanded else unique_users == users)
                or users & val_reader.selected_users):
            raise TrainError("01 §8：预训练人群和监督训练不一致或包含留出用户")
    run.__dict__.update(readers=readers, norm_readers=norm_readers, summaries=summaries, val_reader=val_reader,
                        unique_users=unique_users, population=population, train_reader=train_reader,
                        subset=subset, history_reader=history_reader)


def _fit_and_train(args, out, panels, ledger, run):
    """第四步：建模、拟合归一化、按需继承或预训练，然后监督训练。临时数据随本函数清理。"""
    import torch
    from model.adapter import columns, routing_summary
    from model.loop import CachedBatches, seed_everything
    from model.net import load_init
    from model.artifacts import initial_digest, check_parent
    recipe = run.recipe
    flow = run.flow
    settings = run.settings
    checkpoint = run.checkpoint
    from_checkpoint = run.from_checkpoint
    device = run.device
    primary = run.primary
    staged = run.staged
    summaries = run.summaries
    readers = run.readers
    norm_readers = run.norm_readers
    val_reader = run.val_reader
    unique_users = run.unique_users
    train_reader = run.train_reader
    history_reader = run.history_reader
    plan = columns(primary, args.task, recipe.model)
    n_numeric = plan.n_numeric
    model = flow.build(plan, meta_fingerprint(primary))
    initial = initial_digest(model)
    transfer = dict(inherited=[], reinitialized=[], ignored=[])
    # 03 §1、§4.1：临时数据仅在本次训练期间、仅在 --out 所在文件系统内存在。
    cache_report = None
    pretraining = None
    with ExitStack() as stack:
        # 03 §1、§4.2。区分读取准备、临时写入、拟合与正式训练，不能用任务在途时长代替设备忙时。
        stage_start = time.perf_counter()
        cpu_stage = time.process_time()
        _stage_training(stack, out, readers, norm_readers, val_reader, npu=device.type == "npu")
        fit_start = time.perf_counter()
        cpu_fit = time.process_time()
        norm_batches = flow.fit(model, norm_readers, device)
        device_start = time.perf_counter()
        cpu_device = time.process_time()
        model.to(device)

        # 3. --init：按组继承权重，并把那个模型登记的 data_usage 原样挂进来（01 §9）。
        inherited_usage = None
        inherited_weights = None
        if args.init is not None:
            validation_hash = canonical_user_digest(val_reader.selected_users)
            if from_checkpoint:
                from model.backbone_checkpoint import inherit
                transfer["upstream"], inherited_weights = inherit(
                    model, args.init, flow, panels[0][1], summaries[0], validation_hash, args.seed)
                transfer["initialized"] = ["readout", "head"]
                up = transfer["upstream"]
                if up.get("aux_init") == "reinit" and up.get("aux_objective") != "none":
                    reinit = []
                    if up["aux_objective"] in ("distribution", "both"):
                        reinit.append("pretext.value")
                    if up["aux_objective"] in ("events", "both"):
                        reinit.append("pretext.dynamics")
                    transfer["reinitialized"] = reinit
            else:
                transfer["upstream"] = check_parent(args.init, flow, summaries, args.task,
                                                    validation_hash, meta_fingerprint(primary))
                inherited_weights = load_init(model, args.init, recipe.train.init_groups)
            inherited_usage = ledger.inherit(args.init)
            if (not inherited_weights.loaded or inherited_weights.missing or inherited_weights.shape_mismatch
                    or inherited_weights.unexpected):
                raise TrainError("03 §5.1：初始化组缺失或结构不匹配")

        if not args.quiet:
            print(
                f"train: {primary.panel_id} / {args.task}，"
                f"训练 {train_reader.n_users} 条（{len(unique_users)} 人）、验证 {val_reader.n_users} 人，"
                f"设备 {device}，种子 {args.seed}"
            )

        training = train_reader
        validation = val_reader if val_reader.n_users else None
        if args.device_cache_mib:
            # 03 §4.1：两个切分共用一份预算，分开保管。模型、优化器和工作区另计。
            budget = args.device_cache_mib * 1024**2
            training = CachedBatches(train_reader, device, available_bytes=budget, validation=False)
            if validation is not None:
                validation = CachedBatches(
                    val_reader, device, available_bytes=budget - training.tensor_bytes, validation=True,
                )
            cache_report = {
                "limit_bytes": budget, "train": training.summary(),
                "validation": None if validation is None else validation.summary(),
            }
        train_start = time.perf_counter()
        cpu_train = time.process_time()
        if history_reader is not None:
            seed_everything(args.seed)
            pretraining = dict(
                panel=primary.panel_id, cutoff=primary.feature_end, n_train=history_reader.n_users,
                sha256=canonical_user_digest(history_reader.selected_users),
                order=history_reader.order_fingerprint(),
                **flow.pretrain_description(),
                epochs=flow.pretrain(model, history_reader, device),
            )
            if flow.spec.signal_keys and not settings.legacy:
                pretraining["signals"] = flow.signals(pretraining["epochs"])
            if flow.spec.behavior_probe and not settings.legacy and val_reader.n_users:
                pretraining["holdout"] = flow.probe(model, val_reader, device)
            # 快照在任何监督更新之前落盘，随本次训练产物一起封存签名。
            if checkpoint and checkpoint.export:
                from model.backbone_checkpoint import export
                snapshot = export(model, out, panels[0][1], flow=flow)
            model, transfer = flow.transition(model)
            if checkpoint and checkpoint.export:
                transfer["checkpoint"] = snapshot
        if staged:
            # 03 §3。随机对照和预训练组的微调种子一致，不因预训练批次数改变 dropout。
            seed_everything(args.seed + 1)
        history = train_epochs(
            model, train_reader=training, val_reader=validation, cfg=recipe.train, device=device, pipeline=flow,
        )
        train_end = time.perf_counter()
        cpu_end = time.process_time()
        with torch.no_grad():
            routing = routing_summary(model, validation, device)
        del training, validation
    run.__dict__.update(plan=plan, n_numeric=n_numeric, model=model, initial=initial, transfer=transfer,
                        cache_report=cache_report, pretraining=pretraining, inherited_usage=inherited_usage,
                        inherited_weights=inherited_weights, history=history, routing=routing,
                        norm_batches=norm_batches, stage_start=stage_start, cpu_stage=cpu_stage,
                        fit_start=fit_start, cpu_fit=cpu_fit, device_start=device_start, cpu_device=cpu_device,
                        train_start=train_start, cpu_train=cpu_train, train_end=train_end, cpu_end=cpu_end)


def _save_artifacts(args, out, panels, pretrain, run):
    """第五步：写权重（safetensors）与 config.json。"""
    from model.net import save_model
    from model.artifacts import artifact
    model = run.model
    recipe = run.recipe
    flow = run.flow
    settings = run.settings
    primary = run.primary
    plan = run.plan
    n_numeric = run.n_numeric
    initial = run.initial
    transfer = run.transfer
    inherited_weights = run.inherited_weights
    # 6. 落产物：权重（safetensors，不用 pickle）、config.json、train_report.json。
    save_model(model, out)
    provenance = {
        # 00§7：代码面向的契约集和面板生成版本分开记录。签发状态只认启动器。
        "contract_target": TARGET_CONTRACT_SET,
        "panel_contract_versions": {m.panel_id: m.contract_version for m, _ in panels + pretrain},
    }
    config_payload = {
        **provenance,
        "task": args.task,
        "model": recipe.model.to_json(),
        "meta_fingerprint": model.meta_fingerprint,
        "n_numeric": n_numeric,
        "n_periods": primary.n_periods,
        "panel": primary.panel_id,
        # 03 §1：config.json 要能重建模型。M4 的输入层按列建参数，所以列清单也要在里面
        # （`predict` 仍然从面板的 meta 重算一份，再靠 meta_fingerprint 对账）。
        "columns": plan.to_json(),
    }
    config_payload.update(flow.layout_audit(model))
    transfer.update(freeze_epochs=settings.finetune.freeze_epochs, frozen=flow.freeze_log)
    if inherited_weights:
        transfer.update(inherited=list(inherited_weights.loaded), ignored=list(inherited_weights.skipped))
    config_payload["pipeline"] = artifact(flow, recipe, model, out, config_payload, initial, transfer)
    (out / CONFIG_FILE).write_text(
        json.dumps(config_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return provenance, config_payload


def _report(args, out, panels, pretrain, ledger, run, provenance, config_payload, started, cpu_started):
    """第六步：组装并写出 train_report.json（03 §1）。"""
    import torch
    from model.loop import peak_memory
    recipe = run.recipe
    flow = run.flow
    device = run.device
    primary = run.primary
    plan = run.plan
    model = run.model
    validated = run.validated
    summaries = run.summaries
    unique_users = run.unique_users
    population = run.population
    subset = run.subset
    readers = run.readers
    train_reader = run.train_reader
    val_reader = run.val_reader
    history = run.history
    pretraining = run.pretraining
    cache_report = run.cache_report
    routing = run.routing
    inherited_usage = run.inherited_usage
    inherited_weights = run.inherited_weights
    norm_batches = run.norm_batches
    stage_start = run.stage_start
    cpu_stage = run.cpu_stage
    fit_start = run.fit_start
    cpu_fit = run.cpu_fit
    device_start = run.device_start
    cpu_device = run.cpu_device
    train_start = run.train_start
    cpu_train = run.cpu_train
    train_end = run.train_end
    cpu_end = run.cpu_end
    last = history[-1]
    report: dict[str, Any] = {
        **provenance,
        "task": args.task,
        "seed": args.seed,
        "devices": args.devices,
        "device": str(device),
        "panels": [m.panel_id for m, _ in panels],
        # 准备端拟合记录与模型经账本实际读取的面板分开报告。
        "adapter_fitted": [dict(name=a.name, max_period=a.max_period, sha256=a.sha256)
                           for a in primary.fitted],
        "pretrain_panels": [primary.panel_id] if pretraining is not None else [],
        **({"pretraining": pretraining} if pretraining is not None else {}),
        "validated": validated,
        "anchors": summaries,
        "train_users": len(unique_users),
        "training_population": population,
        **({"supervised_subset": subset} if subset else {}),
        "training_order": [r.stream_order for r in readers],
        "pipeline": config_payload["pipeline"],
        "recipe": recipe.to_json(),
        "recipe_sha256": recipe.sha256,
        "model": {
            **flow.describe(model),
            "meta_fingerprint": model.meta_fingerprint,
            "config_file": CONFIG_FILE,
            "input_layer": recipe.model.input_layer,
            "use_shortcut": recipe.model.use_shortcut,
            "n_bins": recipe.model.n_bins,
            # 方案 要改的（二）：跨域对齐靠的是语义组，组表不一样就对不上。写进来让它看得见
            "column_groups": list(plan.groups),
            "n_tokens": plan.n_tokens,
        },
        "epochs": _epoch_rows(history, primary),
        "metrics": {
            "val_loss": last.val_loss,
            "val_auc": last.val_auc,
            "val_ap": last.val_ap,
            "n_val": last.n_val,
            "n_train": last.n_train,
        },
        "timing": {
            "total_seconds": round(time.perf_counter() - started, 3),
            "epoch_seconds": [round(r.seconds, 3) for r in history],
            # 主机单调时钟的连续区间。建模、校验在首段，设备准备含初始化和可选缓存。
            # 尾部的路由、保存等继续计入 total_seconds。没有为计时额外同步加速器。
            "input_setup_seconds": round(stage_start - started, 6),
            "staging_seconds": round(fit_start - stage_start, 6),
            "normalization_seconds": round(device_start - fit_start, 6),
            "device_setup_seconds": round(train_start - device_start, 6),
            "train_loop_seconds": round(train_end - train_start, 6),
            # 03 §4。进程 CPU 时间包含全部线程，不含等待或子进程，不与墙钟时间相加。
            "cpu_seconds": {
                "input_setup": round(cpu_stage - cpu_started, 6),
                "staging": round(cpu_fit - cpu_stage, 6),
                "normalization": round(cpu_device - cpu_fit, 6),
                "device_setup": round(cpu_train - cpu_device, 6),
                "train_loop": round(cpu_end - cpu_train, 6),
            },
            "norm_stats_batches": norm_batches["norm_stats"],
            "bin_edges_batches": norm_batches["bins"],
        },
        "memory": {
            **peak_memory(device),
            # M4 第三条验收（700 列下按列轴分块后显存在卡内）要的那个估算
            **flow.resources(model, recipe.train.batch_size),
        },
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
        },
        # 03 §3：读取顺序由种子决定并写入报告。
        "order_fingerprint": {
            "train": train_reader.order_fingerprint(),
            "val": val_reader.order_fingerprint(),
        },
        "val_split": {
            "fraction": recipe.train.val_fraction,
            "sha256": canonical_user_digest(val_reader.selected_users),
            "purpose": "val_split",
            "salt": SALTS["val_split"],
            "n_train": train_reader.n_users,
            "n_val": val_reader.n_users,
        },
        "early_stopping": {
            "enabled": False,
            "note": "按技术实现方案 审视（二）去掉：固定训满 epochs 取最后权重，"
            "data_usage 里因此没有 early_stop 这一条",
        },
        # 03 §1：data_usage。由账本自己登记，不是人填的。
        "data_usage": ledger.to_json(),
        "ledger": ledger.stamp(),
    }
    ema_samples = (getattr(recipe.settings.finetune, "ema_samples", 0) if recipe.settings else 0) or recipe.train.ema_samples
    if ema_samples:
        report["parameter_ema"] = {
            "decay_samples": ema_samples,
            "updates": sum(row.ema_updates for row in history),
            "valid_samples": sum(row.n_train for row in history),
            "applied_after_epoch": history[-1].epoch,
        }
        report["early_stopping"]["note"] = (
            "06§3#2：固定训满所有轮次，在最后一次验证前写回参数平均，不按指标选择权重"
        )
    if cache_report is not None:
        report["memory"]["device_cache"] = cache_report
    if routing is not None:
        report["validation_routing"] = routing
    if inherited_usage is not None:
        report["init"] = {
            "dir": inherited_usage.from_init,
            "weights": None if inherited_weights is None else inherited_weights.to_json(),
        }
    if args.unsafe_read or ledger.unsafe_reads:
        # 方案 风险 1 的戳。打开过开关就记，哪怕一次都没真的绕过——「这一轮允许绕过」
        # 本身就是读报告的人该看见的事。
        report["unsafe_read"] = {
            "allowed": bool(args.unsafe_read),
            "used": bool(ledger.unsafe_reads),
            "reads": [u.to_json() for u in ledger.unsafe_reads],
            "note": "开了 --unsafe-read，data_usage 不保证完整，这一次的结果不得用于晋级",
        }
    (out / TRAIN_REPORT_FILE).write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if not args.quiet:
        auc = "—" if last.val_auc is None else f"{last.val_auc:.4f}"
        print(f"train: 完成，{len(history)} 个 epoch，验证 AUC {auc}，产物在 {out}")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.device_cache_mib < 0:
        raise TrainError("03 §4.1：--device-cache-mib 必须为非负整数")
    started = time.perf_counter()
    cpu_started = time.process_time()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ledger = UsageLedger(allow_unsafe_read=args.unsafe_read)

    # 阶段顺序决定读取顺序与随机数消耗，调整前须重新对账同种子权重（03 §3）。
    panels, pretrain = _register(args, ledger)
    payload = recipe_payload(args.recipe)
    if "estimator" in payload:
        return _train_trees(args, panels, ledger, payload, started)
    run = _prepare(args, payload, panels, pretrain, ledger)
    _open_data(args, panels, ledger, run)
    _fit_and_train(args, out, panels, ledger, run)
    provenance, config_payload = _save_artifacts(args, out, panels, pretrain, run)
    _report(args, out, panels, pretrain, ledger, run, provenance, config_payload, started, cpu_started)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (TrainError, ConfigError) as exc:
        print(f"train: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
