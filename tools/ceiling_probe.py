"""零训练信息探针的命令行（04 §4）。

    python3 -m tools.ceiling_probe --panel <面板> --task <任务> --source ratio|partial_07 \\
        --baseline <强树训练产物> ... --out <工作目录>

不训练任何模型。产物是设计阶段的测量，文件名前缀 `ceiling-`，registrable=false。
跑不跑由研究者自己按预期收益和计算成本决定：它不是闸门，也不是任何算法的理论上界，
读数不计入阶段性科研目标。口径、适用范围和两个未来信息标志见 rsi/ceiling.py。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import math

import numpy as np

from evaluator.metrics import weighted_ap, weighted_auc
from ledger.usage import UsageLedger
from panel_io.hashing import SALTS, keep_fraction
from panel_io.reader import UserFilter
from panel_io.repertoire import EXTRA
from panel_io.tables import canonical_user_digest
from rsi import ceiling, priors
from rsi.ceiling import (FUTURE, HOLDOUT_FRACTION, NOT_A_BOUND, SAME_WINDOW, SCHEMA, UNSUPPORTED,
                         exceeds_floor)
from rsi.schema import plain, read, require, save
from rsi.space import WEEK_TARGETS


SOURCES = {"ratio": tuple(f"ratio_{k:02}" for k in EXTRA), "partial_07": WEEK_TARGETS}


def holdout_filter(fraction: float) -> UserFilter:
    """01 §8 规则 2：只在 train 内按 val_split 盐切出的留出上打分。"""
    require(type(fraction) is float and 0 < fraction < 1,
            "01 §8 规则 2：探针只能在训练内留出上打分，留出比例须在 0 与 1 之间（不含两端）")
    return UserFilter(fraction=fraction, purpose="val_split")


def require_holdout(user_ids, fraction: float) -> None:
    """打分前逐人复核留出归属，把全体 train 当打分人群会在这里被拒。"""
    holdout_filter(fraction)
    require(len(user_ids) > 0, "01 §8：训练内留出为空")
    require(all(keep_fraction(str(u), fraction, "val_split") for u in user_ids),
            "01 §8 规则 2：打分人群超出了训练内留出")


def covers_label_window(meta, task: str, columns) -> bool:
    """信息源每一列的观察窗口都盖住任务的标签窗口时，打分等于看答案。"""
    target = meta.tasks[task]
    return all(meta.tasks[c].label_start <= target.label_start
               and meta.tasks[c].label_end >= target.label_end for c in columns)


def future_information(meta, task: str, columns) -> bool:
    """01 §9：只要有一列的观察窗口与任务的标签窗口相交，预测时就拿不到它。

    预测发生在锚点，标签窗口还没开始。`partial_07_*` 只盖首周，不满足 `covers_label_window`，
    但首周也在标签窗口之内，同样是未来信息。两者分开记，别把「不是同窗口」读成「可以当输入」。
    """
    target = meta.tasks[task]
    return any(meta.tasks[c].label_end >= target.label_start
               and meta.tasks[c].label_start <= target.label_end for c in columns)


def scope(meta, task: str, source: str, columns, holdout, baseline) -> dict:
    """报告的适用范围。换数据集、窗口、任务、人群或基线的两份报告不能相减。"""
    target = meta.tasks[task]
    return dict(
        dataset=meta.panel_id.split("/")[0], panel=meta.panel_id, task=task, source=source,
        columns=list(columns),
        window=dict(label_start=target.label_start, label_end=target.label_end,
                    available_at=target.available_at),
        source_windows={c: dict(label_start=meta.tasks[c].label_start,
                                label_end=meta.tasks[c].label_end) for c in columns},
        population=dict(purpose=holdout["purpose"], n_users=holdout["n_users"],
                        sha256=holdout["sha256"],
                        note="训练内 val_split 留出，应评人群由面板的 eval_users 定义"),
        baseline=None if baseline is None else dict(
            estimator="lightgbm", recipes=baseline["recipes"], seeds=baseline["seeds"],
            recipe_sha256=baseline["recipe_sha256"]),
        comparable_with="同数据集、同窗口、同任务、同留出人群、同基线口径的探针报告",
    )


def _oriented(y, score):
    forward, backward = weighted_auc(y, score), weighted_auc(y, -score)
    flipped = backward > forward
    chosen = -score if flipped else score
    return dict(auc=max(forward, backward), ap=weighted_ap(y, chosen), flipped=bool(flipped))


def read_baseline(folders, *, task: str, panel: str, users_sha256: str) -> dict | None:
    """04 §3：同批强树基线取自独立树训练的产物，探针自己不训练。

    同一套方案按种子取平均，多套方案取最好的一套。任务、面板、留出人群必须逐项一致，
    读过非常规数据的训练不能当基线。
    """
    groups: dict[str, dict[int, float]] = {}
    for folder in folders:
        report = read(Path(folder) / "train_report.json")
        require(report.get("estimator") == "lightgbm",
                "04 §3：基线必须是独立强树训练的产物", "PREMISE_FAILED")
        require(report.get("task") == task and report.get("panel") == panel,
                "04 §3：基线的任务或面板与探针不一致", "PREMISE_FAILED")
        split = report.get("val_split")
        require(isinstance(split, dict) and split.get("sha256") == users_sha256,
                "01 §8、02 §5.1：基线的留出人群与探针不一致，数字不能相减", "PREMISE_FAILED")
        stamp = report.get("ledger")
        require(isinstance(stamp, dict) and stamp.get("unsafe_read") == [],
                "03 §1：读过账本之外数据的训练不能当基线", "PREMISE_FAILED")
        seed, key = report.get("seed"), report.get("recipe_sha256")
        auc = (report.get("metrics") or {}).get("val_auc")
        require(type(seed) is int and isinstance(key, str)
                and type(auc) is float and math.isfinite(auc) and 0 <= auc <= 1,
                "03 §1：基线的种子、方案摘要或验证指标缺失", "PREMISE_FAILED")
        require(seed not in groups.setdefault(key, {}), "02 §6.1：同一方案同一种子重复提供", "PREMISE_FAILED")
        groups[key][seed] = auc
    if not groups:
        return None
    require(len({tuple(sorted(g)) for g in groups.values()}) == 1,
            "02 §6.1：各基线方案须使用同一组种子", "PREMISE_FAILED")
    means = {key: sum(g.values()) / len(g) for key, g in groups.items()}
    best = max(means, key=means.get)
    return dict(auc=means[best], recipe_sha256=best, recipes=len(means), seeds=sorted(groups[best]),
                selection="各方案三种子均值里取最好，含挑选偏倚")


def probe(ledger, meta, *, task: str, source: str, fraction: float = HOLDOUT_FRACTION,
          baselines=()) -> dict:
    """返回一份探针报告。缺细档列时报告 unsupported，不用二值标签伪造上界。

    `ledger` 须已登记 `meta`（`UsageLedger.register`）。探针不训练，也不产生任何判定。
    """
    require(source in SOURCES, f"04 §4：未知信息源，只接受 {sorted(SOURCES)}")
    require(task in meta.tasks, f"01 §5：面板 {meta.panel_id} 没有任务 {task}")
    columns = SOURCES[source]
    require(task not in columns, "04 §4：任务本身就是打分列之一，上界必然是 1")
    base = dict(schema_version=SCHEMA, registrable=False, probe_as_score=True, kind="design_measurement",
                panel=meta.panel_id, task=task, source=source, columns=list(columns))
    missing = [c for c in columns if c not in meta.tasks]
    if missing:
        return dict(base, status="unsupported",
                    reason=f"{UNSUPPORTED}：面板 {meta.panel_id} 缺少细档列 {missing}")

    reader = ledger.open_labels(meta, task=task, use="finetune", split="train", auxiliary=columns,
                                user_filter=holdout_filter(fraction), batch_size=4096)
    require(tuple(reader.auxiliary) == columns, "01 §9：细档列的可用期晚于主任务可用期，不能用来打分")
    users, labels = [], []
    for batch in reader:
        n = batch.n_real
        users.extend(str(u) for u in batch.user_id[:n])
        labels.append(np.asarray(batch.label[:n], dtype=np.float64))
    require_holdout(users, fraction)
    table = np.concatenate(labels)
    y, scores = table[:, 0], table[:, 1:]
    require(not np.isnan(table).any(), "01 §8：细档列与主任务的应评人群不一致，不能补值")

    measured = _oriented(y, scores.sum(axis=1))
    digest = canonical_user_digest(users)
    baseline = read_baseline(baselines, task=task, panel=meta.panel_id, users_sha256=digest)
    headroom = None if baseline is None else measured["auc"] - baseline["auc"]
    covers = covers_label_window(meta, task, columns)
    future = future_information(meta, task, columns)
    warnings = [NOT_A_BOUND]
    if covers:
        warnings.append(SAME_WINDOW)
    if future:
        warnings.append(FUTURE)
    if baseline is None:
        warnings.append("没有提供同批强树基线，这份报告只有信息源自身的读数，不能和任何基线相减")
    elif not exceeds_floor(headroom):
        warnings.append(f"读数减基线 {headroom:.6f} 不超过 06 §1#1 的跨期波动经验量级 "
                        f"{priors.NOISE_FLOOR}，这个差距可能只是噪声")
    holdout = dict(purpose="val_split", salt=SALTS["val_split"], fraction=fraction,
                   n_users=len(users), sha256=digest)
    return dict(
        base, status="probed", holdout=holdout,
        scope=scope(meta, task, source, columns, holdout, baseline),
        source_auc=measured, baseline=baseline, headroom_auc=headroom,
        noise_floor=priors.NOISE_FLOOR,
        exceeds_noise_floor=None if headroom is None else exceeds_floor(headroom),
        source_covers_label_window=covers, future_information=future,
        prediction_time_available=not future, counts_toward_goals=False,
        warnings=warnings, data_usage=ledger.to_json(), ledger=ledger.stamp(),
    )


def _output(out: Path, panel: Path, task: str, source: str) -> Path:
    """03 §1：探针产物写到独立目录，不和训练产物、面板混放，也不覆盖已有报告。"""
    out, panel = plain(out), plain(panel)
    require(not out.is_relative_to(panel) and not panel.is_relative_to(out),
            "03 §1：--out 不能放在面板里，面板也不能放在 --out 里")
    require(not out.exists() or (out.is_dir() and all(p.name.startswith(ceiling.PREFIX) for p in out.iterdir())),
            f"03 §1：--out 须是独立目录，里面只能有 {ceiling.PREFIX} 开头的探针产物")
    path = out / f"{ceiling.PREFIX}{task}-{source}.json"
    require(not path.exists(), f"03 §1：不覆盖已有探针报告 {path}")
    return path


def run(panel: Path, task: str, source: str, out: Path, *, baselines=(),
        fraction: float = ceiling.HOLDOUT_FRACTION) -> dict:
    path = _output(out, panel, task, source)
    ledger = UsageLedger()
    meta = ledger.register(plain(panel), role="--panel")
    report = probe(ledger, meta, task=task, source=source, fraction=fraction, baselines=baselines)
    ceiling.validate_report(report)
    save(path, report)
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--panel", type=Path, required=True, help="含细档标签列的锚点目录")
    parser.add_argument("--task", required=True, help="要探的主任务")
    parser.add_argument("--source", required=True, choices=tuple(SOURCES), help="信息源")
    parser.add_argument("--baseline", type=Path, action="append", default=[],
                        help="同批强树训练产物目录（gbdt.control 的 --out），按方案和种子重复给出")
    parser.add_argument("--val-fraction", type=float, default=ceiling.HOLDOUT_FRACTION,
                        help="训练内留出比例，须与强树基线一致")
    parser.add_argument("--out", type=Path, required=True, help="独立目录")
    args = parser.parse_args(argv)
    try:
        report = run(args.panel, args.task, args.source, args.out,
                     baselines=args.baseline, fraction=args.val_fraction)
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as exc:
        print(f"04 §4：探针未完成：{exc}", file=sys.stderr)
        return 2
    if report["status"] == "unsupported":
        print(report["reason"])
    else:
        print(json.dumps(dict(ceiling.readout(report), registrable=False,
                              scope=report["scope"]["comparable_with"]),
                         ensure_ascii=False, sort_keys=True))
        for line in report["warnings"]:
            print("注意：" + line, file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
