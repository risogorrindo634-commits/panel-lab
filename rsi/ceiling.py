"""04 §4、06 §1#1：零训练上界探针与新任务准入闸门。

回答「某个信息源在某个任务上最多能到多少 AUC」：不训练任何模型，把已经发布的细档序数标签列当打分列，
在训练内留出上对主任务打分，再和同批强树基线比。它是设计阶段的测量，不是研究结论，产物一律
registrable=false，不进基准页、研究记忆或任何成绩清单。

读取只经 `UsageLedger.open_labels`（use="finetune"、split="train"），算指标只调 `evaluator.metrics`。
打分列来自标签，本模块不得被训练路径（train.py、predict.py、model/、gbdt/）导入。

打分按「低于几个阈值」计数，越多越像减收。它假定正例率随细档单调，这对减收类任务成立，
但不是任意排序下的最优上界。计数方向反了时取反向的那一个，并记 flipped。

**来源覆盖整个标签窗口时上界没有信息量。** `ratio_*` 与主任务 `drop_50` 用的是同一个未来四周，
`ratio_08` 本身就是 `drop_50`，打分几乎等于看答案。报告用 source_covers_label_window 记下这一点。
`partial_07_*` 只看首周，是标签窗口的真前缀，上界才有区分度。
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from evaluator.metrics import weighted_ap, weighted_auc
from panel_io.hashing import SALTS, keep_fraction
from panel_io.reader import UserFilter
from panel_io.repertoire import EXTRA
from panel_io.tables import canonical_user_digest
from rsi import priors
from rsi.schema import read, require
from rsi.space import WEEK_TARGETS


SCHEMA = "ceiling-probe-v1"
PREFIX = "ceiling-"
# 与首轮强树的 val_fraction 一致（rsi/first_round.py），留出人群才能逐人对上。
HOLDOUT_FRACTION = 0.25
SOURCES = {"ratio": tuple(f"ratio_{k:02}" for k in EXTRA), "partial_07": WEEK_TARGETS}
UNSUPPORTED = "该域暂不支持细档探针"
# 闸门上线前已经在研究的任务：合成演练的 churn 和长期主任务 drop_50。其他任务都算新任务。
ESTABLISHED_TASKS = ("churn", "drop_50")
SAME_WINDOW = "信息源覆盖任务的整个标签窗口，上界近似等于标签本身，不能说明输入里还有可学信息"


def exceeds_floor(headroom: float) -> bool:
    """「超过」是严格大于。两个浮点数相减会多出末位误差，正好落在地板上的不算超过。"""
    return headroom - priors.NOISE_FLOOR > 1e-12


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
    """信息源每一列的观察窗口都盖住任务的标签窗口时，上界等于看答案。"""
    target = meta.tasks[task]
    return all(meta.tasks[c].label_start <= target.label_start
               and meta.tasks[c].label_end >= target.label_end for c in columns)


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

    bound = _oriented(y, scores.sum(axis=1))
    digest = canonical_user_digest(users)
    baseline = read_baseline(baselines, task=task, panel=meta.panel_id, users_sha256=digest)
    headroom = None if baseline is None else bound["auc"] - baseline["auc"]
    covers = covers_label_window(meta, task, columns)
    warnings = [SAME_WINDOW] if covers else []
    if baseline is None:
        warnings.append("没有提供同批强树基线，无法算上界减基线，这份报告过不了闸门")
    return dict(
        base, status="probed",
        holdout=dict(purpose="val_split", salt=SALTS["val_split"], fraction=fraction,
                     n_users=len(users), sha256=digest),
        upper_bound=bound, baseline=baseline, headroom_auc=headroom, noise_floor=priors.NOISE_FLOOR,
        exceeds_noise_floor=None if headroom is None else exceeds_floor(headroom),
        source_covers_label_window=covers, warnings=warnings,
        data_usage=ledger.to_json(), ledger=ledger.stamp(),
    )


def validate_report(report) -> None:
    """闸门只认这一种报告：探针产物、不可登记、打分列标明是标签。"""
    require(isinstance(report, dict) and report.get("schema_version") == SCHEMA,
            "04 §4：不是零训练上界探针报告", "POLICY_BLOCKED")
    require(report.get("registrable") is False and report.get("probe_as_score") is True,
            "02 §8：探针产物必须标明 registrable=false 与 probe_as_score=true", "POLICY_BLOCKED")


def admit(task: str, report, panels) -> None:
    """04 §4、06 §1#1：新任务排队前必须有一份过噪声地板的探针报告，缺哪一条就指明哪一条。

    只拒绝排队，不改任何判定门槛。已在研究的任务（`ESTABLISHED_TASKS`）不受影响。
    它和提案级的最小可检测效应准入是两道闸门，不合并。
    """
    if task in ESTABLISHED_TASKS:
        return
    head = f"04 §4、06 §1#1：新任务 {task} 不能排队，"
    require(report is not None, head + "没有零训练上界探针报告", "POLICY_BLOCKED")
    validate_report(report)
    require(report.get("status") == "probed", head + "探针未得出上界（" + str(report.get("reason")) + "）",
            "POLICY_BLOCKED")
    require(report.get("task") == task, head + "探针报告对应的是别的任务", "POLICY_BLOCKED")
    require(str(report.get("panel", "")).split("/")[0] in {p.split("/")[0] for p in panels},
            head + "探针报告对应的是别的数据集", "POLICY_BLOCKED")
    bound = (report.get("upper_bound") or {}).get("auc")
    baseline = (report.get("baseline") or {}).get("auc")
    require(type(bound) is float and math.isfinite(bound), head + "探针报告没有上界", "POLICY_BLOCKED")
    require(type(baseline) is float and math.isfinite(baseline), head + "探针报告缺同批强树基线",
            "POLICY_BLOCKED")
    # 不信报告里写好的布尔值，用两个原始数重算。
    headroom = bound - baseline
    require(exceeds_floor(headroom),
            head + f"上界减基线 {headroom:.6f} 不超过噪声地板 {priors.NOISE_FLOOR}", "POLICY_BLOCKED")
