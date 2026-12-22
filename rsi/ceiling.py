"""04 §4：零训练信息探针。测某个信息源在某个任务上有多少预测力，供分析和定优先级用。

不训练任何模型，把已经发布的细档序数标签列当打分列，在训练内留出上对主任务打分，再和同批强树基线比。
它是设计阶段的测量，不是研究结论，产物一律 registrable=false，不进基准页、研究记忆或任何成绩清单。

**它不是闸门。** 跑不跑由研究者按历史证据、预期收益和计算成本自己决定；缺细档列、缺强树基线或探针
不适用时，研究照常进行，本模块不拒绝任何排队、提案或训练。**它也不是任何算法的理论性能上界**：
测到的只是「这一个信息源按这一种打分方式能到多少」，换信息源、换表示、换算法都可能更高或更低。
报告里的 `headroom_auc` 是这个信息源相对该基线的距离，不是可达收益的承诺。阶段性科研目标的达成
一律按真实实验读数算（`rsi/goals.py`），探针数字不计入。

读取只经 `UsageLedger.open_labels`（use="finetune"、split="train"），算指标只调 `evaluator.metrics`。
打分列来自标签，本模块不得被训练路径（train.py、predict.py、model/、gbdt/）导入。

打分按「低于几个阈值」计数，越多越像减收。它假定正例率随细档单调，这对减收类任务成立，
但不是任意排序下的最优上界。计数方向反了时取反向的那一个，并记 flipped。

**两类信息源都不是预测时可得的输入**，报告用 `prediction_time_available=false` 和 `future_information`
标明，谁都不能把它们接到特征里：

- `ratio_*` 与主任务 `drop_50` 用的是同一个未来四周，`ratio_08` 本身就是 `drop_50`，打分几乎等于
  看答案。这种来源只作诊断，报告用 `source_covers_label_window` 和 `SAME_WINDOW` 记下信息重叠风险。
- `partial_07_*` 只看首周，是标签窗口的真前缀，所以探针有区分度，但首周结束前根本拿不到它。
  它只能当训练内的辅助监督目标（见 `model/repertoire_layout.py`），不能当实际预测时的输入。

**报告只在自己那一套范围里成立。** `scope` 写明数据集、时间窗口、任务、人群和基线，换窗口、换人群或
换基线的两份报告不能相减。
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
SAME_WINDOW = "信息源覆盖任务的整个标签窗口，打分近似等于看答案，不能说明输入里还有可学信息"
FUTURE = "信息源取自标签窗口之内，预测时拿不到，只能作诊断或训练内辅助监督，不得当作模型输入"
# 探针数字只说明这个信息源，不说明任何算法能到哪，也不计入阶段性目标（rsi/goals.py）。
NOT_A_BOUND = "这是该信息源按单调计数打分的读数，不是任何算法的理论上界，也不是可达收益的承诺"


def exceeds_floor(headroom: float) -> bool:
    """06 §1#1 的经验量级参照：严格大于才算超过。

    只用于在报告里提示「这个差距比跨期波动的经验量级还小」，不构成任何准入或判定。
    阶段性科研目标另见 `rsi/goals.py`，两个数不互相代入。
    """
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


def validate_report(report) -> None:
    """读一份探针报告前先核对它确实是探针产物：不可登记、打分列标明是标签。

    只保证「别把探针数字当成可登记结论」，不产生任何准入判断。
    """
    require(isinstance(report, dict) and report.get("schema_version") == SCHEMA,
            "04 §4：不是零训练信息探针报告", "POLICY_BLOCKED")
    require(report.get("registrable") is False and report.get("probe_as_score") is True,
            "02 §8：探针产物必须标明 registrable=false 与 probe_as_score=true", "POLICY_BLOCKED")


def comparable(left, right) -> bool:
    """两份报告能不能放在一起比。范围里任何一项不同就不能，避免跨窗口错误比较。"""
    for report in (left, right):
        validate_report(report)
        require(report.get("status") == "probed", "04 §4：未得出读数的报告不参与比较", "PREMISE_FAILED")
    keys = ("dataset", "panel", "task", "window", "population", "baseline")
    return all(left["scope"].get(k) == right["scope"].get(k) for k in keys)


def readout(report) -> dict:
    """给分析和优先级排序用的一行摘要。只搬运报告里的数，不重算、不下结论。"""
    validate_report(report)
    if report.get("status") != "probed":
        return dict(status=report.get("status"), reason=report.get("reason"), source_auc=None)
    return dict(status="probed", source=report["source"], task=report["task"],
                source_auc=report["source_auc"]["auc"], flipped=report["source_auc"]["flipped"],
                baseline_auc=None if report["baseline"] is None else report["baseline"]["auc"],
                headroom_auc=report["headroom_auc"],
                diagnostic_only=report["source_covers_label_window"],
                prediction_time_available=report["prediction_time_available"],
                counts_toward_goals=False, warnings=report["warnings"])
