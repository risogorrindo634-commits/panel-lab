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

# 独立计划副本只理解报告。面板、留出和评测器只在 tools.ceiling_probe 宿主可用。
from rsi import priors
from rsi.schema import require


SCHEMA = "ceiling-probe-v1"
PREFIX = "ceiling-"
# 与首轮强树的 val_fraction 一致（rsi/first_round.py），留出人群才能逐人对上。
HOLDOUT_FRACTION = 0.25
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
