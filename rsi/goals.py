"""04 §4：分层科研目标 G0–G5 与最终挑战。只指导探索、衡量进展和分配资源。

**不改变正式评测、晋级和最终验收规则。** 判定只在 `evaluator/`，分级只在 `rsi/levels.py`，
晋级按 00 §8.1，最终挑战仍按 04 的正式口径（ΔAUC > 0.200）。本模块不产生判定、不排队、
不停发、不给任何许可。`tests/test_goals.py` 有一条扫描，保证 `evaluator/`、`rsi/decisions.py`、
`rsi/levels.py`、`rsi/judge.py` 都不导入它。

**与 06 §1#1 的 `NOISE_FLOOR` 分开定义。** 那是跨期波动的经验量级，回答「这么小的差别会不会
只是噪声」；这里的 G2 是研究目标，回答「下一步先把相对强树的差距打到多少」。两个数当前都等于
0.004 是巧合：噪声地板改了不等于目标改了，反之亦然。两者都不是判定门槛。

**三个维度分开记，不合成一个总分**（方案三）：

| 维度 | 参照 | 说明 |
| --- | --- | --- |
| `random_init` | 同配置随机初始化对照 | 预训练迁移到底值不值，G0 就看它 |
| `transformer` | 当前可比的 Transformer 工作对照 | 本轮机制相对自家最好算法的增量，驱动持续迭代 |
| `tree` | 同输入强树基线 | 阶段性目标 G1–G5 和最终挑战的参照 |

**低于目标不等于该放弃。** 收益低于 G2 的机制照样保留、组合、继续优化：
`assess` 只在 `follow_up` 里给建议，不输出任何「拒绝」。阶段性目标也不是逐级晋级流程——
越级达到更高一层照记，不要求先过前一层。

**达成情况只认可比的真实实验读数。** 零训练探针（`rsi/ceiling.py`）测的是某个信息源的预测力，
不是任何算法的理论上界，也不计入目标达成：`assess` 的三个维度只接收回传里的配对读数。
"""

from __future__ import annotations

from dataclasses import dataclass

from rsi.schema import number, require

SCHEMA = "research-goals-v1"
#: 参照系。阶段性目标按同输入强树算，G0 按同配置随机初始化对照算。
REFERENCES = ("random_init", "transformer", "tree")


@dataclass(frozen=True)
class Stage:
    key: str
    reference: str
    threshold: float | None
    strict: bool
    note: str


STAGES = (
    Stage("G0", "random_init", 0.0, False, "预训练模型稳定优于匹配的随机初始化对照"),
    Stage("G1", "tree", 0.0, False, "追平同输入强树基线"),
    Stage("G2", "tree", 0.004, False, "相对同输入强树 ΔAUC ≥ 0.004"),
    Stage("G3", "tree", 0.010, False, "相对同输入强树 ΔAUC ≥ 0.010"),
    Stage("G4", "tree", 0.020, False, "相对同输入强树 ΔAUC ≥ 0.020"),
    Stage("G5", "tree", 0.050, False, "相对同输入强树 ΔAUC ≥ 0.050"),
    Stage("final", "tree", 0.200, True, "最终挑战：ΔAUC > 0.200，沿用 04 的正式判定口径"),
)
#: 当前重点突破的那一层。改这里只改研究优先级，不改任何门槛。
FOCUS = "G2"
#: 三档证据强度。只有 evaluator/ 的正式判定产物才算第三档，本模块不代它下结论。
OBSERVED, REPLICATED, JUDGED = "初步观察", "稳定复验", "正式判定"
CONFIRMATIONS = (OBSERVED, REPLICATED, JUDGED)
#: 稳定复验至少要的独立批次数。同一批次换算法读数不算复验。
MIN_BATCHES = 2


def stage(key: str) -> Stage:
    found = next((s for s in STAGES if s.key == key), None)
    require(found is not None, f"04 §4：没有登记的阶段性目标 {key}", "PREMISE_FAILED")
    return found


def table() -> list[dict]:
    """给报告和交接用的目标表。顺序即层级顺序。"""
    return [dict(key=s.key, reference=s.reference, threshold=s.threshold,
                 comparison=">" if s.strict else ">=", note=s.note) for s in STAGES]


def meets(delta, item: Stage) -> bool:
    """达成判断。G1–G5 用不小于，最终挑战按 04 的原文用严格大于。"""
    if delta is None:
        return False
    value = number(delta, minimum=-1)
    return value > item.threshold if item.strict else value >= item.threshold - 1e-12


def reached(deltas: dict) -> str | None:
    """三个维度各自的读数能达到的最高一层。缺的维度不猜，按未达成处理。"""
    require(set(deltas) <= set(REFERENCES), f"04 §4：参照系只认 {REFERENCES}", "PREMISE_FAILED")
    met = [s.key for s in STAGES if meets(deltas.get(s.reference), s)]
    return met[-1] if met else None


def gap(deltas: dict, target: str = FOCUS) -> float | None:
    """离目标还差多少（正数表示还差）。对应维度没有读数时给 None，不外推。"""
    item = stage(target)
    delta = deltas.get(item.reference)
    return None if delta is None else round(item.threshold - number(delta, minimum=-1), 9)


def confirmation(*, batches: int = 1, periods: int = 1, judged: bool = False) -> str:
    """证据强度分三档。单次实验最多算初步观察，正式判定只能由 evaluator/ 给出。"""
    require(batches >= 1 and periods >= 1, "04 §4：批次数和周期数至少为 1", "PREMISE_FAILED")
    if judged:
        return JUDGED
    return REPLICATED if batches >= MIN_BATCHES and periods >= MIN_BATCHES else OBSERVED


def follow_up(deltas: dict, *, level: str, target: str = FOCUS) -> list[str]:
    """下一步建议。只建议，不排队、不拒绝。"""
    advice = []
    item = stage(target)
    hit = reached(deltas)
    # 「达标」看的是当前重点目标那一层，不是「随便哪一层达到了」：G0 或 G1 达到但没到 G2
    # 仍然按低于目标处理，照样保留和继续优化。
    on_target = meets(deltas.get(item.reference), item)
    if on_target and level == OBSERVED:
        advice.append("已达阶段性目标但只有初步观察：优先安排多种子复验")
        advice.append("在另一个时间锚点上复验，跨期波动的经验量级见 06 §1#1")
        if hit != "G0":
            advice.append("必要时跨任务复验，确认不是单任务偶然")
    if on_target and level == REPLICATED:
        advice.append("已稳定复验：按 02 §6 走正式判定，判定口径不因阶段性目标改变")
    positive = {k: v for k, v in deltas.items() if v is not None and number(v, minimum=-1) > 0}
    if not on_target and positive:
        # 低于目标的有效机制照样留着。方案三：可保留、组合、继续优化。
        advice.append(f"收益低于 {target}（{item.threshold}）但方向为正：保留该机制，"
                      "可与其他机制组合或继续优化，不作放弃处理")
    if not positive:
        advice.append("当前没有方向为正的维度：先找混杂和泄漏，再换机制或换问题")
    if deltas.get("tree") is None:
        advice.append("没有同输入强树基线的可比读数，阶段性目标按未知处理，不据此排优先级")
    return advice


def assess(deltas: dict, *, batches: int = 1, periods: int = 1, judged: bool = False,
           target: str = FOCUS) -> dict:
    """汇总一份只读的进展说明：当前读数、达到哪一层、离重点目标还差多少、下一步建议。"""
    require(set(deltas) <= set(REFERENCES), f"04 §4：参照系只认 {REFERENCES}", "PREMISE_FAILED")
    level = confirmation(batches=batches, periods=periods, judged=judged)
    hit = reached(deltas)
    return dict(dimensions={k: deltas.get(k) for k in REFERENCES}, reached=hit,
                gap_to_target=gap(deltas, target), confirmation=level,
                follow_up=follow_up(deltas, level=level, target=target))


def from_findings(findings, *, factor: str, tasks, tree=None, batches: int = 1,
                  periods: int = 1, target: str = FOCUS) -> dict:
    """把一批回传里已核验的配对读数整理成三个维度，逐任务给一份进展说明。

    只搬运 `rsi.experience.analyze` 算好的配对均值，本模块不碰任何原始读数（护栏 3）。
    不可归因（`attributable=false`）的配对按没测到处理，不填进维度，也不充当达成证据。
    强树基线的 ΔAUC 不在回传里：`tree` 由调用方按同口径提供（例如独立树训练的 `train_report.json`
    与本批同留出人群的读数），没有就是 None，对应的阶段性目标按未知处理。
    """
    rows = []
    for task in tasks:
        deltas = {"tree": None if tree is None else tree.get(task) if isinstance(tree, dict) else tree}
        for key, want in (("random_init", "initialization"), ("transformer", factor)):
            found = [f for f in findings if f["task"] == task and f["factor"] == want
                     and f["comparison"][0].startswith(("candidate-", "variant"))]
            deltas[key] = (found[0]["val_auc"]["mean"]
                           if len(found) == 1 and found[0]["attributable"] else None)
        rows.append(dict(task=task, **assess(deltas, batches=batches, periods=periods, target=target)))
    return dict(schema=SCHEMA, target=target, focus_threshold=stage(target).threshold,
                stages=table(), tasks=rows,
                note="阶段性目标只指导探索和排优先级，不改变正式评测、晋级和最终验收规则",
                judgement_unchanged=True, registrable=False)
