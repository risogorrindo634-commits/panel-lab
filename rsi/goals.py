"""04 §4：分层科研目标 G0–G5 与最终挑战。只指导探索、衡量进展和分配资源。

**不改变正式评测、晋级和最终验收规则。** 判定只在 `evaluator/`，分级只在 `rsi/levels.py`，
晋级按 00 §8.1，最终挑战仍按 04 的正式口径（ΔAUC > 0.200）。本模块不产生判定、不排队、
不停发、不给任何许可。`tests/test_goals.py` 有一条扫描，保证 `evaluator/`、`rsi/decisions.py`、
`rsi/levels.py`、`rsi/judge.py` 都不导入它。

**与 06 §1#1 的 `NOISE_FLOOR` 分开定义。** 那是跨期波动的经验量级，回答「这么小的差别会不会
只是噪声」；这里的 G2 是研究目标，回答「下一步先把相对强树的差距打到多少」。两个数当前都等于
0.004 是巧合：噪声地板改了不等于目标改了，反之亦然。两者都不是判定门槛。

**四个维度分开记，不合成一个总分**（方案三）：

| 维度 | 参照 | 说明 |
| --- | --- | --- |
| `random_init` | 同配置随机初始化对照 | 预训练迁移到底值不值，G0 就看它 |
| `ablation` | 本轮匹配消融对照 | 本轮那一个因素自己的效应，来自同批同种子的配对 |
| `transformer` | 当前最佳可比 Transformer 工作对照 | 相对自家最好算法的增量，驱动持续迭代 |
| `tree` | 同输入强树基线 | 阶段性目标 G1–G5 和最终挑战的参照 |

`ablation` 和 `transformer` 是两件事，不互相顶替：前者是本轮消融（候选减同批消融臂），后者要
跨轮比到当前最好的可比工作。只有后者能回答「比自家最好的算法强没强」，所以 `from_findings`
只填 `ablation`，`transformer` 要调用方按同口径给跨轮读数，给不了就是未知。

**达成分两档记。** `reached` 是读数够到的那一层（可能只有单次观察），`established` 只记
稳定复验或正式判定支持的那一层。G0 要的是「稳定优于」：单次 ΔAUC 为正只进 `reached`，
进不了 `established`，而且 ΔAUC 恰为零不算达成（严格大于）。

**本模块不判定最终挑战。** 0.200 仍登记在目标表里当长期目标，但 `reached` 最高只记到 G5：
强树对照的 ΔAUC 超过 0.200 时只提示「按 02 §6 走正式判定」，达没达成由现有正式评测体系说了算，
这里不代它下结论，也不把「正式判定」当成本模块能给的状态（`formal_only=True` 就是这个意思）。

**低于目标不等于该放弃。** 收益低于 G2 的机制照样保留、组合、继续优化：
`assess` 只在 `follow_up` 里给建议，不输出任何「拒绝」。阶段性目标也不是逐级晋级流程——
越级达到更高一层照记，不要求先过前一层。

**缺读数是未知，不是未达成。** 某个维度没有可比读数时 `meets` 给 `None`，进度按未知报，
既不记达成，也不说「收益低于目标」。强树那一维优先从已核验的公开基准报告自动取数
（`from_reports`，同输入强树对照 `same_input`），取不到就保持未知，不要求任何人手填。
取数只认**同一候选算法、同一契约版本、同一实验范围和同一评测档位**的可比报告：不同算法、
不同契约版本或不同范围的数混在一起算出来的「进度」不描述任何一个候选，宁可按未知处理。

**达成情况只认可比的真实实验读数。** 零训练探针（`rsi/ceiling.py`）测的是某个信息源的预测力，
不是任何算法的理论上界，也不计入目标达成：`assess` 的四个维度只接收回传和正式评测里的配对读数。
"""

from __future__ import annotations

from dataclasses import dataclass

from rsi.schema import number, require

SCHEMA = "research-goals-v1"
#: 参照系。阶段性目标按同输入强树算，G0 按同配置随机初始化对照算。
REFERENCES = ("random_init", "ablation", "transformer", "tree")
#: 公开基准报告里同输入强树那一档对照的键名（`tools/research_benchmark.py`）。
SAME_INPUT = "same_input"
#: 评测器认定「更高」的写法。只有它才算正式判定支持的方向。
HIGHER = "更高"
PASSED = "通过"


@dataclass(frozen=True)
class Stage:
    key: str
    reference: str
    threshold: float | None
    strict: bool
    #: True 表示达成状态只能来自 evaluator/ 的正式判定，不能只凭一次对照读数。
    formal: bool
    note: str


STAGES = (
    Stage("G0", "random_init", 0.0, True, False, "预训练模型稳定优于匹配的随机初始化对照"),
    Stage("G1", "tree", 0.0, False, False, "追平同输入强树基线"),
    Stage("G2", "tree", 0.004, False, False, "相对同输入强树 ΔAUC ≥ 0.004"),
    Stage("G3", "tree", 0.010, False, False, "相对同输入强树 ΔAUC ≥ 0.010"),
    Stage("G4", "tree", 0.020, False, False, "相对同输入强树 ΔAUC ≥ 0.020"),
    Stage("G5", "tree", 0.050, False, False, "相对同输入强树 ΔAUC ≥ 0.050"),
    # formal=True：只登记目标，本模块不判定达成。04 的正式口径仍是严格大于 0.200。
    Stage("final", "tree", 0.200, True, True, "最终挑战：ΔAUC > 0.200，达成与否由正式评测体系判定"),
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
                 comparison=">" if s.strict else ">=", formal_only=s.formal, note=s.note) for s in STAGES]


def meets(delta, item: Stage) -> bool | None:
    """达成判断。G0 和最终挑战按原文用严格大于，G1–G5 用不小于。

    没有可比读数时给 `None`——未知不是未达成，调用方不能把它当成「收益低于目标」。
    """
    if delta is None:
        return None
    value = number(delta, minimum=-1)
    return value > item.threshold if item.strict else value >= item.threshold - 1e-12


def reached(deltas: dict) -> str | None:
    """读数够到的最高一层，**最高只到 G5**。缺的维度按未知处理，不猜。

    `formal` 那一层（最终挑战）一概不参与：本模块不判定它，ΔAUC 超过 0.200 也只记 G5，
    达没达成由 `evaluator/` 的正式评测体系给（00 §8.1、02 §6）。
    """
    require(set(deltas) <= set(REFERENCES), f"04 §4：参照系只认 {REFERENCES}", "PREMISE_FAILED")
    met = [s.key for s in STAGES if not s.formal and meets(deltas.get(s.reference), s) is True]
    return met[-1] if met else None


def established(deltas: dict, *, level: str) -> str | None:
    """稳定复验或正式判定支持的最高一层。单次观察只进 `reached`，不进这里。"""
    require(level in CONFIRMATIONS, f"04 §4：证据强度只认 {CONFIRMATIONS}", "PREMISE_FAILED")
    return None if level == OBSERVED else reached(deltas)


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
    # 仍然按低于目标处理，照样保留和继续优化。None 是未知，既不算达标也不算低于目标。
    on_target = meets(deltas.get(item.reference), item)
    if on_target and level == OBSERVED:
        advice.append("已达阶段性目标但只有初步观察：优先安排多种子复验")
        advice.append("在另一个时间锚点上复验，跨期波动的经验量级见 06 §1#1")
        if hit != "G0":
            advice.append("必要时跨任务复验，确认不是单任务偶然")
    if on_target and level == REPLICATED:
        advice.append("已稳定复验：按 02 §6 走正式判定，判定口径不因阶段性目标改变")
    positive = {k: v for k, v in deltas.items() if v is not None and number(v, minimum=-1) > 0}
    if on_target is False and positive:
        # 低于目标的有效机制照样留着。方案三：可保留、组合、继续优化。
        advice.append(f"收益低于 {target}（{item.threshold}）但方向为正：保留该机制，"
                      "可与其他机制组合或继续优化，不作放弃处理")
    if not positive:
        advice.append("当前没有方向为正的维度：先找混杂和泄漏，再换机制或换问题")
    if on_target is None:
        # 进度未知时不能同时说「低于目标」：那是把缺读数当成了坏读数。
        named = "同输入强树基线" if item.reference == "tree" else item.reference
        advice.append(f"没有{named}的可比读数，{target} 的进度按未知处理，"
                      "不据此排优先级，也不记为低于目标")
    if deltas.get("random_init") is not None and level == OBSERVED and meets(deltas["random_init"],
                                                                            stage("G0")) is True:
        advice.append("G0 要的是稳定优于随机初始化：先复验再记达成，单次观察不写进 established")
    if deltas.get("ablation") is not None and deltas.get("transformer") is None:
        advice.append("只有本轮消融读数，缺当前最佳可比 Transformer 工作对照：两者不能互相顶替")
    if meets(deltas.get("tree"), stage("final")) is True:
        advice.append(f"强树对照已超过最终挑战的数值（{stage('final').threshold}），"
                      "但本模块不判定最终挑战：按 02 §6 走正式判定，达成与否由正式评测体系给")
    return advice


def assess(deltas: dict, *, batches: int = 1, periods: int = 1, judged: bool = False,
           target: str = FOCUS) -> dict:
    """汇总一份只读的进展说明：当前读数、达到哪一层、离重点目标还差多少、下一步建议。"""
    require(set(deltas) <= set(REFERENCES), f"04 §4：参照系只认 {REFERENCES}", "PREMISE_FAILED")
    level = confirmation(batches=batches, periods=periods, judged=judged)
    item = stage(target)
    on_target = meets(deltas.get(item.reference), item)
    return dict(dimensions={k: deltas.get(k) for k in REFERENCES},
                reached=reached(deltas), established=established(deltas, level=level),
                on_target=on_target, progress_known=on_target is not None,
                gap_to_target=gap(deltas, target), confirmation=level,
                # 最终挑战只登记目标，不在这里判定；达成与否看 evaluator/ 的正式评测。
                final_challenge=dict(threshold=stage("final").threshold, judged_elsewhere=True),
                follow_up=follow_up(deltas, level=level, target=target))


#: 一份报告的可比身份：同候选算法、同契约版本、同实验范围、同评测档位才算同一条线。
COMPARABLE = ("candidate", "contract", "scope", "phase")


def comparable_reports(reports, *, dataset: str, task: str, candidate=None, contract=None,
                       scope=None, phase=None) -> tuple[list[dict], str | None]:
    """挑出同数据集、同任务且彼此可比的那一组报告（04 §4、07 §5.4）。

    可比的定义是 `COMPARABLE` 四项全同：候选算法、契约版本、实验范围摘要、评测档位。
    不同算法的 ΔAUC 混在一起既不是这个候选的进度，也不是那个候选的，所以给不出唯一一组时
    一律按未知处理，不挑一份当代表。调用方可以用关键字显式指定要看哪一条线。
    """
    want = dict(candidate=candidate, contract=contract, scope=scope, phase=phase)
    rows = [r for r in reports if r["dataset"] == dataset and r["task"] == task
            and all(v is None or r[k] == v for k, v in want.items())]
    if not rows:
        given = {k: v for k, v in want.items() if v is not None}
        return [], ("公开基准报告里没有同数据集同任务"
                    + (f"、且 {given} 相符" if given else "") + "的同输入强树对照")
    groups = {tuple(r[k] for k in COMPARABLE) for r in rows}
    if len(groups) > 1:
        return [], (f"同一任务有 {len(groups)} 组互不可比的报告"
                    f"（{COMPARABLE} 不同：{sorted(groups)}），无法确定这是哪个候选的进度")
    return rows, None


def from_reports(reports, *, dataset: str, tasks, candidate=None, contract=None, scope=None,
                 phase=None) -> dict:
    """从已核验的公开基准报告里自动取同输入强树对照的 ΔAUC（04 §4、07 §5.4）。

    只读 `tools/research_benchmark.catalog` 已核验过的结构，本模块不算任何指标（护栏 3），
    也不再要求任何人手填强树读数。取数口径：

    - 只认同一数据集、同一任务的报告，其余窗口和数据集一概不取。
    - 再按 `COMPARABLE` 四项（候选算法、契约版本、实验范围、评测档位）收敛成唯一一组；
      有多组互不可比的报告时按未知处理，不混算、不挑代表。可用关键字显式指定要看哪一条线。
    - 这一组里多个评测期取最小的那个 ΔAUC，口径同 `rsi/continuous.summarize`（偏保守）。
    - 同一组里对照树不同时同样按未知处理。
    - `judged` 只记「这一组的每个评测期都给出通过且方向更高」，它是证据强度那一档的依据；
      最终挑战达没达成不由本模块判断（见模块说明）。
    """
    found = {}
    for task in tasks:
        rows, missing = comparable_reports(reports, dataset=dataset, task=task, candidate=candidate,
                                           contract=contract, scope=scope, phase=phase)
        if missing:
            found[task] = dict(delta=None, reason=missing)
            continue
        require(all(SAME_INPUT in period["contrasts"] for r in rows for period in r["periods"]),
                f"04 §4、07 §5.4：基准报告缺 {SAME_INPUT} 对照，不是已核验的公开汇总", "PREMISE_FAILED")
        parts = [(r, period["contrasts"][SAME_INPUT]) for r in rows for period in r["periods"]]
        trees = {part["reference"] for _, part in parts}
        if len(trees) > 1:
            found[task] = dict(delta=None, reason=f"同一任务引用了多棵不同的对照树 {sorted(trees)}，"
                                                  "无法确定可比基线")
            continue
        worst = min(parts, key=lambda item: number(item[1]["mean_d_auc"], minimum=-1))
        decided = all(part["verdict"] == PASSED and part["direction"] == HIGHER for _, part in parts)
        found[task] = dict(delta=number(worst[1]["mean_d_auc"], minimum=-1), reference=worst[1]["reference"],
                           evidence=worst[0]["evidence"], verdict=worst[1]["verdict"],
                           direction=worst[1]["direction"], periods=len(parts), judged=decided,
                           reason=None, **{k: worst[0][k] for k in COMPARABLE})
    return found


def _initialization(findings, task):
    """主候选对随机初始化的读数。

    同一任务有多个 variant 时，`initialization` 这个因素会有多条（主候选一条、每个 variant 各
    一条）。按比较左臂挑主候选那条，不能因为「条数不唯一」就把主候选的收益置空。
    """
    rows = [f for f in findings if f["task"] == task and f["factor"] == "initialization"]
    primary = [f for f in rows if f["comparison"][0] == "candidate-" + task]
    if primary:
        return primary[0]
    variants = [f for f in rows if f["comparison"][0].startswith("variant")]
    # 没有主候选读数时，只有唯一一个 variant 才能代表本任务，多个就不挑代表。
    return variants[0] if len(variants) == 1 else None


def _paired(found):
    """配对读数只在归因成立时算数，不可归因按没测到处理。"""
    return found["val_auc"]["mean"] if found is not None and found["attributable"] else None


def from_findings(findings, *, factor: str, tasks, tree=None, reports=None, dataset=None,
                  candidate=None, contract=None, scope=None, phase=None,
                  transformer=None, batches: int = 1, periods: int = 1, target: str = FOCUS) -> dict:
    """把一批回传里已核验的配对读数整理成四个维度，逐任务给一份进展说明。

    只搬运 `rsi.experience.analyze` 算好的配对均值，本模块不碰任何原始读数（护栏 3）。
    不可归因（`attributable=false`）的配对按没测到处理，不填进维度，也不充当达成证据。

    - `ablation` 来自本轮那个因素的消融配对（候选减同批消融臂）。
    - `transformer` 只从 `transformer` 参数来：跨轮的当前最佳可比工作不在本批回传里。
    - `tree` 优先从 `reports`（已核验的公开基准报告）自动取数，只取同一候选算法、契约版本、
      实验范围和评测档位的那一组（`candidate` / `contract` / `scope` / `phase` 可以显式指定）；
      `tree` 参数是分析方的显式覆盖，两者都没有就按未知处理，不要求手填。
    """
    automatic = {} if reports is None else from_reports(
        reports, dataset=dataset, tasks=tasks, candidate=candidate, contract=contract,
        scope=scope, phase=phase)
    rows = []
    for task in tasks:
        picked = automatic.get(task) or {}
        given = None if tree is None else tree.get(task) if isinstance(tree, dict) else tree
        deltas = {"tree": picked.get("delta") if given is None else given,
                  "ablation": _paired(next((f for f in findings if f["task"] == task and f["factor"] == factor
                                            and f["comparison"][0] == "candidate-" + task), None)),
                  "random_init": _paired(_initialization(findings, task)),
                  "transformer": None if transformer is None
                  else transformer.get(task) if isinstance(transformer, dict) else transformer}
        # 证据强度里的「正式判定」只能来自公开基准报告那一路；分析方显式给的数覆盖读数，
        # 但带不来那一档。最终挑战达没达成本模块一概不判（见模块说明）。
        judged = bool(given is None and picked.get("judged"))
        rows.append(dict(task=task, tree_source=picked or None,
                         **assess(deltas, batches=batches, periods=periods, judged=judged, target=target)))
    return dict(schema=SCHEMA, target=target, focus_threshold=stage(target).threshold,
                stages=table(), tasks=rows,
                note="阶段性目标只指导探索和排优先级，不改变正式评测、晋级和最终验收规则",
                judgement_unchanged=True, registrable=False)
