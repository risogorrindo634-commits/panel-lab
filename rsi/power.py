"""04 §4、06 §1#1：最小可检测效应（MDE）与提案准入。

做法：同一配置、同一锚点、同一任务、同类设备上，不同种子的指标两两相减，得到真实效应为零时 Δ 的
经验分布。把它平移 δ，按预登记的聚合规则重采样，判为支持的概率达到 0.8 的最小 δ 就是 MDE。
只用现成的逐种子指标（评测器和读取记录给出的标量），这里不算任何指标。

读数时记住四件事：

1. δ=0 时判为支持的概率不是显著性水平。它由规则形状决定（3 个种子全为正约 1/8，几乎与噪声大小无关），
   没有人事先挑过 α，也不含同批并行配置取最大值带来的选择偏差，后者另列。
2. MDE 只反映种子噪声。跨期波动（06 §1#1 的 0.004）和跨设备基线差不在里面，过了准入不等于结论能跨期成立。
3. 评测器的方向结论另要求配对均值不小于 T = max(2σ₀, 0.003)（02 §6.1）。本 MDE 只针对"同向"本身，
   不含这道门槛。
4. all_seeds（每个种子都为正）下，种子越多 MDE 越高：要过的关更多了。加种子换来的是更低的误判率，
   不是更小的可检测效应。mean（种子均值为正）下加种子才会压低 MDE。

两两相减不利用同号种子配对可能带来的相关，偏保守。本模块只决定提案排不排队；
evaluator/、rsi/decisions.py、rsi/levels.py 一律不读它（tests/test_power.py 扫描）。
"""

from __future__ import annotations

import numpy as np

from evaluator.verdict import MIN_SEEDS, T_FLOOR
from rsi.schema import Blocked, digest, fields, identifier, number, require

SCHEMA = "mde-v1"
#: rsi/decisions.py 的两种聚合方式。
RULES = ("all_seeds", "mean")
METRICS = ("auc", "ap")
TARGET_POWER = 0.8
#: 不同种子的无序配对下限。低于它经验分布只有几个台阶，给出的数没有意义。
MIN_PAIRS = 10
DRAWS = 20000
SELECTION_DRAWS = 2000
DEVICES = ("cpu", "npu", "synthetic")
#: 时间边界尚未核清的数据域前缀，其配对不能当零效应样本（阶段零 Z2）。
UNRESOLVED_DOMAINS = ("vk",)
INSUFFICIENT = "证据不足以估计 MDE"


def device_class(value) -> str:
    """执行节点回执里的设备身份归到类别。CPU 回执不带身份。跨类别的差异不是种子噪声。"""
    if value is None or isinstance(value, str) and value.split(":")[0] == "cpu":
        return "cpu"
    require(isinstance(value, str) and value.strip(), "03 §4：设备身份无法识别")
    return "synthetic" if value == "synthetic" else "npu"


def runs(analysis: dict) -> list[dict]:
    """从 `rsi.experience.analyze` 核验过的回传里取逐种子读数。"""
    data = analysis["study"]["data"]
    return [dict(device=device_class(r["device"]), panel=f"{data['dataset']}/{r['anchor']}", task=r["task"],
                 config=f"{analysis['evidence']}/{r['arm']}", seed=r["seed"], auc=r["val_auc"], ap=r["val_ap"],
                 receipt=r["receipt"])
            for r in analysis["scale"]]


def groups(records: list[dict]) -> list[dict]:
    """按（设备类别、锚点、任务、配置）归组。同一回执只算一次，逐字节相同的重跑组也只算一次。"""
    table, seen = {}, set()
    for r in records:
        require(r["device"] in DEVICES, "03 §4：未知设备类别")
        if r["receipt"] in seen:
            continue
        seen.add(r["receipt"])
        key = (r["device"], r["panel"], r["task"], r["config"])
        values = table.setdefault(key, {})
        require(r["seed"] not in values, "03 §3：同一配置的种子重复")
        values[r["seed"]] = (number(r["auc"]), number(r["ap"]))
    out, copies = [], set()
    for (device, panel, task, config), values in table.items():
        same = (device, panel, task, tuple(sorted(values.items())))
        if same in copies:
            continue
        copies.add(same)
        out.append(dict(device=device, panel=panel, task=task, config=config,
                        auc=[values[s][0] for s in sorted(values)], ap=[values[s][1] for s in sorted(values)]))
    return out


def null_sample(selected: list[dict], metric: str) -> tuple[np.ndarray, int]:
    """零效应样本。返回正负对称的 Δ 和无序配对数。混进别的锚点、任务或设备直接抛错。"""
    require(metric in METRICS, "04 §4：未知指标")
    require(selected, INSUFFICIENT + "：没有任何回传读数")
    for key, why in (("device", "跨设备差异不是种子噪声（跨设备基线差与要检出的效应同阶）"),
                     ("panel", "跨期波动不能当种子噪声（06 §1#1）"),
                     ("task", "不同任务的噪声不能混为一个分布")):
        require(len({g[key] for g in selected}) == 1, "04 §4：零效应样本混入了多个 " + key + "：" + why)
    domain = selected[0]["panel"].split("/")[0].lower()
    require(not domain.startswith(UNRESOLVED_DOMAINS),
            "01 §9：该数据域的时间边界尚未核清，不能用作零效应样本", "POLICY_BLOCKED")
    deltas = []
    for g in selected:
        values = g[metric]
        deltas += [values[i] - values[j] for i in range(len(values)) for j in range(i + 1, len(values))]
    require(len(deltas) >= MIN_PAIRS,
            f"{INSUFFICIENT}：同配置不同种子只有 {len(deltas)} 对，下限 {MIN_PAIRS} 对")
    require(any(d != 0 for d in deltas),
            INSUFFICIENT + "：零效应样本全是 0，多半是同一次运行的复制（03 §3）")
    half = np.asarray(deltas, dtype=np.float64)
    return np.concatenate([half, -half]), len(deltas)


def _draw(null, shape, seed):
    return null[np.random.default_rng(seed).integers(0, null.size, shape)]


def _statistic(sample, rule):
    """支持 ⇔ 统计量加 δ 大于 0。all_seeds 看最小的种子，mean 看均值。"""
    require(rule in RULES, "04 §4：未知决策规则")
    return sample.min(axis=-1) if rule == "all_seeds" else sample.mean(axis=-1)


def support_probability(null, delta: float, seeds: int, rule: str, *, draws: int = DRAWS) -> float:
    """真实效应为 δ 时判为支持的概率。同一组抽样用于所有 δ，因此对 δ 单调。"""
    return float(np.mean(_statistic(_draw(null, (draws, seeds), 0), rule) + delta > 0))


def minimum_detectable(null, seeds: int, rule: str, *, target: float = TARGET_POWER, draws: int = DRAWS) -> float:
    """使判为支持的概率达到 target 的最小 δ。统计量固定后它就是一个分位数，不用迭代二分。"""
    need = np.sort(-_statistic(_draw(null, (draws, seeds), 0), rule))
    value = float(need[int(np.ceil(target * draws)) - 1])
    return max(value, 0.0) + 1e-12


def selection_bias(null, seeds: int, configs: int, rule: str, *, draws: int = SELECTION_DRAWS) -> dict:
    """configs 个零效应配置里挑最好的一个，能凭空得到多大的均值，又有多大机会至少一个被判支持。"""
    sample = _draw(null, (draws, configs, seeds), 1)
    return dict(configs=configs, expected_max_mean_delta=float(sample.mean(axis=2).max(axis=1).mean()),
                p_any_supported=float(np.mean((_statistic(sample, rule) > 0).any(axis=1))))


def estimate(records: list[dict], *, seeds: int, rule: str = "all_seeds", configs: int | None = None) -> dict:
    """按（设备类别、锚点、任务）分列 MDE。分列之间的零效应样本互不合并。"""
    require(rule in RULES, "04 §4：未知决策规则")
    require(type(seeds) is int and seeds >= MIN_SEEDS, f"02 §6.1：判定至少需要 {MIN_SEEDS} 个种子")
    require(configs is None or type(configs) is int and configs >= 1, "04 §4：并行配置数须为正整数")
    partitions, excluded = {}, []
    for g in groups(records):
        key = (g["device"], g["panel"], g["task"])
        if g["panel"].split("/")[0].lower().startswith(UNRESOLVED_DOMAINS):
            excluded.append("/".join(key))
        else:
            partitions.setdefault(key, []).append(g)
    entries = []
    for (device, panel, task), selected in sorted(partitions.items()):
        entry = dict(device=device, panel=panel, task=task, groups=len(selected), metrics=None, reason=None)
        try:
            metrics = {}
            for metric in METRICS:
                null, pairs = null_sample(selected, metric)
                metrics[metric] = dict(
                    pairs=pairs, sd=float(null.std()), mde=minimum_detectable(null, seeds, rule),
                    p_support_at_zero=support_probability(null, 0.0, seeds, rule),
                    selection=selection_bias(null, seeds, configs or len(selected), rule))
            entry["metrics"] = metrics
        except Blocked as exc:
            entry["reason"] = str(exc)
        entries.append(entry)
    require(any(e["metrics"] for e in entries),
            INSUFFICIENT + "：没有任何一组（设备、锚点、任务）的样本够用；"
            + "；".join(sorted({e["reason"] for e in entries if e["reason"]})), "POLICY_BLOCKED")
    return dict(schema=SCHEMA, rule=rule, seeds=seeds, target_power=TARGET_POWER, min_pairs=MIN_PAIRS,
                draws=DRAWS, verdict_floor=T_FLOOR, entries=entries, excluded=sorted(set(excluded)),
                registrable=False)


def validate(report) -> None:
    fields(report, "schema rule seeds target_power min_pairs draws verdict_floor entries excluded registrable")
    require(report["schema"] == SCHEMA and report["rule"] in RULES and report["registrable"] is False
            and report["target_power"] == TARGET_POWER and report["min_pairs"] == MIN_PAIRS,
            "04 §4：不是本版本的 MDE 报告，或参数被改过", "POLICY_BLOCKED")
    require(type(report["seeds"]) is int and report["seeds"] >= MIN_SEEDS and isinstance(report["entries"], list),
            "02 §6.1：MDE 报告的种子数或分列缺失", "POLICY_BLOCKED")
    for entry in report["entries"]:
        fields(entry, "device panel task groups metrics reason")
        require(entry["device"] in DEVICES, "03 §4：MDE 报告的设备类别未知", "POLICY_BLOCKED")
        identifier(entry["task"])
        if entry["metrics"] is not None:
            for metric in METRICS:
                require(number(entry["metrics"][metric]["mde"]) > 0, "04 §4：MDE 须为正数", "POLICY_BLOCKED")


def admissible(expected_effect: float, mde: float) -> bool:
    """预登记的预期效应检不检得出。低于 MDE 即不可判定。"""
    require(number(expected_effect) > 0, "04 §4：预登记预期效应须为正数", "POLICY_BLOCKED")
    require(number(mde) > 0, "04 §4：MDE 须为正数", "POLICY_BLOCKED")
    return float(expected_effect) >= float(mde)


def admit(policy: dict, *, expected_effect=None, report=None) -> dict | None:
    """提案准入（04 §4、06 §1#1）。通过时返回写进冻结计划的预登记记录。

    合成工程演练可以两样都不给：它验证的是编排机制，没有可预登记的效应。其余任务缺一不可。
    """
    required = policy["scope"] != "synthetic" or policy["backend"] != "cpu"
    if expected_effect is None and report is None:
        require(not required, "04 §4、06 §1#1：非合成或 NPU 任务的提案须同时给出预登记预期效应和 MDE 报告",
                "POLICY_BLOCKED")
        return None
    require(expected_effect is not None and report is not None,
            "04 §4：预期效应和 MDE 报告须同时给出", "POLICY_BLOCKED")
    validate(report)
    # 冻结的问题按评测器的方向结论判定，逐种子都要成立。换个更松的聚合规则算出来的 MDE 不算数。
    require(report["rule"] == "all_seeds", "02 §6.1：本入口的问题按逐种子同向判定，MDE 须用 all_seeds 计算",
            "POLICY_BLOCKED")
    require(report["seeds"] == len(policy["seeds"]), "02 §6.1：MDE 报告的种子数与策略不一致", "POLICY_BLOCKED")
    domain = policy["judge_anchors"][0].split("/")[0]
    matched = [e for e in report["entries"] if e["metrics"] is not None and e["task"] == policy["task"]
               and e["device"] == policy["backend"] and e["panel"].split("/")[0] == domain]
    require(matched, f"{INSUFFICIENT}：报告里没有数据域 {domain}、任务 {policy['task']}、"
                     f"设备 {policy['backend']} 的分列", "POLICY_BLOCKED")
    # 多个锚点各自成列时取最严的一个。
    bound = max(e["metrics"]["auc"]["mde"] for e in matched)
    require(admissible(expected_effect, bound),
            f"04 §4、06 §1#1：预登记预期效应 {expected_effect} 低于 MDE {bound:.6f}。"
            "该提案在当前种子与锚点数下不可判定，请改变信息源"
            "（all_seeds 要求每个种子同向，加种子或锚点只会抬高 MDE）", "POLICY_BLOCKED")
    return dict(expected_effect=float(expected_effect), mde=bound, mde_sha256=digest(report),
                seeds=report["seeds"], rule=report["rule"])
