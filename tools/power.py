"""从已核验回传算 MDE。用法见 rsi/power.py 与 M9-START.md。

python3 -m tools.power --code . --returns <回传目录或 round-1.json…> --seeds 3 --rule all_seeds \\
    --out <工作目录>/mde.json
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from evaluator.verdict import MIN_SEEDS, T_FLOOR
from rsi import experience, guard, handoff, power, station
from rsi.power import (DRAWS, INSUFFICIENT, METRICS, MIN_PAIRS, RULES, SCHEMA, SELECTION_DRAWS,
                       TARGET_POWER, UNRESOLVED_DOMAINS, groups)
from rsi.schema import Blocked, plain, require, save
from tools.env_policy import WRITABLE_DIRS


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


def packets(paths):
    """03 §1.1：只认服务投递的完整 round-1.json。反馈投影和封存汇总里没有逐种子读数。

    03 §4.2：中止的批次整份跳过。判断沿用 `rsi.station.phase`（投了 research-stopped.json
    就是中止），和研究索引、`rsi.inquiry` 的排除口径是同一条规则——故障批次的读数进了零效应
    配对分布，估出来的就是故障的方差，不是种子噪声。
    """
    for path in paths:
        path = plain(path)
        source = path / "round-1.json" if path.is_dir() else path
        require(source.name == "round-1.json" and source.is_file(),
                f"03 §1.1：{path} 里没有完整回传 round-1.json，无法取逐种子读数", "PREMISE_FAILED")
        if station.phase(source.parent) == "stopped":
            print(f"跳过中止批次：{source.parent}", file=sys.stderr)
            continue
        yield handoff._input(source.parent, source.name)


def output(code, out, inputs):
    """03 §1：结果不落进回传目录；落在代码目录里时只能进可写白名单。"""
    code, out = plain(code), plain(out)
    for path in map(plain, inputs):
        guard.disjoint(out, path if path.is_dir() else path.parent)
    if out.is_relative_to(code):
        require(any(out.is_relative_to(code / name) for name in WRITABLE_DIRS),
                "03 §1：代码目录内只能写可写白名单", "POLICY_BLOCKED")
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description="最小可检测效应（04 §4、06 §1#1）")
    parser.add_argument("--code", type=Path, required=True)
    parser.add_argument("--returns", type=Path, nargs="+", required=True, help="回传目录或其中的 round-1.json")
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--rule", choices=power.RULES, default="all_seeds")
    parser.add_argument("--parallel", type=int, help="估计选择偏差用的并行配置数，缺省取样本里的配置数")
    parser.add_argument("--exclude", action="append", default=[],
                        help="按回执摘要排除无效批次，取 rsi.inquiry.journal 的 excluded")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        out = output(args.code, args.out, args.returns)
        records = [r for event in packets(args.returns)
                   for r in power.runs(experience.analyze(event), excluded=args.exclude)]
        report = estimate(records, seeds=args.seeds, rule=args.rule, configs=args.parallel)
        save(out, report)
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as exc:
        print(f"MDE 估计失败：{exc}", file=sys.stderr)
        return 2
    print(json.dumps([dict(device=e["device"], panel=e["panel"], task=e["task"], reason=e["reason"],
                           mde=e["metrics"] and {k: v["mde"] for k, v in e["metrics"].items()},
                           p_support_at_zero=e["metrics"] and e["metrics"]["auc"]["p_support_at_zero"])
                      for e in report["entries"]], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
