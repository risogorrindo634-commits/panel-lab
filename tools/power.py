"""从已核验回传算 MDE。用法见 rsi/power.py 与 M9-START.md。

python3 -m tools.power --code . --returns <回传目录或 round-1.json…> --seeds 3 --rule all_seeds \\
    --out <工作目录>/mde.json
"""

import argparse
import json
import sys
from pathlib import Path

from rsi import experience, guard, handoff, power, station
from rsi.schema import plain, require, save
from tools.env_policy import WRITABLE_DIRS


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
        report = power.estimate(records, seeds=args.seeds, rule=args.rule, configs=args.parallel)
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
