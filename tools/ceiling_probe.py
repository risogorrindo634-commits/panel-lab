"""零训练上界探针的命令行（04 §4、06 §1#1）。

    python3 -m tools.ceiling_probe --panel <面板> --task <任务> --source ratio|partial_07 \\
        --baseline <强树训练产物> ... --out <工作目录>

不训练任何模型。产物是设计阶段的测量，文件名前缀 `ceiling-`，registrable=false。
判断与口径见 rsi/ceiling.py。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from ledger.usage import UsageLedger
from rsi import ceiling
from rsi.schema import plain, require, save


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
    report = ceiling.probe(ledger, meta, task=task, source=source, fraction=fraction, baselines=baselines)
    ceiling.validate_report(report)
    save(path, report)
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--panel", type=Path, required=True, help="含细档标签列的锚点目录")
    parser.add_argument("--task", required=True, help="要探的主任务")
    parser.add_argument("--source", required=True, choices=tuple(ceiling.SOURCES), help="信息源")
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
        base = report["baseline"]
        print(json.dumps(dict(
            upper_bound_auc=report["upper_bound"]["auc"],
            baseline_auc=None if base is None else base["auc"],
            headroom_auc=report["headroom_auc"], exceeds_noise_floor=report["exceeds_noise_floor"],
            source_covers_label_window=report["source_covers_label_window"], registrable=False,
        ), ensure_ascii=False, sort_keys=True))
        for line in report["warnings"]:
            print("注意：" + line, file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
