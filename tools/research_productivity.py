"""04 §4：研究产出与记忆有效性的六个数。判断逻辑和口径在 rsi/productivity.py。

python3 -m tools.research_productivity --code . --ledger <账本目录> \\
    --returns <回传目录或 round-1.json…> [--round-id R | --budget-id B] \\
    --out <工作目录>/productivity.json

缺项按缺项报告：没给账本就没有卡时类的数，没给回传就不核对复验，分母为零一律给 null，
不外推也不补默认值。中止批次按 rsi.station.phase 整份跳过，已判缺陷的回执用 --exclude 传摘要；
分子分母不是同一批实验时产出率给 null 并写明原因。只写 --out，不调用执行端，
不接任何闸门（方案 W2「不要做」）。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from rsi import dag_ledger, experience, productivity
from rsi.schema import plain, read, save
from tools.power import output, packets


def registrations(knowledge) -> list[dict]:
    """公开登记里显式采用的旧配对。没有公开研究资料时如实给空，不猜。"""
    studies = plain(knowledge) / "window-studies.json"
    if not studies.is_file():
        return []
    return [dict(key=item["key"], proposal=item["proposal"], use=(item["memory"] or {}).get("use"))
            for item in read(studies)["studies"] if item.get("memory")]


def history(code):
    """已核验轮次的设计与配对方向，来源同 tools.research_memory。"""
    from tools import research_memory

    if not (plain(code) / "doc/research/memory-cases.json").is_file():
        return []
    rounds, _ = research_memory.library(plain(code))
    return rounds


def briefs(code, rounds, *, limit=4):
    """逐轮盲检索回放，口径同 tools.research_memory --replay。只取命中轮次的设计。"""
    from tools import research_memory

    designs = {item["key"]: item["design"] for item in rounds}
    specs = research_memory._inputs(plain(code) / "doc/research")[1]
    result = []
    for spec in specs:
        if spec["key"] not in designs:
            continue
        brief = research_memory.preview(plain(code), spec, limit=limit)
        result.append(dict(key=spec["key"], design=designs[spec["key"]],
                           reminders=[dict(key=hit["key"], design=designs[hit["key"]])
                                      for hit in brief["reminders"]]))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description="研究产出与记忆有效性度量（04 §4、03 §4.2）")
    parser.add_argument("--code", type=Path, required=True)
    parser.add_argument("--ledger", type=Path, help="开发账本目录")
    parser.add_argument("--returns", type=Path, nargs="*", default=[], help="回传目录或其中的 round-1.json")
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--round-id", help="只算这一轮的卡时")
    scope.add_argument("--budget-id", help="只算这个预算编号的卡时")
    parser.add_argument("--exclude", action="append", default=[],
                        help="按回执摘要排除无效批次，取 rsi.inquiry.journal 的 excluded；中止件自动跳过")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        inputs = [p for p in (args.ledger, *args.returns) if p]
        out = output(args.code, args.out, inputs)
        code = plain(args.code)
        rounds = history(code)
        batches = [productivity.observed(event, experience.analyze(event))
                   for event in packets(args.returns)]
        # 04 §4：中止批次由 tools.power.packets 按 rsi.station.phase 整份跳过；已判缺陷的回执
        # 由 --exclude 传摘要进来（取 rsi.inquiry.journal 的 excluded），这里不另立一套判断。
        result = productivity.report(excluded=args.exclude,
            rows=None if args.ledger is None else dag_ledger.read_rows(args.ledger),
            batches=batches, registrations=registrations(code / "doc/research"),
            briefs=briefs(code, rounds),
            history=rounds, round_id=args.round_id, budget_id=args.budget_id)
        save(out, result)
    except (OSError, KeyError, IndexError, TypeError, ValueError, RuntimeError) as exc:
        print(f"研究产出度量失败：{exc}", file=sys.stderr)
        return 2
    print(json.dumps({k: result[k] for k in ("provisional", "card_hours", "decidable_per_card_hour",
                                             "decidable_per_card_hour_reason")}
                     | dict(duplicate_rate=result["duplicates"] and result["duplicates"]["rate"],
                            replication_rate=result["replication"]["rate"],
                            influence_rate=result["influence"]["rate"],
                            restart_rate=result["restarts"]["rate"],
                            insufficient_rate=result["output"]["insufficient_rate"]),
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
