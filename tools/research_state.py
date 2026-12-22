"""04 §4：从处置链、只读回传和公开快照重建研究状态。判断逻辑在 rsi/state.py。

python3 -m tools.research_state --code . --memory <处置链目录> --publication <公开快照.json> \\
    --archive <归档根目录> --ledger <账本目录> --out <工作目录>/state.json

缺页、断链、摘要不符或快照与处置链指向不同批次时退出码为 2，报错写明位置。只写 --out，不调用执行端。
新会话接续先看工作区简报（`python3 -m rsi.workspace runs/research`，AGENTS.md 第九节）；
本命令做对账，分工见 rsi/state.py 的模块说明。
加 --record <记录目录> 时，每次重启无论成败都追加一条记录，供核对阶段一退出条件（三次真实重启）。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from rsi import guard, state
from rsi.schema import plain, require, save
from tools.env_policy import WRITABLE_DIRS


def output(code, out, inputs):
    """03 §1：结果不落进输入目录、不顶掉输入文件；落在代码目录里时只能进可写白名单。"""
    code, out = plain(code), plain(out)
    for path in (plain(p) for p in inputs if p):
        if path.is_dir():
            guard.disjoint(out, path)
        else:
            require(out != path, "03 §1：结果不能写到输入文件上", "POLICY_BLOCKED")
    if out.is_relative_to(code):
        require(any(out.is_relative_to(code / name) for name in WRITABLE_DIRS),
                "03 §1：代码目录内只能写可写白名单", "POLICY_BLOCKED")
    return out


def next_draft(code, knowledge):
    """04 §4：健康账本里还没登记的下一批，草稿口径同 tools.research_records --next。

    公开研究资料不在时如实写不可得，不猜下一题。
    """
    from tools import research_pages as pages
    from tools.research_records import checked, draft

    rounds, records = knowledge / "rounds.json", knowledge / "health-records.json"
    if not (rounds.is_file() and records.is_file()):
        return dict(available=False, draft=None)
    specs = pages.health_catalog(pages._plans(pages.read(rounds)))
    saved = {r["study"] for r in checked(pages.read(records), specs, pages.TOPIC_COUNT)["records"]}
    spec = next((s for s in specs if s["study"] not in saved), None)
    return dict(available=True, draft=spec and draft(code, spec))


def record(folder, result):
    """04 §4：一次重启一条记录，只追加，不改旧记录。"""
    number = len(list(folder.glob("*.json"))) + 1 if folder.is_dir() else 1
    save(folder / f"{number:08}.json",
         dict(schema="research-restart-v1", status=result["status"], sequence=result.get("sequence"),
              head=result.get("head"), problem=result.get("problem")))


def main(argv=None):
    parser = argparse.ArgumentParser(description="跨会话研究状态重建（04 §4）")
    parser.add_argument("--code", type=Path, required=True)
    parser.add_argument("--memory", type=Path, required=True, help="宿主处置链目录")
    parser.add_argument("--publication", type=Path, help="公开快照 latest.json")
    parser.add_argument("--archive", type=Path, nargs="*", default=[], help="只读归档根目录")
    parser.add_argument("--journal", type=Path, help="研究处置记录")
    parser.add_argument("--ledger", type=Path, help="开发账本目录")
    parser.add_argument("--knowledge", type=Path, help="研究知识目录，缺省为 <code>/doc/research")
    parser.add_argument("--record", type=Path, help="重启记录目录")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    log = None
    try:
        inputs = [args.memory, args.publication, args.journal, args.ledger, *args.archive]
        out = output(args.code, args.out, inputs)
        log = args.record and output(args.code, args.record, inputs)
        result = state.rebuild(args.memory, args.publication, args.archive, journal=args.journal,
                               ledger=args.ledger)
        code = plain(args.code)
        result["next_registered_study"] = next_draft(code, args.knowledge or code / "doc/research")
        save(out, result)
        if log:
            record(log, result)
    except (OSError, KeyError, IndexError, TypeError, ValueError, RuntimeError) as exc:
        print(f"研究状态重建失败：{exc}", file=sys.stderr)
        if log:
            record(log, dict(status="blocked", problem=str(exc)))
        return 2
    print(json.dumps(dict(sequence=result["sequence"], batches=len(result["batches"]),
                          in_flight=len(result["in_flight"]),
                          pending_settlement=len(result["pending_settlement"]),
                          next=[s["action"] for s in result["next"]]), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
