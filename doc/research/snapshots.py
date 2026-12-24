"""04 §4、07§5。把主干上的科研策略和经验库登记成历史快照（doc/snapshots/），并同步进评测页。

登记只追加，不改旧页。每次运行按天取主干最后一个提交，一天最多补一页，策略或证据有变化或满一周才登记。
Git 保存着中间的全部提交，漏跑几天也能按同一规则补齐，不需要有人记着。运行期的研究记忆、底层模型
和执行环境不在仓库里，由研究工作区自己的快照记录（rsi/workspace.py），这里如实标未知。

`mainline.py` 每轮归纳时会顺带调用本脚本，不必单独运行。放在 doc/research/ 的理由同 mainline.py。

    python3 doc/research/snapshots.py            # 登记并同步
    python3 doc/research/snapshots.py --check    # 只核对记录链和页面副本
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

SOURCE = Path(__file__).resolve().parent
REPO = SOURCE.parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from rsi import snapshot  # noqa: E402

STORE = REPO / "doc" / "snapshots"
BEGIN, END = "// <snapshot-catalog>\n", "// </snapshot-catalog>\n"
DAY = timezone(timedelta(hours=8))
KINDS = {"baseline": "能力基准", "strategy": "策略变化", "evidence": "新增证据", "periodic": "定期", "model": "底层模型变化",
         "backfill": "首个可恢复时点"}


def require(ok, reason):
    if not ok:
        raise ValueError(f"04 §4 历史快照：{reason}")


def daily(code: Path, since: datetime | None) -> list[str]:
    """主干按天取最后一个提交。只走第一父提交，分支里的中间状态不算主干用过的策略。"""
    ref = next((r for r in ("refs/remotes/origin/main", "refs/heads/main", "HEAD")
                if snapshot.git(code, "rev-parse", "--verify", "-q", r)), "HEAD")
    days = {}
    for line in snapshot.git(code, "log", "--first-parent", "--reverse", "--format=%H %cI", ref).splitlines():
        sha, moment = line.split()
        moment = datetime.fromisoformat(moment)
        if since is None or moment > since:
            days[moment.astimezone(DAY).date()] = sha
    return list(days.values())


def register(code: Path = REPO, store: Path = STORE) -> int:
    rows = snapshot.chain(store, "科研快照")
    since = datetime.fromisoformat(rows[-1]["formed"]) if rows else None
    added = 0
    commits = daily(code, since)
    for sha in commits:
        body = snapshot.at_commit(code, sha)
        if body["registered"] is None:
            continue    # 还没有公开登记表，当时能看到哪些证据无法可靠恢复，不补录
        # 首次建档时，当前主干就是能力基准，更早的都是补录。
        first = since is None
        why = "baseline" if first and sha == commits[-1] else snapshot.due(rows[-1] if rows else None, body)
        if why:
            backfilled = first and sha != commits[-1]
            kind = "backfill" if backfilled and why == "baseline" else why
            rows.append(snapshot.append(store, rows, dict(body, trigger=kind, backfilled=backfilled)))
            added += 1
    return added


def catalog(store: Path = STORE) -> list[dict]:
    """页面只要时间、版本、触发原因和证据范围，其余到原始记录里看。"""
    rows = snapshot.chain(store, "科研快照")
    require(rows and any(r["trigger"] == "baseline" for r in rows), "还没有能力基准快照")
    return [dict(id=f"{n:08}", formed=r["formed"], recorded=r["recorded"], commit=r["commit"],
                 kind=KINDS[r["trigger"]], backfilled=r["backfilled"],
                 batches=r["registered"]["count"], last=r["registered"]["last"], unknown=r["unknown"],
                 parts={k: v["sha256"][:12] for k, v in r["parts"].items()}) for n, r in enumerate(rows, 1)]


def render(viewer: str, rows: list[dict]) -> str:
    require(viewer.count(BEGIN) == 1 and viewer.count(END) == 1, "viewer.js 里的快照标记必须各有一处")
    head, rest = viewer.split(BEGIN)
    _, tail = rest.split(END)
    text = json.dumps(rows, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    require("</" not in text and "//" not in text, "快照记录含有会破坏脚本的字符")
    return head + BEGIN + "const snapshotCatalog=" + text + "\n" + END + tail


def sync(check: bool = False) -> str:
    added = 0 if check else register()
    page = SOURCE / "viewer.js"
    old = page.read_text(encoding="utf-8")
    rows = catalog()
    new = render(old, rows)
    if check:
        require(new == old, "viewer.js 里的快照副本已过期，请运行 python3 doc/research/snapshots.py")
    elif new != old:
        page.write_text(new, encoding="utf-8")
    return f"历史快照：{len(rows)} 页" + ("，已与来源一致" if check else f"，本次新增 {added} 页，已同步")


def main(argv=None):
    parser = argparse.ArgumentParser(description="登记科研历史快照并同步到评测页")
    parser.add_argument("--check", action="store_true", help="只核对，不写文件")
    print(sync(parser.parse_args(argv).check))


if __name__ == "__main__":
    try:
        main()
    except ValueError as error:
        sys.exit(str(error))
