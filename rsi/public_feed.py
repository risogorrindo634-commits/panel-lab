"""04§4、07§5.4。把独立执行端的回传件自动整理成研究页的公开摘录。

    python3 -m rsi.public_feed --workspace runs/research --previous old.json --out new.json

由 `deployment/pages_sync.py --workspace` 调用。主机定时运行，不经过智能体，也不需要逐批登记。每份回执都由 `rsi.cycle.restore` 按原规则重新核验。
研究记忆断链或已入库的回执不符时整体失败，线上保留旧版。还没入库的新来件不符时只隔离这一批，其余照常发布，
被隔离的批次由 `rsi.registry_public` 标在登记里。读数直接取核验器给出的配对差值，这里不另算指标。
公开内容只有 `RUN`、`FINDING` 列出的字段。路径、设备、环境、作业与回执编号和研究者的自由文本都不外传。
本文件只读，不写研究记忆，不提交训练，也不判断结论。
"""
import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import time

from rsi.schema import Blocked, digest, fields, plain, require

SCHEMA = "research-feed-v1"
FEED = "schema at waiting excluded runs"
RUN = "evidence study batch date dataset anchor seeds level algorithm factor action supported trials hours findings"
FINDING = "task factor left right attributable auc ap"
EFFECT = "direction mean deltas"
ACTIONS = ("advance", "explore", "pivot", "hold", "stop")
DIRECTIONS = ("positive", "negative", "flat", "mixed", "insufficient")
BAD = "07§5.4：公开研究摘录字段或取值不符"
MAX_RUNS = 400
REFRESH = 6 * 3600           # 没有新内容时，隔这么久才更新一次同步时间，免得每半小时发布一次空变化


def _effect(value):
    return dict(direction=value["direction"], mean=value["mean"], deltas=value["deltas"])


def project(record, batch, date):
    """一份已核验回执的公开投影。只挑登记的字段，新增内部字段不会自动外传。"""
    doc = record["study"]
    anchor, = doc["data"]["anchors"]
    return dict(evidence=record["evidence"], study=digest(doc), batch=batch, date=date, dataset=doc["data"]["dataset"],
                anchor=anchor, seeds=doc["seeds"], level=doc["level"], algorithm=doc["recipe"]["algorithm"]["name"],
                factor=doc["factor"], action=record["primary"]["action"], supported=record["primary"]["supported"],
                trials=doc["resources"]["trials"], hours=round(record["hours"], 3),
                findings=[dict(task=f["task"], factor=f["factor"], left=f["comparison"][0], right=f["comparison"][1],
                               attributable=f["attributable"], auc=_effect(f["val_auc"]), ap=_effect(f["val_ap"]))
                          for f in record["findings"]])


def unverified(where):
    """还没入库、又没通过核验的新来件目录。读不懂的那一批不挡住其他批次。"""
    from rsi import experience, workspace

    pages = list(workspace.pages(where["memory"]))
    receipts, archives = (pages[-1]["receipts"], pages[-1]["archives"]) if pages else ({}, [])
    roots = {*archives, *([str(where["archive"])] if where["archive"] else [])}
    found = []
    for child in sorted(c for r in roots for c in plain(Path(r)).iterdir() if (c/"round-1.json").exists()):
        if str(plain(child)) not in receipts:
            try:
                experience.load(plain(child))
            except (Blocked, KeyError, TypeError, ValueError):
                found.append(child)
    return found


def batch_number(folder):
    """目录名只在是纯批次号时公开。其他命名可能带主机信息。"""
    return int(folder.name) if re.fullmatch("[0-9]{1,6}", folder.name) else None


def gather(root, now=None):
    """读工作区登记的回传根目录。只读，不写交接、记忆或快照。返回摘录、各回执的核验记录和被隔离的目录。"""
    from rsi import cycle, inquiry, station, workspace

    where = workspace.settings(root)
    require(where["archive"] or where["memory"].exists(), "04 §4：工作区没有登记回传目录，也没有研究记忆")
    broken = unverified(where)
    state, history = cycle.restore(where["memory"], where["archive"], [], None, skip=broken)
    paths = {key: Path(path) for path, key in state["receipts"].items()}
    runs = []
    for record in history:
        folder = paths[record["evidence"]]
        when = datetime.fromtimestamp((folder / "round-1.json").stat().st_mtime, timezone.utc)
        runs.append(project(record, batch_number(folder), when.strftime("%Y-%m-%dT%H:%M:%SZ")))
    excluded = inquiry.journal(inquiry.agenda(history), state["events"])["excluded"]
    waiting = sum(station.phase(child) == "accepted" for base in state["archives"]
                  for child in plain(Path(base)).iterdir() if child.is_dir())
    feed = validate(dict(schema=SCHEMA, at=int(time.time() if now is None else now), waiting=waiting,
                         excluded=sorted(set(excluded)), runs=sorted(runs, key=_order)))
    return feed, {r["evidence"]: dict(record=r, folder=paths[r["evidence"]]) for r in history}, broken


def collect(root, now=None):
    return gather(root, now)[0]


def _order(run):
    return run["date"], run["evidence"]


def _name(value):
    require(type(value) is str and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", value), BAD)


def _integer(value, high):
    require(type(value) is int and 0 <= value <= high, BAD)


def _sha(value):
    require(type(value) is str and re.fullmatch("[0-9a-f]{64}", value), BAD)


def validate(feed):
    """采集端和构建端共用。未知字段、越界数值和自由文本一律拒绝。"""
    try:
        fields(feed, FEED)
        require(feed["schema"] == SCHEMA and type(feed["runs"]) is list and len(feed["runs"]) <= MAX_RUNS
                and type(feed["excluded"]) is list, BAD)
        _integer(feed["at"], 4_102_444_800)
        _integer(feed["waiting"], 1000)
        for key in feed["excluded"]:
            _sha(key)
        for run in feed["runs"]:
            fields(run, RUN)
            _sha(run["evidence"])
            _sha(run["study"])
            require(re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", run["date"]), BAD)
            datetime.strptime(run["date"], "%Y-%m-%dT%H:%M:%SZ")
            for key in ("dataset", "level", "algorithm", "factor"):
                _name(run[key])
            for key, high in (("anchor", 10_000), ("trials", 100_000)):
                _integer(run[key], high)
            require(run["batch"] is None or type(run["batch"]) is int and 0 <= run["batch"] < 10**6, BAD)
            require(type(run["seeds"]) is list and 0 < len(run["seeds"]) <= 64, BAD)
            for seed in run["seeds"]:
                _integer(seed, 2**32)
            require(run["action"] in ACTIONS and type(run["supported"]) is bool and type(run["hours"]) in (int, float)
                    and 0 <= run["hours"] < 1e6 and type(run["findings"]) is list and 0 < len(run["findings"]) <= 200, BAD)
            for row in run["findings"]:
                fields(row, FINDING)
                for key in ("task", "factor", "left", "right"):
                    _name(row[key])
                require(type(row["attributable"]) is bool, BAD)
                for effect in (row["auc"], row["ap"]):
                    fields(effect, EFFECT)
                    require(effect["direction"] in DIRECTIONS and len(effect["deltas"]) == len(run["seeds"])
                            and all(type(x) in (int, float) and math.isfinite(x) and -1 <= x <= 1
                                    for x in [effect["mean"], *effect["deltas"]]), BAD)
        keys = [run["evidence"] for run in feed["runs"]]
        require(len(set(keys)) == len(keys) and feed["runs"] == sorted(feed["runs"], key=_order), BAD)
    except (KeyError, TypeError, ValueError) as exc:
        raise Blocked(BAD) from exc
    return feed


def merge(old, new):
    """已公开的批次只增不减，不被后来的核验代码改写。返回新摘录和读数有出入的批次。"""
    require(new["at"] >= old["at"], "07§5.4：新摘录早于线上数据，拒绝回退")
    rows = {run["evidence"]: run for run in old["runs"]}
    same = lambda run: {k: v for k, v in run.items() if k not in ("date", "batch")}
    changed = [run["evidence"] for run in new["runs"] if run["evidence"] in rows and same(rows[run["evidence"]]) != same(run)]
    for run in new["runs"]:
        rows.setdefault(run["evidence"], run)
    result = dict(new, runs=sorted(rows.values(), key=_order), excluded=sorted({*old["excluded"], *new["excluded"]}))
    if new["at"] - old["at"] < REFRESH and dict(result, at=old["at"]) == old:
        result = old
    return validate(result), changed


def _load(path):
    try:
        return validate(json.loads(path.read_text(encoding="utf-8")))
    except json.JSONDecodeError as exc:
        raise Blocked(BAD) from exc


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workspace", type=Path, help="研究工作区。省略时只核验并沿用线上已有的摘录")
    parser.add_argument("--previous", type=Path, help="线上已有的摘录")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not (args.workspace or args.previous):
        parser.error("至少给出 --workspace 或 --previous")
    try:
        old = _load(args.previous) if args.previous else None
        feed, changed = collect(plain(args.workspace)) if args.workspace else old, []
        if old and args.workspace:
            feed, changed = merge(old, feed)
    except (Blocked, OSError) as exc:
        raise SystemExit(f"公开研究摘录未通过核验：{exc}") from exc
    with args.out.open("x", encoding="utf-8") as out:
        json.dump(feed, out, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    print(json.dumps(dict(runs=len(feed["runs"]), waiting=feed["waiting"], excluded=len(feed["excluded"]), changed=changed)))


if __name__ == "__main__":
    main()
