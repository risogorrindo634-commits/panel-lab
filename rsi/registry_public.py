"""04 §4、07 §5.4。统一登记的公开投影。看板的研究状态只读它，不再拼接几份手工文件。

    python3 -m rsi.registry_public --code . --latest latest.json --out registry.json [--workspace runs/research]

由 `deployment/pages_sync.py` 调用。研究主机带 `--workspace`，先同步工作区登记再投影。GitHub 工作流看不到
主机，沿用线上已有的投影，线上还没有时由公开回传推导一份历史登记。

只公开 `QUESTION` 等常量列出的字段。登记里的说明文字会公开，登记入口就拒绝路径、网址和标签，这里再核对一次。
"""
import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re

from rsi import goals, handoff, path, public_feed, register, registry, registry_import, workspace
from rsi.schema import Blocked, digest, fields, plain, require

SCHEMA = "research-registry-public-v1"
VIEW = "schema at source pages head waiting problems gaps pending counts questions comparisons"
#: 2026-12-26 增加。线上旧文档没有这几项，读取时放行，下次投影自动补上。
ADDED = "routes flying steps registration"
QUESTION = ("id origin hypothesis counterexample stop goal parent nodes change status decision decisions missing_controls "
            "undecided ladder designs executions")
DECISION = "id outcome text scope next author at supersedes basis"
ROUTE = "id origin title aim parent questions current verdicts"
VERDICT = "id dataset state cause text next author at supersedes basis"
STEP = "id dataset question designs after via via_changes changes settings source title reason author step"
CHANGE = "factor before after tested"
FLYING = "batch phase design question change dataset anchor"
DESIGN = "id role study recipe dataset anchor span tasks seeds"
EXECUTION = "id design origin batch at progress validity attempt rerun missing cause"
COMPARISON = "id question execution control batch control_batch reference task arm control_arm anchor auc ap attributable usable quoted"
LADDER = "goal dataset recipe task result windows missing_windows comparisons confirmation seeds quoted confirmed_by"
BAD = "07 §5.4：公开登记字段或取值不符"
SOURCES = ("workspace", "history")
REFRESH = public_feed.REFRESH


def _pick(row, names):
    return {k: row[k] for k in names.split()}


def _registration(root, book, flying):
    """04 §4。登记命令也能补录在途问题。只公开先后关系，不公开票据、时刻或文件信息。"""
    archive = workspace.settings(root)["archive"]
    if not archive:
        return {}
    written = {r["id"]: datetime.fromisoformat(r["at"]).timestamp() for r in book.rows
               if r["kind"] == "question" and r["record"]["origin"] == "registered"}
    if not written:
        return {}
    designs = book.records["design"]
    by_number, folders = {}, [p for p in archive.iterdir() if p.is_dir()]
    for folder in folders:
        n = public_feed.batch_number(folder)
        if n is not None:
            by_number[n] = folder if n not in by_number else None
    first, unknown, counted = {}, set(), set()
    executed = [dict(x, id=k) for k, x in book.records["execution"].items()]
    for x in [*executed, *(flying or [])]:
        d = designs.get(x["design"])
        if not d or d["role"] != "network" or d["question"] not in written:
            continue
        q, folder = d["question"], by_number.get(x["batch"])
        if folder is None:
            unknown.add(q)
            continue
        counted.add(folder)
        try:
            ack = handoff._input(folder, "research-accepted.json")
            if ack["schema"] != "research-accepted-v1" or ack["study"] != d["study"]:
                unknown.add(q)
                continue
            # 与公开回传日期一样读独立投递时间。晚到、复制过的文件不能证明事先登记。
            at = (folder/"research-accepted.json").stat().st_mtime
            if q in first and at == first[q][0]:
                unknown.add(q)
            if q not in first or at < first[q][0]:
                first[q] = (at, folder, x)
        except (Blocked, KeyError, OSError, TypeError):
            unknown.add(q)
    # 签收过同一研究、却没进登记也不在途的批次，例如回传没通过核验。它可能才是首次执行，不能当作没有。
    asked = {x["study"]: x["question"] for x in designs.values() if x["role"] == "network" and x["question"] in written}
    for folder in folders:
        if folder in counted or not (folder/"research-accepted.json").exists():
            continue
        try:
            q = asked.get(handoff._input(folder, "research-accepted.json")["study"])
            at = (folder/"research-accepted.json").stat().st_mtime
        except (Blocked, KeyError, OSError, TypeError):
            continue
        if q is not None:
            unknown.add(q)
            if q not in first or at < first[q][0]:
                first[q] = (at, folder, {})
    result = {}
    positions = {r["id"]: i for i, r in enumerate(book.rows)}
    heads = {digest(r): i for i, r in enumerate(book.rows)}
    for q, (at, folder, x) in first.items():
        if at < written[q]:
            result[q] = "after"
        elif q not in unknown and x.get("evidence"):
            # 只认首次签收那批的已核验回传。后来复验开出的票据不能追认早先的问题。
            try:
                event = handoff._input(folder, "round-1.json")
                ticket = event["summary"]["proposal"]["goal"].get("ticket") or {}
                d = x["design"]
                if (digest(event["packet"]) == x["evidence"] and event["packet"]["study_sha256"] == designs[d]["study"]
                        and type(ticket) is dict and ticket.get("schema") == register.TICKET
                        and ticket["question"] == q and ticket["design"] == d and ticket["study"] == designs[d]["study"]
                        and positions[d] <= heads.get(ticket["registry"], -1) < positions[x["id"]]):
                    result[q] = "before"
            except (Blocked, KeyError, OSError, TypeError, AttributeError):
                continue
    return result


def project(book, *, at, source, waiting, problems, known=None, flying=None, root=None):
    """登记到公开字段的投影。状态和层级全部取自 `view`，这里不另作判断。"""
    now = datetime.fromtimestamp(at, timezone.utc)
    known, view, written = known or {}, book.view(), {}
    for row in book.rows:
        if row["kind"] in ("execution", "decision", "verdict"):
            written[row["id"]] = row["at"]
    records, questions = book.records, []
    for q in view["questions"]:
        raw = records["question"][q["id"]]
        mine = {k: v for k, v in records["decision"].items() if v["question"] == q["id"]}
        study = next((known[records["design"][d]["study"]] for d in q["designs"] if records["design"][d]["study"] in known), None)
        questions.append(dict(
            _pick(q, "id goal parent nodes status missing_controls ladder"), origin=raw["origin"], hypothesis=raw["hypothesis"],
            counterexample=raw["counterexample"], stop=raw["stop"], change=study and registry_import.change(study),
            decision=q["decision"], undecided=len(q["undecided"]),
            decisions=[dict(_pick(v, "outcome text scope next author supersedes basis"), id=k, at=written[k]) for k, v in mine.items()],
            designs=[dict(_pick(records["design"][d], "role study recipe dataset anchor span tasks seeds"), id=d) for d in q["designs"]],
            executions=[dict(_pick(records["execution"][x["id"]], "design origin batch attempt missing"), id=x["id"],
                             at=written[x["id"]], progress=x["progress"], validity=x["validity"], cause=x["cause"],
                             # 重跑说明是自由文本，公开原因即可。
                             rerun=x["rerun"] and _pick(x["rerun"], "of reason")) for x in q["executions"]]))
    comparisons = []
    for k, c in records["comparison"].items():
        left, right = (records["execution"][c[s]["execution"]] for s in ("candidate", "control"))
        comparisons.append(dict(id=k, question=book.question_of(k), execution=c["candidate"]["execution"],
                                control=c["control"]["execution"], batch=left["batch"], control_batch=right["batch"],
                                reference=c["reference"], task=c["task"], arm=c["candidate"]["arm"], control_arm=c["control"]["arm"],
                                anchor=records["design"][left["design"]]["anchor"], auc=c["auc"], ap=c["ap"],
                                attributable=c["attributable"], usable=book.usable(k), quoted=c["basis"]["kind"] == "quote"))
    routes = [dict(r, verdicts=[dict(_pick(v, "dataset state cause text next author supersedes basis"), id=k, at=written[k])
                                for k, v in records["verdict"].items() if v["route"] == r["id"]]) for r in view["routes"]]
    # flying 为空值表示发布端看不到主机，不等于没有在途批次。
    timing = _registration(root, book, flying) if root is not None else {}
    return validate(dict(schema=SCHEMA, routes=routes, flying=flying, registration=timing, steps=register.lineage(book, known), at=at, source=source, pages=len(book.rows), head=digest(book.rows[-1]) if book.rows else None,
                         waiting=waiting, problems=problems, gaps=registry_import.gaps(book), pending=register.pending(book, now),
                         counts=view["counts"], questions=questions, comparisons=comparisons))


def _effect(value):
    fields(value, "mean deltas")
    require(all(type(x) in (int, float) and math.isfinite(x) and -1 <= x <= 1
                for x in [value["mean"], *(value["deltas"] or [])]), BAD)


def validate(doc):
    """采集端和发布端共用。未知字段、越界数值和不宜公开的文字一律拒绝。"""
    try:
        fields({k: v for k, v in doc.items() if k not in ADDED.split()}, VIEW)
        require(doc["schema"] == SCHEMA and doc["source"] in SOURCES and type(doc["at"]) is int, BAD)
        ids = set()
        for q in doc["questions"]:
            fields(q, QUESTION)
            require(re.fullmatch(r"Q-\d{4,}", q["id"]) and q["status"] in (*registry.OUTCOMES, "needs_review"), BAD)
            for key in ("hypothesis", "counterexample", "stop"):
                registry.public_text(q[key])
            for v in q["decisions"]:
                fields(v, DECISION)
                for key in ("text", "scope", "next"):
                    registry.public_text(v[key])
            for names, rows in ((DESIGN, q["designs"]), (EXECUTION, q["executions"]), (LADDER, q["ladder"])):
                for row in rows:
                    fields(row, names)
            require(all(r["goal"] in [s.key for s in goals.STAGES] for r in q["ladder"]), BAD)
            ids.add(q["id"])
        timing = doc.get("registration", {})
        require(type(timing) is dict and set(timing) <= {q["id"] for q in doc["questions"] if q["origin"] == "registered"}
                and all(value in ("before", "after") for value in timing.values()), BAD)
        known = {r["id"] for r in doc.get("routes", [])}
        for r in doc.get("routes", []):
            fields(r, ROUTE)
            require(re.fullmatch(r"R-\d{4,}", r["id"]) and (r["parent"] is None or r["parent"] in known) and set(r["questions"]) <= ids, BAD)
            registry.public_text(r["title"], 40)
            registry.public_text(r["aim"])
            for v in r["verdicts"]:
                fields(v, VERDICT)
                require(v["state"] in registry.STATES and v["cause"] in (None, *registry.STOPS), BAD)
                registry.public_text(v["text"])
                registry.public_text(v["next"])
            for c in r["current"].values():
                fields(c, "verdict status")
                require(c["verdict"] in {v["id"] for v in r["verdicts"]} and c["status"] in (*registry.STATES, "needs_review"), BAD)
        seen = set()
        for s in doc.get("steps", []):
            fields(s, STEP)
            # 前一步必须排在前面，页面顺着往回走不会成环。
            require(s["question"] in ids and s["source"] in path.SOURCES and (s["after"] is None or s["after"] in seen), BAD)
            for text, limit in ((s["title"], 40), (s["reason"], None)):
                if text is not None:
                    registry.public_text(text, *([limit] if limit else []))
            for c in s["changes"] + s["via_changes"]:
                fields(c, CHANGE)
            seen.add(s["id"])
        for x in doc.get("flying") or []:
            fields(x, FLYING)
            require(x["question"] is None or x["question"] in ids, BAD)
        for c in doc["comparisons"]:
            fields(c, COMPARISON)
            require(c["question"] in ids and c["reference"] in registry.CONTROLS, BAD)
            _effect(c["auc"])
            _effect(c["ap"])
        for p in doc["problems"]:
            fields(p, "batch reason")
    except (KeyError, TypeError, ValueError) as exc:
        if isinstance(exc, Blocked):
            raise
        raise Blocked(BAD) from exc
    return doc


def advance(old, new):
    """只能向前更新。线上已有的问题、比较和决定不能消失或被改写。"""
    if old is None:
        return new
    if old["source"] == new["source"]:
        require(new["pages"] >= old["pages"] and new["at"] >= old["at"], "04 §4：登记比线上旧，拒绝回退")
    else:
        # 主机首次接管时可能补上同图强树，比较编号会后移。问题编号和读数仍须与线上一致。
        require(new["source"] == "workspace", "04 §4：已由主机登记接管，不能退回历史推导")
    content = lambda c: tuple(c[k] for k in ("question", "batch", "control_batch", "reference", "task", "arm", "control_arm"))
    fixed = lambda doc: {**{q["id"]: q["hypothesis"] for q in doc["questions"]},
                         **{content(c): digest([c["auc"], c["ap"]]) for c in doc["comparisons"]},
                         **{v["id"]: v["text"] for q in doc["questions"] for v in q["decisions"]},
                         **{r["id"]: r["title"] for r in doc.get("routes", [])},
                         **{v["id"]: v["text"] for r in doc.get("routes", []) for v in r["verdicts"]}}
    before, after = fixed(old), fixed(new)
    lost = [k for k in before if after.get(k) != before[k]]
    require(not lost, f"04 §4：线上已公开的登记 {lost[:3]} 消失或被改写")
    same = lambda doc: digest({k: v for k, v in doc.items() if k != "at"})
    return old if same(old) == same(new) and new["at"]-old["at"] < REFRESH else new


def current(code, latest, workspace=None, repo=None):
    old = latest.get("registry")
    if old is not None:
        validate(old)
    if workspace is not None:
        result = register.sync(workspace, code, repo=repo)
        return advance(old, project(result["book"], at=result["feed"]["at"], source="workspace", waiting=result["waiting"],
                                    problems=[dict(p, reason=p["reason"] if not registry.PRIVATE.search(p["reason"]) else "登记被拒，原因见主机日志")
                                              for p in result["problems"]], known=result["known"],
                                    flying=result["flying"], root=workspace))
    if old is not None and old["source"] == "workspace":
        return old
    feed = latest.get("research")
    if feed is None:
        return old
    feed = public_feed.validate(feed)
    return advance(old, project(registry_import.from_feed(feed, code), at=feed["at"], source="history", waiting=feed["waiting"],
                                problems=[], known=registry_import.studies(code)))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--code", type=Path, required=True)
    parser.add_argument("--latest", type=Path, required=True, help="已含公开回传摘录的 latest.json")
    parser.add_argument("--previous", type=Path, help="线上现有的 latest.json，取其中已公开的登记")
    parser.add_argument("--workspace", type=Path, help="研究工作区，只在研究主机上用")
    parser.add_argument("--repo", type=Path, help="带历史的仓库。发布时 --code 是导出的目录，复核强树要从仓库取当时的代码")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        latest = json.loads(args.latest.read_text(encoding="utf-8"))
        if args.previous:
            latest["registry"] = json.loads(args.previous.read_text(encoding="utf-8")).get("registry")
        doc = current(plain(args.code), latest, args.workspace and plain(args.workspace), args.repo)
    except (Blocked, OSError, json.JSONDecodeError) as exc:
        raise SystemExit(f"公开登记未通过核验：{exc}") from exc
    with args.out.open("x", encoding="utf-8") as out:
        json.dump(doc, out, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    print(json.dumps(dict(questions=len(doc["questions"]) if doc else 0, problems=doc["problems"] if doc else [])))


if __name__ == "__main__":
    main()
