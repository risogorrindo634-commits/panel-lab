"""07§5。校验科研主线登记（mainlines.json），并同步进研究页的 viewer.js。

主线是长期维护的归纳：科研逻辑由研究 Agent 读记录后写，程序只管两件事。一是每条结论都挂着
能在来源里逐字找到的引句；二是登记里声称的方向（全部提高、全部下降……）和已核验的逐种子读数
对得上。指标一律不写进登记，页面从公开读数现算。这里只看配对差的正负，不是评测，不作判定或晋级。

每个已登记的实验批次都要么进了某条主线，要么在 unfiled 里写明为什么不进。新一批结果登记后
不更新主线，测试会失败——这是“每轮结束归纳一次”的把手。

放在 doc/research/ 而不是 tools/：tools/ 随包交付，改它会让已冻结的研究配方失配。

    python3 doc/research/mainline.py                       # 校验并同步，顺带登记历史快照
    python3 doc/research/mainline.py --check               # 只校验并核对是否已同步
    python3 doc/research/mainline.py --public <公开目录>    # 连读数方向和早期引句一起核对
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

SOURCE = Path(__file__).resolve().parent
REPO = SOURCE.parents[1]
BEGIN, END = "// <mainline-catalog>\n", "// </mainline-catalog>\n"
SEEDS = (17, 29, 43)
EARLY = 22
MAINS = ("joint_E", "joint_J")
TOP = {"schema", "asOf", "note", "position", "findings", "priorities", "next", "lines", "readings", "unfiled"}
PRIORITIES = ("P0", "P1", "P2")
VALUES = ("proven", "promising", "blocked", "asset")
STATES = ("works", "active", "pause", "stop")
STOPS = ("refuted", "insufficient", "technical", "priority")
KINDS = ("start", "win", "find", "fail", "turn", "open", "tech", "next", "asset", "reported")
VERDICTS = ("held", "failed", "mixed", "open")
EXPECTS = ("up", "down", "auc-up", "auc-down", "none-up", "mixed")
METRIC = re.compile(r"\d\.\d{3}")
LADDER = {"train": ("yes", "no", "reported"), "cross": ("yes", "tie", "no", "none"), "locked": ("yes", "no", "none")}
BATCH_FIELDS = ("title", "design", "reading", "explanation")
QUESTION_FIELDS = ("title", "finding", "limit", "next")


def require(ok, reason):
    if not ok:
        raise ValueError(f"07§5 科研主线：{reason}")


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def batches(source: Path = SOURCE) -> list[str]:
    """登记在册的研究轮次与窗口批次，按登记先后排列。"""
    windows = load(source / "window-studies.json")
    return ["pilot", "bridge", "grouping", *(p["key"] for p in load(source / "rounds.json")),
            *(s["key"] for s in windows["studies"])]


def known(source: Path = SOURCE) -> list[str]:
    """需要归纳去向的全部批次：早期探索加上后续登记。"""
    return [f"early:{n}" for n in range(1, EARLY + 1)] + batches(source)


def _text(value, where):
    require(type(value) is str and value.strip(), f"{where} 须是非空文字")
    # 指标由页面从已核验读数现算。手写进文字里的数值过一轮就可能过期，而且没有东西能发现。
    require(not METRIC.search(value), f"{where} 里写了指标数值：{value}。指标不进登记，写进 readings 由页面现算")
    return value


def _evidence(items, repo: Path, study: dict | None, where: str):
    require(type(items) is list and items, f"{where} 没有依据")
    for item in items:
        require(type(item) is dict, f"{where} 的依据须为对象")
        if set(item) == {"reported"}:
            # 读数未公开的通过记录只认 mission.json 里声明过的那一处，页面上同样标“待核对”。
            declared = load(repo / "doc" / "research" / "mission.json").get("reported", [])
            require(item["reported"] in {r["stage"] for r in declared}, f"{where} 引用的通过记录没有在 mission.json 声明")
            continue
        if set(item) == {"file", "absent"}:
            # “没有开启某项”只能靠核对文件里确实没有这个字段。
            path = item["file"]
            require(type(path) is str and path.startswith(("recipes/", "doc/")) and ".." not in Path(path).parts
                    and (repo / path).is_file(), f"{where} 指向的文件不存在：{path}")
            _text(item["absent"], where)
            require(item["absent"] not in (repo / path).read_text(encoding="utf-8"),
                    f"{where} 声称 {path} 里没有 {item['absent']}，实际已经有了，请改主线")
            continue
        quote = item.get("quote")
        require(type(quote) is str and len(quote.strip()) >= 6, f"{where} 的依据须带至少六个字的原文引句")
        keys = set(item) - {"quote"}
        if keys == {"file"}:
            path = item["file"]
            require(type(path) is str and path.startswith("doc/") and ".." not in Path(path).parts
                    and (repo / path).is_file(), f"{where} 的依据文件须是 doc/ 下存在的研究记录：{path}")
            original = (repo / path).read_text(encoding="utf-8")
        elif keys == {"batch", "field"}:
            require(type(item["batch"]) is int and 1 <= item["batch"] <= EARLY, f"{where} 的批次号超出范围")
            require(item["field"] in BATCH_FIELDS, f"{where} 的批次字段未知")
            if study is None:
                continue
            original = study["batches"].get(str(item["batch"]), {}).get(item["field"])
        else:
            require(keys == {"question", "field"}, f"{where} 的依据须指向文件、早期批次或研究问题之一")
            require(item["field"] in QUESTION_FIELDS, f"{where} 的问题字段未知")
            if study is None:
                continue
            original = {q["id"]: q for q in study["groups"]}.get(item["question"], {}).get(item["field"])
        original = "\n".join(original) if type(original) is list else str(original or "")
        require(quote in original, f"{where} 的引句在来源里找不到：{quote}")


def _nodes(line: dict, data: dict, repo: Path, study: dict | None, keys: set):
    where = f"主线 {line['id']}"
    nodes = line["nodes"]
    require(type(nodes) is list and 3 <= len(nodes) <= 7, f"{where} 须有 3 至 7 个关键转折")
    place, cells = {}, set()
    for node in nodes:
        at = f"{where} 的节点 {node.get('id')}"
        require({"id", "row", "lane", "from", "kind", "short", "title", "note", "rounds", "evidence"} <= set(node)
                <= {"id", "row", "lane", "from", "kind", "short", "title", "note", "rounds", "evidence", "reading"},
                f"{at} 的字段不对")
        require(node["id"] not in place, f"{at} 重复")
        require(type(node["row"]) is int and node["row"] >= 0 and node["lane"] in (0, 1), f"{at} 的位置不对")
        require((node["row"], node["lane"]) not in cells, f"{at} 和别的节点占了同一格")
        require(node["kind"] in KINDS, f"{at} 的类型未知")
        for field in ("short", "title", "note"):
            _text(node[field], at)
        require(len(node["short"]) <= 10, f"{at} 的短标题超过十个字")
        require(all(k in keys for k in node["rounds"]), f"{at} 引用了未登记的批次")
        if "reading" in node:
            require(node["reading"] in data["readings"], f"{at} 引用了未登记的读数")
        _evidence(node["evidence"], repo, study, at)
        place[node["id"]] = node
        cells.add((node["row"], node["lane"]))
    for node in nodes:
        at = f"{where} 的节点 {node['id']}"
        require(bool(node["from"]) == (node["row"] > 0), f"{at}：除起点外都要写明从哪一步来")
        for source in node["from"]:
            require(source in place and place[source]["row"] < node["row"], f"{at} 的来路须是更靠上的节点")
            start = place[source]
            # 跨行连线沿起点那一列向下走，到目标行上方再拐过去，中间不能压过别的节点。
            require(not any((r, start["lane"]) in cells for r in range(start["row"] + 1, node["row"])),
                    f"{at} 的连线会穿过别的节点")


def _priorities(data: dict, repo: Path, ids: list):
    """科研优先级是研究 Agent 按最新证据维护的数据，不写死在页面里。

    两件事由程序盯住，免得优先级过期了还挂着：新批次登记后须复核一次（reviewedThrough）；
    P0 要突破的层级一旦记录通过，须重新排序。排什么、为什么这么排，程序不管。
    """
    plan = data["priorities"]
    require(type(plan) is dict and set(plan) == {"declared", "source", "basis", "reviewedThrough"}, "优先级说明的字段不对")
    require(re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(plan["declared"])), "优先级须写明确定日期")
    _text(plan["source"], "优先级来源"), _text(plan["basis"], "排序依据")
    latest = batches(repo / "doc" / "research")[-1]
    require(plan["reviewedThrough"] == latest,
            f"优先级复核到 {plan['reviewedThrough']}，之后又登记了批次（最新是 {latest}）。请按新证据复核优先级后更新 reviewedThrough")
    passed = {r["stage"] for r in load(repo / "doc" / "research" / "mission.json").get("reported", [])}
    require(type(data["next"]) is list and 1 <= len(data["next"]) <= 4, "下一步须为一到四条")
    order = []
    for item in data["next"]:
        require(type(item) is dict and {"line", "priority", "title", "why"} <= set(item)
                <= {"line", "priority", "goal", "title", "why"} and item["line"] in ids, "下一步须指向某条主线")
        _text(item["title"], "下一步"), _text(item["why"], "下一步")
        require(item["priority"] in PRIORITIES, f"下一步的优先级须是 {'、'.join(PRIORITIES)} 之一")
        order.append(PRIORITIES.index(item["priority"]))
        if "goal" in item:
            require(re.fullmatch(r"G[0-5]|final", str(item["goal"])), f"未知的目标层级：{item['goal']}")
        if item["priority"] == "P0":
            require("goal" in item, "P0 须写明要突破哪一级目标")
            require(item["goal"] not in passed, f"P0 目标 {item['goal']} 已记录通过，须按最新阶段重排优先级")
    require(order == sorted(order) and order[0] == 0, "下一步须从 P0 起按优先级从高到低排列")


def validate(data: dict, repo: Path = REPO, study: dict | None = None) -> dict:
    require(type(data) is dict and set(data) == TOP and data["schema"] == 1, "顶层字段或版本不对")
    require(re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(data["asOf"])), "asOf 须是归纳日期")
    _text(data["position"], "当前位置")
    source = repo / "doc" / "research"
    keys = set(known(source))
    readings = data["readings"]
    require(type(readings) is dict and readings, "没有任何读数引用")
    used = set()
    allowed = {*batches(source), "early"}
    for name, spec in readings.items():
        at = f"读数 {name}"
        require(spec.get("expect") in EXPECTS, f"{at} 须写明声称的方向")
        kind = spec.get("type")
        if kind == "pair":
            require(set(spec) == {"type", "items", "expect"} and spec["items"], f"{at} 的字段不对")
            require(all(len(i) == 3 and i[0] in allowed and i[1] != i[2] for i in spec["items"]),
                    f"{at} 的配对须写成 [批次, 实验臂, 对照臂]")
        elif kind == "cross":
            require(set(spec) == {"type", "batch", "against", "arms", "expect"} and spec["arms"], f"{at} 的字段不对")
            require(spec["batch"] in allowed and spec["against"] in allowed and spec["batch"] != spec["against"],
                    f"{at} 须比较两个不同批次")
        elif kind == "tree":
            require(set(spec) == {"type", "batch", "arm", "expect"} and spec["batch"] in allowed, f"{at} 的字段不对")
        else:
            require(kind == "sole" and set(spec) == {"type", "batch", "arm", "against", "expect"}
                    and spec["batch"] in allowed and spec["against"], f"{at} 的类型未知或字段不对")

    def use(name, where):
        require(name in readings, f"{where} 引用了未登记的读数 {name}")
        used.add(name)

    catalog = {n["id"] for n in load(source / "algorithm-map.json")["nodes"]}
    ids, filed = [], set()
    require(type(data["lines"]) is list and data["lines"], "没有任何主线")
    for line in data["lines"]:
        require({"id", "title", "question", "finding", "value", "valueText", "ladder", "headline", "assets",
                 "hypothesis", "discoveries", "next", "nextEvidence", "nodes", "outcome"} <= set(line)
                <= {"id", "title", "question", "finding", "value", "valueText", "ladder", "headline", "assets",
                    "hypothesis", "discoveries", "next", "nextEvidence", "nodes", "outcome", "caveat", "algorithms"},
                f"主线字段不对：{line.get('id')}")
        where = f"主线 {line['id']}"
        require(re.fullmatch(r"[a-z][a-z0-9-]*", line["id"]) and line["id"] not in ids, f"{where} 的编号重复或不规范")
        ids.append(line["id"])
        for field in ("title", "question", "finding", "valueText", "next"):
            _text(line[field], where)
        require(line["value"] in VALUES, f"{where} 的价值类别未知")
        outcome = line["outcome"]
        require(set(outcome) == {"state", "cause", "text"} and outcome["state"] in STATES, f"{where} 的结局未知")
        # 与 rsi/registry.py 的路线结论同一套说法：技术故障不能说明路线走不通。
        require(outcome["cause"] in STOPS if outcome["state"] in ("pause", "stop") else outcome["cause"] is None, f"{where} 的终止原因不对")
        require((outcome["state"], outcome["cause"]) != ("stop", "technical"), f"{where} 不能因技术故障终止")
        require(outcome["state"] != "works" or line["ladder"]["train"] == "yes", f"{where} 训练内没有达到，不能写走通")
        _text(outcome["text"], where)
        require(set(line["ladder"]) == set(LADDER) and all(line["ladder"][k] in v for k, v in LADDER.items()),
                f"{where} 须分别写明训练内、跨期和独立锁定的验证状态")
        require(1 <= len(line["headline"]) <= 2, f"{where} 的关键指标须为一到两项")
        for item in line["headline"]:
            require(set(item) == {"reading", "label"}, f"{where} 的关键指标字段不对")
            use(item["reading"], where)
        require(type(line["assets"]) is list and line["assets"], f"{where} 须列出可复用机制或写明暂无")
        for asset in line["assets"]:
            _text(asset, where)
        hypothesis = line["hypothesis"]
        require(hypothesis.get("verdict") in VERDICTS, f"{where} 的原假设须写明结论")
        for item in [hypothesis, *line["discoveries"]]:
            _text(item.get("text"), where)
            if "reading" in item:
                use(item["reading"], where)
            _evidence(item.get("evidence"), repo, study, f"{where} 的结论")
        require(line["discoveries"], f"{where} 须把额外发现和原假设分开写")
        if "caveat" in line:
            _text(line["caveat"].get("text"), where)
            _evidence(line["caveat"].get("evidence"), repo, study, f"{where} 的限制")
        _evidence(line["nextEvidence"], repo, study, f"{where} 的下一步")
        require(set(line.get("algorithms", [])) <= catalog, f"{where} 链接了算法地图里没有的节点")
        _nodes(line, data, repo, study, keys)
        for node in line["nodes"]:
            filed.update(node["rounds"])
            if "reading" in node:
                used.add(node["reading"])

    for item in data["findings"]:
        require(set(item) == {"line", "title", "reading", "note"} and item["line"] in ids, "重要发现须指向某条主线")
        _text(item["title"], "重要发现"), _text(item["note"], "重要发现")
        use(item["reading"], "重要发现")
    _priorities(data, repo, ids)
    require(1 <= len(data["findings"]) <= 3, "首屏的发现须为一到三条")
    # 强树对照等只在页面头部引用的读数。
    used.add("volume_tree")
    require(used >= set(readings), f"有读数没有任何地方引用：{sorted(set(readings) - used)}")

    unfiled = data["unfiled"]
    require(type(unfiled) is dict and all(k in keys and str(v).strip() for k, v in unfiled.items()),
            "unfiled 须写明批次和不纳入的原因")
    require(not filed & set(unfiled), f"同一批次既进了主线又写了不纳入：{sorted(filed & set(unfiled))}")
    missing = [k for k in known(source) if k not in filed and k not in unfiled]
    require(not missing, "这些批次还没有归纳：" + "、".join(missing)
            + "。请读它们的记录，写进某条主线，或在 unfiled 里写明原因")
    return data


def tables(public: Path) -> tuple[dict, dict, dict, list | None]:
    """公开快照里的逐种子读数。停发、未核验的批次不给读数。"""
    latest = load(public / "latest.json")
    studies = sorted(public.glob("study-*.json"))
    require(len(studies) == 1, "公开目录须恰好有一份研究摘录 study-*.json")
    study = load(studies[0])
    windows = load(SOURCE / "window-studies.json")["studies"]
    named = {"pilot": latest.get("pilot"), "bridge": latest.get("bridge"), "grouping": latest.get("grouping")}
    named.update((p["key"], info) for p, info in zip(load(SOURCE / "rounds.json"), latest.get("followups", [])))
    named.update((spec["key"], run["progress"])
                 for spec, run in zip(windows, latest.get("system", {}).get("batches", []))
                 if not spec.get("exclusion"))
    out = {}
    for key, info in named.items():
        if not info or not info.get("verified") or info.get("stop"):
            continue
        for row in info["rows"]:
            if row.get("state") == "settled" and "val_auc" in row:
                out.setdefault(key, {}).setdefault(row["arm"], {})[row["seed"]] = (row["val_auc"], row["val_ap"])
    for run in study["runs"].values():
        if run.get("exit") == 0:
            out.setdefault("early", {}).setdefault(run["arm"], {})[run["seed"]] = (run["auc"], run["ap"])
    tree = load(SOURCE / "tree-reference.json")
    return out, dict(zip(tree["seeds"], tree["scores"])), study, latest


def differences(spec: dict, table: dict, tree: dict) -> list[list[tuple]] | None:
    """每组配对一行，每行三个种子的 (ΔAUC, ΔAP)。缺任何一个读数返回 None。"""
    def arm(batch, name):
        got = table.get(batch, {}).get(name, {})
        return [got[s] for s in SEEDS] if all(s in got for s in SEEDS) else None

    def pair(left, right):
        return None if left is None or right is None else [(a[0] - b[0], a[1] - b[1]) for a, b in zip(left, right)]

    if spec["type"] == "pair":
        rows = [pair(arm(b, c), arm(b, r)) for b, c, r in spec["items"]]
    elif spec["type"] == "cross":
        rows = [pair(arm(spec["batch"], a), arm(spec["against"], a)) for a in spec["arms"]]
    elif spec["type"] == "tree":
        got = arm(spec["batch"], spec["arm"])
        rows = [None if got is None else [(v[0] - tree[s], None) for v, s in zip(got, SEEDS)]]
    else:
        rows = [pair(arm(spec["batch"], spec["arm"]), arm(spec["batch"], r)) for r in spec["against"]]
    return None if any(r is None for r in rows) else rows


def holds(expect: str, rows: list) -> bool:
    every = lambda f: all(f(d) for row in rows for d in row)
    up = lambda d: d[0] > 0 and (d[1] is None or d[1] > 0)
    down = lambda d: d[0] < 0 and (d[1] is None or d[1] < 0)
    if expect == "up":
        return every(up)
    if expect == "down":
        return every(down)
    if expect == "auc-up":
        return every(lambda d: d[0] > 0)
    if expect == "auc-down":
        return every(lambda d: d[0] < 0)
    if expect == "none-up":
        return not any(all(up(d) for d in row) for row in rows)
    return not every(up) and not every(down)


def beaten(table: dict, against) -> list[tuple[str, str]]:
    """哪些非主网实验臂在全部种子、两项指标上超过所有主网。"""
    out = []
    for batch, arms in table.items():
        if batch == "early" or not all(r in arms for r in against):
            continue
        for name, got in arms.items():
            if name in MAINS or not all(s in got and all(s in arms[r] for r in against) for s in SEEDS):
                continue
            if all(got[s][i] > arms[r][s][i] for r in against for s in SEEDS for i in (0, 1)):
                out.append((batch, name))
    return out


def check_readings(data: dict, table: dict, tree: dict) -> list[str]:
    """返回与公开读数对不上的登记。"""
    wrong = []
    for name, spec in data["readings"].items():
        rows = differences(spec, table, tree)
        if rows is None:
            wrong.append(f"{name}：公开快照里缺读数")
        elif not holds(spec["expect"], rows):
            wrong.append(f"{name}：声称 {spec['expect']}，读数不是")
        elif spec["type"] == "sole" and beaten(table, spec["against"]) != [(spec["batch"], spec["arm"])]:
            wrong.append(f"{name}：声称只有 {spec['arm']} 超过主网，现在还有别的实验臂做到了")
    return wrong


def render(viewer: str, data: dict) -> str:
    require(viewer.count(BEGIN) == 1 and viewer.count(END) == 1, "viewer.js 里的科研主线标记必须各有一处")
    head, rest = viewer.split(BEGIN)
    _, tail = rest.split(END)
    value = {k: v for k, v in data.items() if k not in ("schema", "note")}
    text = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return head + BEGIN + "const mainlineCatalog=" + text.replace("<", "\\u003c") + "\n" + END + tail


def main(argv=None):
    parser = argparse.ArgumentParser(description="校验并同步科研主线")
    parser.add_argument("--check", action="store_true", help="只核对是否已同步，不写文件")
    parser.add_argument("--public", type=Path, help="含 latest.json 和 study-*.json 的公开目录，核对读数方向")
    args = parser.parse_args(argv)
    table = tree = study = None
    if args.public:
        table, tree, study, _ = tables(args.public)
    data = validate(load(SOURCE / "mainlines.json"), study=study)
    if table is not None:
        wrong = check_readings(data, table, tree)
        require(not wrong, "登记与公开读数对不上：\n  " + "\n  ".join(wrong))
    page = SOURCE / "viewer.js"
    old = page.read_text(encoding="utf-8")
    new = render(old, data)
    if args.check:
        require(new == old, "viewer.js 里的科研主线副本已过期，请运行 python3 doc/research/mainline.py")
    else:
        if new != old:
            page.write_text(new, encoding="utf-8")
        # 04 §4。归纳一轮时顺带登记历史快照，不必另外记着。
        sys.path.insert(0, str(SOURCE))
        import snapshots
        print(snapshots.sync())
    print(f"科研主线：{len(data['lines'])} 条，{len(data['readings'])} 组读数引用"
          + ("，读数方向已核对" if table is not None else "")
          + ("，已与来源一致" if args.check else "，已同步"))


if __name__ == "__main__":
    try:
        main()
    except ValueError as error:
        sys.exit(str(error))
