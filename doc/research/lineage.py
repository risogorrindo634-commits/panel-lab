"""07§5。校验研究路径的演进关系登记（lineage.json），并同步进研究页的 viewer.js。

登记只写“谁从谁演进、凭哪句原文”，不写指标、不打分。引句须在来源里逐字存在：
手记和设计页直接在仓库里核对；早期探索的批次登记不在仓库里，带 --study 时按研究摘录核对，
页面读到快照后还会再核一遍，找不到原句的边不画、不进路径。
研究引用、历史对照复用和技术续跑由页面从研究登记自动识别，不允许写进这里冒充演进。

放在 doc/research/ 而不是 tools/：tools/ 随包交付，改它会让已冻结的研究配方失配。

    python3 doc/research/lineage.py                      # 校验并同步
    python3 doc/research/lineage.py --check              # 只校验并核对是否已同步
    python3 doc/research/lineage.py --check --study PATH # 连早期探索的引句一起核对
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

SOURCE = Path(__file__).resolve().parent
REPO = SOURCE.parents[1]
BEGIN, END = "// <lineage-catalog>\n", "// </lineage-catalog>\n"
# 能写进登记的演进关系。页面里同名的中文说明见 viewer.js 的 lineage-core 段。
TYPES = ("inherit", "improve", "combine", "ablation", "retest", "replicate", "pivot", "inspire")
EARLY = 22
EARLY_ID = re.compile(r"early:([1-9][0-9]?)")
BATCH_FIELDS = ("title", "design", "reading", "explanation")
QUESTION_FIELDS = ("title", "finding")


def require(ok, reason):
    if not ok:
        raise ValueError(f"07§5 研究路径：{reason}")


def rounds(source: Path = SOURCE) -> list[str]:
    """已登记研究轮次的键，按登记先后排列。"""
    plans = json.loads((source / "rounds.json").read_text(encoding="utf-8"))
    windows = json.loads((source / "window-studies.json").read_text(encoding="utf-8"))
    return ["pilot", "bridge", "grouping", *(p["key"] for p in plans), *(s["key"] for s in windows["studies"])]


def _quote_source(repo: Path, evidence: dict, study: dict | None, where: str):
    """返回引句应当出现的原文；早期记录在没有研究摘录时返回 None。"""
    require(type(evidence) is dict, f"{where} 的依据须为对象")
    quote = evidence.get("quote")
    require(type(quote) is str and len(quote.strip()) >= 6, f"{where} 的依据须带至少六个字的原文引句")
    keys = set(evidence) - {"quote"}
    if keys == {"file"}:
        path = evidence["file"]
        require(type(path) is str and path.startswith("doc/") and ".." not in Path(path).parts,
                f"{where} 的依据文件须是 doc/ 下的研究记录")
        require((repo / path).is_file(), f"{where} 指向的文件不存在：{path}")
        return (repo / path).read_text(encoding="utf-8")
    if keys == {"batch", "field"}:
        require(type(evidence["batch"]) is int and 1 <= evidence["batch"] <= EARLY, f"{where} 的批次号超出范围")
        require(evidence["field"] in BATCH_FIELDS, f"{where} 的批次字段未知")
        if study is None:
            return None
        value = study["batches"].get(str(evidence["batch"]), {}).get(evidence["field"])
    else:
        require(keys == {"question", "field"}, f"{where} 的依据须指向文件、早期批次或研究问题之一")
        require(evidence["field"] in QUESTION_FIELDS, f"{where} 的问题字段未知")
        if study is None:
            return None
        value = {q["id"]: q for q in study["groups"]}.get(evidence["question"], {}).get(evidence["field"])
    return "\n".join(value) if type(value) is list else str(value or "")


def validate(data: dict, repo: Path = REPO, study: dict | None = None) -> dict:
    require(type(data) is dict and set(data) == {"schema", "note", "lanes", "edges"} and data["schema"] == 1,
            "lineage.json 的顶层字段须为 schema、note、lanes、edges")
    order = rounds(repo / "doc" / "research")
    early = []
    for lane in data["lanes"]:
        require(set(lane) == {"key", "title", "batches"} and lane["title"].strip(), "早期泳道须写明 key、title、batches")
        early += lane["batches"]
    require(sorted(early) == list(range(1, EARLY + 1)), "早期批次须在泳道里各出现一次")

    def place(node, where):
        match = EARLY_ID.fullmatch(node) if type(node) is str else None
        if match:
            require(1 <= int(match[1]) <= EARLY, f"{where} 的早期批次超出范围：{node}")
            return (0, int(match[1]))
        require(node in order, f"{where} 引用了未登记的实验 {node}")
        return (1, order.index(node))

    seen = set()
    require(type(data["edges"]) is list and data["edges"], "没有任何演进关系")
    for edge in data["edges"]:
        require(type(edge) is dict and {"from", "to", "type", "evidence"} <= set(edge)
                <= {"from", "to", "type", "evidence", "mechanism"}, f"演进关系的字段不对：{edge}")
        where = f"{edge['from']} → {edge['to']}"
        require(edge["type"] in TYPES,
                f"{where} 的关系类型 {edge['type']} 不能登记；引用、对照复用和技术续跑只由研究登记自动识别")
        start, end = place(edge["from"], where), place(edge["to"], where)
        # 演进只能朝后。这条同时排除自环和环路。它不是推断依据：没有引句仍然不成立。
        require(start < end, f"{where} 指向更早或同一个实验")
        key = (edge["from"], edge["to"], edge["type"])
        require(key not in seen, f"{where} 的 {edge['type']} 关系重复登记")
        seen.add(key)
        if edge["type"] in ("inherit", "improve", "combine", "ablation"):
            require(type(edge.get("mechanism")) is str and edge["mechanism"].strip(), f"{where} 须写明传下去的机制")
        require(type(edge["evidence"]) is list and edge["evidence"], f"{where} 没有依据")
        for item in edge["evidence"]:
            original = _quote_source(repo, item, study, where)
            require(original is None or item["quote"] in original, f"{where} 的引句在来源里找不到：{item['quote']}")
    return data


def unlinked(data: dict, repo: Path = REPO) -> list[str]:
    """除首轮外，没有任何已登记演进来路的轮次。只提示维护者，不算错误：记录里可能确实没写。"""
    targets = {e["to"] for e in data["edges"]}
    return [key for key in rounds(repo / "doc" / "research")[1:] if key not in targets]


def render(viewer: str, value: dict) -> str:
    require(viewer.count(BEGIN) == 1 and viewer.count(END) == 1, "viewer.js 里的研究路径标记必须各有一处")
    head, rest = viewer.split(BEGIN)
    _, tail = rest.split(END)
    text = json.dumps({"lanes": value["lanes"], "edges": value["edges"]}, ensure_ascii=False, separators=(",", ":"))
    return head + BEGIN + "const lineageCatalog=" + text.replace("<", "\\u003c") + "\n" + END + tail


def main(argv=None):
    parser = argparse.ArgumentParser(description="校验并同步研究路径的演进关系")
    parser.add_argument("--check", action="store_true", help="只核对是否已同步，不写文件")
    parser.add_argument("--study", type=Path, help="研究摘录 study-*.json，用来核对早期探索的引句")
    args = parser.parse_args(argv)
    study = json.loads(args.study.read_text(encoding="utf-8")) if args.study else None
    data = validate(json.loads((SOURCE / "lineage.json").read_text(encoding="utf-8")), study=study)
    page = SOURCE / "viewer.js"
    old = page.read_text(encoding="utf-8")
    new = render(old, data)
    if args.check:
        require(new == old, "viewer.js 里的研究路径副本已过期，请运行 python3 doc/research/lineage.py")
    elif new != old:
        page.write_text(new, encoding="utf-8")
    print(f"研究路径：{len(data['edges'])} 条演进关系" + ("，已与来源一致" if args.check else "，已同步"))
    missing = unlinked(data)
    if missing:
        print("还没有登记演进来路的轮次（原记录没写、或只是容量核对时可以留空）：" + "、".join(missing))


if __name__ == "__main__":
    try:
        main()
    except ValueError as error:
        sys.exit(str(error))
