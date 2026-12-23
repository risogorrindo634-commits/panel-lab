"""07§5。校验算法地图目录（algorithm-map.json），并同步进研究页的 viewer.js。

目录只登记结构、机制说明和“哪些对照算作证据”，不保存指标。节点颜色由页面在浏览器里
读已核验快照推导（viewer.js 里的 algorithm-core 段）。本脚本不算 AUC/AP，不作判定。

放在 doc/research/ 而不是 tools/：tools/ 随包交付，新增或改动其中任何 .py 都会改变代码
摘要，已冻结的研究配方随之失配（tests/test_research_frontier.py）。页面功能不该有这个副作用。

    python3 doc/research/algorithm_map.py            # 校验并同步
    python3 doc/research/algorithm_map.py --check    # 只校验并核对是否已同步

维护方法见 doc/research/algorithm-map.md。
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

SOURCE = Path(__file__).resolve().parent
if str(SOURCE.parents[1]) not in sys.path:
    sys.path.append(str(SOURCE.parents[1]))
BEGIN, END = "// <algorithm-catalog>\n", "// </algorithm-catalog>\n"
PRIORITIES = ("P0", "P1", "P2", "P3")
# 指标精度的小数。目录里只有引用历史文档的条目可以带，且必须能在原文逐字找到。
METRIC = re.compile(r"\d\.\d{4,}")
DECIMAL = re.compile(r"\d+\.\d+")
IDS = {
    "dimensions": re.compile(r"d[1-9]"),
    "routes": re.compile(r"d[1-9]\.[a-z0-9-]+"),
    "nodes": re.compile(r"d[1-9]\.[a-z0-9-]+\.[a-z0-9-]+"),
    "hypotheses": re.compile(r"H-[A-Z][0-9]"),
}
EVIDENCE = {
    "contrast": ("candidate reference label", "role"),
    "edges": ("edges label", "role invert"),
    "cross": ("batch against arms label", ""),
    "record": ("batches text doc", ""),
    "plan": ("recipe text", ""),
    "doc": ("doc lean text", ""),
    "verdict": ("factor label", ""),
}


def require(ok, reason):
    if not ok:
        raise ValueError(f"07§5 算法地图：{reason}")


def _fields(item, required, optional, where):
    required, optional = set(required.split()), set(optional.split())
    require(type(item) is dict and required <= set(item) <= required | optional,
            f"{where} 的字段不在清单内或缺少必要字段")


def _text(value, where):
    require(type(value) is str and value.strip(), f"{where} 须为非空文字")
    require(not METRIC.search(value), f"{where} 含指标数值，指标只能来自已核验快照：{value}")


def _texts(values, where):
    require(type(values) is list and values, f"{where} 须为非空列表")
    for value in values:
        _text(value, where)


def _path(repo, value, where):
    require(type(value) is str and value and not value.startswith("/") and ".." not in Path(value).parts,
            f"{where} 须为仓库内相对路径")
    require((repo / value).is_file(), f"{where} 指向的文件不存在：{value}")


def _registry(source, read):
    """可引用的实验臂与批次，只取自已登记的研究清单。"""
    from tools import research_pages as pages
    rounds = json.loads(read(source / "rounds.json"))
    windows = json.loads(read(source / "window-studies.json"))
    arms = {*pages.PILOT_ARMS, *pages.BRIDGE_ARMS, *pages.GROUPING_ARMS}
    for plan in [*rounds, *windows.get("designs", [])]:
        arms.update(row[0] for row in plan["design"])
    batches = ["pilot", "bridge", "grouping", *(p["key"] for p in rounds), *(s["key"] for s in windows["studies"])]
    return arms, set(batches), pages.FACTORS


class _Check:
    def __init__(self, repo, arms, batches, factors, edges, refs):
        self.repo, self.arms, self.batches, self.factors = repo, arms, batches, factors
        self.edges, self.refs = edges, refs

    def evidence(self, item, where):
        require(type(item) is dict and item.get("type") in EVIDENCE, f"{where} 的证据类型未知")
        kind = item["type"]
        required, optional = EVIDENCE[kind]
        _fields(item, "type " + required, optional, where)
        require(item.get("role", "primary") in ("primary", "context"), f"{where} 的证据角色未知")
        if "label" in item:
            _text(item["label"], where)
        if kind == "contrast":
            for key in ("candidate", "reference"):
                require(item[key] in self.arms, f"{where} 引用了未登记的实验臂 {item[key]}")
            require(item["candidate"] != item["reference"], f"{where} 不能拿实验臂和自己配对")
        elif kind == "cross":
            require(item["batch"] in self.batches and item["against"] in self.batches, f"{where} 引用了未登记批次")
            require(item["arms"] and set(item["arms"]) <= self.arms, f"{where} 引用了未登记的实验臂")
        elif kind == "edges":
            require(type(item["edges"]) is list and item["edges"], f"{where} 须列出对照边")
            require(type(item.get("invert", False)) is bool, f"{where} 的 invert 须为布尔值")
            if self.edges is not None:
                missing = set(item["edges"]) - self.edges
                require(not missing, f"{where} 引用了摘录里没有的对照边 {sorted(missing)}")
        elif kind == "record":
            require(item["batches"] and all(type(b) is str and b.isdigit() for b in item["batches"]),
                    f"{where} 须写明站点批次号")
            _text(item["text"], where)
            _path(self.repo, item["doc"], where)
        elif kind == "plan":
            require(item["recipe"].startswith("recipes/"), f"{where} 的预登记须指向 recipes/")
            _path(self.repo, item["recipe"], where)
            _text(item["text"], where)
        elif kind == "doc":
            require(item["lean"] in ("positive", "negative"), f"{where} 的倾向只能是 positive 或 negative")
            _path(self.repo, item["doc"], where)
            require(type(item["text"]) is str and item["text"].strip(), f"{where} 缺少说明")
            original = (self.repo / item["doc"]).read_text(encoding="utf-8")
            for number in DECIMAL.findall(item["text"]):
                require(number in original, f"{where} 引用的数值 {number} 在 {item['doc']} 里找不到")
        else:
            require(item["factor"] in self.factors, f"{where} 引用了未登记的正式问题")

    def item(self, entry, where, goals):
        require(set(entry.get("goals", [])) <= goals, f"{where} 的目标层级未登记")
        require(set(entry.get("refs", [])) <= self.refs, f"{where} 引用了文献库里没有的条目")
        for path in [*entry.get("code", []), *entry.get("docs", [])]:
            _path(self.repo, path, where)
        for evidence in entry.get("evidence", []):
            self.evidence(evidence, where)


def validate(catalog, source=SOURCE, *, study=None, read=Path.read_bytes):
    """逐项核对目录。任何一条不合规就拒绝构建。"""
    source = Path(source).resolve()
    repo = source.parents[1]
    _fields(catalog, "schema report surveyed anchor goals dimensions routes nodes hypotheses roadmap ladder diagnosis batches refs",
            "", "目录顶层")
    require(catalog["schema"] == 1, "目录版本未知")
    _path(repo, catalog["report"], "report")
    require(type(catalog["anchor"]) is int and catalog["anchor"] > 0, "默认评测周无效")

    seen = set()
    for section, pattern in IDS.items():
        require(type(catalog[section]) is list and catalog[section], f"{section} 不能为空")
        for entry in catalog[section]:
            key = entry.get("id") if type(entry) is dict else None
            require(type(key) is str and pattern.fullmatch(key), f"{section} 的编号不合规：{key}")
            require(key not in seen, f"编号重复：{key}")
            seen.add(key)

    goals = set()
    for row in catalog["goals"]:
        require(type(row) is list and len(row) == 3, "目标层级须为 [编号, 名称, 判据]")
        goals.add(row[0])

    refs = catalog["refs"]
    for key, row in refs.items():
        require(type(row) is list and len(row) == 3 and all(type(x) is str and x for x in row), f"文献 {key} 格式错误")
        require(row[2].startswith("https://"), f"文献 {key} 须用 https 链接")

    arms, batches, factors = _registry(source, read)
    edges = None
    if study and study.get("groups"):
        edges = {e["id"] for g in study["groups"] for e in g["edges"]}
    check = _Check(repo, arms, batches, factors, edges, set(refs))

    dimensions = {d["id"] for d in catalog["dimensions"]}
    for entry in catalog["dimensions"]:
        _fields(entry, "id name short summary assets proven avoid gaps", "", entry["id"])
        for key in ("name", "short", "summary", "assets", "proven", "avoid", "gaps"):
            _text(entry[key], f"{entry['id']}.{key}")

    routes = {}
    for entry in catalog["routes"]:
        _fields(entry, "id dim name works idea pros cons innovation refs", "lum extra", entry["id"])
        require(entry["dim"] == entry["id"].split(".")[0] and entry["dim"] in dimensions, f"{entry['id']} 的维度不符")
        for key in ("name", "works", "idea", "pros", "cons", "innovation"):
            _text(entry[key], f"{entry['id']}.{key}")
        require(entry.get("lum", 1) in (1, 2, 3, 4, 5), f"{entry['id']} 的 LUM 通用性须为 1–5")
        check.item(entry, entry["id"], goals)
        routes[entry["id"]] = 0

    nodes = set()
    for entry in catalog["nodes"]:
        key = entry["id"]
        _fields(entry, "id route name summary goals", "code refs evidence notes next gap docs", key)
        require(entry["route"] in routes and key.startswith(entry["route"] + "."), f"{key} 的路线不存在或与编号不符")
        _text(entry["name"], key)
        _text(entry["summary"], key)
        for field in ("notes", "next"):
            if field in entry:
                _texts(entry[field], f"{key}.{field}")
        require(entry.get("gap", 1) in (1, 2, 3), f"{key} 的空白价值须为 1–3")
        check.item(entry, key, goals)
        routes[entry["route"]] += 1
        nodes.add(key)
    empty = [k for k, n in routes.items() if not n]
    require(not empty, f"路线下没有任何节点：{empty}")

    for entry in catalog["hypotheses"]:
        key = entry["id"]
        _fields(entry, "id dim name short priority value goals mechanism basis ablation falsify lum links refs",
                "evidence", key)
        require(entry["dim"] in dimensions and entry["priority"] in PRIORITIES, f"{key} 的维度或优先级无效")
        require(set(entry["value"]) == {"research", "novelty", "cheap", "lum"}
                and all(v in (1, 2, 3, 4, 5) for v in entry["value"].values()), f"{key} 的评分须为 1–5")
        for field in ("name", "short", "basis", "lum"):
            _text(entry[field], f"{key}.{field}")
        _texts(entry["mechanism"], f"{key}.mechanism")
        # 消融与证伪里写的是预先约定的判据阈值，不是读数，只要求非空。
        for field in ("ablation", "falsify"):
            require(type(entry[field]) is str and entry[field].strip(), f"{key}.{field} 须为非空文字")
        require(entry["links"] and set(entry["links"]) <= nodes, f"{key} 关联了不存在的节点")
        check.item(entry, key, goals)

    hypotheses = {h["id"] for h in catalog["hypotheses"]}
    for row in catalog["roadmap"]:
        require(type(row) is list and len(row) == 5 and row[0] in PRIORITIES, "路线图须为 [阶段, 标题, 聚焦, 产出, 假设]")
        for value in row[1:4]:
            _text(value, "路线图")
        require(row[4] and set(row[4]) <= hypotheses, f"路线图引用了不存在的假设：{row[4]}")
    for row in catalog["ladder"]:
        require(type(row) is list and len(row) == 3, "目标阶梯须为 [层级, 突破机制, 可行性]")
        for value in row:
            _text(value, "目标阶梯")

    for row in catalog["diagnosis"]:
        require(type(row) is list and len(row) == 3, "归因层须为 [标题, 说明, 节点]")
        _text(row[0], "归因标题")
        _text(row[1], "归因说明")
        require(set(row[2]) <= nodes, f"归因引用了不存在的节点：{row[2]}")

    for key, row in catalog["batches"].items():
        require(key in batches, f"批次 {key} 未登记")
        _fields(row, "doc", "title route", f"批次 {key}")
        _path(repo, row["doc"], f"批次 {key}")
    return catalog


def embed(catalog) -> str:
    """可以直接写进脚本的单行 JSON。尖括号与 & 一律转义，避免夹带标签。"""
    text = json.dumps(catalog, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":"))
    for raw, safe in (("<", "\\u003c"), (">", "\\u003e"), ("&", "\\u0026"), ("\u2028", "\\u2028"), ("\u2029", "\\u2029")):
        text = text.replace(raw, safe)
    return text


def render(viewer: str, catalog) -> str:
    """把目录放进 viewer.js 的标记段，其余内容原样保留。"""
    require(viewer.count(BEGIN) == 1 and viewer.count(END) == 1, "viewer.js 里的目录标记必须各有一处")
    head, rest = viewer.split(BEGIN)
    _, tail = rest.split(END)
    return head + BEGIN + "const algorithmCatalog=" + embed(catalog) + "\n" + END + tail


def load(source=SOURCE, *, study=None):
    from tools.research_pages import _unique
    catalog = json.loads((Path(source) / "algorithm-map.json").read_bytes(), object_pairs_hook=_unique)
    return validate(catalog, source, study=study)


def main(argv=None):
    parser = argparse.ArgumentParser(description="校验算法地图目录并同步进 viewer.js")
    parser.add_argument("--check", action="store_true", help="只校验并核对是否已同步，不写文件")
    parser.add_argument("--study", type=Path, help="公开研究摘录 study-*.json，给了就核对早期对照边编号")
    args = parser.parse_args(argv)
    try:
        catalog = load(study=json.loads(args.study.read_bytes()) if args.study else None)
        page = SOURCE / "viewer.js"
        old = page.read_bytes().decode()
        new = render(old, catalog)
        if args.check:
            require(new == old, "viewer.js 里的目录副本已过期，请运行 python3 doc/research/algorithm_map.py")
        elif new != old:
            page.write_bytes(new.encode())
    except (OSError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1
    print(f"目录合规：{len(catalog['dimensions'])} 个维度、{len(catalog['routes'])} 条路线、"
          f"{len(catalog['nodes'])} 个节点、{len(catalog['hypotheses'])} 个假设、{len(catalog['refs'])} 条文献")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
