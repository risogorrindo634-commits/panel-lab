"""07§5.4。把数据集目录和研究路线的历史归类抄进 viewer.js，页面不另写一份。

- datasets.json：数据集名称、任务定义和注意事项。新增数据集只改它。
- registry-history.json 的 routes：历史问题按改动因素归入哪条路线。主机登记接管前，页面按同一规则临时归类。

放在 doc/research/ 的理由同 mainline.py：tools/ 随包交付，改它会让已冻结的研究配方失配。

    python3 doc/research/catalogs.py            # 校验并同步
    python3 doc/research/catalogs.py --check    # 只核对是否已同步
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

SOURCE = Path(__file__).resolve().parent
BEGIN, END = "// <page-catalogs>\n", "// </page-catalogs>\n"
FIELDS = {"key", "name", "about", "task", "action", "rule", "features", "source", "tasks", "caveat"}
#: 目录只写定义。成绩一律由页面从已核验读数取，写进这里会过期而没人发现。
SCORE = re.compile(r"\d\.\d{3}")


def require(ok, reason):
    if not ok:
        raise ValueError(f"07§5 页面目录：{reason}")


def _text(value, where):
    require(type(value) is str and value.strip(), f"{where} 须是非空文字")
    require(not SCORE.search(value), f"{where} 里写了指标数值")


def validate(data):
    require(set(data) == {"schema", "note", "main", "datasets"} and data["schema"] == 1, "数据集目录字段不对")
    keys, names = [], []
    for d in data["datasets"]:
        where = f"数据集 {d.get('key')}"
        require(set(d) == FIELDS, f"{where} 的字段须为 {sorted(FIELDS)}")
        require(type(d["key"]) is str and re.fullmatch(r"[a-z][a-z0-9_]*", d["key"]), f"{where} 的编号不规范")
        for key in ("name", "about", "action", "rule", "features", "source"):
            _text(d[key], where)
        require(type(d["tasks"]) is dict and d["task"] in d["tasks"], f"{where} 的主任务没有定义")
        for text in d["tasks"].values():
            _text(text, where)
        if d["caveat"] is not None:
            require(set(d["caveat"]) == {"title", "text", "link", "label"} and d["caveat"]["link"].startswith("https://"),
                    f"{where} 的注意事项须写标题、说明和出处")
            _text(d["caveat"]["title"], where)
            _text(d["caveat"]["text"], where)
        keys.append(d["key"])
        names.append(d["name"])
    require(len(set(keys)) == len(keys) and len(set(names)) == len(names), "数据集重复")
    require(data["main"] in keys, "主数据集不在目录里")
    return data


def render(viewer, data, seeds):
    require(viewer.count(BEGIN) == 1 and viewer.count(END) == 1, "viewer.js 里的页面目录标记必须各有一处")
    head, rest = viewer.split(BEGIN)
    _, tail = rest.split(END)
    dump = lambda value: json.dumps(value, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    return (head + BEGIN + "const datasetCatalog=" + dump({k: data[k] for k in ("main", "datasets")})
            + "\nconst routeSeeds=" + dump(seeds) + "\n" + END + tail)


def main(argv=None):
    parser = argparse.ArgumentParser(description="校验并同步页面目录")
    parser.add_argument("--check", action="store_true", help="只核对是否已同步，不写文件")
    args = parser.parse_args(argv)
    load = lambda name: json.loads((SOURCE / name).read_text(encoding="utf-8"))
    data = validate(load("datasets.json"))
    page = SOURCE / "viewer.js"
    old = page.read_text(encoding="utf-8")
    new = render(old, data, load("registry-history.json")["routes"])
    if args.check:
        require(new == old, "viewer.js 里的页面目录已过期，请运行 python3 doc/research/catalogs.py")
    elif new != old:
        page.write_text(new, encoding="utf-8")
    print(f"数据集 {len(data['datasets'])} 个" + ("，已与来源一致" if args.check else "，已同步"))


if __name__ == "__main__":
    try:
        main()
    except ValueError as error:
        sys.exit(str(error))
