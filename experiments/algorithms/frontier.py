"""04 §4。在独立开发检出预编邻域。只产出备选配方，不生成观测、派单或授权。"""
import argparse
from pathlib import Path

from rsi import guard, inquiry, overlay, research, strategies
from rsi.schema import digest, plain, read, require


def neighbors(code, study):
    """从候选及其单因素对照分别展开，不对未来输赢赋值。"""
    extended = inquiry.extend(code, study, [study["factor"]])
    for base in (study["recipe"], overlay.merge(study["recipe"], study["ablation"])):
        # 对照点不一定能作为原题候选，先扩原题，再以对照点重建合法搜索轴。
        axes = strategies.compatible_axes(code, extended, base, study["factor"])
        space = dict(extended, recipe=base, search=axes)

        def independent(rows, rng):
            return [r for r in strategies.adaptive(rows, rng)
                    if len(r["changes"]) == 1 and r["factor"] != study["factor"]]

        for row in strategies.propose(code, space, [], parent=study, limit=6,
                                      strategy="independent", policies={"independent": independent}):
            yield row["proposal"]


def compile_frontier(code, rows, out, depth=1):
    """保留原始排名。每层只沿首个假设展开，防止无依据的组合爆炸。"""
    guard.disjoint(code, out)
    require(not out.exists() and type(depth) is int and 0 <= depth <= 3,
            "04 §4：输出须为新目录，展开深度限 0 到 3")
    require(0 < len(rows) <= 8, "04 §4：需要一至八个候选")
    installed = research.installed_recipes(code)
    roots = []
    for row in rows:
        doc = row["proposal"]
        require(row.get("execution_authorized") is False and digest(doc) == row["study_sha256"]
                and doc["data"] == rows[0]["proposal"]["data"],
                "04 §4：候选摘要、权限或数据范围不符")
        roots.append(doc)
    plans = {}

    def add(doc):
        key = digest(doc)
        if key in plans:
            return
        frozen = research.compile_plan(code, doc)["frozen"]
        require(frozen["study_sha256"] == key and installed.get(key, frozen) == frozen,
                "00 §5.3：当前实现与冻结版本不一致")
        plans[key] = frozen

    for doc in roots:
        add(doc)
    point = roots[0]
    # 只预编一种独立种子组。真正复验仍须 replicate 根据实际争议、历史和种子占用选择。
    count = len(point["seeds"])
    first = max(point["seeds"]) + 1
    if first + count <= 2**32 - 1:
        add(research.register(dict(point, seeds=list(range(first, first+count))), point["variants"]))
    for _ in range(depth):
        branch = []
        for doc in neighbors(code, point):
            if digest(doc) in plans:
                continue
            add(doc)
            branch.append(doc)
        if not branch:
            break
        point = branch[0]
    out.mkdir(parents=True)
    for key, frozen in plans.items():
        if key not in installed:
            research.save_recipe(code, out, frozen)
    return [key for key in plans if key not in installed]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--depth", type=int, default=1)
    args = parser.parse_args()
    ctx = read(plain(args.context))
    require(not ctx.get("blocked"), "04 §4：停止或隔离的问题不得继续展开")
    keys = compile_frontier(Path(__file__).resolve().parents[2], ctx["candidates"], plain(args.out), args.depth)
    print("新增备选配方数", len(keys))


if __name__ == "__main__":
    main()
