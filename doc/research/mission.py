"""07§5、04§4。首页与评测页用的目标阶梯和项目声明，从仓库里的权威来源抄进 viewer.js。

数值和口径只认来源：阶梯与重点层级取自 rsi/goals.py（只读语法树，不导入执行），长期挑战口径摘自
契约 04 §3，科研愿景摘自 README。愿景宣言和阶段名称仓库里没有别处可读，登记在 mission.json 并写明来源。
达成状态不在这里，由页面按本页已核验快照推导。放在 doc/research/ 的理由同 algorithm_map.py。

    python3 doc/research/mission.py            # 同步
    python3 doc/research/mission.py --check    # 只核对是否已同步
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from pathlib import Path

SOURCE = Path(__file__).resolve().parent
REPO = SOURCE.parents[1]
BEGIN, END = "// <mission-catalog>\n", "// </mission-catalog>\n"
CHALLENGE = re.compile(r"每个判定期和独立锁定期均须通过，且每一期对两棵树各自的种子平均 ΔAUC 都严格大于 (\d\.\d+)。")


def require(ok, reason):
    if not ok:
        raise ValueError(f"07§5 目标阶梯：{reason}")


def goals(source: str) -> tuple[list[dict], str]:
    """从 rsi/goals.py 的源码里读出 STAGES 和 FOCUS。"""
    found = {}
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            found[node.targets[0].id] = node.value
    require("STAGES" in found and "FOCUS" in found, "rsi/goals.py 里没有 STAGES 或 FOCUS")
    names = ("key", "reference", "threshold", "strict", "formal", "note")
    stages = []
    for call in found["STAGES"].elts:
        require(isinstance(call, ast.Call) and len(call.args) == len(names), "STAGES 的写法变了，请更新本脚本")
        stages.append(dict(zip(names, (ast.literal_eval(a) for a in call.args))))
    focus = ast.literal_eval(found["FOCUS"])
    require(focus in {s["key"] for s in stages}, f"FOCUS={focus} 不在阶梯里")
    return stages, focus


def catalog(repo: Path = REPO) -> dict:
    declared = json.loads((SOURCE / "mission.json").read_text(encoding="utf-8"))
    for key in ("vision", "stage", "declared", "source"):
        require(type(declared.get(key)) is str and declared[key].strip(), f"mission.json 缺少 {key}")
    pretraining = declared.get("pretraining", {})
    contrasts = pretraining.get("contrasts")
    require(type(pretraining.get("name")) is str and contrasts and all(
        len(row) == 3 and all(type(v) is str and v for v in row) and row[1].startswith("pwm_next_random")
        for row in contrasts), "预训练对照须写成 [候选, 匹配随机初始化, 名称]")
    stages, focus = goals((repo / "rsi" / "goals.py").read_text(encoding="utf-8"))
    # 读数还没进公开快照的通过记录。页面单独标“记录已过、待核对”，不参与达成层级的计算。
    reported = declared.get("reported", [])
    for row in reported:
        require(set(row) == {"stage", "batches", "text", "limit", "records", "declared"}
                and row["stage"] in {s["key"] for s in stages if not s["formal"]}
                and all(type(row[k]) is str and row[k].strip() for k in ("batches", "text", "limit", "declared"))
                and row["records"] and all(type(n) is int and n > 0 for n in row["records"]),
                "通过记录须写明开发层级、批次、结论、限制、记录它的 PR 号和日期")
    contract = (repo / "contracts" / "04_research_contract.md").read_text(encoding="utf-8")
    challenge = CHALLENGE.search(contract)
    require(challenge, "契约 04 §3 里找不到挑战口径原句")
    aim = re.search(r"^\*\*科研愿景\*\*\s*(.+)$", (repo / "README.md").read_text(encoding="utf-8"), re.M)
    require(aim, "README 里找不到科研愿景")
    require(float(challenge[1]) == next(s for s in stages if s["key"] == "final")["threshold"],
            "契约与 rsi/goals.py 的长期门槛不一致")
    return dict(vision=declared["vision"], stage=declared["stage"], declared=declared["declared"],
                source=declared["source"], aim=aim[1].strip(),
                challenge=dict(sentence=challenge[0], threshold=float(challenge[1])),
                stages=stages, focus=focus, pretraining=pretraining, reported=reported)


def render(viewer: str, value: dict) -> str:
    require(viewer.count(BEGIN) == 1 and viewer.count(END) == 1, "viewer.js 里的目标标记必须各有一处")
    head, rest = viewer.split(BEGIN)
    _, tail = rest.split(END)
    text = json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    require("</" not in text and "//" not in text, "抄录内容含有会破坏脚本的字符")
    return head + BEGIN + "const missionCatalog=" + text + "\n" + END + tail


def main(argv=None):
    parser = argparse.ArgumentParser(description="同步首页目标阶梯到 viewer.js")
    parser.add_argument("--check", action="store_true", help="只核对是否已同步，不写文件")
    args = parser.parse_args(argv)
    page = SOURCE / "viewer.js"
    old = page.read_text(encoding="utf-8")
    new = render(old, catalog())
    if args.check:
        require(new == old, "viewer.js 里的目标副本已过期，请运行 python3 doc/research/mission.py")
    elif new != old:
        page.write_text(new, encoding="utf-8")
    print("目标阶梯与来源一致" if args.check else "已同步目标阶梯")


if __name__ == "__main__":
    try:
        main()
    except ValueError as error:
        sys.exit(str(error))
