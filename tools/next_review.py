"""04 §4、07 §5.4。单独复盘一批 NEXT 的配方差距，并在目标版本预检一个因素。

只读已发布且逐项核验的留出标量。额外比较是事后诊断，不改原问题、研究记忆、
选窗或判定。预检调用普通算法目录，不向执行服务提交任务。
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from rsi import guard, native_rounds, native_windows, pairing, pwm_pilot as pilot
from rsi.schema import digest, plain, read, require
from tools import research_memory, system_monitor, window_health, window_recall


def rate_design(code):
    """04 §4。只导出算法名称和事前比较，不能据此登记批次或发布结果。"""
    proposal = pilot.next_rate_proposal(code / "recipes")
    labels = {"joint_E": ("E", "主力单网"), "joint_J": ("J", "工作对照"),
              pilot.NEXT_MAIN: ("NJ", "从零监督，提供学习率参照"),
              pilot.FULL: ("NX", "预训练并保留解冻辅助，原学习率"),
              pilot.INITIALIZED: ("NI", "预训练并关闭解冻辅助，原学习率"),
              pilot.RANDOM: ("NR", "随机初始化，匹配冻结与原学习率"),
              pilot.RATE_FULL: ("LX", "完整预训练方案，只提高微调学习率"),
              pilot.RATE_INITIALIZED: ("LI", "关闭解冻辅助，只提高微调学习率"),
              pilot.RATE_RANDOM: ("LR", "随机初始化，只提高微调学习率")}
    names = proposal["classes"]
    return dict(key="next_rate", primary=proposal["goal"]["primary"],
                design=[[arm, *labels[arm]] for arm in names["order"]],
                contrasts=[[labels[arm][0] for arm in pair] for pair in names["contrasts"].values()])


def _paired(plan, run):
    """先在同一种子内拆开配方、初始化和辅助项。恒等式不说明三个因素彼此独立。"""
    seeds = plan["goal"]["seeds"]
    rows = {(row["arm"], row["seed"]): row for row in run["rows"]}
    require(len(rows) == len(run["rows"]) and set(rows) == {
        (name, seed) for name in plan["pair"] for seed in seeds
    }, "04 §4：NEXT 留出结果必须完整配对")
    extra = dict(random_recipe=[pilot.RANDOM, pilot.NEXT_MAIN])
    contrasts = dict(plan["classes"]["contrasts"], **extra)
    differences = pairing.paired(rows, contrasts, seeds)
    steps = ("random_recipe", "initialization", "auxiliary")
    for metric in ("val_auc", "val_ap"):
        for values in zip(*(differences[k][metric]["per_seed"] for k in (*steps, "original")), strict=True):
            require(math.isclose(math.fsum(values[:3]), values[3], rel_tol=0, abs_tol=1e-14),
                    "04 §4：配对路径与登记的整体比较不一致")
    # 只有两组比较的每个种子、两项指标均落后，才提出配方检查。不能用均值盖住反例。
    screen = all(v < 0 for name in ("random_recipe", "original") for metric in ("val_auc", "val_ap")
                 for v in differences[name][metric]["per_seed"])
    return dict(exploratory=extra, paired={name: differences[name] for name in (*steps, "original")},
                check_schedule=screen)


def _rate_plan(code, plan, rows):
    """只取原监督对照的学习率。三对单因素试验保留各自的初始化、首轮冻结和历史目标。"""
    source = guard.code_digest(code)
    task = plan["goal"]["task"]
    actual = native_windows._inspect(code, task, plan["pair"])
    grids, keys = native_windows._next_grids(plan, actual, code, source)
    checks = native_windows.matched_rates(code, task, actual, grids, keys, source)
    require(guard.code_digest(code) == source, "00 §5.1：预检时目标版本发生变化")
    # 同一实验内重跑所有原对照。三项干预只多算新配方，不把各自的起点重复计费。
    cost = math.fsum(r["card_hours"] * (2 if r["arm"] in checks else 1) for r in rows)
    return dict(factor="finetune.lr", reference=pilot.NEXT_MAIN, grids=checks,
                hypothesis="在首轮冻结和优化器分组不变时，较低的微调学习率同时限制了随机初始化和预训练方案。",
                falsification="提高学习率后，NX 或 NR 任一个种子的留出 AUC 或 AP 未提高，停止按共同瓶颈解释。",
                primary=pilot.FULL, trigger="exploratory", test_queries=0,
                unchanged=[k for k in plan["pair"] if k not in checks],
                trials=(len(plan["pair"]) + len(checks)) * len(plan["goal"]["seeds"]),
                estimated_card_hours=cost, execution_authorized=False)


def _rate_lineage(code, spec, scope, evidence):
    """07 §5.4。复算父问题及新图，只输出摘要，范围原件及两份输入标识不进入公开解释。"""
    require(evidence is not None and spec["proposal"] == pilot.RATE_PARENT,
            "04 §4：诊断没有触发或原问题不属于本次配对研究")
    native_windows._scope(scope)
    parent = pilot.for_training_windows(pilot.next_full_proposal(code / "recipes"), scope)
    require(digest(parent) == spec["proposal"], "04 §4：登记问题与原配方、输入或人群不一致")
    study, = native_rounds.campaign([dict(code=str(code), scope=scope)], automatic=True)["rounds"]
    card = study["card"]
    require(card["primary"] == pilot.RATE_FULL and len(card["tasks"]) == evidence["trials"]
            and card["proposal_sha256"] != spec["proposal"] and not card["execution_authorized"],
            "04 §4：原生研究图与配对问题不一致")
    for name, original in pilot.RATE_PAIRS.items():
        pair = [card["arms"][n]["candidate_sha256"] for n in (original, name)]
        require(pair == list(evidence["grids"][original]["arms"]),
                "03 §5.1：原生提案与留出反馈生成的候选不一致")
    return dict(parent=spec["proposal"], audit=spec["audit"], source=card["source"],
                proposal=card["proposal_sha256"], card=digest(card), primary=card["primary"],
                hypothesis=study["hypothesis"], falsification=study["falsification"],
                trials=len(card["tasks"]), execution_authorized=False, test_queries=0)


def review(code, publication, key, *, prepare=False, rate_scope=None):
    """旧窗只按原版本单列。预检另用当前代码，不接收任意结果行或推理向量。"""
    source = code / "doc" / "research"
    catalog, batches = research_memory.checked_windows(source, publication, code)
    require(catalog is not None and key in window_health.checked(source, catalog),
            "07 §5.4：缺少该窗的登记或配方绑定")
    index = next(i for i, s in enumerate(catalog["studies"]) if s["key"] == key)
    spec = catalog["studies"][index]
    require(spec["design"] == "next_full" and not spec.get("exclusion") and index < len(batches),
            "04 §4：只能复盘已登记且未排除的 NEXT 两阶段批次")
    run = batches[index]["progress"]
    require(run["study"] == spec["study"] and run["verified"] and not run["stop"]
            and not run["predictions"] and not run["queries"] and system_monitor.audit(run["rows"]) == spec["audit"],
            "04 §4：缺少整批核验结果，不能用在途、失败或未绑定的记录作诊断")
    scope = window_health._context(catalog, index)
    plan = window_recall._proposal(code, scope, spec["design"])
    window_recall.training_protocol(code, plan, spec["version"])
    result = _paired(plan, run)
    proposal = _rate_plan(code, plan, run["rows"]) if (prepare or rate_scope is not None) and result["check_schedule"] else None
    if rate_scope is not None:
        result["lineage"] = _rate_lineage(code, spec, rate_scope, proposal)
    return dict(key=key, version=spec["version"], scope=scope, audit=spec["audit"], study=spec["study"],
                seeds=plan["goal"]["seeds"], **result, proposal=proposal, execution_authorized=False,
                registrable=False, promoted=False, test_queries=0)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code", type=Path, required=True)
    parser.add_argument("--publication", type=Path, required=True, help="公开看板的完整快照")
    parser.add_argument("--key", required=True, help="单个独立批次的公开编号")
    parser.add_argument("--prepare", action="store_true", help="命中诊断条件才展开单因素配方草案")
    parser.add_argument("--rate-scope", type=Path, help="从原训练范围复算配对实验卡，核对父问题与新候选")
    args = parser.parse_args(argv)
    try:
        scope = read(plain(args.rate_scope)) if args.rate_scope is not None else None
        result = review(plain(args.code), plain(args.publication), args.key, prepare=args.prepare, rate_scope=scope)
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
