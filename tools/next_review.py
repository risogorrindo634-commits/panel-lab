"""04 §4、07 §5.4。单独复盘一批 NEXT 的配方差距，并在目标版本预检一个因素。

只读已发布且逐项核验的留出标量。额外比较是事后诊断，不改原问题、研究记忆、
选窗或判定。预检调用普通算法目录，不向执行服务提交任务。
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from rsi import guard, native, native_windows, pairing, pwm_pilot as pilot
from rsi.schema import digest, plain, require
from tools import research_memory, system_monitor, window_health, window_recall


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
    entries = {k: v for grid in grids for k, v in grid["arms"].items()}
    reference = actual[pilot.NEXT_MAIN]["finetune"]["lr"]
    checks = {}
    for name in (pilot.FULL, pilot.INITIALIZED, pilot.RANDOM):
        key = keys[name]
        base = entries[key]
        rate = base["effective"]["finetune"]["lr"]
        require(rate != reference, "04 §4：原学习率已一致，无法开展此消融")
        space = dict(base_sha256=key, axes=[["finetune.lr", [rate, reference]]])
        grid = native.grid(code, task, base["recipe"], space, source=source)
        before, after = grid["arms"].values()
        require(digest(before["effective"]) == key and not before["changes"],
                "03 §5.1：历史干预对应的起始配置不符")
        require(set(after["changes"]) == {"finetune.lr"} and after["effective"]["finetune"]["lr"] == reference,
                "03 §5.1：学习率预检混入其他因素")
        checks[name] = grid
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


def review(code, publication, key, *, prepare=False):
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
    proposal = _rate_plan(code, plan, run["rows"]) if prepare and result["check_schedule"] else None
    return dict(key=key, version=spec["version"], scope=scope, audit=spec["audit"], study=spec["study"],
                seeds=plan["goal"]["seeds"], **result, proposal=proposal, execution_authorized=False,
                registrable=False, promoted=False, test_queries=0)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code", type=Path, required=True)
    parser.add_argument("--publication", type=Path, required=True, help="公开看板的完整快照")
    parser.add_argument("--key", required=True, help="单个独立批次的公开编号")
    parser.add_argument("--prepare", action="store_true", help="命中诊断条件才展开单因素配方草案")
    args = parser.parse_args(argv)
    try:
        result = review(plain(args.code), plain(args.publication), args.key, prepare=args.prepare)
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
