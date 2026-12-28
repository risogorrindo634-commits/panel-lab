"""04 §4、07 §5.4。只读检索本次提案以前的同范围窗口对照。

五窗线索仍走 research_memory。这里不把跨窗口方向混入五窗索引，也不把
事后的回看当成当时采用的理由。一次只在单批内依照登记方向比较末轮标量。
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from rsi import memory, pwm_pilot
from rsi.schema import TARGET_CONTRACT_SET, digest
from tools import research_memory as archive
from tools import research_pages as pages
from tools import research_records as records
from tools import system_monitor as monitor


def _check(condition, reason):
    if not condition:
        raise ValueError("04 §4、07 §5.4：窗口回看" + reason)


def _proposal(code, scope, name):
    # 只接收已登记的设计，禁止未知名回退到当前默认配方。
    _check(type(name) is str and (name == "weekpair" or name in monitor.WINDOW_DESIGNS)
           and callable(getattr(pwm_pilot, name + "_proposal", None)), "未找到对应的已登记配方")
    plan = pwm_pilot.for_training_windows(records._proposal(code, name), scope)
    goal = plan["goal"]
    _check(goal["metric_source"] == "last_epoch_train_holdout" and goal["labels"] == "train"
           and goal["test_queries"] == 0 and not goal["promoted"]
           and goal["seeds"] == list(pages.SEEDS) and goal["reference"] == "joint_J",
           "训练内留出协议不符")
    return plan


def training_protocol(code, plan, version):
    """04 §4。对照配方相同时沿用旧键。仅在同窗历史学习中匹配整套分阶段协议。"""
    pair, goal = plan["pair"], plan["goal"]
    staged = {pwm_pilot.FULL: "next_full", pwm_pilot.RATE_FULL: "next_rate"}
    if goal["primary"] in staged:
        # 预训练、解冻和随机初始化本就是三个不同的干预。逐一核对冻结配方，
        # 不能仅按共享的 E、J 或任务名把整轮归入普通监督批，也不能发布输入摘要。
        design = staged[goal["primary"]]
        registered = records._proposal(code, design)
        versions = ("1.9", "1.10", "1.11", "1.12") if design == "next_rate" else ("1.7", "1.8", "1.9", "1.10", "1.11", "1.12")
        _check(version in versions and len(goal["train_ends"]) == 1
               and list(pair) == list(registered["pair"])
               and digest(pair) == digest(registered["pair"])
               and digest(plan["classes"]) == digest(registered["classes"]),
               "同窗历史学习对照或训练协议不符")
        return {design: {k: c["train"] for k, c in pair.items()}}
    train = pair[goal["primary"]]["train"]
    _check(all(c["train"] == train for c in pair.values()), "新对照没有使用同一训练协议")
    return train


def _compare(plan, source, target, run):
    """保留历史主候选的各组比较与实际复用的分支。不能用分数选择比较。"""
    main = plan["goal"]["primary"]
    seeds = plan["goal"]["seeds"]
    rows = {(r["arm"], r["seed"]): r for r in run["rows"]}
    # 共享 E、J 不能让所有研究自动互为依据。按实际配置辨认曾经的消融。
    wanted = {target["primary"], *target["components"]}
    reused = sorted(a for a, cfg in source["configs"].items() if cfg in wanted)
    changes = sorted(set(source["mechanisms"]) & set(target["mechanisms"]))
    pairs = []
    for a, b in plan["classes"]["contrasts"].values():
        if a == main or a in reused or b in reused:
            pairs.append(memory.paired_signs(rows, a, b, seeds))
    return dict(primary=main, shared_arms=reused, shared_fields=changes, pairs=pairs)


def recall(code, publication, scope, design, proposal, *, version=TARGET_CONTRACT_SET):
    """用当前输入复算既有提案。摘要不同则保留缺口，不跨样本或协议借用。"""
    archive.check_scope(scope)
    target = _proposal(code, scope, design)
    _check(type(proposal) is str and re.fullmatch(r"[0-9a-f]{64}", proposal)
           and digest(target) == proposal, "目标提案摘要与设计或输入不符")
    source = code / "doc" / "research"
    training_protocol(code, target, version)
    catalog, batches = archive.checked_windows(source, publication, code)
    return _history(code, scope, target, catalog, batches, version=version)


def _history(code, scope, target, catalog, batches, *, version=TARGET_CONTRACT_SET):
    """顺序来自校验过的登记表。先截断到目标之前，再按范围筛选。"""
    # 00 §7。显式回放旧版时只匹配当时的方案，不将历史证据改号用于新版本。
    _check(version in monitor.WINDOW_CONTRACTS, "不支持的公开登记版本")
    proposal = digest(target)
    protocol = training_protocol(code, target, version)
    anchor = records._proposal(code, "pilot")["pair"]["pwm_mean"]
    current = memory.describe(target, anchor)
    history, unavailable = [], []
    for i, batch in enumerate(batches):
        spec = catalog["studies"][i]
        # 老提案回放时硬截断。即使今日已有后验结果，也不能倒填其检索依据。
        if spec["proposal"] == proposal and spec["version"] == version:
            break
        dataset, _, weeks = catalog["preparations"][spec["prep"]]
        if (monitor._capacity(catalog, i) or dataset != scope["dataset"]
                or weeks != scope["train_ends"] or spec["task"] != scope["task"]
                or spec["version"] != version):
            continue
        run = batch["progress"]
        if spec.get("exclusion") or spec["study"] in monitor.EXCLUSIONS:
            unavailable.append([spec["key"], "excluded"])
            continue
        if not run["verified"] or run["stop"] or not spec["audit"]:
            unavailable.append([spec["key"], "unverified"])
            continue
        plan = _proposal(code, scope, spec["design"])
        if digest(plan) != spec["proposal"]:
            unavailable.append([spec["key"], "proposal_mismatch"])
            continue
        # 即使配方名不变，训练设置、留出或目标稍有差异也不沿用。
        goal = plan["goal"]
        _check(goal["primary"] == spec["primary"] and run["study"] == spec["study"]
               and spec["audit"] == monitor.audit(run["rows"]),
               "历史主臂、任务或证据摘要不符")
        comparable = dict(goal, primary=target["goal"]["primary"]) == target["goal"]
        if not comparable or training_protocol(code, plan, version) != protocol:
            unavailable.append([spec["key"], "protocol_mismatch"])
            continue
        pages._validate_training(run, spec["study"], tuple(plan["pair"]), version=version)
        details = _compare(plan, memory.describe(plan, anchor), current, run)
        history.append(dict(key=spec["key"], design=spec["design"], evidence=spec["audit"],
                            steps=run["rows"][0]["expected_steps"], **details))
    return dict(schema="m9-window-recall-v1", proposal=proposal, seeds=list(pages.SEEDS),
                history=history, unavailable=unavailable, training_authorized=False, registrable=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code", required=True, type=Path, help="已核对的本地代码目录")
    parser.add_argument("--publication", required=True, type=Path, help="已公开快照")
    parser.add_argument("--scope", required=True, type=Path, help="本批训练范围")
    parser.add_argument("--design", required=True, help="事先确定的设计键")
    parser.add_argument("--proposal-sha256", required=True, help="与范围、设计共同绑定的提案摘要")
    parser.add_argument("--contract-version", choices=monitor.WINDOW_CONTRACTS, default=TARGET_CONTRACT_SET,
                        help="公开研究登记的原版本。默认按当前版本检索，旧版只用于历史回放")
    args = parser.parse_args(argv)
    scope = json.loads(pages.read(args.scope), object_pairs_hook=pages._unique)
    result = recall(args.code.resolve(), args.publication, scope, args.design, args.proposal_sha256,
                    version=args.contract_version)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, sort_keys=True))


if __name__ == "__main__":
    main()
