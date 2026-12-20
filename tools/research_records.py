"""04 §4、07 §5.4。研究手记的公开索引和可重建草稿。此处不读运行目录或回执原件。

登记只补充配方身份、预登记问题的引用和已有证据的连接。阶段、费用、结论方向和
采用与否必须回到各自的公开快照核验。生成草稿只展开配方，不导入训练入口。
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re

# 只绑定已公开研究手记的版本。锚点范围或模型输入改变时须另立范围，不能复用这些键。
SCHEMA = 1
DIGEST = "629b973d07fa62da46c54d9e5bc7c5115bfc5f36f4ad800eb40830db034f8f6b"
METHODS = {"structure", "ablation", "factorial", "capacity", "replication", "exploration"}
ACTIONS = {"continue", "revise", "repeat", "pause", "pivot", "end"}
REASONS = {"control", "evidence", "retry", "unchanged"}
FIRST = (
    ("pilot", "1.4", "b560a054563ca1086112de4ee67b24e79094d310"),
    ("bridge", "1.5", "e3b18806ca432ab84ab7e712a1b2531da20fc846"),
    ("grouping", "1.5", "8b944009ac758f540d0d45f251f20c51b3152a2a"),
)


def _require(ok, reason):
    if not ok:
        raise ValueError("04 §4、07 §5.4：研究评测" + reason)


def _exact(item, keys):
    _require(type(item) is dict and set(item) == set(keys.split()), "存在未公开字段或缺项")


def _unique(pairs):
    _require(len(dict(pairs)) == len(pairs), "字段重复")
    return dict(pairs)


def _hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False,
                                    ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def catalog(plans, early):
    """前三轮与原验证器的固定任务图连接，后续直接复用轮次清单。"""
    rows = [dict(key=k, contract=v, release=c, study=h, arms=list(arms), topic=None)
            for (k, v, c), (h, arms) in zip(FIRST, early, strict=True)]
    # 早三轮公开方案各有独立的固定命题。以后由轮次清单给出配对及方向。
    for spec, ref in zip(rows, ("joint_J", "pwm_base", "pwm_mean"), strict=True):
        spec["pairs"] = {(spec["arms"][2], ref), (spec["arms"][2], "joint_J")}
    for p in plans:
        tags = {tag: arm for arm, tag, *_ in p["design"]}
        pairs = {tuple(tags[k] for k in pair) for pair in p["contrasts"] if len(pair) == 2}
        rows.append(dict(key=p["key"], contract=p["contract"], release=p["release"], study=p["study"],
                         arms=[a[0] for a in p["design"]], topic=p["topic"], pairs=pairs))
    return rows


def _validate_note(record, spec, previous, topics):
    _exact(record, "key study release contract topic configs primary scope working note")
    for k in ("key", "study", "release", "topic", "contract"):
        _require(type(record[k]) is type(spec[k]) and record[k] == spec[k], "版本、方向或实验来源不符")
    arms, configs = spec["arms"], record["configs"]
    _require(type(configs) is dict and set(configs) == set(arms)
             and all(type(v) is str and re.fullmatch("[0-9a-f]{64}", v) for v in configs.values()),
             "缺少完整的模型与训练配置摘要")
    _require(record["primary"] == arms[2] and record["working"] == "joint_J", "主臂或工作对照被替换")
    # 对同一数据集的不同运行契约也分组。未知输入须先在准备和投递端有新范围，并单独增加对应读取器。
    _require(record["scope"] == "y5b-weekly-v1-5w-346-h19", "训练输入未对齐")
    note = record["note"]
    _exact(note, "hypothesis previous also method test stop reviewed action repeat")
    _require(type(note["hypothesis"]) is str and re.fullmatch("[a-z][a-z0-9_]{0,47}", note["hypothesis"]),
             "假设编号无效")
    refs = note["previous"]
    _require(type(refs) is list and all(type(v) is str and v in previous for v in refs)
             and len(refs) == len(set(refs)), "不得引用本轮、未来或未知证据")
    also = note["also"]
    _require(type(also) is list and all(type(x) is int and 1 <= x <= topics and x != record["topic"]
                                       for x in also) and len(set(also)) == len(also), "关联问题未登记或重复")
    _require(type(note["method"]) is str and note["method"] in METHODS, "实验目的未登记")
    test = note["test"]
    _require(type(test) is list and all(type(pair) is list and len(pair) == 2 and pair[0] != pair[1]
             and all(type(k) is str for k in pair) and tuple(pair) in spec["pairs"] for pair in test)
             and (not test or any(pair[0] == record["primary"] for pair in test)), "配对对照不在原计划中")
    _require(len({frozenset(pair) for pair in test}) == len(test), "同一配对被反向或重复登记")
    _require(type(note["reviewed"]) is bool and
             ((note["action"] is None and not note["reviewed"]) or
              (note["reviewed"] and type(note["action"]) is str and note["action"] in ACTIONS)),
             "不能提前登记下一步行动")
    if note["stop"] is not None:
        stop = note["stop"]
        _exact(stop, "reference rule within")
        _require(type(stop["reference"]) is str and (record["primary"], stop["reference"]) in spec["pairs"]
                 and stop["rule"] in ("all_below", "not_all_above")
                 and (stop["within"] is None or type(stop["within"]) is int and 1 <= stop["within"] <= 100),
                 "停止条件、期限或参照无效")
    _require(type(note["repeat"]) is dict, "复验原因格式错误")
    for arm, reason in note["repeat"].items():
        _exact(reason, "because source")
        src = reason["source"]
        _require(arm in arms and type(src) is str and src in previous
                 and type(reason["because"]) is str and reason["because"] in REASONS,
                 "复验依据未登记")
        prior = previous[src]
        if reason["because"] == "control":
            _require(arm != record["primary"], "主候选不能改记为复训对照")
        if reason["because"] == "unchanged":
            _require(arm == record["primary"] and prior["configs"][prior["primary"]] == configs[arm]
                     and prior["note"]["reviewed"] and prior["note"]["test"],
                     "无依据追加须指向已复核的同一主候选")
        if reason["because"] != "evidence":
            _require(prior["scope"] == record["scope"] and prior["contract"] == record["contract"]
                     and configs[arm] in prior["configs"].values(), "复验引用不匹配的输入、配方或运行契约")
        else:
            _require(src in refs and prior["note"]["reviewed"], "重探缺少先前研究引用")


def checked(raw, specs, topics):
    """输入采用静态摘要与字段白名单双重校验，不能将分析注释当作指标或命令。"""
    _require(hashlib.sha256(raw).hexdigest() == DIGEST, "登记摘要不匹配")
    item = json.loads(raw, object_pairs_hook=_unique)
    _exact(item, "schema policy records replications")
    _require(type(item["schema"]) is int and item["schema"] == SCHEMA, "登记格式不兼容")
    policy = item["policy"]
    _exact(policy, "window share wins findings")
    size = policy["window"]
    _require(type(size) is int and 1 <= size <= 100 and type(policy["share"]) in (float, int)
             and 0 < policy["share"] <= 1 and all(type(policy[k]) is int and 0 <= policy[k] <= size
             for k in ("wins", "findings")), "风险阈值不合法")
    expected = {s["key"]: s for s in specs}
    previous = {}
    _require(type(item["records"]) is list, "没有研究记录列表")
    for row in item["records"]:
        _require(type(row) is dict and type(row.get("key")) is str and row["key"] in expected
                 and row["key"] not in previous, "任务图未登记或引用重复")
        key = row["key"]
        _require(list(expected).index(key) > max((list(expected).index(p) for p in previous), default=-1),
                 "计划顺序倒置")
        _validate_note(row, expected[key], previous, topics)
        previous[key] = row
    _require(type(item["replications"]) is list, "复现引用格式错误")
    linked = set()
    for link in item["replications"]:
        _exact(link, "source candidate reference factor")
        _require(type(link["source"]) is str and link["source"] in previous and link["source"] not in linked,
                 "原始结论不可识别或重复")
        src = previous[link["source"]]
        # 这里只登记原命题与评测器问题的关联，实际跨期证据另由只读适配层逐项核对。
        # 目前能够表达单一配对。多配对命题不能把其中一组通过当作完整复现。
        _require(link["candidate"] == src["primary"] and link["factor"] in ("moe", "same_input", "frozen")
                 and src["note"]["reviewed"]
                 and src["note"]["test"] == [[link["candidate"], link["reference"]]],
                 "没有同一命题的跨期证据")
        linked.add(link["source"])
    return item


def _proposal(code, key):
    """只取仓库本身可复算的公开提案。旧记录没有程序入口就不推断配置等价。"""
    from rsi import pwm_pilot as candidate

    directory = code / "recipes"
    if key == "pilot":
        pair = candidate.recipes(directory, initial=True)
        return {"pair": pair, "goal": candidate.outline(pair, initial=True)["goal"]}
    if key == "bridge":
        return candidate.bridge_proposal(code)
    name = ("window" if key == "windows" else key) + "_proposal"
    _require(re.fullmatch(r"[a-z][a-z0-9_]*_proposal", name), "没有对应的已登记配方入口")
    factory = getattr(candidate, name, None)
    # 新提案沿用唯一入口。下面还会逐项核对该轮的臂、主候选和训练范围。
    return candidate.proposal(code) if factory is None else factory(directory)


def draft(code, spec):
    """由公开提案生成一份保守草稿。未知的因果解释、时限与结论保持空缺。"""
    plan = _proposal(code, spec["key"])
    pair, goal = plan["pair"], plan["goal"]
    _require(list(pair) == spec["arms"] and goal["primary"] == spec["arms"][2]
             and goal["reference"] == "joint_J" and goal["route"] == "pwm-yambda-v1"
             and goal["task"] == "drop_50" and goal["train_ends"] == [11, 13, 15, 17, 19]
             and goal["metric_source"] == "last_epoch_train_holdout" and goal["labels"] == "train"
             and goal["seeds"] == [17, 29, 43] and not goal["test_queries"], "提案范围不符")
    # 名称不提供配置身份。模型、训练参数或其他实际取值变化时均保留差异。
    configs = {k: _hash({f: v for f, v in values.items() if f != "name"}) for k, values in pair.items()}
    _require(all(v["train"] == pair["joint_E"]["train"] for v in pair.values()), "固定训练协议有变化")
    key = spec["key"]
    note = dict(hypothesis=key, previous=[], also=[], method="exploration", test=[],
                stop=None, reviewed=False, action=None, repeat={})
    return dict(key=key, study=spec["study"], release=spec["release"], contract=spec["contract"],
                topic=spec["topic"], scope="y5b-weekly-v1-5w-346-h19", primary=goal["primary"],
                working=goal["reference"], configs=configs, note=note)


def main():
    """04 §4。只向标准输出写出新登记草稿，不改动历史或发布摘要。"""
    from tools import research_pages as pages

    parser = argparse.ArgumentParser(description="按公开的五窗提案生成研究评测记录草稿")
    parser.add_argument("--code", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--key", help="已登记的执行批次")
    mode.add_argument("--next", action="store_true", help="按顺序为下一个未登记的批次创建草稿")
    args = parser.parse_args()
    plans = pages._plans(pages.read(args.code / "doc" / "research" / "rounds.json"))
    specs = pages.health_catalog(plans)
    if args.next:
        raw = pages.read(args.code / "doc" / "research" / "health-records.json")
        saved = {r["study"] for r in checked(raw, specs, pages.TOPIC_COUNT)["records"]}
        spec = next((p for p in specs if p["study"] not in saved), None)
        if spec is None:
            print("null")
            return
    else:
        spec = next((p for p in specs if p["key"] == args.key), None)
        _require(spec is not None, "没有登记的任务图")
    card = draft(args.code, spec)
    # 04 §4。提案前给 Agent 留一份独立交接。标准输出的草稿仍只含原计划，不替 Agent 认领引用。
    if args.next:
        import sys
        from tools import research_memory

        print(research_memory.explain(research_memory.preview(args.code, spec)), file=sys.stderr)
    print(json.dumps(card, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
