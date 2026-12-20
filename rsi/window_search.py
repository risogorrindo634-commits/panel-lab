"""01§2.1、04§4：由合法训练覆盖推导可用锚点，比较同一末窗上的密度与跨度。

只接收准备端声明的公开训练侧摘要。提案不打开任何面板，不发令，不接收判定结果。
"""

from __future__ import annotations

import argparse
from pathlib import Path

from rsi.recorded import valid_hash
from rsi.schema import canonical, digest, fields, identifier, number, plain, read, require, save


def schedules(source):
    """先排除不完整历史、不可观测负例、缺目标和监督延迟，保留逐项原因。"""
    fields(source, "dataset task data_version source_sha256 population_sha256 history_weeks "
           "complete_weeks training_cutoff available_at negatives_observable qualified_column")
    identifier(source["dataset"])
    for key in ("source_sha256", "population_sha256"):
        valid_hash(source[key])
    require(source["task"] == "drop_50" and source["qualified_column"] == "c_002"
            and type(source["data_version"]) is str and source["data_version"].strip(),
            "04§2：主任务、数据版本或有效次数的字段语义未对齐")
    history = number(source["history_weeks"], integer=True, minimum=4)
    cutoff = number(source["training_cutoff"], integer=True)
    weeks, reveal, observed = (source[k] for k in ("complete_weeks", "available_at", "negatives_observable"))
    require(type(weeks) is list and weeks and all(type(w) is int and 0 <= w <= cutoff for w in weeks)
            and weeks == sorted(set(weeks)) and type(reveal) is dict and type(observed) is dict
            and set(reveal) == set(observed) <= {str(w) for w in weeks}
            and all(type(t) is int and t >= int(k) + 4 for k, t in reveal.items())
            and all(type(o) is bool for o in observed.values()),
            "01§8–9：训练范围、逐窗负例可观测性或标签发布期不合法")
    complete, valid, rejected = set(weeks), [], {}
    for end in weeks:
        key = str(end)
        if not complete.issuperset(range(end - history + 1, end + 1)):
            reason = "历史不足或缺期"
        elif not complete.issuperset(range(end + 1, end + 5)):
            reason = "未来四周未覆盖"
        elif key not in reveal:
            reason = "无训练用途登记"
        elif not observed[key]:
            reason = "负例不可观测"
        elif reveal[key] > cutoff:
            reason = "监督超过训练截止"
        else:
            valid.append(end)
            continue
        rejected[key] = reason
    require(valid, "01§8：没有具备完整历史和合法监督的训练窗")
    # 01§9：末窗供训练内留出。历史标签即便在全局截止前到齐，也不能晚于该窗的实际训练时点。
    # 数据发布有延迟时，提前过滤，避免把不可训练的整批任务交给执行端。
    final_reveal = reveal[str(valid[-1])]
    for end in valid:
        if reveal[str(end)] > final_reveal:
            rejected[str(end)] = "历史监督晚于末窗训练时点"
    valid = [end for end in valid if reveal[str(end)] <= final_reveal]
    # 密集方案先保留所有数据。对照从同一末窗倒推，防止不慎更换验证人群和时点。
    disjoint = []
    for end in reversed(valid):
        if not disjoint or end + 4 <= disjoint[-1]:
            disjoint.append(end)
    recent = [end for end in valid if end + 4 > valid[-1]]
    choices = {}
    for name, ends in (("dense", valid), ("disjoint_targets", disjoint[::-1]), ("recent", recent)):
        if any(ends == e["train_ends"] for e in choices.values()):
            continue
        choices[name] = dict(source, schema_version="m9-public-training-v1", train_ends=ends,
                             available_at={str(e): reveal[str(e)] for e in ends}, negatives_observable=True)
    return dict(source_sha256=digest(source), choices=choices, rejected=rejected,
                holdout_week=valid[-1], training_authorized=False, registrable=False)


def paired_report(packet, summary):
    """03§4.2：只对受信端已经核对的全批回执作投影，不扫描运行目录或还原预测。"""
    proposal = summary["proposal"]
    goal, pair = proposal["goal"], proposal["pair"]
    require(summary["feedback"] == digest(packet) and packet["schema_version"] == "m9-pwm-pilot-feedback-v1"
            and goal["route"] == "pwm-public-v1" and goal["labels"] == "train"
            and goal["metric_source"] == "last_epoch_train_holdout" and number(goal["test_queries"], integer=True) == 0
            and goal["evidence_sha256"] == packet["evidence_sha256"] and packet["queries"] == 0
            and packet["split"] == "train_holdout" and packet["predictions"] == 0
            and packet["promoted"] is False and packet["registrable"] is False,
            "01§8、04§4：训练反馈与冻结问题不符")
    rows = packet["rows"]
    expected = {(name, seed) for name in pair for seed in goal["seeds"]}
    require(len(rows) == len(expected) == packet["trials"] == summary["own_trials"]
            and {(r["arm"], r["seed"]) for r in rows} == expected
            and len({valid_hash(r["population"]) for r in rows}) == 1
            and len({valid_hash(r["fingerprint"]) for r in rows}) == len(rows), "04§4：训练批次或人群不完整")
    arms = []
    for row in rows:
        cfg = pair[row["arm"]]
        require(row["holdout_sha256"] == packet["holdout_sha256"]
                and row["recipe_sha256"] == digest(cfg) == proposal["classes"]["recipes"][row["arm"]]
                and cfg["train"]["joint"] is (len(goal["train_ends"]) > 1),
                "04§4：训练配方或留出名单发生变化")
        # 单窗与联合入口的必要区别不参与跨排布的同配方判断。原摘要仍留在逐项回执。
        shared = dict(cfg, train={k: v for k, v in cfg["train"].items() if k != "joint"})
        arms.append(dict(recipe_sha256=digest(shared),
                         **{k: row[k] for k in ("arm", "seed", "receipt", "val_auc", "val_ap")}))
    return dict(arms=arms, **{k: packet[k] for k in ("split", "predictions", "queries", "promoted",
                                                     "registrable", "evidence_sha256", "holdout_sha256")})


def deliveries(source, verified):
    """04§4：调用方先验签，按排布传入完整回传。不能用手填的指标投影替代整批回执。"""
    return _deliveries(schedules(source)["choices"], verified)


def _deliveries(choices, verified):
    """04§4：普通排布与独立容量测量各自从合法来源导出范围，共用完整回传检查。"""
    require(type(verified) is dict and set(verified) <= set(choices), "04§4：训练反馈排布未登记")
    outputs, same = {}, None
    for name, delivery in verified.items():
        fields(delivery, "packet summary budget_id promoted")
        packet, item = delivery["packet"], delivery["summary"]
        fields(packet, "schema_version split rows graph_sha256 study_sha256 registration_sha256 env_id "
                       "protected_sha256 trials card_hours predictions queries registrable promoted "
                       "evidence_sha256 holdout_sha256")
        fields(item, "arms graph proposal feedback own_trials own_hours trials hours queries")
        require(delivery["promoted"] is False and packet["graph_sha256"] == item["graph"]
                and number(packet["card_hours"]) == number(item["own_hours"]) > 0
                and number(item["trials"], integer=True) >= number(item["own_trials"], integer=True)
                and number(item["hours"]) >= item["own_hours"], "03§4.2：任务图或批次账目不符")
        for k in ("study_sha256", "graph_sha256", "registration_sha256", "protected_sha256"):
            valid_hash(packet[k])
        plan = item["proposal"]
        fields(plan, "pair goal classes")
        goal, expected = plan["goal"], choices[name]
        require(all(goal[k] == expected[k] for k in ("dataset", "task", "train_ends"))
                and goal["promoted"] is False and packet["evidence_sha256"] == digest(expected)
                and set(plan["pair"]) == set(item["arms"]) == set(plan["classes"]["recipes"]),
                "04§4：回传范围、训练窗口或候选与计划不符")
        valid_hash(goal["inputs_sha256"])
        identity = (identifier(delivery["budget_id"]), packet["env_id"], packet["protected_sha256"],
                    goal["reference"], goal["primary"], goal["seeds"], plan["classes"]["contrasts"])
        if same is None:
            same = identity
        require(same == identity, "04§4：跨排布的研究、运行环境或配对关系变化")
        outputs[name] = paired_report(packet, item)
    return outputs


def select(source, feedback):
    """04§4：只用对齐的末轮训练内回执选开发排布。未做完的实验不能凭部分高分获选。

    调用方须已核验签名和只读回执来源。这里只提下一批建议，不发放任何执行凭证。
    """
    choices = schedules(source)["choices"]
    tables = _paired_tables(choices, feedback)
    return _choose(choices, feedback, tables)


def _paired_tables(choices, feedback):
    """04§4：只核对全部条目，不据此认定容量测量拥有选窗权。"""
    require(type(feedback) is dict and set(feedback) <= set(choices),
            "04§4：候选布局与训练覆盖不符")
    seen, tables, match = set(), {}, None
    for name, report in feedback.items():
        fields(report, "split predictions queries promoted registrable evidence_sha256 arms holdout_sha256")
        require(report["split"] == "train_holdout" and report["registrable"] is False
                and report["promoted"] is False and type(report["queries"]) is int and report["queries"] == 0
                and type(report["predictions"]) is int and report["predictions"] == 0
                and report["evidence_sha256"] == digest(choices[name]),
                "01§8、04§4：只接收相同来源的训练内配对反馈")
        holdout = valid_hash(report["holdout_sha256"])
        require(type(report["arms"]) is list and report["arms"], "04§4：缺配对反馈")
        table = {}
        for row in report["arms"]:
            fields(row, "arm seed recipe_sha256 receipt val_auc val_ap")
            receipt = valid_hash(row["receipt"])
            key = (identifier(row["arm"]), number(row["seed"], integer=True), valid_hash(row["recipe_sha256"]))
            values = (number(row["val_auc"]), number(row["val_ap"]))
            require(key not in table and receipt not in seen and max(values) <= 1,
                    "04§4：重复种子、重复回执或无效指标")
            table[key] = values
            seen.add(receipt)
        arms, seeds = {k[0] for k in table}, {k[1] for k in table}
        require({"joint_E", "joint_J"} < arms and len(seeds) >= 3
                and {(k[0], k[1]) for k in table} == {(a, s) for a in arms for s in seeds}
                and len(table) == len(arms) * len(seeds) and len({(a, r) for a, _, r in table}) == len(arms),
                "04§4：须保留主力单网、容量对照、状态候选与全部配对种子")
        if match is None:
            match = holdout, set(table)
        require((holdout, set(table)) == match, "04§4：末窗人群、种子、配方或候选不同")
        tables[name] = table
    return tables


def _choose(choices, feedback, tables):
    missing = [k for k in choices if k not in feedback]
    # 仅在所有模型、种子、两项验证指标上都超过密集方案才缩减窗口。
    # 多个方案同时通过时不按一次最高分挑选，先取训练窗较少者。此规则只作开发决策。
    winners = [] if missing else [
        name for name, rows in tables.items() if name != "dense"
        and all(all(a > b for a, b in zip(row, tables["dense"][key], strict=True))
                for key, row in rows.items())]
    selected = min(winners, key=lambda n: (len(choices[n]["train_ends"]), n), default="dense")
    return dict(selected=None if missing else selected, next_trial=missing[0] if missing else None,
                missing=missing, better_than_dense=winners, feedback_sha256=digest(feedback),
                training_authorized=False, registrable=False)


def _preparation(plan):
    """03§4.2。冻结候选和整份来源，预生成清单只为准备端减少等待，不主张已获执行资格。"""
    names = list(plan["choices"])
    index = dict(schema_version="m9-window-preparation-v1", source_sha256=plan["source_sha256"],
                 holdout_week=plan["holdout_week"], order=names,
                 choices={k: digest(v) for k, v in plan["choices"].items()},
                 training_authorized=False, registrable=False)
    entries = {identifier(k)+".json": canonical(v)+b"\n" for k, v in plan["choices"].items()}
    # 最后写入索引，避免中断的半批交给选窗。相同内容重放时不改原文件。
    return {**entries, "index.json": canonical(index)+b"\n"}


def _prepared(root, plan, *, create=False):
    root = plain(root)
    wanted = _preparation(plan)
    if create:
        root.mkdir(parents=True, exist_ok=True)
    require(root.is_dir(), "03§1：找不到窗口准备目录")
    present = {p.name for p in root.iterdir()}
    require(present <= wanted.keys() and (present == wanted.keys() or (create and "index.json" not in present)),
            "03§4.2：窗口准备目录不完整或存在其他内容")
    for name in present:
        path = plain(root/name)
        require(path.is_file() and not path.is_symlink() and path.read_bytes() == wanted[name],
                "01§8、04§4：准备清单与本次来源或候选不符")
    if create:
        for name, body in wanted.items():
            if name not in present:
                save(root/name, body)
        _prepared(root, plan)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--source", required=True, type=Path, help="已核对的训练覆盖摘要")
    parser.add_argument("--feedback", type=Path, help="可选的已核验训练内反馈")
    parser.add_argument("--next", action="store_true", help="只输出下一批的训练清单供准备端独立复核")
    parser.add_argument("--memory-out", type=Path, help="另存只读研究交接，不改变标准输出或选窗结果")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--prepare-out", type=Path, help="提前写出全部合法的训练侧准备清单，不派发任务")
    group.add_argument("--prepared", type=Path, help="核对已准备的全套候选，仍按已验证的反馈选窗")
    args = parser.parse_args(argv)
    source = read(args.source)
    plan = schedules(source)
    verified = {} if args.feedback is None else read(args.feedback)
    feedback = deliveries(source, verified)
    if args.next:
        choice = select(source, feedback)["next_trial"]
        require(choice is not None, "04§4：已完成此轮全部排布，不重复派发")
        result = plan["choices"][choice]
    else:
        result = plan if args.feedback is None else select(source, feedback)
    if args.prepared is not None:
        _prepared(args.prepared, plan)
    if args.prepare_out is not None:
        _prepared(args.prepare_out, plan, create=True)
    if args.memory_out is not None:
        from rsi.memory import window_record
        save(args.memory_out, window_record(source, verified))
    print(canonical(result).decode())


if __name__ == "__main__":
    main()
