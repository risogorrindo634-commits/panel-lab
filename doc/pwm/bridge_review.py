"""04 §4：按预登记方向整理训练侧回传。只读汇总，不能代替服务验签或唯一评测器。"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
from statistics import fmean

from rsi import pwm_pilot, window_search
from rsi.recorded import bounded, valid_hash
from rsi.schema import canonical, digest, fields, number, read, require


def _paired(rows, contrasts, seeds):
    """只对已回传的末轮指标做配对减法。不给训练内信号附加跨期判定。"""
    def diff(left, right, key):
        return [rows[left, s][key] - rows[right, s][key] for s in seeds]

    pairs = {name: {k: diff(*arms, k) for k in ("val_auc", "val_ap")}
             for name, arms in contrasts.items()}
    # 两个差值必须逐种子相减。同周期注意力对照仍保留因果卷积。
    if "message" in contrasts:
        pairs["history_interaction"] = {
            k: [a - b for a, b in zip(pairs["message"][k], pairs["local_message"][k], strict=True)]
            for k in ("val_auc", "val_ap")}
    if "change_four" in contrasts:
        # 04 §4：先在同一用户窗口、同一个种子内扣除一期变化，不能分别挑最优种子。
        pairs["span_interaction"] = {
            k: [a - b for a, b in zip(pairs["change_four"][k], pairs["change_one"][k], strict=True)]
            for k in ("val_auc", "val_ap")}
    if "before_full" in contrasts:
        pairs["placement_interaction"] = {
            k: [a - b for a, b in zip(pairs["before_full"][k], pairs["before_short"][k], strict=True)]
            for k in ("val_auc", "val_ap")}
    if "match_recent" in contrasts:
        pairs["match_interaction"] = {
            k: [a - b for a, b in zip(pairs["match_recent"][k], pairs["match_uniform"][k], strict=True)]
            for k in ("val_auc", "val_ap")}
    if "normalized" in contrasts:
        pairs["pool_interaction"] = {
            k: [a - b for a, b in zip(pairs["normalized"][k], pairs["unnormalized"][k], strict=True)]
            for k in ("val_auc", "val_ap")}
    if "own_keys" in contrasts:
        pairs["axis_interaction"] = {
            k: [a - b for a, b in zip(pairs["own_keys"][k], pairs["mean_keys"][k], strict=True)]
            for k in ("val_auc", "val_ap")}
    if "follow" in contrasts:
        pairs["analog_interaction"] = {
            k: [a - b for a, b in zip(pairs["follow"][k], pairs["follow_binary"][k], strict=True)]
            for k in ("val_auc", "val_ap")}
    if "strict_half" in contrasts:
        pairs["boundary_interaction"] = {
            k: [a - b for a, b in zip(pairs["strict_half"][k], pairs["strict_level"][k], strict=True)]
            for k in ("val_auc", "val_ap")}
    if "weekly" in contrasts:
        pairs["weekalign_interaction"] = {
            k: [a - b for a, b in zip(pairs["weekly"][k], pairs["weekly_binary"][k], strict=True)]
            for k in ("val_auc", "val_ap")}
    if "location_abs" in contrasts:
        pairs["routing_interaction"] = {
            k: [a - b for a, b in zip(pairs["location"][k], pairs["location_abs"][k], strict=True)]
            for k in ("val_auc", "val_ap")}
    if "side_alone" in contrasts:
        # 04 §4。同一种子内比较给出和不给出完整间隔长度时的注意力偏置收益。
        pairs["cadence_interaction"] = {
            k: [a - b for a, b in zip(pairs["side_with"][k], pairs["side_alone"][k], strict=True)]
            for k in ("val_auc", "val_ap")}
    if "adaptive_lag" in contrasts:
        # 04 §4。先在同一个种子内算两组缩放收益之差，避免把参照水平变化算作波动收益。
        pairs["rhythm_interaction"] = {
            k: [a - b for a, b in zip(pairs["adaptive"][k], pairs["adaptive_lag"][k], strict=True)]
            for k in ("val_auc", "val_ap")}
    if "delta_with" in contrasts:
        # 04 §4：两组原方案的额外参数量不同。区分新投影和改变其输入，两者各自按种子配对。
        for term in ("delta", "level", "change"):
            pairs[term + "_interaction"] = {
                k: [a - b for a, b in zip(pairs[term + "_with"][k], pairs[term + "_alone"][k], strict=True)]
                for k in ("val_auc", "val_ap")}
    if "refresh_with" in contrasts:
        pairs["refine_interaction"] = {
            k: [a - b for a, b in zip(pairs["refresh_with"][k], pairs["refresh_alone"][k], strict=True)]
            for k in ("val_auc", "val_ap")}
    if "learned_sign" in contrasts:
        pairs["contrast_interaction"] = {
            k: [a - b for a, b in zip(pairs["learned_sign"][k], pairs["fixed_sign"][k], strict=True)]
            for k in ("val_auc", "val_ap")}
    if "uniform_conv" in contrasts:
        pairs["paths_interaction"] = {
            k: [a - b for a, b in zip(pairs["uniform_conv"][k], pairs["uniform_point"][k], strict=True)]
            for k in ("val_auc", "val_ap")}
    if "total_with" in contrasts:
        pairs["volume_interaction"] = {
            k: [a - b for a, b in zip(pairs["total_with"][k], pairs["total_alone"][k], strict=True)]
            for k in ("val_auc", "val_ap")}
    return {name: {k: dict(per_seed=v, mean=fmean(v)) for k, v in measures.items()}
            for name, measures in pairs.items()}


def _rhythm_decision(paired):
    return _paired_decision(paired, ("original", "innovation", "adaptive", "center"))


def _query_decision(paired):
    """04 §4。必须同时优于相同参数的组均值键和关闭查询的原 AV。"""
    return _paired_decision(paired, ("original", "selection"))


def _analog_decision(paired):
    """04 §4。分别要求超过原父项、错配、均值和仅用活跃标志检索。"""
    return _paired_decision(paired, ("original", "follow", "retrieval", "amplitude"))


def _boundary_decision(paired):
    """04 §4。滑动段本身、阶跃与界线分别有直接对照，只检验固定主候选。"""
    return _paired_decision(paired, ("original", "sliding", "strict_half", "position_step"))


def _weekalign_decision(paired):
    """04 §4。对位、幅度和容量对照都预先固定，旁支不能替换主候选。"""
    return _paired_decision(paired, ("original", "weekly", "unrestricted", "strength"))


def _projection_decision(paired):
    """04 §4。只判断单网机制，缺同范围树证据时保留原要求，不发出采用建议。"""
    result = _paired_decision(paired, ("original", "location", "alignment"))
    result.update(matched_tree="unavailable", retain=False)
    return result


def _cadence_decision(paired):
    return _paired_decision(paired, ("original", "intervals", "side_with", "length_with"))


def _paired_decision(paired, tests):
    """04 §4。按预先登记的主对照给开发建议。负结果只关闭对应机制，不影响其他研究。"""
    def check(name):
        rows = [paired[name][k]["per_seed"] for k in ("val_auc", "val_ap")]
        require(all(len(r) >= 3 and len(r) == len(rows[0]) for r in rows), "04 §4：主对照缺少配对种子")
        values = [bounded(v, signed=True) for row in rows for v in row]
        if all(v > 0 for v in values):
            return "positive"
        return "negative" if all(v < 0 for v in values) else "mixed"

    signs = {k: check(k) for k in (*tests, "incumbent", "capacity")}
    missing = [k for k in tests if signs[k] != "positive"]
    if missing:
        action = "stop_variant"
    elif signs["incumbent"] == signs["capacity"] == "positive":
        action = "replicate"
    else:
        action = "keep_control"
    return dict(signs=signs, unmet=missing, action=action, training_authorized=False,
                test_queries=0, promoted=False, registrable=False)


def review(code, deliveries, *, training_scope=None, grouping=False, windows=False, grid=False, history=False, memory=False, match=False, pool=False, axis=False, volume=False, paths=False, contrast=False, refine=False, weekpair=False, rhythm=False, cadence=False, projection=False, weekalign=False, boundary=False, analog=False, query=False, survival=False, next_supervised=False, next_full=False):
    """接收同一计划的一轮或多轮已核验回传。只输出汇总、来源摘要和费用，不回显原始记录。"""
    require(sum((windows, grouping, grid, history, memory, match, pool, axis, volume, paths, contrast, refine, weekpair, rhythm, cadence, projection, weekalign, boundary, analog, query, survival, next_supervised, next_full)) <= 1, "04 §4：一次只能回看一份计划")
    if projection:
        plan = pwm_pilot.projection_proposal(code / "recipes")
    elif next_full:
        require(training_scope is not None and len(training_scope["train_ends"]) == 1,
                "04 §4：NEXT 两阶段复核必须指定独立单窗")
        plan = pwm_pilot.next_full_proposal(code / "recipes")
    elif next_supervised:
        plan = pwm_pilot.next_supervised_proposal(code / "recipes")
    elif survival:
        plan = pwm_pilot.survival_proposal(code / "recipes")
    elif query:
        plan = pwm_pilot.query_proposal(code / "recipes")
    elif analog:
        plan = pwm_pilot.analog_proposal(code / "recipes")
    elif boundary:
        plan = pwm_pilot.boundary_proposal(code / "recipes")
    elif weekalign:
        plan = pwm_pilot.weekalign_proposal(code / "recipes")
    elif cadence:
        plan = pwm_pilot.cadence_proposal(code / "recipes")
    elif rhythm:
        plan = pwm_pilot.rhythm_proposal(code / "recipes")
    elif weekpair:
        plan = pwm_pilot.weekpair_proposal(code / "recipes")
    elif refine:
        plan = pwm_pilot.refine_proposal(code / "recipes")
    elif contrast:
        plan = pwm_pilot.contrast_proposal(code / "recipes")
    elif paths:
        plan = pwm_pilot.paths_proposal(code / "recipes")
    elif volume:
        plan = pwm_pilot.volume_proposal(code / "recipes")
    elif axis:
        plan = pwm_pilot.axis_proposal(code / "recipes")
    elif pool:
        plan = pwm_pilot.pool_proposal(code / "recipes")
    elif match:
        plan = pwm_pilot.match_proposal(code / "recipes")
    elif memory:
        plan = pwm_pilot.memory_proposal(code / "recipes")
    elif history:
        plan = pwm_pilot.history_proposal(code / "recipes")
    elif grid:
        plan = pwm_pilot.grid_proposal(code / "recipes")
    elif windows:
        plan = pwm_pilot.window_proposal(code / "recipes")
    elif grouping:
        plan = pwm_pilot.grouping_proposal(code / "recipes")
    else:
        plan = pwm_pilot.bridge_proposal(code)
    # 04 §4：预期范围来自独立部署端已经核验的冻结记录，不从待核对的反馈反推。
    public = training_scope is not None
    if public:
        fields(training_scope, "route dataset task train_ends evidence_sha256 inputs_sha256")
        require(training_scope["route"] == "pwm-public-v1" and training_scope["task"] == plan["goal"]["task"]
                and len(deliveries) == 1, "01 §8：每种训练排布必须单独复核完整批次")
        valid_hash(training_scope["inputs_sha256"])
        valid_hash(training_scope["evidence_sha256"])
        plan = pwm_pilot.for_training_windows(plan, training_scope)
    classes, seeds = plan["classes"], plan["goal"]["seeds"]
    expected = [(name, seed) for name in classes["order"] for seed in seeds]
    rows, orders, sizes = {}, {}, {}
    feedback, costs, references = [], [], set()
    scope, cohort, counters = set(), set(), set()
    prior_hours = None
    identifiers = {"fingerprint": set(), "receipt": set()}
    for delivery in deliveries:
        fields(delivery, "packet summary budget_id promoted")
        packet, item = delivery["packet"], delivery["summary"]
        fields(packet, "schema_version split rows graph_sha256 study_sha256 registration_sha256 env_id "
                       "protected_sha256 trials card_hours predictions queries registrable promoted"
                       + (" evidence_sha256 holdout_sha256" if public else ""))
        require(delivery["promoted"] is False and packet["promoted"] is False
                and packet["registrable"] is False and packet["split"] == "train_holdout"
                and packet["schema_version"] == "m9-pwm-pilot-feedback-v1"
                and number(packet["queries"], integer=True) == number(packet["predictions"], integer=True) == 0,
                "01 §8：只接受未晋级、零查询的训练内回传")
        require(digest(item["proposal"]) == digest(plan) and digest(packet) == item["feedback"]
                and item["graph"] == packet["graph_sha256"], "04 §4：计划、任务图或回传摘要不符")
        if public:
            window_search.paired_report(packet, item)
            valid_hash(packet["holdout_sha256"])
        feedback.append(item["feedback"])
        scope.add(digest([delivery["budget_id"], valid_hash(packet["study_sha256"]),
                          packet["env_id"], valid_hash(packet["protected_sha256"])]))
        references.add(valid_hash(packet["graph_sha256"]))
        valid_hash(packet["registration_sha256"])
        part = packet["rows"]
        count = number(packet["trials"], integer=True, minimum=1)
        require(count == len(part) == item["own_trials"] and count % len(seeds) == 0,
                "03 §4.2：须按完整的配对种子组结算")
        for row in part:
            fields(row, "arm seed fingerprint recipe_sha256 population order n_train n_val expected_steps "
                        "parameters peak_bytes val_auc val_ap receipt card_hours" + (" holdout_sha256" if public else ""))
            key = row["arm"], number(row["seed"], integer=True)
            require(len(rows) < len(expected) and key == expected[len(rows)]
                    and row["recipe_sha256"] == classes["recipes"][key[0]],
                    "04 §4：顺序、种子或配方不符")
            rows[key] = row
            for name, values in identifiers.items():
                values.add(valid_hash(row[name]))
            for name in ("n_train", "n_val", "expected_steps", "parameters", "peak_bytes"):
                number(row[name], integer=True, minimum=1)
            for name in ("val_auc", "val_ap"):
                bounded(row[name])
            require(0 < number(row["card_hours"]) <= 2, "03 §4：单次训练计费不符")
            fields(row["order"], "train val")
            for value in row["order"].values():
                valid_hash(value)
            require(orders.setdefault(key[1], row["order"]) == row["order"]
                    and sizes.setdefault(key[0], row["parameters"]) == row["parameters"],
                    "03 §3：相同种子读序或同组参数量变化")
            cohort.add((valid_hash(row["population"]), row["n_train"], row["n_val"], row["expected_steps"]))
        cost = math.fsum(row["card_hours"] for row in part)
        require(math.isclose(cost, number(packet["card_hours"]), rel_tol=1e-12)
                and math.isclose(cost, number(item["own_hours"]), rel_tol=1e-12),
                "03 §4.2：分轮计费不符")
        costs.append(cost)
        counters.add((number(item["trials"], integer=True) - len(rows), number(item["queries"], integer=True)))
        prior = number(item["hours"]) - math.fsum(costs)
        if prior_hours is None:
            prior_hours = prior
        require(item["trials"] >= len(rows) and prior >= -1e-10
                and math.isclose(prior, prior_hours, abs_tol=1e-10, rel_tol=1e-12),
                "03 §4.2：累计消耗不一致")
    require(len(rows) == len(expected) and len(scope) == len(cohort) == len(counters) == 1
            and len(references) == len(feedback) and all(len(v) == len(rows) for v in identifiers.values()),
            "03 §4.2、04 §4：未完成、重复结算或跨计划、人群、步数发生变化")
    # 第二轮 N 减少了 64 个参数。分组对照全部沿用 N，单组也须匹配。
    excluded = set(pwm_pilot.BASELINES)
    if next_full:
        # 04 §4。NX、NI 各自含历史头，NR 与 NJ 不携带历史头，推理侧四者同构。
        excluded.update((pwm_pilot.NEXT_MAIN, pwm_pilot.RANDOM))
        require(sizes[pwm_pilot.FULL] > sizes[pwm_pilot.RANDOM] == sizes[pwm_pilot.NEXT_MAIN],
                "04 §4：NEXT 两阶段历史头或随机对照参数量不符")
    elif next_supervised:
        excluded.add(pwm_pilot.NEXT_PARENT)
        require(sizes[pwm_pilot.NEXT_MAIN] > sizes[pwm_pilot.NEXT_PARENT],
                "04 §4：NEXT 大骨干参数量与参照关系不符")
    elif query:
        excluded.add(pwm_pilot.QUERY_PARENT)
        require(sizes[pwm_pilot.QUERY_MAIN] - sizes[pwm_pilot.QUERY_PARENT] == 12352,
                "04 §4：末窗查询参数量与提案不符")
    elif analog:
        excluded.add(pwm_pilot.ANALOG_PARENT)
        require(sizes[pwm_pilot.ANALOG_MAIN] - sizes[pwm_pilot.ANALOG_PARENT] == 9216,
                "04 §4：历史片段后续读出的参数量与提案不符")
    elif weekalign:
        excluded.add(pwm_pilot.ALIGN_PARENT)
        require(sizes[pwm_pilot.ALIGN_MAIN] - sizes[pwm_pilot.ALIGN_PARENT] == 6848,
                "04 §4：周内对齐新增读出的参数量与提案不符")
    elif projection:
        excluded.add(pwm_pilot.PROJECTION_PARENT)
        require(sizes[pwm_pilot.PROJECTION_MAIN] > sizes[pwm_pilot.PROJECTION_PARENT],
                "04 §4：逐列投影未增加参数")
    elif cadence:
        # AV 没有回访层。另五项只有信号开关不同，不能把 AV 纳入等参数声明。
        excluded.add(pwm_pilot.CADENCE_PARENT)
        require(sizes[pwm_pilot.CADENCE_MAIN] > sizes[pwm_pilot.CADENCE_PARENT],
                "04 §4：回访层未增加任何参数")
    elif weekpair:
        # 04 §4：只在分窗投影相同的两组内要求等容量，并核对新增参数是否可加。
        n, av = sizes[pwm_pilot.WINDOW_PARENT], sizes[pwm_pilot.WEEKPAIR_PARENT]
        d, vd = sizes["pwm_delta1"], sizes[pwm_pilot.WEEKPAIR_MAIN]
        require(n < min(av, d) and d == sizes["pwm_level1"] and vd - av == d - n,
                "04 §4：一周分窗或总量读出的参数量不匹配")
        excluded.update((pwm_pilot.WEEKPAIR_PARENT, pwm_pilot.WINDOW_PARENT, "pwm_delta1", "pwm_level1"))
    elif volume:
        excluded.add(pwm_pilot.VOLUME_PARENT)
    elif pool:
        excluded.add(pwm_pilot.POOL_PARENT)
    elif match:
        excluded.add(pwm_pilot.MATCH_PARENT)
    elif memory:
        excluded.add(pwm_pilot.MEMORY_PARENT)
    elif history:
        excluded.add(pwm_pilot.HISTORY_PARENT)
    elif grid:
        excluded.add(pwm_pilot.GRID_LINEAR)
    elif windows:
        excluded.add(pwm_pilot.WINDOW_PARENT)
    elif not (grouping or axis or paths or contrast or refine or rhythm or boundary or survival):
        excluded.add("pwm_mean")
    require(len({sizes[arm] for arm in classes["order"] if arm not in excluded}) == 1,
            "04 §4：匹配组的参数量不同，停止单因素归因")
    report = dict(scope="train_holdout", signature_verified_here=False, registrable=False, promoted=False,
                  seeds=seeds, feedback=feedback, trials=len(rows), card_hours=math.fsum(costs),
                  contrasts=classes["contrasts"], paired=_paired(rows, classes["contrasts"], seeds))
    if next_full:
        report["next_full_decision"] = _paired_decision(
            report["paired"], ("original", "initialization", "auxiliary", "transfer"))
    if next_supervised:
        report["next_supervised_decision"] = _paired_decision(report["paired"], ("original", "graph"))
    if survival:
        report["survival_decision"] = _paired_decision(report["paired"], ("original", "tail"))
    if query:
        report["query_decision"] = _query_decision(report["paired"])
    if analog:
        report["analog_decision"] = _analog_decision(report["paired"])
    if boundary:
        report["boundary_decision"] = _boundary_decision(report["paired"])
    if weekalign:
        report["weekalign_decision"] = _weekalign_decision(report["paired"])
    if projection:
        report["projection_decision"] = _projection_decision(report["paired"])
    if cadence:
        report["cadence_decision"] = _cadence_decision(report["paired"])
    if rhythm:
        report["rhythm_decision"] = _rhythm_decision(report["paired"])
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code", type=Path, required=True, help="对应计划的只读代码目录")
    parser.add_argument("--feedback", type=Path, nargs="+", required=True, help="按轮次排序的服务回传")
    parser.add_argument("--training-scope", type=Path, help="1.6 执行端冻结的本批 training_only 对象")
    version = parser.add_mutually_exclusive_group()
    version.add_argument("--survival", action="store_true", help="比较个人回访间隔与固定日回访率")
    version.add_argument("--next-full", action="store_true", help="复核 NEXT 初始化和解冻辅助对照")
    version.add_argument("--next-supervised", action="store_true", help="比较 NEXT 随机初始化的联合与分解图")
    version.add_argument("--query", action="store_true", help="比较末窗查询的独立组键与组均值键")
    version.add_argument("--analog", action="store_true", help="比较相似两周和它之后已见的四周")
    version.add_argument("--boundary", action="store_true", help="比较历史四周分布和严格减半界线")
    version.add_argument("--weekalign", action="store_true", help="跨周同一日位注意力")
    version.add_argument("--projection", action="store_true", help="逐列投影与语义组对齐")
    version.add_argument("--cadence", action="store_true", help="日级回访间隔与截止日读出")
    version.add_argument("--rhythm", action="store_true", help="个人历史水平与波动尺度对照")
    version.add_argument("--weekpair", action="store_true", help="单周分窗与总量读出配对")
    version.add_argument("--refine", action="store_true", help="复用因果层的二次字段交互")
    version.add_argument("--contrast", action="store_true", help="长期水平与短期突变注意力对照")
    version.add_argument("--paths", action="store_true", help="逐列时间编码与跨周注意力对照")
    version.add_argument("--volume", action="store_true", help="锚点计数读出对照")
    version.add_argument("--axis", action="store_true", help="分组跨周注意力对照")
    version.add_argument("--pool", action="store_true", help="核对组内动态与静态加权对照")
    version.add_argument("--match", action="store_true", help="核对相似周与邻近周对照")
    version.add_argument("--memory", action="store_true", help="核对双通道的周距权重")
    version.add_argument("--history", action="store_true", help="核对列内与组内的变化幅度")
    version.add_argument("--grid", action="store_true", help="核对分段刻度对照")
    version.add_argument("--windows", action="store_true", help="核对相邻分窗的对照")
    version.add_argument("--grouping", action="store_true", help="仅核对字段分组对照的回传")
    args = parser.parse_args()
    print(canonical(review(args.code, [read(p) for p in args.feedback], grouping=args.grouping,
                    training_scope=read(args.training_scope) if args.training_scope else None,
                    windows=args.windows, grid=args.grid, history=args.history, memory=args.memory, match=args.match, pool=args.pool, axis=args.axis, volume=args.volume, paths=args.paths, contrast=args.contrast, refine=args.refine, weekpair=args.weekpair, rhythm=args.rhythm, cadence=args.cadence, projection=args.projection, weekalign=args.weekalign, boundary=args.boundary, analog=args.analog, query=args.query, survival=args.survival, next_supervised=args.next_supervised, next_full=args.next_full)).decode())
