"""04 §4。仅整理已验签的训练内留出标量，不计算预测分数或正式判定。"""
from statistics import fmean

from rsi.recorded import bounded
from rsi.schema import require


def paired(rows, contrasts, seeds):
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


def decision(paired, tests):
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
