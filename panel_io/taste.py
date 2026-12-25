"""01 §3、§9。旧复听面板与首轮开发投影分别校验窗口，共用首窗冻结的曲目坐标系。"""

from panel_io import repertoire
from panel_io.bridge import YAMBDA_LARGE, VK_CLUSTERS, VK_CLUSTER_GROUP
from panel_io.item_context import DIM
from panel_io.listens import BASE, check_base_layout
from panel_io.repertoire import INTERVAL_WIDTH, TRAIN_ENDS, WINDOWS

END = TRAIN_ENDS["A01"]
GROUP = "早期曲目"
FIELDS = (
    *(f"taste_{scope}_{i:02}" for scope in ("all", "qualified") for i in range(DIM)),
    "known_ratio", "qualified_known_ratio", "known_qualified_ratio",
)
WIDTH = INTERVAL_WIDTH + len(FIELDS)
MODES = ("masked", "quality", "all", "coverage")

# 01§2.1、02§5：独立服务只接受已登记的开发窗。不能扩展旧 WINDOWS，
# 它同时决定旧适配器可读取的最后一周。交付端不依赖宿主 rsi，由测试核对两侧排布。
DEVELOPMENT = {
    "train": {11: ("A01",), 13: ("R13",), 15: ("R15",), 17: ("R17",), 19: ("A02",)},
    "inference": {23: ("J1",), 27: ("J2", "A03")},
}


TRANSFER = "T11"
# 01 §8、04 §4。沿用旧档位身份，新档位必须由只读准备计划选定并逐批绑定。
TRANSFER_SIZES = {1: "next-yambda-holdout-v1", 10: "next-yambda-holdout-p10-v1",
                  100: "next-yambda-holdout-p100-v1"}
# 04 §4。U11 仅扩无标签历史。训练与留出标签仍严格来自原 1% 层。
HISTORY_TRANSFER = "U11"
HISTORY_SIZES = {10: "next-yambda-holdout-p10-s1-v1", 100: "next-yambda-holdout-p100-s1-v1"}
TRANSFER_MODES = {mode: (pct, pct) for pct, mode in TRANSFER_SIZES.items()}
TRANSFER_MODES.update({mode: (pct, 1) for pct, mode in HISTORY_SIZES.items()})
# 01 §8。低活跃样本只进入特征流。单窗起点由已冻结坐标、终点由首次判定时点确定。
SPARSE_SIZES = {p: f"next-yambda-history-p{p}-s1-observed-v1" for p in TRANSFER_SIZES}
TRANSFER_MODES.update({mode: (p, 1) for p, mode in SPARSE_SIZES.items()})
TRANSFER_ENDS = range(END, min(DEVELOPMENT["inference"]) - 4 + 1)
TRANSFER_ANCHORS = {f"{prefix}{e}" for e in TRANSFER_ENDS for prefix in "TUV"}
EXPANDED_ANCHORS = {a for a in TRANSFER_ANCHORS if a[0] in "UV"}


TRANSFER_TASKS = ("drop_50", "drop_75", "drop_days_50")
# 01§8。档位只描述采样。旧凭据保留原数据身份，周计数投影不借用音乐域名称。
WEEKLY_MODES = {m.replace("next-yambda-", "next-weekly-"): m for m in TRANSFER_MODES}
WEEKLY_TASKS = ("drop_50", "drop_75")
TRANSFER_PROFILES = {YAMBDA_LARGE: ("yambda", TRANSFER_TASKS), "vk_lsvd": ("vk", WEEKLY_TASKS)}


def accepts(dataset, mode, end):
    """各域沿用自己的截止证明。周计数的最晚窗口由覆盖清单决定。"""
    if type(dataset) is not str or dataset not in TRANSFER_PROFILES or type(mode) is not str or type(end) is not int:
        return False
    if dataset == YAMBDA_LARGE:
        return mode in TRANSFER_MODES and end in TRANSFER_ENDS
    return mode in WEEKLY_MODES and end >= END


def transfer_anchor(mode, end):
    """01 §8。旧 T11、U11 名称不变。V 额外包含有历史、未达主任务门槛的训练用户。"""
    if type(end) is not int or not (end >= END if mode in WEEKLY_MODES else
                                    mode in TRANSFER_MODES and end in TRANSFER_ENDS):
        raise ValueError("01 §8：迁移档位或时点越界")
    mode = WEEKLY_MODES.get(mode, mode)
    prefix = "V" if mode in SPARSE_SIZES.values() else "U" if mode in HISTORY_SIZES.values() else "T"
    return f"{prefix}{end}"


def is_transfer(meta):
    if meta.contract_version != "1.9" or meta.dataset not in TRANSFER_PROFILES:
        return False
    # 04§4：原域报表摘要只带锚点名。加载完整视图时 check_development 仍逐窗核对时点。
    if meta.dataset == YAMBDA_LARGE:
        return meta.anchor in TRANSFER_ANCHORS
    return meta.anchor in tuple(f"{prefix}{meta.feature_end}" for prefix in "TUV")


def weekly_columns():
    """01§5：周统计、均值、标准差、最大值的字段次序与变换均需一致。"""
    groups = ["活跃", "活跃", "有效次数"] + ["反馈"]*6 + ["时长"]*5 + [VK_CLUSTER_GROUP]*4
    return [dict(name=f"c_{i:03}", kind="numeric", group=g,
                 transform="log1p" if i < len(groups) else "none") for i, g in enumerate(groups * 4)]


def _weekly(meta, role):
    e = meta.feature_end
    expected = weekly_columns()
    if (role not in ("train", "inference") or e < END or meta.schema_version != "panel-2"
            or meta.feature_start != e - 11 or meta.n_periods != 12 or meta.period_unit != "week"
            or meta.static or len(meta.tasks) != 1 or not set(meta.tasks) <= set(WEEKLY_TASKS)
            or len(meta.columns) != len(expected) or len(meta.fitted) != 1):
        raise ValueError("01§8：周计数迁移任务、时间或列布局不符")
    task, = meta.tasks.values()
    fit, = meta.fitted
    if (task.eval_users is not None or (task.label_start, task.label_end, task.available_at) != (e+1, e+4, e+4)
            or fit.name != VK_CLUSTERS or fit.max_period != END):
        raise ValueError("01§9：监督可用期或冻结坐标不符")
    for c, spec in zip(meta.columns, expected, strict=True):
        if (any(getattr(c, k) != v for k, v in spec.items())
                or any(v is not None for v in (c.n_values, c.window, c.reveal_lag, c.negatives))):
            raise ValueError("01§5：迁移周统计字段不符")
    return check_digest(fit.sha256)


def is_development_layout(meta):
    """不能靠删除最后一组的分组名跳过坐标校验。"""
    return is_transfer(meta) or (meta.contract_version in ("1.1", "1.6") and meta.dataset == YAMBDA_LARGE
            and (len(meta.columns) == WIDTH or any(c.group == GROUP for c in meta.columns)))


def check_development(meta, role):
    """01§5、§9：角色由调用入口给定，不能由面板自报。单个视图不决定整轮排布。"""
    e = meta.feature_end
    if is_transfer(meta) and meta.dataset != YAMBDA_LARGE:
        return _weekly(meta, role)
    aliases = DEVELOPMENT.get(role, {}).get(e)
    if meta.contract_version == "1.6":
        # 新训练投影按首窗坐标和首个判定时点推导可用区间，旧七窗清单仍逐名核对。
        if (role != "train" or meta.anchor != f"W{e}" or e < END or e + 4 > min(DEVELOPMENT["inference"])):
            raise ValueError("01§8：新训练窗越过冻结坐标或原问题的判定时点")
        aliases = (meta.anchor,)
    transfer = is_transfer(meta)
    if transfer:
        if (role not in ("train", "inference") or e not in TRANSFER_ENDS or len(meta.tasks) != 1
                or not set(meta.tasks) <= set(TRANSFER_TASKS)):
            raise ValueError("01§8：迁移任务、角色或训练时点未登记")
        aliases = tuple(f"{prefix}{e}" for prefix in "TUV")
    if (not aliases or meta.anchor not in (*aliases, f"W{e}") or meta.dataset != YAMBDA_LARGE
            or (not transfer and meta.contract_version not in ("1.1", "1.6")) or meta.schema_version != "panel-2"
            or meta.feature_start != e - 11 or meta.n_periods != 12 or meta.period_unit != "week"
            or meta.static or len(meta.columns) != WIDTH or (not transfer and set(meta.tasks) != {"drop_50"})):
        raise ValueError("01§3、§5、02§5：首轮开发视图的角色、时间窗、版本或列布局不符")
    task = next(iter(meta.tasks.values()))
    if transfer and (task.available_at != e + 4 or task.eval_users is not None):
        raise ValueError("01§8：只接受训练内四周结果及隔离视图")
    if (task.label_start != e + 1 or task.label_end != e + 4 or task.available_at < task.label_end
            or (role == "train" and task.available_at > min(DEVELOPMENT["inference"]))):
        raise ValueError("01§2.1、§9：首轮四周目标或监督可用期不符")
    check_base_layout(meta)
    for i, c in enumerate(meta.columns[BASE:INTERVAL_WIDTH], BASE):
        group = repertoire.GROUP if i < repertoire.WIDTH else repertoire.INTERVAL_GROUP
        if (c.name, c.kind, c.transform, c.group) != (f"c_{i:03}", "numeric", "log1p", group):
            raise ValueError(f"01§3、§5：首轮复听或时距布局第 {i} 列不符")
    if any(any(value is not None for value in (c.n_values, c.window, c.reveal_lag, c.negatives))
           for c in meta.columns):
        raise ValueError("01§5：首轮数值列不能携带枚举或历史标签定义")
    return _coordinates(meta)


def check_digest(value):
    if (not isinstance(value, str) or len(value) != 64
            or any(c not in "0123456789abcdef" for c in value)):
        raise ValueError("01 §9：早期曲目需要冻结权重的十六进制 SHA-256 摘要")
    return value


def check_frozen(meta):
    """列名相同但方向不同的两套向量不能在多窗训练、推理或独立对照间替换。"""
    if meta.contract_version == "1.6" or is_transfer(meta):
        return check_development(meta, "train")
    if meta.contract_version == "1.1":
        # 指纹只核对结构与坐标。实际挂载还要用请求的角色核对，不能用末周替代授权。
        role = "train" if meta.feature_end in DEVELOPMENT["train"] else "inference"
        return check_development(meta, role)
    if (
        meta.dataset != YAMBDA_LARGE or WINDOWS.get(meta.anchor) != meta.feature_end
        or meta.n_periods != 12 or meta.period_unit != "week"
        or meta.feature_start != meta.feature_end - 11
        or len(meta.columns) != WIDTH
    ):
        raise ValueError("01 §3、§9：早期曲目只用于同一首窗词表下的 5b 十二周面板")
    return _coordinates(meta)


def _coordinates(meta):
    if len(meta.fitted) != 1:
        raise ValueError("01 §9：早期曲目须有且仅有一份冻结向量")
    ref = meta.fitted[0]
    if ref.name != "item_context" or ref.max_period != END or ref.max_period > meta.feature_end:
        raise ValueError("01 §9：三窗和下一窗均须使用首窗末冻结的曲目向量")
    for i, c in enumerate(meta.columns[INTERVAL_WIDTH:], INTERVAL_WIDTH):
        if (c.name, c.kind, c.transform, c.group) != (f"c_{i:03}", "numeric", "none", GROUP):
            raise ValueError(f"01 §3：早期曲目第 {i} 列必须保留原方向或覆盖率")
    return check_digest(ref.sha256)
