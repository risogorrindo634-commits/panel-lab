"""04 §2、§4：可复算的 Yambda 用户状态演化监督对照。只提案，不发令或登记。"""

from rsi import first_round
from rsi.policy import SEEDS
from rsi.schema import digest, legacy_recipe as recipe, require


# 对照同时改变时不能继续声称参数匹配。按已有配方的规范 JSON 复核，版本变化另立提案。
BASELINES = {
    "joint_E": "8f48234a771e3960e7329feb855922207d4e481c8025832d6683a4df5bf2ccc4",
    "joint_J": "83b11a11227586bfb2b26d183f0544f34749bb62c95b0c724dfd125dfeb11a75",
}
INITIAL_CHANGES = {
    "pwm_single": ("pwm_grouping", "single"),
    "pwm_mean": ("pwm_state", False),
    "pwm_block": ("pwm", "block"),
    "pwm_no_conv": ("enc_layers", 0),
}


def variants(*, initial=False):
    """首轮拆分组数和编码路径，本轮拆分跨周传递与每周状态读出。"""
    # 03 §4.1：346 列、批量 512 的独立算子核对见 doc/pwm/ascend.md。宽表仍可显式分块。
    base = dict(d_model=64, n_heads=4, d_col=8, n_layers=1, enc_layers=1, n_bins=8,
                column_chunks=1, recompute_chunks=False, dropout=0.3, use_shortcut=False,
                input_layer="columns", pwm="factored", pwm_state=True,
                pwm_causal=True, pwm_grouping="semantic")
    if initial:
        return {"pwm_base": base, **{arm: {**base, k: v} for arm, (k, v) in INITIAL_CHANGES.items()}}
    # 04 §4：对照的原始模型摘要不变。只有启用的均值路径才写入配方。
    primary = dict(base, pwm_bridge_mean=True)
    models = {PRIMARY: primary}
    for arm, diff in CHANGES.items():
        model = dict(primary, **diff)
        for key in ("pwm_bridge_mean", "pwm_readout_mean"):
            if model.get(key) is False:
                del model[key]
        models[arm] = model
    return models


ROUTE = "pwm-yambda-v1"
TRAIN_ENDS = (11, 13, 15, 17, 19)
INITIAL_MAIN = (*BASELINES, "pwm_base")
INITIAL_ARMS = (*INITIAL_MAIN, *INITIAL_CHANGES)
PRIMARY = "pwm_bridge_mean"
MAIN = (*BASELINES, PRIMARY)
# 04 §4：以下差异均相对主候选。多开关的行须与其相邻对照配对，不能作单因素结论。
CHANGES = {
    "pwm_base": dict(pwm_bridge_mean=False),
    "pwm_both_mean": dict(pwm_readout_mean=True),
    "pwm_readout_mean": dict(pwm_bridge_mean=False, pwm_readout_mean=True),
    "pwm_local_mean": dict(pwm="local"),
    "pwm_local_state": dict(pwm="local", pwm_bridge_mean=False),
    "pwm_mean": dict(pwm_bridge_mean=False, pwm_state=False),
}
ARMS = (*MAIN, *CHANGES)
# 每行自左减右。同期注意力仍能利用逐列时间卷积。前两项之差才是跨周交互效应。
CONTRASTS = {
    "message": (PRIMARY, "pwm_base"),
    "local_message": ("pwm_local_mean", "pwm_local_state"),
    "mean_history": (PRIMARY, "pwm_local_mean"),
    "state_history": ("pwm_base", "pwm_local_state"),
    "readout": ("pwm_readout_mean", "pwm_base"),
    "readout_after_mean": ("pwm_both_mean", PRIMARY),
    "message_before_mean": ("pwm_both_mean", "pwm_readout_mean"),
    "remove_state": ("pwm_mean", "pwm_both_mean"),
    "capacity": (PRIMARY, "joint_J"),
    "incumbent": (PRIMARY, "joint_E"),
}


def recipes(directory, *, initial=False):
    """从已登记原版复核后统一切换分片暂存，保留种子和读取次序。各臂独立。"""
    require(first_round._network_pair(directory) == BASELINES,
            "03 §3、04 §4：对照配方变化，重新审查提案")
    models = {arm: first_round._document(directory / (arm + ".json")) for arm in BASELINES}
    require({arm: digest(value) for arm, value in models.items()} == BASELINES,
            "03 §5.1：对照读取前后不一致")
    train = dict(models["joint_J"]["train"], stream_order="shard")
    for arm, settings in variants(initial=initial).items():
        models[arm] = dict(name=arm, model=settings)
    for config in models.values():
        config["train"] = dict(train)
        recipe(config)
    return models


def outline(models, *, initial=False):
    """提前固定目标、因素、谱系、顺序和费用计数。摘要只供审核，不能替代签发。"""
    arms = INITIAL_ARMS if initial else ARMS
    main = INITIAL_MAIN if initial else MAIN
    controls = ({arm: dict(field=k, value=v) for arm, (k, v) in INITIAL_CHANGES.items()}
                if initial else {arm: dict(changes=dict(diff)) for arm, diff in CHANGES.items()})
    require(tuple(models) == arms, "04 §4：小试候选顺序或数量变化")
    goal = dict(route=ROUTE, task="drop_50", train_ends=list(TRAIN_ENDS), seeds=list(SEEDS),
                labels="train", metric_source="last_epoch_train_holdout", test_queries=0,
                reference="joint_J", primary=main[-1], promoted=False)
    classes = dict(main=list(main), parent=main[-1], controls=controls,
                   recipes={arm: digest(models[arm]) for arm in arms})
    if not initial:
        # JSON 规范化会重排对象键。显式保留排队次序和成对方向，防止重排、事后倒置仍沿用摘要。
        classes.update(order=list(arms), contrasts={k: list(v) for k, v in CONTRASTS.items()})
    return dict(goal=goal, classes=classes, goal_sha256=digest(goal), classes_sha256=digest(classes),
                trials=len(arms) * len(SEEDS), queries=0)


def bridge_proposal(code):
    """04 §4：保留第二轮原始配方和声明，供回看和跨批拒绝测试。"""
    pair = recipes(code / "recipes")
    plan = outline(pair)
    return dict(pair=pair, goal=plan["goal"], classes=plan["classes"])


GROUP_PRIMARY = "pwm_balanced_mean"
GROUP_PARENT = "pwm_mean"
GROUP_SINGLE = "pwm_single_mean"


def grouping_proposal(directory):
    """04 §4：固定组均值架构，比较均衡、语义与单组。所有对照在同一批内配对。"""
    previous = recipes(directory)
    original = previous[GROUP_PARENT]
    # 04 §4：选择已经在两批中出现过的 N，沿用同一数值编码与时间通路。
    # 任何旧配方的漂移都需要新假设，不能只保留一个相同的实验名字。
    require(digest(original) == "b039854f1296df44a87395872bf45ecd6165f29c1bb971af136243eac8a29d14",
            "04 §4：组均值父配方发生变化，停止使用原分组假设")
    pair = {k: previous[k] for k in BASELINES}
    for name, grouping in ((GROUP_PRIMARY, "balanced"), (GROUP_PARENT, "semantic"), (GROUP_SINGLE, "single")):
        config = dict(name=name, model=dict(original["model"], pwm_grouping=grouping),
                      train=dict(original["train"]))
        recipe(config)
        pair[name] = config
    # 04 §4：实验卡的两个对照相对本批主候选声明。科学起点 N 同时保留原配方复训。
    controls = {k: dict(changes=dict(pwm_grouping=pair[k]["model"]["pwm_grouping"]))
                for k in (GROUP_PARENT, GROUP_SINGLE)}
    contrasts = dict(balanced_semantic=[GROUP_PRIMARY, GROUP_PARENT],
                     balanced_single=[GROUP_PRIMARY, GROUP_SINGLE],
                     semantic_single=[GROUP_PARENT, GROUP_SINGLE],
                     capacity=[GROUP_PRIMARY, "joint_J"], incumbent=[GROUP_PRIMARY, "joint_E"])
    classes = dict(main=[*BASELINES, GROUP_PRIMARY], parent=GROUP_PRIMARY,
                   controls=controls, recipes={k: digest(v) for k, v in pair.items()},
                   order=list(pair), contrasts=contrasts)
    goal = dict(outline(previous)["goal"], primary=GROUP_PRIMARY)
    return dict(pair=pair, goal=goal, classes=classes)


# 04 §4：只由当前版本选定上批的一个聚合方案。载入、执行及回放不得再择优。
WINDOW_PARENT = GROUP_PARENT
WINDOW_MAIN = "pwm_delta4"
WINDOW_CONTROLS = {
    "pwm_level4": dict(pwm_window="level"),
    "pwm_relative4": dict(pwm_window="relative"),
    "pwm_delta1": dict(pwm_span=1),
    "pwm_level1": dict(pwm_window="level", pwm_span=1),
}


def window_proposal(directory):
    """04 §2、§4：在固定分组与训练人群上比较近期水平、相邻差和有界差。"""
    old = grouping_proposal(directory)
    original = old["pair"][WINDOW_PARENT]
    require(WINDOW_PARENT in (GROUP_PRIMARY, GROUP_PARENT, GROUP_SINGLE)
            and original["model"]["pwm"] == "factored" and not original["model"]["pwm_state"],
            "04 §4：分窗参照必须来自上批的组均值路径")
    pair = {k: old["pair"][k] for k in BASELINES}
    main = dict(original["model"], pwm_window="delta", pwm_span=4)
    for k in (WINDOW_MAIN, WINDOW_PARENT, *WINDOW_CONTROLS):
        if k == WINDOW_PARENT:
            pair[k] = original
        else:
            pair[k] = dict(name=k, model={**main, **WINDOW_CONTROLS.get(k, {})}, train=dict(original["train"]))
        recipe(pair[k])
    contrasts = dict(change_four=[WINDOW_MAIN, "pwm_level4"], change_one=["pwm_delta1", "pwm_level1"],
                     span_delta=[WINDOW_MAIN, "pwm_delta1"], span_level=["pwm_level4", "pwm_level1"],
                     relative=["pwm_relative4", WINDOW_MAIN], delta_base=[WINDOW_MAIN, WINDOW_PARENT],
                     level_base=["pwm_level4", WINDOW_PARENT], capacity=[WINDOW_MAIN, "joint_J"],
                     incumbent=[WINDOW_MAIN, "joint_E"])
    # 03 §4.2：原样复训的旧模型不带新增参数，单独记账，不纳入等容量结构中。
    classes = dict(main=[*BASELINES, WINDOW_MAIN, WINDOW_PARENT], parent=WINDOW_MAIN,
                   controls={k: dict(changes=dict(diff)) for k, diff in WINDOW_CONTROLS.items()},
                   recipes={k: digest(v) for k, v in pair.items()}, order=list(pair), contrasts=contrasts)
    return dict(pair=pair, goal=dict(old["goal"], primary=WINDOW_MAIN), classes=classes)


# 04 §4：上一轮选中的字段和时间路径在提交时固定。只比较数值刻度。
GRID_PARENT = WINDOW_PARENT
GRID_MAIN = "pwm_grid_sparse"
GRID_FIXED = "pwm_grid_fixed"
GRID_LINEAR = "pwm_grid_linear"


def grid_proposal(directory):
    """比较原八段、标准化固定八段、按列回退和不同容量的标量投影。"""
    old = window_proposal(directory)
    require(GRID_PARENT in (WINDOW_PARENT, WINDOW_MAIN, *WINDOW_CONTROLS), "04 §4：分段父项须来自分窗对照")
    base = old["pair"][GRID_PARENT]
    numeric = base["model"]
    require(numeric["n_bins"] == 8 and numeric.get("pwm_grid", "default") == "default"
            and numeric["pwm"] == "factored" and numeric["pwm_causal"],
            "04 §4：须从同一因果网络的八段分位数开始")
    pair = {k: old["pair"][k] for k in BASELINES}
    for name, change in ((GRID_MAIN, dict(pwm_grid="sparse")), (GRID_PARENT, None),
                         (GRID_LINEAR, dict(n_bins=0)), (GRID_FIXED, dict(pwm_grid="fixed"))):
        pair[name] = base if change is None else dict(
            name=name, model={**numeric, **change}, train=dict(base["train"]))
        recipe(pair[name])
    # 标量投影同时改变参数量与训练统计的读取次数，独立列为整体对照。
    contrasts = dict(sparse_quantile=[GRID_MAIN, GRID_PARENT], fixed_quantile=[GRID_FIXED, GRID_PARENT],
                     sparse_fixed=[GRID_MAIN, GRID_FIXED], linear_quantile=[GRID_LINEAR, GRID_PARENT],
                     sparse_linear=[GRID_MAIN, GRID_LINEAR], capacity=[GRID_MAIN, "joint_J"],
                     incumbent=[GRID_MAIN, "joint_E"])
    classes = dict(main=[*BASELINES, GRID_MAIN, GRID_PARENT, GRID_LINEAR], parent=GRID_MAIN,
                   controls={GRID_FIXED: dict(changes=dict(pwm_grid="fixed"))},
                   recipes={k: digest(v) for k, v in pair.items()}, order=list(pair), contrasts=contrasts)
    return dict(pair=pair, goal=dict(old["goal"], primary=GRID_MAIN), classes=classes)


# 04 §4：固定上一轮的数值与时间路径，只改变幅度统计的位置和回看期数。
HISTORY_PARENT = GRID_PARENT
HISTORY_MAIN = "pwm_field11"
HISTORY_CONTROLS = {
    "pwm_group11": dict(pwm_change="group"),
    # 04 §4：第四轮短窗优于四周差分，改用紧邻上一周，另和等参数当期投影配对。
    "pwm_field1": dict(pwm_lags=1),
    "pwm_group1": dict(pwm_change="group", pwm_lags=1),
    "pwm_field0": dict(pwm_lags=0),
}


def _matched(old, primary, repeat, main, controls, contrasts):
    """04 §4：同一训练配方，同批复训参照。未匹配参数量的原模型不纳入等容量对照。"""
    base = old["pair"][repeat]
    pair = {k: old["pair"][k] for k in BASELINES}
    for k in (primary, repeat, *controls):
        if k == repeat:
            pair[k] = base
        else:
            pair[k] = dict(name=k, model={**main, **controls.get(k, {})}, train=dict(base["train"]))
        recipe(pair[k])
    classes = dict(main=[*BASELINES, primary, repeat], parent=primary,
                   controls={k: dict(changes=dict(diff)) for k, diff in controls.items()},
                   recipes={k: digest(v) for k, v in pair.items()}, order=list(pair), contrasts=contrasts)
    return dict(pair=pair, goal=dict(old["goal"], primary=primary), classes=classes)


def history_proposal(directory):
    """同等容量下，比较先合并再计算幅度与先计算幅度再合并。"""
    old = grid_proposal(directory)
    require(HISTORY_PARENT in (GRID_PARENT, GRID_MAIN, GRID_FIXED, GRID_LINEAR), "04 §4：逐列对照须来自刻度实验")
    base = old["pair"][HISTORY_PARENT]
    require(base["model"]["pwm"] == "factored" and base["model"]["pwm_causal"]
            and base["model"].get("pwm_change", "off") == "off", "04 §4：逐列对照须从同一因果模型开始")
    main = dict(base["model"], pwm_change="field", pwm_lags=11)
    contrasts = dict(before_full=[HISTORY_MAIN, "pwm_group11"], before_short=["pwm_field1", "pwm_group1"],
                     span_field=[HISTORY_MAIN, "pwm_field1"], span_group=["pwm_group11", "pwm_group1"],
                     level=[HISTORY_MAIN, "pwm_field0"], original=[HISTORY_MAIN, HISTORY_PARENT],
                     recent_level=["pwm_field1", "pwm_field0"], recent_original=["pwm_field1", HISTORY_PARENT],
                     recent_capacity=["pwm_field1", "joint_J"], recent_incumbent=["pwm_field1", "joint_E"],
                     capacity=[HISTORY_MAIN, "joint_J"], incumbent=[HISTORY_MAIN, "joint_E"])
    return _matched(old, HISTORY_MAIN, HISTORY_PARENT, main, HISTORY_CONTROLS, contrasts)


# 04 §4：仅改变两个记忆通道的时间尺度，不更换原有跨期注意力及读出。
MEMORY_PARENT = HISTORY_PARENT
MEMORY_MAIN = "pwm_fs"
MEMORY_CONTROLS = {"pwm_" + k: dict(pwm_memory=k) for k in ("sf", "ff", "ss", "uu")}


def memory_proposal(directory):
    """检查快慢是否互补。两个通道的顺序都要与三个同速对照比较。"""
    old = history_proposal(directory)
    require(MEMORY_PARENT in (HISTORY_PARENT, HISTORY_MAIN, *HISTORY_CONTROLS),
            "04 §4：双通道参照必须是上一轮实际配方")
    base = old["pair"][MEMORY_PARENT]
    require(base["model"]["pwm"] == "factored" and base["model"]["pwm_causal"]
            and base["model"].get("pwm_memory", "off") == "off", "04 §4：记忆对照需从同一因果模型开始")
    main = dict(base["model"], pwm_memory="fs")
    contrasts = dict(fast=[MEMORY_MAIN, "pwm_ff"], slow=[MEMORY_MAIN, "pwm_ss"],
                     uniform=[MEMORY_MAIN, "pwm_uu"], reverse_fast=["pwm_sf", "pwm_ff"],
                     reverse_slow=["pwm_sf", "pwm_ss"], reverse_uniform=["pwm_sf", "pwm_uu"],
                     order=[MEMORY_MAIN, "pwm_sf"], original=[MEMORY_MAIN, MEMORY_PARENT],
                     capacity=[MEMORY_MAIN, "joint_J"], incumbent=[MEMORY_MAIN, "joint_E"])
    return _matched(old, MEMORY_MAIN, MEMORY_PARENT, main, MEMORY_CONTROLS, contrasts)


# 04 §4：固定原有字段路径与读出，限定只检索同一用户自己的历史。
MATCH_PARENT = MEMORY_PARENT
MATCH_MAIN = "pwm_combined"
MATCH_CONTROLS = {"pwm_" + k: dict(pwm_match=k) for k in ("similar", "recent", "flat", "opposite")}


def match_proposal(directory):
    """比较有无时间衰减时的内容匹配，并用反转相似度检验方向性。"""
    old = memory_proposal(directory)
    require(MATCH_PARENT in (MEMORY_PARENT, MEMORY_MAIN, *MEMORY_CONTROLS),
            "04 §4：相似周参照必须是上一轮实际配方")
    base = old["pair"][MATCH_PARENT]
    require(base["model"]["pwm"] == "factored" and base["model"]["pwm_causal"]
            and base["model"].get("pwm_match", "off") == "off", "04 §4：相似周须在因果网络上进行配对")
    main = dict(base["model"], pwm_match="combined")
    contrasts = dict(match_recent=[MATCH_MAIN, "pwm_recent"], match_uniform=["pwm_similar", "pwm_flat"],
                     time_content=[MATCH_MAIN, "pwm_similar"], time_uniform=["pwm_recent", "pwm_flat"],
                     direction=[MATCH_MAIN, "pwm_opposite"], original=[MATCH_MAIN, MATCH_PARENT],
                     capacity=[MATCH_MAIN, "joint_J"], incumbent=[MATCH_MAIN, "joint_E"])
    return _matched(old, MATCH_MAIN, MATCH_PARENT, main, MATCH_CONTROLS, contrasts)


# 04 §4：在同一分组内，比较动态选择、静态偏好与纯缩放。
POOL_PARENT = MATCH_PARENT
POOL_MAIN = "pwm_dynamic"
POOL_CONTROLS = {"pwm_" + k: dict(pwm_pool=k) for k in ("fixed", "dynamic_raw", "fixed_raw", "scale")}


def pool_proposal(directory):
    """均值基线之外的五组各增加每列一个参数，主候选用当期向量幅度调整权重。"""
    old = match_proposal(directory)
    require(POOL_PARENT in (MATCH_PARENT, MATCH_MAIN, *MATCH_CONTROLS),
            "04 §4：组内加权参照必须是上一轮实际配方")
    base = old["pair"][POOL_PARENT]
    require(base["model"]["pwm"] == "factored" and base["model"]["pwm_causal"]
            and base["model"].get("pwm_pool", "off") == "off", "04 §4：组内加权须从等权因果网络出发")
    main = dict(base["model"], pwm_pool="dynamic")
    contrasts = dict(normalized=[POOL_MAIN, "pwm_fixed"], unnormalized=["pwm_dynamic_raw", "pwm_fixed_raw"],
                     dynamic_mass=[POOL_MAIN, "pwm_dynamic_raw"], fixed_mass=["pwm_fixed", "pwm_fixed_raw"],
                     selection=[POOL_MAIN, "pwm_scale"], original=[POOL_MAIN, POOL_PARENT],
                     capacity=[POOL_MAIN, "joint_J"], incumbent=[POOL_MAIN, "joint_E"])
    return _matched(old, POOL_MAIN, POOL_PARENT, main, POOL_CONTROLS, contrasts)


# 04 §4：把历史周权重和跨周内容的来源拆开。同期注意力、层数、参数和末周读出不变。
AXIS_PARENT = POOL_PARENT
AXIS_MAIN = "pwm_linked"
AXIS_CONTROLS = {"pwm_" + k: dict(pwm_axis=k) for k in ("weights", "values", "shared", "pooled")}


def axis_proposal(directory):
    """比较哪些组能独立选周、传递内容和接收历史消息。"""
    old = pool_proposal(directory)
    require(AXIS_PARENT in (POOL_PARENT, POOL_MAIN, *POOL_CONTROLS),
            "04 §4：分组跨周注意力需复用上一轮实际配方")
    base = old["pair"][AXIS_PARENT]
    require(base["model"]["pwm"] == "factored" and base["model"]["pwm_causal"]
            and not base["model"]["pwm_state"] and base["model"].get("pwm_axis", "off") == "off",
            "04 §4：分组跨周注意力须从所有组共用一条因果历史开始")
    main = dict(base["model"], pwm_axis="linked")
    contrasts = dict(own_keys=[AXIS_MAIN, "pwm_values"], mean_keys=["pwm_weights", "pwm_shared"],
                     own_content=[AXIS_MAIN, "pwm_weights"], mean_content=["pwm_values", "pwm_shared"],
                     both=[AXIS_MAIN, "pwm_shared"], delivery=[AXIS_MAIN, "pwm_pooled"],
                     replication=["pwm_shared", AXIS_PARENT], original=[AXIS_MAIN, AXIS_PARENT],
                     capacity=[AXIS_MAIN, "joint_J"], incumbent=[AXIS_MAIN, "joint_E"])
    return _matched(old, AXIS_MAIN, AXIS_PARENT, main, AXIS_CONTROLS, contrasts)


# 04 §4：对齐主网在锚点读出上已有的计数分支。五个对照的投影形状相同，实际有效输入不同。
VOLUME_PARENT = AXIS_PARENT
VOLUME_MAIN = "pwm_volume_full"
VOLUME_CONTROLS = {"pwm_volume_" + k: dict(pwm_volume=k) for k in ("total", "profile", "zero", "sorted")}


def volume_proposal(directory):
    """检验任务专用的读出分支能否解释部分差距。各臂共用主任务、五窗和同一个状态骨干。"""
    old = axis_proposal(directory)
    require(VOLUME_PARENT in (AXIS_PARENT, AXIS_MAIN, *AXIS_CONTROLS),
            "04 §4：任务读出的参照必须是上一轮实际配方")
    base = old["pair"][VOLUME_PARENT]
    require(base["model"]["pwm"] == "factored" and base["model"]["pwm_causal"]
            and not base["model"]["pwm_state"] and base["model"].get("activity", "off") == "off"
            and base["model"].get("pwm_volume", "off") == "off",
            "04 §4：任务读出须从没有活动支路的因果分解模型开始")
    mode = old["pair"]["joint_J"]["model"]["activity"]
    require(mode == old["pair"]["joint_E"]["model"]["activity"] == "qualified",
            "04 §2：只复用两个主对照已有的有效次数分支")
    main = dict(base["model"], pwm_volume="full", activity=mode)
    contrasts = dict(signal=[VOLUME_MAIN, "pwm_volume_zero"], original=[VOLUME_MAIN, VOLUME_PARENT],
                     total_with=[VOLUME_MAIN, "pwm_volume_profile"],
                     total_alone=["pwm_volume_total", "pwm_volume_zero"],
                     profile_with=[VOLUME_MAIN, "pwm_volume_total"],
                     profile_alone=["pwm_volume_profile", "pwm_volume_zero"],
                     chronology=[VOLUME_MAIN, "pwm_volume_sorted"],
                     bias_only=["pwm_volume_zero", VOLUME_PARENT],
                     capacity=[VOLUME_MAIN, "joint_J"], incumbent=[VOLUME_MAIN, "joint_E"])
    return _matched(old, VOLUME_MAIN, VOLUME_PARENT, main, VOLUME_CONTROLS, contrasts)


# 04 §4：匹配参数表和任务读出，仅改变两处在当周状态形成前能查阅的历史。
PATHS_PARENT = VOLUME_PARENT
PATHS_MAIN = "pwm_paths_flat"
PATHS_CONTROLS = {"pwm_paths_" + mode: dict(pwm_paths=mode)
                  for mode in ("self", "learn_point", "flat_point", "self_point")}


def paths_proposal(directory):
    """列内历史与跨周注意力能互相替代吗。查阅当周、因果等权或内容加权，逐种子检验。"""
    old = volume_proposal(directory)
    require(PATHS_PARENT in (VOLUME_PARENT, VOLUME_MAIN), "04 §4：时间通路只接受上一轮规定的两个起点")
    base = old["pair"][PATHS_PARENT]
    require(base["model"].get("pwm_paths", "off") == "off"
            and base["model"]["pwm"] == "factored" and not base["model"]["pwm_state"]
            and base["model"]["pwm_causal"] and base["model"]["enc_layers"] > 0,
            "04 §4：时间通路需要原始的逐列卷积与跨周注意力")
    main = dict(base["model"], pwm_paths="flat")
    local, learn, flat, point = (f"pwm_paths_{v}" for v in ("self", "learn_point", "flat_point", "self_point"))
    contrasts = dict(uniform_conv=[PATHS_MAIN, PATHS_PARENT], uniform_point=[flat, learn],
                     past_conv=[PATHS_MAIN, local], past_point=[flat, point],
                     learned_conv=[PATHS_PARENT, local], learned_point=[learn, point],
                     column_learned=[PATHS_PARENT, learn], column_flat=[PATHS_MAIN, flat],
                     column_local=[local, point],
                     capacity=[PATHS_MAIN, "joint_J"], incumbent=[PATHS_MAIN, "joint_E"])
    return _matched(old, PATHS_MAIN, PATHS_PARENT, main, PATHS_CONTROLS, contrasts)


# 04 §4：半数头保留原有注意力，另半数头在两个时间集合内分别归一化。
CONTRAST_PARENT = PATHS_PARENT
CONTRAST_MAIN = "pwm_contrast_learn_delta"
CONTRAST_CONTROLS = {"pwm_contrast_" + mode: dict(pwm_contrast=mode)
                     for mode in ("learn_mean", "fixed_delta", "fixed_mean", "spaced")}


def contrast_proposal(directory):
    """改变时间头的归一化与符号，复用字段层、位置、残差、前馈层、投影和任务头。"""
    old = paths_proposal(directory)
    require(CONTRAST_PARENT in (PATHS_PARENT, PATHS_MAIN), "04 §4：差分注意力须从上轮预登记的保留项出发")
    base = old["pair"][CONTRAST_PARENT]
    require(base["model"].get("pwm_contrast", "off") == "off" and base["model"]["n_heads"] == 4
            and base["model"].get("pwm_paths", "off") in ("off", "flat")
            and base["model"]["pwm"] == "factored" and not base["model"]["pwm_state"]
            and base["model"]["pwm_causal"], "04 §4：只接受具有四头完整因果前缀的原模型")
    main = dict(base["model"], pwm_contrast="learn_delta")
    mean, fixed, average, spaced = CONTRAST_CONTROLS
    contrasts = dict(learned_sign=[CONTRAST_MAIN, mean], fixed_sign=[fixed, average],
                     learned_delta=[CONTRAST_MAIN, fixed], learned_level=[mean, average],
                     adjacent=[CONTRAST_MAIN, spaced], original=[CONTRAST_MAIN, CONTRAST_PARENT],
                     split_level=[mean, CONTRAST_PARENT], capacity=[CONTRAST_MAIN, "joint_J"],
                     incumbent=[CONTRAST_MAIN, "joint_E"])
    return _matched(old, CONTRAST_MAIN, CONTRAST_PARENT, main, CONTRAST_CONTROLS, contrasts)


# 04 §4：以重复使用一种权重控制参数量。第二次同期交互从前一次输出中选取查询键和值。
REFINE_PARENT = CONTRAST_PARENT
REFINE_MAIN = "pwm_refine_both"
REFINE_CONTROLS = {"pwm_refine_" + mode: dict(pwm_refine=mode)
                   for mode in ("keys", "values", "neither", "global")}


def refine_proposal(directory):
    """比较相同的两个计算深度，仅改变第二次组间注意力是否使用更新后的查询键和值。"""
    old = contrast_proposal(directory)
    require(REFINE_PARENT in (CONTRAST_PARENT, CONTRAST_MAIN), "04 §4：二次注意力必须来自上轮保留范围")
    base = old["pair"][REFINE_PARENT]
    require(base["model"].get("pwm_refine", "off") == "off" and base["model"]["n_layers"] == 1
            and base["model"]["pwm"] == "factored" and base["model"]["pwm_causal"]
            and not base["model"]["pwm_state"], "04 §4：只复用完整的单层因果分解块")
    main = dict(base["model"], pwm_refine="both")
    keys, values, neither, shared = REFINE_CONTROLS
    contrasts = dict(revisit=[REFINE_MAIN, neither], original=[REFINE_MAIN, REFINE_PARENT],
                     refresh_with=[REFINE_MAIN, values], refresh_alone=[keys, neither],
                     contents_with=[REFINE_MAIN, keys], contents_alone=[values, neither],
                     resolved=[REFINE_MAIN, shared], global_only=[shared, neither],
                     depth_control=[neither, REFINE_PARENT],
                     capacity=[REFINE_MAIN, "joint_J"], incumbent=[REFINE_MAIN, "joint_E"])
    return _matched(old, REFINE_MAIN, REFINE_PARENT, main, REFINE_CONTROLS, contrasts)


def for_training_windows(plan, scope):
    """04 §4：按独立准备端核过的输入复用整组配对；单窗只关闭联合训练开关。"""
    joint = len(scope["train_ends"]) > 1
    pair = {arm: dict(cfg, train=dict(cfg["train"], joint=joint)) for arm, cfg in plan["pair"].items()}
    classes = dict(plan["classes"], recipes={name: digest(cfg) for name, cfg in pair.items()})
    return dict(pair=pair, goal={**plan["goal"], **scope}, classes=classes)


# 04 §4：回到两条已有信号的支路。沿用原配方，禁止从后续其他问题中临时挑换骨干。
WEEKPAIR_PARENT = "pwm_volume_total"
WEEKPAIR_MAIN = "pwm_volume_delta1"
WEEKPAIR_LEVEL = "pwm_volume_level1"


def weekpair_proposal(directory):
    """同一因果组均值模型，交叉计数读出与一周变化。额外保留两个当期水平对照。"""
    v = volume_proposal(directory)
    w = window_proposal(directory)
    base = WINDOW_PARENT
    require(base == VOLUME_PARENT == "pwm_mean" and WEEKPAIR_PARENT == "pwm_volume_total"
            and all(v["pair"][k] == w["pair"][k] for k in (*BASELINES, base))
            and dict(v["goal"], primary=w["goal"]["primary"]) == w["goal"],
            "04 §4：须使用第四轮和第十一轮共同的组均值骨干、训练配方和问题")
    old = v["pair"][WEEKPAIR_PARENT]
    require(old["model"] == dict(w["pair"][base]["model"], pwm_volume="total", activity="qualified"),
            "04 §4：只接收第十一轮固定的计数总量读出")
    pair = {k: v["pair"][k] for k in BASELINES}
    d, a = "pwm_delta1", "pwm_level1"
    for name in (WEEKPAIR_MAIN, WEEKPAIR_PARENT, base, d, a, WEEKPAIR_LEVEL):
        if name in (WEEKPAIR_MAIN, WEEKPAIR_LEVEL):
            mode = "delta" if name == WEEKPAIR_MAIN else "level"
            pair[name] = dict(name=name, model=dict(old["model"], pwm_span=1, pwm_window=mode),
                              train=dict(old["train"]))
        else:
            pair[name] = (v if name == WEEKPAIR_PARENT else w)["pair"][name]
        recipe(pair[name])
    for arm, mode in ((d, "delta"), (a, "level")):
        require(pair[arm]["model"] == dict(pair[base]["model"], pwm_span=1, pwm_window=mode)
                and pair[arm]["train"] == old["train"] == pair[base]["train"],
                "04 §4：须逐项复用原一周分窗，禁止改动训练配方或增加输入")
    contrasts = dict(delta_with=[WEEKPAIR_MAIN, WEEKPAIR_PARENT], delta_alone=[d, base],
                     level_with=[WEEKPAIR_LEVEL, WEEKPAIR_PARENT], level_alone=[a, base],
                     count_delta=[WEEKPAIR_MAIN, d], count_level=[WEEKPAIR_LEVEL, a],
                     count_only=[WEEKPAIR_PARENT, base], change_with=[WEEKPAIR_MAIN, WEEKPAIR_LEVEL],
                     change_alone=[d, a], capacity=[WEEKPAIR_MAIN, "joint_J"], incumbent=[WEEKPAIR_MAIN, "joint_E"])
    # 重训的四个原方案不补默认字段，完整保留其摘要。只有新增的两组配方是一处字段可互换的对照。
    classes = dict(main=[*BASELINES, WEEKPAIR_MAIN, WEEKPAIR_PARENT, base, d, a], parent=WEEKPAIR_MAIN,
                   controls={WEEKPAIR_LEVEL: dict(changes=dict(pwm_window="level"))},
                   recipes={k: digest(v) for k, v in pair.items()}, order=list(pair), contrasts=contrasts)
    return dict(pair=pair, goal=dict(v["goal"], primary=WEEKPAIR_MAIN), classes=classes)


# 同一历史和同一分解注意力，观察本周相对个人基准的偏离量。旧方案仍可按原提交复算。
RHYTHM_PARENT = WEEKPAIR_PARENT
RHYTHM_MAIN = "pwm_local_scaled"
RHYTHM_CONTROLS = {"pwm_" + key: dict(pwm_volume=key)
                   for key in ("local_plain", "lag_scaled", "lag_plain", "context")}


def rhythm_proposal(directory):
    """04 §4。用二乘二对照区分参考水平和历史波动尺度，在原总量读出上复验。"""
    old = weekpair_proposal(directory)
    base = old["pair"][RHYTHM_PARENT]
    require(RHYTHM_PARENT == "pwm_volume_total" and base["model"] == dict(
        old["pair"]["pwm_mean"]["model"], activity="qualified", pwm_volume="total")
        and base["train"] == old["pair"]["joint_E"]["train"] == old["pair"]["joint_J"]["train"],
        "04 §4：历史波动对照必须从已登记的有效总量分支出发")
    raw, lag, plain, context = RHYTHM_CONTROLS
    contrasts = dict(adaptive=[RHYTHM_MAIN, raw], adaptive_lag=[lag, plain],
                     center=[RHYTHM_MAIN, lag], center_plain=[raw, plain],
                     innovation=[RHYTHM_MAIN, context], context_only=[context, RHYTHM_PARENT],
                     original=[RHYTHM_MAIN, RHYTHM_PARENT], capacity=[RHYTHM_MAIN, "joint_J"],
                     incumbent=[RHYTHM_MAIN, "joint_E"])
    main = dict(base["model"], pwm_volume="local_scaled")
    return _matched(old, RHYTHM_MAIN, RHYTHM_PARENT, main, RHYTHM_CONTROLS, contrasts)


CADENCE_PARENT = WEEKPAIR_PARENT
CADENCE_MAIN = "pwm_return_both"
CADENCE_CONTROLS = {"pwm_return_" + k: dict(pwm_return=k) for k in ("duration", "risk", "days", "bag")}


def cadence_proposal(directory):
    """04 §4。回到总量基线。分别检验周内日序、已结束的间隔、与仍在延续的间隔比较。"""
    old = weekpair_proposal(directory)
    base = old["pair"][CADENCE_PARENT]
    require(base["model"] == dict(old["pair"]["pwm_mean"]["model"], activity="qualified", pwm_volume="total")
            and base["train"] == old["pair"]["joint_J"]["train"] == old["pair"]["joint_E"]["train"],
            "04 §4：回访读出要求同配方的总量父项、主力和工作对照")
    duration, risk, days, bag = CADENCE_CONTROLS
    contrasts = dict(side_with=[CADENCE_MAIN, duration], side_alone=[risk, days],
                     length_with=[CADENCE_MAIN, risk], length_alone=[duration, days],
                     timing=[days, bag], daily=[days, CADENCE_PARENT], bag=[bag, CADENCE_PARENT],
                     intervals=[CADENCE_MAIN, days], original=[CADENCE_MAIN, CADENCE_PARENT],
                     capacity=[CADENCE_MAIN, "joint_J"], incumbent=[CADENCE_MAIN, "joint_E"])
    main = dict(base["model"], pwm_return="both")
    return _matched(old, CADENCE_MAIN, CADENCE_PARENT, main, CADENCE_CONTROLS, contrasts)


PROJECTION_PARENT = WEEKPAIR_PARENT
PROJECTION_MAIN = "pwm_projection_local"
PROJECTION_CONTROLS = {"pwm_projection_" + mode: dict(pwm_field_projection=mode)
                       for mode in ("shared", "magnitude", "magnitude_shared", "rotated")}


def projection_proposal(directory):
    """投影到原组、投影到所有组和错组对照。用绝对偏离检查方向信息在新增路径里的作用。"""
    old = weekpair_proposal(directory)
    require(PROJECTION_PARENT == WEEKPAIR_PARENT, "04 §4：九窗差分未通过，逐列投影只复用总量读出")
    base = old["pair"][PROJECTION_PARENT]["model"]
    require(base.get("pwm_volume") == "total" and base["pwm"] == "factored" and not base["pwm_state"]
            and base.get("pwm_grouping") == "semantic" and base.get("pwm_field_projection", "off") == "off",
            "04 §4：逐列投影只接受未附加此路径的语义组均值骨干")
    primary = dict(base, pwm_field_projection="local")
    shared, magnitude, both, rotated = PROJECTION_CONTROLS
    contrasts = dict(location=[PROJECTION_MAIN, shared], location_abs=[magnitude, both],
                     original=[PROJECTION_MAIN, PROJECTION_PARENT], alignment=[PROJECTION_MAIN, rotated],
                     sign_local=[PROJECTION_MAIN, magnitude], sign_shared=[shared, both],
                     common=[shared, PROJECTION_PARENT], relocation=[rotated, shared],
                     capacity=[PROJECTION_MAIN, "joint_J"], incumbent=[PROJECTION_MAIN, "joint_E"])
    return _matched(old, PROJECTION_MAIN, PROJECTION_PARENT, primary, PROJECTION_CONTROLS, contrasts)


ALIGN_PARENT = WEEKPAIR_PARENT
ALIGN_MAIN = "pwm_align_same"
ALIGN_CONTROLS = {"pwm_align_" + mode: dict(pwm_align=mode)
                  for mode in ("shift", "all", "binary_same", "binary_shift")}


def weekalign_proposal(directory):
    """04 §4。近四周逐日查询此前八周，区分日位、次数和增加读出容量的影响。"""
    old = weekpair_proposal(directory)
    base = old["pair"][ALIGN_PARENT]
    require(base["model"] == dict(old["pair"]["pwm_mean"]["model"], activity="qualified", pwm_volume="total")
            and base["train"] == old["pair"]["joint_J"]["train"] == old["pair"]["joint_E"]["train"],
            "04 §4：日位对齐要求同配方的总量父项、主力和工作对照")
    shift, full, binary, shifted_binary = ALIGN_CONTROLS
    contrasts = dict(weekly=[ALIGN_MAIN, shift], weekly_binary=[binary, shifted_binary],
                     strength=[ALIGN_MAIN, binary], shifted_strength=[shift, shifted_binary],
                     unrestricted=[ALIGN_MAIN, full], unrestricted_parent=[full, ALIGN_PARENT],
                     rotated=[shift, ALIGN_PARENT], original=[ALIGN_MAIN, ALIGN_PARENT],
                     capacity=[ALIGN_MAIN, "joint_J"], incumbent=[ALIGN_MAIN, "joint_E"])
    main = dict(base["model"], pwm_align="same")
    return _matched(old, ALIGN_MAIN, ALIGN_PARENT, main, ALIGN_CONTROLS, contrasts)


BOUNDARY_PARENT = WEEKPAIR_PARENT
BOUNDARY_MAIN = "pwm_boundary_half_step"
BOUNDARY_CONTROLS = {"pwm_boundary_" + mode: dict(pwm_volume="boundary_" + mode)
                     for mode in ("half_smooth", "level_step", "level_smooth", "windows")}


def boundary_proposal(directory):
    """04 §4。固定总量骨干和读出形状，隔离滑动四周、参照位置和严格阶跃。"""
    old = weekpair_proposal(directory)
    base = old["pair"][BOUNDARY_PARENT]
    require(base["model"] == dict(old["pair"]["pwm_mean"]["model"], activity="qualified", pwm_volume="total")
            and base["train"] == old["pair"]["joint_J"]["train"] == old["pair"]["joint_E"]["train"],
            "04 §4：历史边界要求同配方的总量父项、主力和工作对照")
    smooth, level, level_smooth, windows = BOUNDARY_CONTROLS
    contrasts = dict(strict_half=[BOUNDARY_MAIN, smooth], strict_level=[level, level_smooth],
                     position_step=[BOUNDARY_MAIN, level], position_smooth=[smooth, level_smooth],
                     sliding=[BOUNDARY_MAIN, windows], windows_only=[windows, BOUNDARY_PARENT],
                     smooth_half=[smooth, windows], smooth_level=[level_smooth, windows],
                     original=[BOUNDARY_MAIN, BOUNDARY_PARENT], capacity=[BOUNDARY_MAIN, "joint_J"],
                     incumbent=[BOUNDARY_MAIN, "joint_E"])
    main = dict(base["model"], pwm_volume="boundary_half_step")
    return _matched(old, BOUNDARY_MAIN, BOUNDARY_PARENT, main, BOUNDARY_CONTROLS, contrasts)


ANALOG_PARENT = WEEKPAIR_PARENT
ANALOG_MAIN = "pwm_analog_follow"
ANALOG_CONTROLS = {"pwm_analog_" + mode: dict(pwm_analog=mode)
                   for mode in ("rotated", "binary", "binary_rotated", "uniform")}


def analog_proposal(directory):
    """04 §4。过往同类片段之后的轨迹，能否超过错配后续、均值和只用活跃标记的检索？"""
    old = weekpair_proposal(directory)
    base = old["pair"][ANALOG_PARENT]
    require(base["model"] == dict(old["pair"]["pwm_mean"]["model"], activity="qualified", pwm_volume="total")
            and base["train"] == old["pair"]["joint_J"]["train"] == old["pair"]["joint_E"]["train"],
            "04 §4：历史片段后续读出要求同配方的总量父项、主力和工作对照")
    rotated, binary, binary_rotated, uniform = ANALOG_CONTROLS
    contrasts = dict(follow=[ANALOG_MAIN, rotated], follow_binary=[binary, binary_rotated],
                     amplitude=[ANALOG_MAIN, binary], reversed_amplitude=[rotated, binary_rotated],
                     retrieval=[ANALOG_MAIN, uniform], averaging=[uniform, ANALOG_PARENT],
                     rotation=[rotated, ANALOG_PARENT], original=[ANALOG_MAIN, ANALOG_PARENT],
                     capacity=[ANALOG_MAIN, "joint_J"], incumbent=[ANALOG_MAIN, "joint_E"])
    main = dict(base["model"], pwm_analog="follow")
    return _matched(old, ANALOG_MAIN, ANALOG_PARENT, main, ANALOG_CONTROLS, contrasts)


QUERY_PARENT = WEEKPAIR_PARENT
QUERY_MAIN = "pwm_query_groups"
QUERY_CONTROLS = {"pwm_query_mean": dict(pwm_query="mean")}


def query_proposal(directory):
    """04 §4。主任务对最终各周组令牌的查询，能否超过只区分周的等参数读出？"""
    old = weekpair_proposal(directory)
    base = old["pair"][QUERY_PARENT]
    require(base["model"] == dict(old["pair"]["pwm_mean"]["model"], activity="qualified", pwm_volume="total")
            and base["train"] == old["pair"]["joint_J"]["train"] == old["pair"]["joint_E"]["train"],
            "04 §4：组查询要求同配方的总量父项、主力和工作对照")
    mean, = QUERY_CONTROLS
    contrasts = dict(selection=[QUERY_MAIN, mean], pooled=[mean, QUERY_PARENT],
                     original=[QUERY_MAIN, QUERY_PARENT], capacity=[QUERY_MAIN, "joint_J"],
                     incumbent=[QUERY_MAIN, "joint_E"])
    main = dict(base["model"], pwm_query="groups")
    return _matched(old, QUERY_MAIN, QUERY_PARENT, main, QUERY_CONTROLS, contrasts)


SURVIVAL_PARENT = WEEKPAIR_PARENT
SURVIVAL_MAIN = "pwm_wait_empirical"
SURVIVAL_CONTROLS = {"pwm_wait_geometric": dict(pwm_volume="wait_geometric")}


def survival_proposal(directory):
    """04 §4。相同等待、完整间隔数和均值下，检验个人尾部比例能否改善预测。"""
    old = weekpair_proposal(directory)
    base = old["pair"][SURVIVAL_PARENT]
    require(base["model"] == dict(old["pair"]["pwm_mean"]["model"], activity="qualified", pwm_volume="total")
            and base["train"] == old["pair"]["joint_J"]["train"] == old["pair"]["joint_E"]["train"],
            "04 §4：等待尾部比较要求同配方的总量父项、主力和工作对照")
    geometric, = SURVIVAL_CONTROLS
    contrasts = dict(tail=[SURVIVAL_MAIN, geometric], constant=[geometric, SURVIVAL_PARENT],
                     original=[SURVIVAL_MAIN, SURVIVAL_PARENT], capacity=[SURVIVAL_MAIN, "joint_J"],
                     incumbent=[SURVIVAL_MAIN, "joint_E"])
    main = dict(base["model"], pwm_volume="wait_empirical")
    return _matched(old, SURVIVAL_MAIN, SURVIVAL_PARENT, main, SURVIVAL_CONTROLS, contrasts)


NEXT_PARENT = WEEKPAIR_PARENT
NEXT_MAIN = "pwm_next_joint"
NEXT_FACTORED = "pwm_next_factored"


def next_supervised_proposal(directory):
    """04 §2、§4。只比较随机初始化监督。联合与分解等参数，原来三项只作整网参照。"""
    old = weekpair_proposal(directory)
    require(old["pair"][NEXT_PARENT]["train"] == old["pair"]["joint_E"]["train"]
            == old["pair"]["joint_J"]["train"], "04 §4：NEXT 与对照的训练方法须相同")
    main = dict(d_model=256, d_col=16, n_heads=8, n_layers=6, enc_layers=0, dropout=0.1, n_bins=32,
                column_chunks=22, use_shortcut=False, input_layer="columns", pwm_backbone="next_supervised",
                pwm="block", pwm_state=True, pwm_causal=True, pwm_grouping="semantic")
    controls = {NEXT_FACTORED: dict(pwm="factored")}
    contrasts = dict(original=[NEXT_MAIN, NEXT_PARENT], graph=[NEXT_MAIN, NEXT_FACTORED],
                     capacity=[NEXT_MAIN, "joint_J"], incumbent=[NEXT_MAIN, "joint_E"])
    return _matched(old, NEXT_MAIN, NEXT_PARENT, main, controls, contrasts)


FULL = "pwm_next_full"
INITIALIZED = "pwm_next_initialized"
RANDOM = "pwm_next_random"

# 04 §4。只登记完整首窗的既有提案摘要。它绑定任务、输入、训练来源、消融与种子，
# 不能按数据集名、窗口号或部分成绩让另一批自动改用新配方。摘要不提供执行权限。
RATE_PARENT = "6c7823d015d91295a98181b1661e0ebee6bf350bff82a3545af34adf2cf70911"
RATE_FULL = "pwm_next_full_lr"
RATE_INITIALIZED = "pwm_next_initialized_lr"
RATE_RANDOM = "pwm_next_random_lr"
RATE_PAIRS = {RATE_FULL: FULL, RATE_INITIALIZED: INITIALIZED, RATE_RANDOM: RANDOM}


def next_full_proposal(directory):
    """04 §2、§4。只提交两阶段研究设计。服务须另核已冻结的单窗，旧执行器继续拒绝。"""
    old = next_supervised_proposal(directory)
    baseline = old["pair"][NEXT_MAIN]
    common = dict(baseline["train"], joint=False)
    transfer = dict(common, lr=1e-4, freeze_epochs=1)
    pretrain = dict(transfer, pretrain_epochs=2, pretrain_lr=3e-4)
    main = [*BASELINES, FULL, NEXT_MAIN]
    pair = {k: dict(old["pair"][k], train=dict(common)) for k in BASELINES}
    for name, key, train in (
        (FULL, "next_full", dict(pretrain, history_aux=0.1)),
        (NEXT_MAIN, "next_supervised", common),
        (INITIALIZED, "next_full", dict(pretrain, history_aux=0.0)),
        (RANDOM, "next_sft_random", transfer),
    ):
        pair[name] = dict(name=name, model=dict(baseline["model"], pwm_backbone=key), train=train)
        recipe(pair[name])
    controls = {INITIALIZED: dict(changes=dict(history_aux=0.0)),
                RANDOM: dict(changes=dict(history_aux=0.0, pretrain_epochs=0, pwm_backbone="next_sft_random"))}
    contrasts = dict(original=[FULL, NEXT_MAIN], auxiliary=[FULL, INITIALIZED],
                     initialization=[INITIALIZED, RANDOM], transfer=[FULL, RANDOM],
                     capacity=[FULL, "joint_J"], incumbent=[FULL, "joint_E"])
    classes = dict(main=main, parent=FULL, controls=controls, order=list(pair), contrasts=contrasts,
                   recipes={name: digest(cfg) for name, cfg in pair.items()})
    goal = dict(old["goal"], primary=FULL, train_ends=[old["goal"]["train_ends"][-1]])
    return dict(pair=pair, goal=goal, classes=classes)


def next_rate_proposal(directory):
    """04 §4。原六项只重建一次。新增三项分别只对齐 NJ 的微调学习率。"""
    old = next_full_proposal(directory)
    original = old["pair"]
    rate = original[NEXT_MAIN]["train"]["lr"]
    variants = {}
    for name, base in RATE_PAIRS.items():
        cfg = original[base]
        require(cfg["train"]["lr"] < rate, "04 §4：不具备提高学习率的基础配方")
        variants[name] = dict(cfg, name=name, train=dict(cfg["train"], lr=rate))
        recipe(variants[name])
    # 主处理仍是完整预训练加解冻辅助。NI 的变化用于解释机制，不能接替主处理。
    main = [*BASELINES, RATE_FULL, FULL, NEXT_MAIN]
    prior = old["classes"]["controls"]
    controls = {**prior,
                RATE_INITIALIZED: dict(changes=dict(prior[INITIALIZED]["changes"], lr=rate)),
                RATE_RANDOM: dict(changes=dict(prior[RANDOM]["changes"], lr=rate))}
    all_configs = {**original, **variants}
    pair = {name: all_configs[name] for name in [*main, *controls]}
    contrasts = dict(rate_full=[RATE_FULL, FULL], rate_random=[RATE_RANDOM, RANDOM],
                     rate_initialized=[RATE_INITIALIZED, INITIALIZED],
                     initialization=[RATE_INITIALIZED, RATE_RANDOM], auxiliary=[RATE_FULL, RATE_INITIALIZED],
                     transfer=[RATE_FULL, RATE_RANDOM], original=[RATE_FULL, NEXT_MAIN],
                     incumbent=[RATE_FULL, "joint_E"], capacity=[RATE_FULL, "joint_J"],
                     prior_initialization=[INITIALIZED, RANDOM], prior_auxiliary=[FULL, INITIALIZED])
    classes = dict(main=main, parent=FULL, controls=controls, order=list(pair), contrasts=contrasts,
                   recipes={name: digest(cfg) for name, cfg in pair.items()})
    return dict(pair=pair, goal=dict(old["goal"], primary=RATE_FULL), classes=classes)


def _window_question(ends):
    """04 §4。按预登记的监督跨度选择问题。只在各批内部作匹配比较。"""
    if len(ends) == 1:
        return next_full_proposal
    # 01 §8、04 §4。四周降幅任务的三个不重叠目标段可检验字段读出，
    # 不让相同的未来周在多次监督中出现。相邻四窗单独检验短时回访尾部。
    # 两者不拿来选窗口，不能用不同范围的分数差证明前一个机制更好。
    if len(ends) == 3 and all(b - a >= 4 for a, b in zip(ends, ends[1:])):
        return query_proposal
    if len(ends) == 4 and all(b - a == 1 for a, b in zip(ends, ends[1:])):
        return survival_proposal
    return analog_proposal


def public_plan(code, scope):
    """04 §4：单窗保留两阶段 NEXT，各种多窗独立登记，不能在同一批中临时换臂。"""
    plan = proposal(code)
    if plan["goal"]["primary"] == NEXT_MAIN:
        # NEXT 的执行和记忆登记只接受单窗。多窗预先选定独立假设，不能等某一组失败后
        # 再用原批次换模型。旧版提案复核、非公开路线和独立单窗的配方均保持原样。
        factory = _window_question(scope["train_ends"])
        plan = factory(code / "recipes")
    current = for_training_windows(plan, scope)
    if current["goal"]["primary"] == FULL and digest(current) == RATE_PARENT:
        # 原安装、旧问题和不匹配的视图保持原有计划。新发行仍由服务绑定新图、计费与设备。
        return for_training_windows(next_rate_proposal(code / "recipes"), scope)
    return current


def proposal(code):
    """执行端仅接受当前登记的提案。旧版函数供回看与精确复算。"""
    return next_supervised_proposal(code / "recipes")
