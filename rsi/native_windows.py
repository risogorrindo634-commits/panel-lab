"""00 §5.3、03 §5.1、04 §4。真实训练窗上的原生搜索与受保护任务图对接。

宿主仅处理预检后的配置，不打开面板、占卡、签名或发令。对已部署的训练格式做精确
匹配，不能把原生搜索中的任意新组合交给执行器。只接受已核验的服务回传用于开发。
"""
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from rsi import guard, native, pairing, pwm_pilot, window_search
from rsi.policy import SEEDS
from rsi.recorded import bounded, valid_hash
from rsi.schema import Blocked, canonical, decode, digest, fields, identifier, legacy_recipe, number, plain, require, save


def _inspect(code, task, configs):
    """调用目标版本的算法入口。旧线格式也必须逐臂展开为算法、阶段与完整训练约束。"""
    result = {}
    with TemporaryDirectory() as directory:
        for name, cfg in configs.items():
            legacy_recipe(cfg)
            path = Path(directory).resolve() / (identifier(name) + ".json")
            save(path, cfg)
            cmd = guard.argv("tools.algorithms", "--task", task, "--recipe", path)
            data = decode(guard._capture(cmd, code))
            require(data["valid"] is True and data["execution_authorized"] is False
                    and data["task"] == task and data["recipe_sha256"] == digest(cfg) == digest(data["recipe"])
                    and data["effective_sha256"] == digest(data["effective"]) and data["changes"] == {},
                    "03 §5.1：目标版本配方、任务或生效配置摘要不符")
            result[name] = data["effective"]
    return result


def _axis(plan, resolved, source, field, values):
    """由主管线按登记轴生成候选。没有唯一、完全相等的执行配方即拒绝整组。"""
    parent = plan["goal"]["primary"]
    initial = resolved[parent]
    space = dict(base_sha256=digest(initial), axes=[["model." + field, values]])
    indexed = {digest(v): k for k, v in resolved.items()}
    require(len(indexed) == len(resolved), "03 §5.1：相同生效配置不得换名重复执行")

    def registered(rows):
        # ModelConfig.to_json 为旧摘要省略关闭的检索字段。只允许这一项省略，仍逐字节核对其余配置。
        keys = []
        for row in rows:
            if row["model"][field] == "off":
                row = dict(row, model={k: v for k, v in row["model"].items() if k != field})
            key = digest(row)
            require(key in indexed, "00 §5.3：搜索结果不在已登记的执行配方中")
            keys.append(indexed[key])
        return [resolved[k] for k in keys]

    grid = native._expand(plan["goal"]["task"], initial, space, source, registered)
    selected = {indexed[key]: key for key in grid["arms"]}
    require(set(selected) == set(resolved) - set(pwm_pilot.BASELINES),
            "04 §4：搜索缺少配对反例或包含工作对照之外的候选")
    return [grid], selected


def _window_grid(plan, resolved, code, source, field, values):
    """原生搜索先独立生成候选，只有原生与登记执行配置逐字段一致时才绑定任务。"""
    task, parent = plan["goal"]["task"], plan["goal"]["primary"]
    catalog = discover(code)
    entry = catalog["algorithms"].get("pwm_window@1")
    if entry is None:
        # 兼容已发布、没有窗口原生类型的检索实验。新算法不能借旧版本的能力派发。
        require(parent == pwm_pilot.ANALOG_MAIN, "03 §5：受检版本没有该原生窗口算法")
        return _axis(plan, resolved, source, field, values)
    spec = catalog["window_spaces"].get(parent)
    require(entry["registered_windows"] is True and spec is not None
            and spec == dict(algorithm="pwm_window@1", field=field, values=values),
            "00 §5.3：受检版本的登记空间和配对实验不符")
    raw = dict(algorithm=dict(name="pwm_window", version=1), model={field: values[0]},
               finetune=resolved[parent]["finetune"])
    base, = native.resolve(code, task, [raw], source=source)
    grid = native.grid(code, task, raw, dict(base_sha256=digest(base), axes=[["model." + field, values]]),
                       source=source)
    data = [x["recipe"] for x in grid["arms"].values()]
    command = guard.argv("tools.algorithms", "--task", task, "--resolve-json", canonical(data).decode(),
                         "--project-window")
    result = decode(guard._capture(command, code))
    require(result.get("valid") is True and result.get("execution_authorized") is False
            and [digest(x) for x in result["effective"]] == list(grid["arms"])
            and len(result["projected"]) == len(values), "03 §5.1：原生算法投影或展开数量变化")
    unmatched, selected = set(resolved) - set(pwm_pilot.BASELINES), {}
    for key, projected in zip(grid["arms"], result["projected"], strict=True):
        candidates = [k for k in unmatched if all(digest(projected[f]) == digest(resolved[k][f])
                                                 for f in ("model", "train"))]
        require(projected["effective_sha256"] == key and len(candidates) == 1,
                "03 §5.1：原生候选缺少唯一、等配置的已登记配方")
        name, = candidates
        selected[name] = key
        unmatched.remove(name)
    require(not unmatched and selected[parent] == grid["baseline"],
            "04 §4：主候选或对照变化")
    return [grid], selected


def _space(plan, resolved, code, source):
    key = plan["goal"]["primary"]
    if key == pwm_pilot.ANALOG_MAIN:
        return _window_grid(plan, resolved, code, source, "pwm_analog",
                     ["follow", "off", "rotated", "binary", "binary_rotated", "uniform"])
    if key == pwm_pilot.QUERY_MAIN:
        return _window_grid(plan, resolved, code, source, "pwm_query", ["groups", "off", "mean"])
    if key == pwm_pilot.SURVIVAL_MAIN:
        return _window_grid(plan, resolved, code, source, "pwm_volume",
                            ["wait_empirical", "total", "wait_geometric"])
    if key == pwm_pilot.FULL:
        return _next_grids(plan, resolved, code, source)
    if key == pwm_pilot.RATE_FULL:
        return _rate_grids(plan, resolved, code, source)
    raise Blocked("04 §4：未登记该研究的原生搜索轴")


def _scope(scope):
    fields(scope, "route dataset task train_ends evidence_sha256 inputs_sha256")
    ends = scope["train_ends"]
    identifier(scope["dataset"])
    for key in ("evidence_sha256", "inputs_sha256"):
        valid_hash(scope[key])
    require(scope["route"] == "pwm-public-v1" and scope["task"] == "drop_50"
            and isinstance(ends, list) and ends and all(type(w) is int and w >= 0 for w in ends)
            and ends == sorted(set(ends)), "01 §8：需要有序的合法训练窗和受检输入范围")


def plan(code, scope):
    """生成整批实验卡。执行器仍从已采纳代码独立复算，卡本身不授予执行权限。"""
    _scope(scope)
    code = plain(code)
    source = guard.code_digest(code)
    proposal = pwm_pilot.public_plan(code, scope)
    configs, goal, classes = (proposal[k] for k in ("pair", "goal", "classes"))
    require(goal["labels"] == "train" and goal["metric_source"] == "last_epoch_train_holdout"
            and goal["test_queries"] == 0 and not goal["promoted"] and goal["seeds"] == SEEDS
            and classes["order"] == list(configs) and classes["recipes"] == {k: digest(v) for k, v in configs.items()}
            and all(cfg["train"]["joint"] is (len(scope["train_ends"]) > 1)
                    and cfg["train"]["stream_order"] == "shard" and cfg["train"]["val_fraction"] == .25
                    and cfg["name"] == k for k, cfg in configs.items()),
            "04 §4：主任务、留出、配方顺序或配对不一致")
    resolved = _inspect(code, scope["task"], configs)
    grids, selected = _space(proposal, resolved, code, source)
    require(guard.code_digest(code) == source, "00 §5.1：预检期间代码改变")
    arms = {name: dict(effective=resolved[name], effective_sha256=digest(resolved[name]),
                       recipe_sha256=classes["recipes"][name], candidate_sha256=selected.get(name))
            for name in classes["order"]}
    tasks = _tasks(arms, list(arms))
    return dict(schema="native-public-window-v1", source=source, scope=scope, primary=goal["primary"],
                proposal_sha256=digest(proposal), grids=grids, arms=arms, tasks=tasks, test_queries=0,
                execution_authorized=False, registrable=False, promoted=False)


def project(card, proposal, frozen):
    """03 §4.2。准备端已独立重建完整图，在传给宿主前只保留配对核验所需字段。

    服务原图的 proposal_sha256 还绑定目录和资源，不能当作卡上纯配方的摘要。
    投影本身不签发、不执行。接收端依旧只认独立身份投递的只读事件。
    """
    fields(frozen, "round_id max_card_hours proposal_sha256 study_sha256 matrix_sha256 jobs comparisons graph_sha256")
    context = valid_hash(frozen["proposal_sha256"])
    jobs = frozen["jobs"]
    require(digest(proposal) == card["proposal_sha256"] and frozen["matrix_sha256"] is None
            and frozen["comparisons"] == [] and isinstance(jobs, list) and len(jobs) == len(card["tasks"])
            and digest([context, jobs]) == frozen["study_sha256"]
            and digest({k: v for k, v in frozen.items() if k != "graph_sha256"}) == frozen["graph_sha256"],
            "00 §5.3、04 §4：独立训练图、任务范围或计划摘要不符")
    dispatch = []
    for job in jobs:
        fields(job, "phase role arm seed job_id backend recipe_sha256 view_sha256 task_order model fingerprint")
        views = job["view_sha256"]
        require(job["role"] == "train" and job["phase"] == "pwm_train" and job["model"] is None
                and job["task_order"] == [card["scope"]["task"]]
                and job["job_id"] == f'{job["arm"]}-{job["seed"]}-fit'
                and type(views) is list and len(views) == len(card["scope"]["train_ends"])
                and digest([valid_hash(v) for v in views]) == card["scope"]["inputs_sha256"]
                and digest([context, {k: v for k, v in job.items() if k != "fingerprint"}]) == job["fingerprint"],
                "01 §8、03 §4.2：训练任务用途、视图顺序或执行指纹不符")
        dispatch.append({k: job[k] for k in ("arm", "seed", "backend", "recipe_sha256", "fingerprint")})
    result = dict(proposal=digest(proposal), study=frozen["study_sha256"], graph=frozen["graph_sha256"],
                  dispatch=dispatch)
    bind(card, result)
    return result


def bind(card, graph):
    """03 §4.2。只接收服务核过的训练图投影。逐项核对全部配方与种子，不凭任务数放行。"""
    fields(graph, "proposal study graph dispatch")
    valid_hash(graph["study"])
    valid_hash(graph["graph"])
    require(graph["proposal"] == card["proposal_sha256"] and card["execution_authorized"] is False
            and card["registrable"] is False and card["promoted"] is False and card["test_queries"] == 0,
            "00 §5.3：任务图与研究范围不符")
    jobs = graph["dispatch"]
    require(isinstance(jobs, list) and len(jobs) == len(card["tasks"]) > 0, "04 §4：实际任务个数不符")
    for item, expected in zip(jobs, card["tasks"], strict=True):
        fields(item, "arm seed backend recipe_sha256 fingerprint")
        require(expected["backend"] == "npu" and digest({k: item[k] for k in expected}) == digest(expected),
                "03 §4.2：执行顺序、配方、种子或后端不一致")
    require(len({valid_hash(j["fingerprint"]) for j in jobs}) == len(jobs), "03 §4.2：任务指纹不唯一")
    return dict(card_sha256=digest(card), graph=graph, execution_authorized=False)


def _next_grids(plan, resolved, code, source):
    """只比较同窗初始化与解冻辅助。查询预训练目标、分块、微调日程等实际值。"""
    ni, nr, nx = pwm_pilot.INITIALIZED, pwm_pilot.RANDOM, pwm_pilot.FULL
    task, first = plan["goal"]["task"], resolved[ni]
    model = first["model"]
    require(len(plan["goal"]["train_ends"]) == 1 and model["pwm"] == "block"
            and model["pwm_backbone"] == "next_full" and first["pretrain"]["enabled"] is True
            and set(resolved) == {ni, nr, nx, pwm_pilot.NEXT_MAIN, *pwm_pilot.BASELINES},
            "00 §5.3：只接受登记过的 NEXT 同窗和配对方案")
    raw = dict(algorithm=first["algorithm"], model=dict(column_chunks=model["column_chunks"]),
               pretrain=first["pretrain"], finetune=first["finetune"])
    base, = native.resolve(code, task, [raw], source=source)
    linked = ["pretrain." + k for k in ("enabled", "objective", "epochs", "batch_size", "lr",
                                        "weight_decay", "dropout", "optimizer", "scheduler", "mask_ratio")]
    spaces = [dict(axes=[["pretrain.enabled", [True, False]]],
                   matched_factors=[*linked, "finetune.initialization"]),
              dict(axes=[["finetune.history_aux", [0., .1]]])]
    grids, selected = [], {}
    for space, comparison in zip(spaces, (nr, nx), strict=True):
        grid = native.grid(code, task, raw, dict(space, base_sha256=digest(base)), source=source)
        for name, (key, arm) in zip((ni, comparison), grid["arms"].items(), strict=True):
            actual, effective = resolved[name], arm["effective"]
            expected_model = dict(model, pwm_backbone="next_sft_random" if name == nr else "next_full")
            require(digest(actual["model"]) == digest(expected_model)
                    and effective["model"] == dict(mode="matched", backbone="block", tokenizer="piecewise",
                                                   column_chunks=model["column_chunks"])
                    and all(digest(effective[k]) == digest(actual[k]) for k in
                            ("algorithm", "pretrain", "finetune", "inference"))
                    and selected.setdefault(name, key) == key, "03 §5.1：原生候选与实际训练阶段不一致")
        grids.append(grid)
    return grids, selected


def matched_rates(code, task, actual, grids, keys, source):
    """04 §4。事后预检与新研究使用同一原生网格。三条路径各自保留原始模型和冻结方式。"""
    entries = {k: v for grid in grids for k, v in grid["arms"].items()}
    reference = actual[pwm_pilot.NEXT_MAIN]["finetune"]["lr"]
    checks = {}
    for name in pwm_pilot.RATE_PAIRS.values():
        key = keys[name]
        base = entries[key]
        rate = base["effective"]["finetune"]["lr"]
        require(rate < reference, "04 §4：原学习率未低于参照，无法开展此消融")
        space = dict(base_sha256=key, axes=[["finetune.lr", [rate, reference]]])
        grid = native.grid(code, task, base["recipe"], space, source=source)
        before, after = grid["arms"].values()
        require(digest(before["effective"]) == key and not before["changes"],
                "03 §5.1：历史干预对应的起始配置不符")
        expected = dict(base["effective"], finetune=dict(base["effective"]["finetune"], lr=reference))
        require(set(after["changes"]) == {"finetune.lr"} and digest(after["effective"]) == digest(expected),
                "03 §5.1：学习率预检混入其他因素")
        checks[name] = grid
    return checks


def _rate_grids(plan, resolved, code, source):
    """03 §5.1。一次生成基线和两类消融，重复引用的网格起点不重复计为物理训练。"""
    published = discover(code)["algorithms"].get("next@1", {})
    require(published.get("matched_rate") is True and set(pwm_pilot.RATE_PAIRS) <= set(resolved),
            "03 §5.1：目标版本缺少配对学习率研究或未登记全部反例")
    prior = {name: value for name, value in resolved.items() if name not in pwm_pilot.RATE_PAIRS}
    grids, selected = _next_grids(plan, prior, code, source)
    checks = matched_rates(code, plan["goal"]["task"], prior, grids, selected, source)
    rate = prior[pwm_pilot.NEXT_MAIN]["finetune"]["lr"]
    for name, base in pwm_pilot.RATE_PAIRS.items():
        old = prior[base]
        expected = dict(old, train=dict(old["train"], lr=rate), finetune=dict(old["finetune"], lr=rate))
        grid = checks[base]
        first, changed = grid["arms"]
        require(first == selected[base] and changed not in selected.values()
                and digest(expected) == digest(resolved[name]),
                "03 §5.1：微调目标与实际配方不一致或候选重复")
        grids.append(grid)
        selected[name] = changed
    return grids, selected


def discover(code):
    """只从受检版本枚举算法及可用阶段，算法声明不等同于执行能力。"""
    code = plain(code)
    source = guard.code_digest(code)
    packet = decode(guard._capture(guard.argv("tools.algorithms"), code))
    require(packet.get("valid") is True and isinstance(packet.get("algorithms"), list)
            and packet["algorithms"] and source == guard.code_digest(code), "03 §5：算法目录缺失或变动")
    entries = {}
    routes, window_spaces = {}, {}
    for item in packet["algorithms"]:
        name = identifier(item["name"])
        version = number(item["version"], integer=True, minimum=1)
        key = f"{name}@{version}"
        stages = item["stages"]
        require(key not in entries and isinstance(stages, list) and stages and len(stages) == len(set(stages))
                and set(stages) <= {"pretrain", "finetune", "inference"},
                "03 §5：算法标识重复或阶段非法")
        service = item["service"]
        # 旧发布仅声明阶段和旧线入口。缺少空间清单时不借用宿主的路由。
        for route, space in service.get("spaces", {}).items():
            require(identifier(route) not in routes, "03 §5：原生搜索路由重复")
            routes[route] = dict(algorithm=key, space=identifier(space))
        for primary, axis in service.get("window_spaces", {}).items():
            require(service.get("registered_windows") is True and identifier(primary) not in window_spaces
                    and type(axis) is list and len(axis) == 2 and type(axis[1]) is list and len(axis[1]) >= 2
                    and len(set(axis[1])) == len(axis[1])
                    and set(axis[1]) <= set(item["parameters"]["model"][identifier(axis[0])]["choices"]),
                    "03 §5：真实窗口路由重复或超出该版本的算法定义")
            window_spaces[primary] = dict(algorithm=key, field=axis[0], values=axis[1])
        entries[key] = dict(stages=stages, declaration_sha256=digest(item), native_service=service["native"],
                            registered_windows=service.get("registered_windows", False))
        if "matched_rate" in item.get("constraints", {}):
            require(key == "next@1" and canonical(item["constraints"]["matched_rate"]) == canonical(
                dict(axis="finetune.lr", source=pwm_pilot.NEXT_MAIN, pairs=3, pretrain_unchanged=True)),
                "03 §5.1：目标版本的学习率配对声明不符")
            entries[key]["matched_rate"] = True
    return dict(source=source, algorithms=entries, routes=routes, window_spaces=window_spaces,
                execution_authorized=False)


def _tasks(arms, order):
    """03 §4.2。任务数组是唯一的执行顺序，规范 JSON 会按键名排列映射。"""
    return [dict(arm=name, seed=seed, backend="npu", recipe_sha256=arms[name]["recipe_sha256"])
            for name in order for seed in SEEDS]


def dependencies(card, catalog):
    """把阶段依赖与物理任务分开。一次服务训练内的预训练、微调、留出前向只记一笔。"""
    require(card["source"] == catalog["source"], "00 §5.1：算法目录和实验卡来自不同代码")
    tasks, arms = card["tasks"], card["arms"]
    require(type(tasks) is list and tasks and isinstance(arms, dict), "03 §4.2：缺少已登记的配对任务")
    for task in tasks:
        fields(task, "arm seed backend recipe_sha256")
        identifier(task["arm"])
    order = list(dict.fromkeys(task["arm"] for task in tasks))
    require(set(order) == set(arms) and digest(tasks) == digest(_tasks(arms, order)),
            "03 §4.2：候选覆盖、种子、后端或配方与派发顺序不一致")
    nodes = []
    for name in order:
        arm = arms[name]
        effective = arm["effective"]
        algo = effective["algorithm"]
        key = f'{algo["name"]}@{algo["version"]}'
        init = effective["finetune"]["initialization"]
        pre = effective["pretrain"]["enabled"]
        stages = (["pretrain"] if pre else []) + ["finetune", "inference"]
        require(key in catalog["algorithms"] and set(stages) <= set(catalog["algorithms"][key]["stages"])
                and init == ("pretrained" if pre else "random") and "checkpoint" not in effective,
                "00 §5.3：登记算法缺少阶段或依赖未登记的外部权重")
        lookup = arm["candidate_sha256"]
        search = None
        if lookup is not None:
            matches = [g["arms"][lookup]["effective"]["algorithm"] for g in card["grids"] if lookup in g["arms"]]
            require(matches and all(x == matches[0] for x in matches), "03 §5：搜索和执行算法未关联")
            search = f'{matches[0]["name"]}@{matches[0]["version"]}'
            require(search in catalog["algorithms"] and set(stages) <= set(catalog["algorithms"][search]["stages"]),
                    "03 §5：算法目录与阶段不一致")
        nodes.append(dict(arm=name, algorithm=key, search_algorithm=search, stages=stages, evaluation="train_holdout",
                          recipe_sha256=arm["recipe_sha256"]))
    return dict(card_sha256=digest(card), discovery_sha256=digest(catalog), pipelines=nodes,
                trials=len(card["tasks"]), execution_authorized=False)


# 只采用事先登记的问题。检索、组查询与预训练各自在自己的观测范围内判别。
TESTS = {pwm_pilot.SURVIVAL_MAIN: ("original", "tail"),
         pwm_pilot.RATE_FULL: ("rate_full", "rate_random"),
         pwm_pilot.ANALOG_MAIN: ("original", "follow", "retrieval", "amplitude"),
         pwm_pilot.QUERY_MAIN: ("original", "selection"),
         pwm_pilot.FULL: ("original", "initialization", "auxiliary", "transfer")}


def feedback(card, binding, verified):
    """仅供独立服务验签后的整批回传。校验关联及消耗，不接收预测向量或重新计算指标。"""
    fields(verified, "budget_id packet promoted summary")
    identifier(verified["budget_id"])
    packet, summary = verified["packet"], verified["summary"]
    fields(packet, "schema_version split rows graph_sha256 study_sha256 registration_sha256 env_id "
                   "protected_sha256 trials card_hours predictions queries registrable promoted "
                   "evidence_sha256 holdout_sha256")
    fields(summary, "arms graph proposal feedback own_trials own_hours trials hours queries")
    graph = binding["graph"]
    require(digest(binding) == digest(bind(card, graph))
            and digest(summary["proposal"]) == graph["proposal"]
            and packet["graph_sha256"] == summary["graph"] == graph["graph"]
            and packet["study_sha256"] == graph["study"] and verified["promoted"] is False
            and number(summary["queries"], integer=True) == number(packet["queries"], integer=True) == 0
            and number(packet["predictions"], integer=True) == 0
            and number(summary["own_trials"], integer=True) == number(packet["trials"], integer=True)
            and set(summary["arms"]) == set(card["arms"]),
            "03 §5.1：回传不属于已登记的搜索卡、研究图或完整候选")
    for key in ("registration_sha256", "protected_sha256", "holdout_sha256", "env_id"):
        valid_hash(packet[key])
    window_search.paired_report(packet, summary)
    rows, receipts, orders, sizes = {}, set(), {}, {}
    require(len(packet["rows"]) == len(graph["dispatch"]), "04 §4：缺少完整配对")
    for row, job in zip(packet["rows"], graph["dispatch"], strict=True):
        fields(row, "arm seed fingerprint recipe_sha256 population order n_train n_val expected_steps "
                    "parameters peak_bytes val_auc val_ap receipt card_hours holdout_sha256")
        require(all(digest(row[k]) == digest(job[k]) for k in ("arm", "seed", "fingerprint", "recipe_sha256"))
                and valid_hash(row["receipt"]) not in receipts and number(row["card_hours"]) > 0,
                "03 §4.2：执行身份、种子、回执或计费不符")
        receipts.add(row["receipt"])
        seed, name = row["seed"], row["arm"]
        fields(row["order"], "train val")
        for k in ("train", "val"):
            valid_hash(row["order"][k])
        for k in ("n_train", "n_val", "expected_steps", "parameters", "peak_bytes"):
            number(row[k], integer=True, minimum=1)
        for k in ("val_auc", "val_ap"):
            bounded(row[k])
        require(orders.setdefault(seed, row["order"]) == row["order"]
                and sizes.setdefault(name, row["parameters"]) == row["parameters"],
                "03 §3：同种子读取顺序或同模型参数量漂移")
        rows[name, seed] = row
    hours = math.fsum(row["card_hours"] for row in rows.values())
    require(len({(r["n_train"], r["n_val"], r["expected_steps"]) for r in rows.values()}) == 1
            and number(summary["own_hours"]) == number(packet["card_hours"])
            and math.isclose(hours, summary["own_hours"], rel_tol=1e-12)
            and number(summary["hours"]) + 1e-12 >= hours and number(summary["trials"], integer=True) >= len(rows),
            "03 §4.2：人群、监督步数或结算不一致")
    proposal = summary["proposal"]
    deltas = pairing.paired(rows, proposal["classes"]["contrasts"], proposal["goal"]["seeds"])
    action = pairing.decision(deltas, TESTS[card["primary"]])
    return dict(card_sha256=digest(card), binding_sha256=digest(binding), feedback_sha256=digest(packet),
                study=graph["study"], primary=card["primary"], scope=card["scope"], paired=deltas,
                decision=action, trials=len(rows), card_hours=hours, execution_authorized=False,
                registrable=False, promoted=False)
