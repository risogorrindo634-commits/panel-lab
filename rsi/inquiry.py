"""04 §4、06 §0。把回传事实、待检验解释和复核处置分开。无训练和定案权限。"""

from collections import defaultdict
from math import prod
from statistics import fmean

from rsi import decisions, guard, native, overlay, research
from rsi.schema import Blocked, decode, digest, fields, require


def cohort(record):
    return digest(sorted((r["task"], r["seed"], r["training"], r["population"], r["validation"])
                         for r in record["scale"] if r["arm"] == "candidate-"+r["task"]))


def working(study, history):
    """只在同一批种子、同一人群和同范围内按最弱任务均值选择开发对照。"""
    candidates = defaultdict(list)
    for record in history:
        if (not record["tier"]["consider_next"] or record["study"]["seeds"] != study["seeds"]
                or not record["primary"]["supported"]
                or record["primary"]["metric"] != study["feedback"]["metric"]):
            continue
        if any(
            f["val_auc"]["direction"] != "positive" or f["val_ap"]["direction"] != "positive"
            for f in record["findings"]
            if f["factor"] == "initialization" and f["comparison"][0].startswith("candidate-")
        ):
            continue
        rows = [r for r in record["scale"] if r["arm"] == "candidate-" + r["task"]]
        score = min(
            fmean(r[study["feedback"]["metric"]] for r in rows if r["task"] == task)
            for task in study["data"]["tasks"]
        )
        candidates[cohort(record)].append(
            dict(
                name="candidate",
                score=score,
                scope=study["data"],
                source=record["evidence"],
                recipe=record["study"]["recipe"],
                hours=record["hours"],
                registrable=False,
            )
        )
    return [max(group, key=lambda c: (c["score"], -c["hours"], c["source"])) for group in candidates.values()]


def repeat_basis(record):
    """04 §4。登记摘要仍绑定原文。复验只比较实际实验、主判据、资源和停止条件。"""
    doc = record["study"]
    proof = record["provenance"]
    if not proof or not record["tier"]["consider_next"]:
        return None
    # 交付版本另核。不同版本只用于阻止重复消耗，不能共同估计收益。
    controls = {k:v for k,v in doc.items() if k not in ("registration","seeds","question","feedback","search")}
    population = sorted((x["arm"], x["training"], x["population"], x["validation"]) for x in record["scale"])
    return digest([controls, doc["question"]["stop"], doc["feedback"]["metric"], decisions.rule(doc),
                   [proof[k] for k in ("inputs","evidence","env")], population])


def independent(basis, seeds, peer_basis, peer_seeds):
    """04 §4。手工复核和自动复验都要求等量、完整且不重叠的种子组。"""
    return bool(basis and basis == peer_basis and len(seeds) == len(peer_seeds)
                and set(seeds).isdisjoint(peer_seeds))


def agenda(history):
    """每条线索均保留证据及反例。整体失败也可提出只保留局部组件的对照。"""
    cases = []
    for record in history:
        comparison_basis = repeat_basis(record)
        study = record["study"]
        # 兼容原复核事件的来源和同机制检查，能否计入还须核对实际预算与人群。
        basis = digest([record["provenance"], study["data"], study["recipe"], study["ablation"],
                        study.get("variants"), study["feedback"]["metric"], decisions.rule(study)])
        for f in record["findings"]:
            signs = (f["val_auc"]["direction"], f["val_ap"]["direction"])
            if not f["attributable"]:
                reason, test = "insufficient", "补齐目标有效数、版本与接收链后重新核验"
            elif signs == ("positive", "positive"):
                reason, test = "retain", "固定其余组件与预算，换种子复核局部收益"
            elif signs == ("negative", "negative"):
                reason, test = "counterexample", "保留负例，复核训练量和输入差异"
            else:
                reason, test = "disputed", "按任务与窗口分层，区分种子波动和机制变化"
            case = dict(
                evidence=record["evidence"],
                task=f["task"],
                factor=f["factor"],
                comparison=f["comparison"],
                result=reason,
            )
            halted = {"halted": True} if record.get("halted") else {}
            cases.append(
                dict(case, **halted, key=digest(case), next_test=test, state="open", basis=basis,
                     seeds=study["seeds"], repeat_basis=comparison_basis)
            )
    return cases


def journal(cases, events):
    """逐条回放研究者的解释。旧记录不可被覆盖，复验必须引用另一份同机制回执。"""
    index = {c["key"]: dict(c) for c in cases}
    # 缺陷属于原始回执。待复验和复核完成只改变线索状态，不能恢复旧回执。
    # 中止批次的回执从头排除。线索仍在，此前引用它的处置记录照样能回放。
    halted = {c["evidence"] for c in cases if c.get("halted")}
    excluded = set(halted)
    trace = []
    reviews = {}
    for event in events:
        fields(event, "case previous action evidence explanation")
        require(
            event["case"] in index
            and event["previous"] == (trace[-1]["sha256"] if trace else None)
            and isinstance(event["explanation"], str)
            and event["explanation"].strip(),
            "04 §4：未知线索、缺解释或研究记录断链",
        )
        item = index[event["case"]]
        action = event["action"]
        transitions = {
            "open": ("defect", "retest", "defer"),
            "defect": ("retest",),
            "defer": ("retest",),
            "retest": ("reviewed", "defect"),
        }
        require(action in transitions.get(item["state"], ()), "04 §4：研究处置状态不符或越权定案")
        if action == "defect":
            excluded.add(item["evidence"])
        if action == "reviewed":
            # 保留旧事件的引用约束，重放时重新核验计入资格。失效记录不删除、不恢复原证据。
            peer = next((r for r in cases if r["evidence"] == event["evidence"]
                         and r["evidence"] != item["evidence"] and r["evidence"] not in excluded - halted
                         and r["task"] == item["task"] and r["factor"] == item["factor"]
                         and r["comparison"] == item["comparison"] and r["result"] != "insufficient"
                         and r["basis"] == item["basis"] and set(r["seeds"]) - set(item["seeds"])), None)
            require(peer is not None, "04 §4：没有同机制的独立复验")
            if (peer["evidence"] in excluded or not independent(
                    item["repeat_basis"], item["seeds"], peer["repeat_basis"], peer["seeds"])):
                action = "retest"
            else:
                reviews[item["key"]] = peer["evidence"]
        else:
            require(event["evidence"] == item["evidence"], "04 §4：处置与来源不符")
        item.update(state=action, explanation=event["explanation"])
        if action == "defect":
            # 缺陷可在复核之后发现。立即撤回依赖该原件的复核，允许后续追加真正独立的复验。
            for key, evidence in reviews.items():
                if evidence in excluded and index[key]["state"] == "reviewed":
                    index[key]["state"] = "retest"
        trace.append(dict(event=event, sha256=digest(event)))
    return dict(cases=list(index.values()), trace=trace, excluded=sorted(excluded), registrable=False)


def capability(code, study):
    """只从受检实现读取当前算法的声明和轴顺序。"""
    source = guard.code_digest(code)
    catalog = decode(guard._capture(guard.argv("tools.algorithms"), code))
    base = study["recipe"]
    (entry,) = [
        e
        for e in catalog["algorithms"]
        if (e["name"], e["version"]) == (base["algorithm"]["name"], base["algorithm"]["version"])
    ]
    require(source == guard.code_digest(code), "00 §5：查询能力期间代码漂移")
    return entry


def available(code, study, candidate, source=None):
    """03 §5.1。只略过不兼容的候选，版本漂移等错误仍向上传递。"""
    try:
        native.resolve(code, study["data"]["tasks"][0], [candidate], source=source, periods=study["data"]["history"])
    except Blocked as error:
        if error.code != "SCHEMA_INVALID":
            raise
        return False
    return True


def discover(code, study, tried, *, diagnostic=False):
    """04 §4。新轴与已有轴的未试离散取值都可进入邻域。"""
    source = guard.code_digest(code)
    entry = capability(code, study)
    base = study["recipe"]
    axes = entry["constraints"]["search_axes"]
    if diagnostic:
        axes = sorted(axes, key=lambda k: not k.startswith("pretrain."))
    for axis in axes:
        section, field = axis.split(".")
        info = entry["parameters"][section][field]
        if field not in base[section]:
            # 03 §5。历史登记不得自动补键，新增轴由显式扩展的配方启用。
            continue
        old = base[section][field]
        options = list(info["choices"])
        if base["algorithm"]["name"] == "next":
            # 03 §5。旧图也签入了整份邻域。保留原轴和值的顺序，避免改变已安装的后续问题。
            if "group_size" not in base["model"]:
                if axis in ("finetune.body_lr_scale", "pretrain.scheduler", "pretrain.lr",
                            "pretrain.batch_size", "finetune.batch_size",
                            "finetune.aux_objective", "finetune.aux_init",
                            "finetune.epochs", "finetune.weight_decay", "finetune.readout",
                            "finetune.ema_samples", "finetune.drop_path", "finetune.objective",
                            "model.trajectory", "model.absence_state", "model.interaction"):
                    continue
                options = [v for v in options if v not in ("warmup_hold_decay", "layerwise_cosine", "plr",
                                                           "events", "events_no_reconstruction",
                                                           "shift4", "decay4", "decay4_all", "group_mask", "block_mask")]
            if "aux_objective" not in base["finetune"]:
                if axis in ("finetune.epochs", "finetune.weight_decay", "finetune.readout",
                            "finetune.ema_samples", "finetune.drop_path", "finetune.objective",
                            "model.trajectory", "model.absence_state", "model.interaction"):
                    continue
                options = [v for v in options if v not in ("layerwise_cosine", "plr", "decay4_all")]
            if axis == "model.width" and old == 256:
                # 04 §4。先检验 512，沿保留的宽骨干再提出 768。
                options = [v for v in options if v != 768]
            # 04 §4、01 §8。只保留匹配消融与完整周覆盖要求。
            if axis == "finetune.history_aux":
                if "aux_objective" in base["finetune"]:
                    options = [0., .1]
                else:
                    if study.get("variants") or old != 0:
                        continue
                    options = [.1]
            if axis == "model.backbone":
                options = [v for v in options if research.matched_backbone(old, v)]
            if axis in ("pretrain.objective", "model.event_token", "finetune.aux_objective") and (
                    study["data"]["unit"] != "week" or study["data"]["history"] != 12):
                if axis == "model.event_token":
                    continue
                if axis == "finetune.aux_objective":
                    options = [v for v in options if v not in ("events", "both")]
                else:
                    options = [v for v in options if v not in ("occurrence", "volume4", "events",
                                                               "events_no_reconstruction", "shift4", "decay4", "decay4_all")]
        values = list(study["search"].get(axis, [old]))
        if not options and (axis in tried or len(values)>1):
            continue
        if not options and info["type"] in ("int", "float"):
            options = [old / 2, old * 2, old + 1]
            if info["type"] == "int":
                options = list(map(int, options))
        for value in options:
            if value in values or len(values) >= 32:
                continue
            candidate = overlay.merge(base, {section: {field: value}})
            if not available(code, study, candidate, source):
                continue
            values.append(value)
            if not info["choices"]:
                break
        if len(values) > len(study["search"].get(axis, [old])):
            yield axis, values
    require(source == guard.code_digest(code), "00 §5：能力探索期间代码漂移")


def neighborhood(axes, base, registered):
    """03 §4。先为每个因素保留基点和一项对照，原登记值优先，余量再给扩展值。"""
    size = prod(map(len, registered.values()))
    require(size <= 4096, "03 §4：搜索笛卡尔积过大，请拆分问题")
    result = {}
    for axis in sorted(registered.keys() & axes.keys()) + [k for k in axes if k not in registered]:
        if axis not in registered:
            size *= 2
            if size > 4096:
                break
        group, name = axis.split(".")
        first = base[group][name]
        result[axis] = ([first] + [v for v in axes[axis] if v != first])[:2]
    for pool in (registered, axes):
        for axis in result:
            capacity = min(32, 4096 // prod(len(v) for k,v in result.items() if k != axis))
            values = result[axis]
            result[axis] = (values + [v for v in pool.get(axis, ()) if v not in values])[:capacity]
    return result


def extend(code, study, tried, limit=2, history=(), *, diagnostic=False):
    """扩充当前搜索邻域。保持既有对照，保留笛卡尔积预算。"""
    axes = {k: list(v) for k, v in study["search"].items()}
    # 单独保留整体落选问题中有双指标支持的组件。历史数值须在当前基点重新解码。
    for record in history:
        old = record["study"]
        axis = old["factor"]
        if not any(
            f["factor"] == axis and f["comparison"] in record["retain_for_retest"] for f in record["findings"]
        ):
            continue
        section, field = axis.split(".")
        if field not in study["recipe"][section]:
            continue
        new = old["recipe"][section][field]
        options = axes.get(axis, [study["recipe"][section][field]])
        if new in options or len(options) >= 32:
            continue
        candidate = overlay.merge(study["recipe"], {section: {field: new}})
        if available(code, study, candidate):
            axes[axis] = options + [new]
    for key, values in discover(code, study, tried, diagnostic=diagnostic):
        if key not in axes and len(axes) - len(study["search"]) >= limit:
            continue
        options = axes.setdefault(key, [])
        options.extend(v for v in values if v not in options)
    draft = dict(study, search=neighborhood(axes, study["recipe"], study["search"]))
    if study["schema"] == research.V2:
        draft = research.register(draft, study["variants"])
    research.compile_plan(code, draft)
    return draft


def conditions(study, factor, recipe):
    """04 §4。去掉被比较的字段，保留其余模型、训练预算和监督条件。"""
    group, field = factor.split(".")
    return digest([study["level"], study.get("matching"), study["resources"]["seconds"],
                   overlay.merge(recipe, {group: {field: None}})])


def precedents(parent, history):
    """04 §4。保留同输入、同任务及同人群的旧条件，仅作复验线索，不估计跨版收益。"""
    doc = parent["study"]
    rule = decisions.rule(doc)
    rows = []
    for record in history:
        old, proof = record["study"], record["provenance"]
        if (record.get("halted") or not proof or not parent["provenance"] or not record["tier"]["consider_next"]
                or record["missing"] or record["unmatched"]
                or old["data"] != doc["data"] or old["recipe"]["algorithm"] != doc["recipe"]["algorithm"]
                or old["feedback"]["metric"] != doc["feedback"]["metric"]
                or any(decisions.rule(old)[k] != rule[k] for k in ("tasks","aggregation","noninferior"))
                or any(proof[k] != parent["provenance"][k] for k in ("inputs","evidence","env"))
                or cohort(record) != cohort(parent)):
            continue
        factor = old["factor"]
        section, field = factor.split(".")
        accepted = record["primary"]["supported"]
        if not accepted and record["primary"]["action"] != "pivot":
            continue
        # 平局说明已经探索，不足以否定该取值。
        checks = record["primary"]["checks"]
        negative = any(not c["noninferior"] or record["primary"]["directions"][t] in ("negative","mixed")
                       for t,c in checks.items())
        rows.append(dict(evidence=record["evidence"], source=proof["source"], factor=factor,
                         value=old["recipe"][section][field], keep=accepted if accepted or negative else None,
                         recipe=digest(old["recipe"]), control=old["ablation"][section][field],
                         control_recipe=digest(overlay.merge(old["recipe"],old["ablation"])),
                         conditions=conditions(old,factor,old["recipe"]), level=old["level"],
                         seconds=old["resources"]["seconds"], matching=old.get("matching"), voting=False))
    return rows


def independent_repeats(record, history):
    """04 §4。除种子外冻结条件一致，实际人群一致。异版仅用于避免重复消耗，不能合票。"""
    basis = repeat_basis(record)
    if not basis or record.get("halted"):
        return
    for other in history:
        if (other["evidence"] != record["evidence"] and not other.get("halted")
                and independent(basis, record["study"]["seeds"], repeat_basis(other), other["study"]["seeds"])):
            yield other


def matched_control(record, other):
    """04 §4。允许不同研究问题共用同一消融臂，必须逐项匹配其配方、人群与版本。"""
    if not repeat_basis(record) or not repeat_basis(other) or other.get("halted"):
        return False
    def key(row):
        doc = row["study"]
        population = sorted((x["arm"], x["training"], x["population"], x["validation"]) for x in row["scale"]
                            if x["arm"].startswith(("ablation-", "untrained-")))
        return digest([row["provenance"], doc["data"], overlay.merge(doc["recipe"], doc["ablation"]),
                       population, decisions.rule(doc), doc["feedback"]["metric"]])
    return independent(key(record), record["study"]["seeds"], key(other), other["study"]["seeds"])


def initialization_review(record, history, *, control=False):
    """04 §4。按任务复核独立种子组的随机对照。只影响后续选题，不覆盖原题处置。"""
    if not record or record["study"]["schema"] != research.V2:
        return []
    # 只按种子与回执编号确定顺序，不用指标挑选。候选组之间也不能共享种子。
    groups = [record]
    used = set(record["study"]["seeds"])
    overlaps = []
    peers = (r for r in history if matched_control(record, r)) if control else independent_repeats(record, history)
    for peer in sorted(peers,
                       key=lambda r: (sorted(r["study"]["seeds"]), r["evidence"])):
        if peer["provenance"] != record["provenance"]:
            continue
        if not used.isdisjoint(peer["study"]["seeds"]):
            overlaps.append(peer["evidence"])
            continue
        groups.append(peer)
        used.update(peer["study"]["seeds"])
    rows = []
    # 共享对照按全部训练任务查重，候选初始化诊断仍限于主判据任务。
    tasks = record["study"]["data"]["tasks"] if control else record["primary"]["rule"]["tasks"]
    for task in tasks:
        evidence = []
        for r in groups:
            for f in r["findings"]:
                factor, arm = ("control_initialization", "ablation-") if control else ("initialization", "candidate-")
                if (f["task"] == task and f["factor"] == factor and f["attributable"]
                        and f["comparison"][0] == arm+task):
                    evidence.append(dict(evidence=r["evidence"], seeds=r["study"]["seeds"],
                                         auc=f["val_auc"]["direction"], ap=f["val_ap"]["direction"]))
        if len(evidence) != len(groups) or len(groups) < 2:
            continue
        signs = {v[k] for v in evidence for k in ("auc", "ap")}
        outcome = "retain" if signs == {"positive"} else "counterexample" if signs == {"negative"} else "disputed"
        rows.append(dict(task=task, result=outcome, comparisons=evidence, excluded_overlap=overlaps, registrable=False))
    return rows


def diagnosis(record):
    """04 §4。主比较与初始化分开。只用同一配对内的变化，不把原始目标损失混排。"""
    if not record or record["primary"]["action"] not in ("explore","pivot"):
        return None
    tasks = record["primary"]["rule"]["tasks"]
    metric = record["primary"]["metric"]
    rows = [f for f in record["findings"] if f["task"] in tasks and f["attributable"]]
    init = [f for f in rows if f["factor"] == "initialization" and f["comparison"][0].startswith("candidate-")]
    main = [f for f in rows if f["factor"] == record["study"]["factor"]]
    transfer = None
    if record["primary"]["action"] == "pivot":
        if record["missing"] or record["unmatched"]:
            return None
        # 主比较和候选初始化即可诊断排序与精度的分歧。两侧负迁移还需要消融的随机组。
        if any(sorted(f["task"] for f in group) != sorted(tasks) for group in (main, init)):
            return None
        stable = {f["task"] for f in main if f[metric]["direction"] == "positive"}
        gap = [f["task"] for f in init if f["task"] in stable and f["val_ap"]["mean"] < 0]
        if metric == "val_auc" and gap:
            transfer = dict(reason="transfer_ap_gap", ap_gap=gap,
                            initialization_loss=[f["task"] for f in init if f[metric]["mean"] < 0],
                            question="主比较改善排序但迁移精度下降，两者能否同时复现")
        control = [f for f in rows if f["factor"] == "control_initialization"]
        if sorted(f["task"] for f in control) == sorted(tasks) and all(f[metric]["mean"] < 0 for f in init + control):
            transfer = dict(transfer or {}, reason="matched_transfer_gap", initialization_loss=list(tasks),
                            question="两侧均落后于各自的随机初始化，迁移差距能否复现")
        elif not transfer and any(f["factor"] == "control_initialization" and not f["attributable"]
                                  and f["task"] in tasks for f in record["findings"]):
            return None
    weak = [f["task"] for f in init if f[metric].get("direction") == "negative"]
    # 留出诊断只比较观测坐标一致的逐种子误差差值；空探针不作反证。
    # 同一信号必须覆盖整组种子。只在配对内判断方向，禁止混加不同尺度的原始损失。
    details = []
    for f in main:
        pairs = f.get("behavior_pairs", [])
        if not pairs or len(pairs) != len(record["study"]["seeds"]):
            continue
        errors = [p.get("error_reduction") or {"V1": p["one_step_error_reduction"]} for p in pairs]
        for signal in sorted(set.intersection(*(set(row) for row in errors))):
            direction = f[metric]["direction"]
            if direction == "positive" and all(row[signal] < 0 for row in errors):
                issue = "probe_loss"
            elif direction == "negative" and all(row[signal] > 0 for row in errors):
                # 探针改善没有迁移时先回退失败因素，不把它当成更换预训练目标的理由。
                issue = "no_transfer"
            else:
                continue
            details.append(dict(task=f["task"], signal=signal, issue=issue))
    interaction = [r["task"] for r in record.get("interactions",[]) if r["task"] in tasks
                   and r[metric]["interaction"]["direction"] == "negative"]
    if not (weak or details or interaction or transfer):
        return None
    reason = "initialization_loss" if weak else "probe_conflict" if details else "negative_interaction"
    # 转向时先恢复主消融。若随机臂逐种子仍强于恢复点，单换失败因素解释不了差距。
    baseline = {f["task"]:f[metric]["deltas"] for f in main if "deltas" in f[metric]}
    stronger = [f["task"] for f in init if f["task"] in weak and f["task"] in baseline
                and all(a < b for a,b in zip(f[metric]["deltas"],baseline[f["task"]],strict=True))]
    result = dict(evidence=record["evidence"], reason=reason, initialization_loss=weak,
                random_beats_ablation=stronger,
                probe_conflict=sorted({d["task"] for d in details}), probe_details=details, negative_interaction=interaction,
                question="相对随机初始化的差距、留出行为误差及交互能否复现")
    if transfer:
        result.update(transfer)
    return result
