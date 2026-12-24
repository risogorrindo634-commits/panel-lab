"""04 §4。可替换的提案排序。搜索只返回待预检的问题，不派发或按原始损失排名。"""
from collections import defaultdict
from itertools import combinations, product
from math import log, sqrt, prod
from random import Random
from statistics import fmean

from rsi import decisions, guard, inquiry, memory, native, overlay, priors, research
from rsi.schema import Blocked, digest, number, require


def grid(rows, rng):
    return rows


def random_order(rows, rng):
    return rng.sample(rows, len(rows))


def local(rows, rng):
    return sorted((r for r in rows if len(r["changes"]) == 1), key=lambda r: -r["score"])


def objective_hint(record, diagnosis):
    """04 §4。自适应策略用迁移证据提出目标消融，诊断本身不指定方向。"""
    return bool(diagnosis and (record["primary"]["action"] == "explore"
                or diagnosis["reason"] in ("matched_transfer_gap", "transfer_ap_gap")
                or diagnosis["random_beats_ablation"]
                or any(d["issue"] == "probe_loss" for d in diagnosis["probe_details"])))


def adaptive(rows, rng):
    """04 §4。一次排序，每个因素先给一次机会，再考虑同因素的其他取值。"""
    def order(r):
        hint = r.get("diagnosis") or {}
        focused = r["factor"] == "pretrain.objective" and hint.get("prioritize_objective")
        return (len(r.get("conflicts", ())), len(r["changes"]), not r["diagnostic_retests"],
                not focused, r["attempts"], r["routine"], bool(r.get("related")),
                -r["score"], -len(r["retained"]))

    seen = set()
    first, later = [], []
    for row in sorted(rows, key=order):
        slot = (len(row["changes"]), row["factor"])
        (later if slot in seen or row.get("conflicts") else first).append(row)
        seen.add(slot)
    return first + later


def mutation(rows, rng):
    return adaptive([row for row in rows if len(row["changes"]) == 2], rng)


STRATEGIES = dict(grid=grid, random=random_order, local=local, adaptive=adaptive, mutation=mutation)


def comparable(code, doc, history, reference=None):
    """同一实现、输入与环境才可计票。多组来件没有指定参照时不替研究者混用。"""
    source = guard.code_digest(code)
    eligible = [r for r in history if r.get("provenance") and r["provenance"]["source"] == source
                and r["study"]["data"] == doc["data"]
                and r["study"]["recipe"]["algorithm"] == doc["recipe"]["algorithm"]]
    if reference:
        matching = [r["provenance"] for r in eligible if r["evidence"] == reference]
        require(len(matching) == 1, "04 §4：工作对照不属于本版同范围历史")
        eligible = [r for r in eligible if r["provenance"] == matching[0]]
    if len({digest(r["provenance"]) for r in eligible}) > 1:
        return []
    return eligible


def compatible_axes(code, doc, effective, factor):
    """组合改变基点时缩小不兼容的轴，保留实际对照。完整图随后还需重新编译。"""
    search = {}
    source = guard.code_digest(code)
    for key, values in doc["search"].items():
        section, field = key.split(".")
        valid = [effective[section][field]]
        for value in values:
            if value in valid:
                continue
            raw = overlay.merge(effective, {section:{field:value}})
            if inquiry.available(code, doc, raw, source):
                valid.append(value)
        if len(valid) > 1:
            search[key] = valid
    require(factor in search, "04 §4：组合中已无合法对照")
    return search


def recipients(doc, recipe, ablation):
    """04 §4。把诊断臂重建到新基点，主比较已覆盖的微调和随机对照不重复训练。"""
    kept, absorbed = [], []
    seen = {digest(r["finetune"]) for r in (recipe, overlay.merge(recipe, ablation))}
    extra = set()
    for row in doc.get("variants", []):
        ft = overlay.merge(recipe["finetune"], row["finetune"])
        key = (row["task"], digest(ft))
        if key[1] in seen or key in extra:
            absorbed.append(row)
        else:
            extra.add(key)
            kept.append(row)
    return kept, absorbed


def disposition(study, records):
    """只允许当前问题的完整同范围回执引导推进。"""
    matches = [r for r in records if digest(r["study"]) == digest(study)]
    require(len(matches) <= 1, "04 §4：同题存在重复回传，请先核对来源")
    return matches[0]["primary"]["action"] if matches else "explore"


def diagnostic_axes(record):
    """04 §4。只将单字段、双指标逐种子获益的诊断映射到实值。多字段差异不能拆分归因。"""
    for row in record["findings"]:
        if (not row["factor"].startswith("variant") or not row["attributable"]
                or row["comparison"] not in record["retain_for_retest"]):
            continue
        # 导出臂用 pretrained，接收臂用 checkpoint。只在重建的同一父节点下消去存取差异。
        _, nodes = research.design(record["study"])
        left, right = row["comparison"]
        if (nodes[left]["parent"] or left) != (nodes[right]["parent"] or right):
            continue
        differences = {k:v for k,v in row["differences"].items() if k != "initialization"}
        if len(differences) != 1:
            continue
        field, change = next(iter(differences.items()))
        yield dict(factor="finetune."+field, before=change["before"], value=change["after"],
                   task=row["task"], evidence=record["evidence"], comparison=row["comparison"])


def is_reference_track(recipe):
    """04 §4。区分独立完整参考路径（显式扩展微调辅助配置）与旧版局部单因素路径。"""
    return (recipe.get("algorithm", {}).get("name") == "next"
            and "aux_objective" in recipe.get("finetune", {}))


def origin(parent, history):
    """04 §4。否定后仅回到相同人群、同一批种子下有充分证据的唯一工作对照。"""
    current = next((r for r in history if digest(r["study"]) == digest(parent)), None)
    if not current or current["primary"]["action"] != "pivot":
        return None
    comparable_rows = [r for r in history if inquiry.cohort(r) == inquiry.cohort(current)
                       and decisions.rule(r["study"])["tasks"] == decisions.rule(parent)["tasks"]]
    # 04 §4。工作对照会成为下一题的实际输入，先检查能否继承再按结果排序。
    # 不能从别题带入转向轴的第三个值，也不能把专项四臂的辅助训练带入普通消融。
    ref_track = is_reference_track(parent["recipe"])
    group, field = parent["factor"].split(".")
    permitted = {digest(parent["recipe"][group][field]), digest(parent["ablation"][group][field])}
    compatible = [r for r in comparable_rows
                  if (is_reference_track(r["study"]["recipe"]) == ref_track)
                  and (ref_track or not r["study"]["recipe"]["finetune"].get("history_aux", 0))
                  and digest(r["study"]["recipe"][group].get(field)) in permitted]
    best = inquiry.working(parent, compatible)
    if len(best) == 1:
        return dict(best[0], basis="working")
    # 04 §4。未获支持不能直接升级为下一题基点。平局没有方向，不把平局写成反证。
    # 对唯一改变的因素回退到实际跑过的消融。该消融仍是暂用对照，不授予获胜身份。
    checks = current["primary"]["checks"]
    effect = current["primary"]["metric"]
    if any(f["factor"] == parent["factor"] and f["task"] in checks
           and (f[effect]["direction"] in ("negative", "mixed") or not checks[f["task"]]["noninferior"])
           for f in current["findings"]):
        return dict(recipe=overlay.merge(parent["recipe"], parent["ablation"]),
                    source=current["evidence"], basis="ablation")
    return None


def conflicts(recipe, precedents, *, control=None):
    """04 §4。回退基点时找实测败方。候选排序还须核对胜方与本次实际消融一致。"""
    key = digest(recipe)
    other = digest(control) if control is not None else None
    return [h["evidence"] for h in precedents if h["keep"] is not None
            and key == (h["control_recipe"] if h["keep"] else h["recipe"])
            and (other is None or other == (h["recipe"] if h["keep"] else h["control_recipe"]))]


def restore_controls(base, axes, precedents, matching):
    """04 §4。若回退点本身已被否定，只沿实测过的单因素消融恢复，不合成未经验证的基点。"""
    steps = []
    while True:
        prior = set(conflicts(base, precedents))
        options = []
        for hint in precedents:
            axis = hint["factor"]
            if (hint["keep"] is not False or axis not in axes
                    or hint.get("recipe") != digest(base) or hint["matching"] != matching
                    or hint["control"] not in axes[axis]):
                continue
            group, name = axis.split(".")
            candidate = overlay.merge(base, {group: {name: hint["control"]}})
            remaining = set(conflicts(candidate, precedents))
            # 必须严格消除反例，不能用另一条冲突换取表面改善，也避免循环回退。
            if remaining < prior:
                options.append((len(remaining), hint["evidence"], candidate, hint))
        if not options:
            return base, steps
        _, evidence, base, hint = min(options, key=lambda entry: entry[:2])
        steps.append(dict(evidence=evidence, factor=hint["factor"], before=hint["value"],
                          control=hint["control"], voting=False))


def propose(code, doc, history, *, strategy="adaptive", limit=8, seed=17, policies=None, reference=None,
            rejected=None, priorities=(), parent=None, inherited=None, precedents=(), diagnosis=None, eligible=None, retry=None):
    """同范围内的差异用于排序，跨范围只作检索。候选无论如何产生都由目标版本重解码。"""
    policies = STRATEGIES if policies is None else policies
    require(strategy in policies and number(limit, integer=True, minimum=1) <= 128, "04 §4：搜索策略或数量无效")
    base, axes = doc["recipe"], doc["search"]
    task = doc["data"]["tasks"][0]
    history = comparable(code, doc, history, reference)
    parent = doc if parent is None else parent
    # 跨版本只用原题处置限制动作，不向当前收益、次数或工作对照加票。
    if inherited:
        require(not any(digest(r["study"]) == digest(parent) for r in history)
                and digest(inherited["study"]) == digest(parent), "04 §4：跨版续题来源冲突")
    # 同分时沿用算法的声明顺序。新机制与已登记因素共用次序，不按字段名称分组。
    declared = inquiry.capability(code, doc)["constraints"]["search_axes"]
    order_axes = [k for k in declared if k in axes]
    require(set(order_axes) == set(axes), "04 §4：未登记的搜索轴")
    axes = {k:axes[k] for k in order_axes}
    action = disposition(parent, [inherited] if inherited else history)
    anchor = origin(parent, [inherited] if inherited else history)
    if inherited and anchor and anchor["basis"] == "working":
        anchor = None
    if (parent["factor"] == "finetune.history_aux" and parent["recipe"]["finetune"]["history_aux"]
            and not is_reference_track(parent["recipe"])):
        # 04 §4。旧版辅助因素只在专项四臂中开启，不能被下一题按普通基点继承；完整参考路径单独保留。
        control = overlay.merge(parent["recipe"], parent["ablation"])
        anchor = dict(recipe=control, source=next((r["evidence"] for r in history if r["study"] == parent), None),
                      basis="ablation")
    if anchor:
        base = anchor["recipe"]
        axes = inquiry.neighborhood(axes, base, parent["search"])
    if action in ("stop", "hold"):
        return []
    observed = defaultdict(list)
    variants = defaultdict(list)
    seen = {memory.fingerprint(base)}
    evidence = set()
    pivots = set()
    # 资源限额、级别或匹配口径改变后只保留检索线索。具体配方在候选构造后再核对。
    scoped = [h for h in precedents if h["level"] == doc["level"] and h["matching"] == doc.get("matching")
              and h["seconds"] == doc["resources"]["seconds"]]
    current = inherited or next((r for r in history if r["study"] == parent),None)
    aligned = {h["evidence"] for h in inquiry.precedents(current,history)} if current else None
    failed = set()
    components, diagnostics = [], []
    ref_track = is_reference_track(base)
    for item in history + ([inherited] if inherited else []):
        old = item["study"]
        require(item["evidence"] not in evidence, "04 §4：回执不能重复计票")
        evidence.add(item["evidence"])
        if item["missing"] or item["unmatched"]:
            continue
        # 04 §4。独立完整参考路径不因其他局部单因素路径失败而被自动淘汰。
        same_track = is_reference_track(old["recipe"]) == ref_track
        seen.update(memory.fingerprint(x) for x in (old["recipe"], overlay.merge(old["recipe"], old["ablation"])))
        # 转向是当前问题的后继约束。旧反例按完整配置排重，不能永久关闭整个因素。
        if item["primary"]["action"] == "pivot" and same_track:
            failed.add(memory.fingerprint(old["recipe"]))
            if old == parent:
                pivots.add(old["factor"])
        if aligned is not None and item is not inherited and item["evidence"] not in aligned:
            continue
        diagnostics.extend(diagnostic_axes(item))
        if item is inherited:
            continue
        # 同批接收任务共用上游，保留最弱的逐任务改善，不当成独立重复。
        comparisons = [r for r in item["findings"] if r["attributable"] and r["factor"] == old["factor"]]
        if comparisons:
            metric = min((r[doc["feedback"]["metric"]] for r in comparisons), key=lambda m:m["mean"])
            axis = old["factor"]
            section, field = axis.split(".")
            positive = [f["task"] for f in comparisons if f["comparison"] in item["retain_for_retest"]]
            if positive:
                components.append(dict(factor=axis, value=old["recipe"][section][field],
                                       tasks=positive, evidence=item["evidence"]))
            sample = (metric["mean"], metric["spread"], item["hours"], item["evidence"])
            context = inquiry.conditions(old, axis, old["recipe"])
            observed[axis, context].append(sample)
            # 只能把改善归到具体取值。反向替换同一对照时，增益符号必须一起翻转。
            a = digest(old["recipe"][section][field])
            b = digest(old["ablation"][section][field])
            variants[axis, context, a, b].append(sample)
            # 反向后的最弱任务是原方向的最强任务，离散度也须随该任务切换。
            strongest = max((r[doc["feedback"]["metric"]] for r in comparisons), key=lambda m:m["mean"])
            variants[axis, context, b, a].append((-strongest["mean"], strongest["spread"], *sample[2:]))
    recovery = []
    if action == "pivot" and anchor and anchor["basis"] == "ablation":
        base, recovery = restore_controls(base, axes, scoped, doc.get("matching"))
        for step in recovery:
            # 恢复的轴本轮不得继续推进。冻结时保留实际比较过的一对值，其余值留在科研邻域。
            pivots.add(step["factor"])
            axes[step["factor"]] = [step["control"], step["before"]]
    seen.add(memory.fingerprint(base))
    require(prod(map(len, axes.values())) <= 4096, "03 §4：搜索笛卡尔积过大，请拆分问题")
    rows = []
    sizes = range(1, len(axes)+1) if strategy in ("grid","random") else (1,2)
    for size in sizes:
        for keys in combinations(axes, size):
            for values in product(*(axes[k][1:] for k in keys)):
                if ("finetune.history_aux" in keys and not ref_track
                        and (len(keys) != 1 or base["finetune"]["history_aux"])):
                    continue
                if action == "advance" and (keys != (parent["factor"],)
                        or digest(values[0]) != digest(decisions.rule(parent)["target"])):
                    if rejected is not None:
                        rejected.append(dict(changes=list(keys), values=list(values), reason="未登记为推进目标"))
                    continue
                # 负例约束也适用于组合与新发现轴。仅在同一失败取值处转向，允许专门改题复验。
                if pivots.intersection(keys):
                    if rejected is not None:
                        rejected.append(dict(changes=list(keys), values=list(values), reason="原假设未获支持，须转向"))
                    continue
                patch = {}
                for key, value in zip(keys, values, strict=True):
                    section, field = key.split(".")
                    patch.setdefault(section, {})[field] = value
                raw = overlay.merge(base, patch)
                if memory.fingerprint(raw) in seen:
                    if rejected is not None:
                        rejected.append(dict(fingerprint=memory.fingerprint(raw),
                                                 reason="原配方未获支持，须转向" if memory.fingerprint(raw) in failed
                                                 else "同范围已有配方"))
                    continue
                # 多因素候选只将新增的一个机制归因，其他变化保留在匹配消融中。
                factor = next((k for k in keys if not k.startswith("finetune.")), keys[0])
                section, field = factor.split(".")
                control = overlay.merge(raw, {section: {field: base[section][field]}})
                history_rows = observed[factor, inquiry.conditions(doc, factor, raw)]
                n = len(history_rows)
                samples = []
                for axis in keys:
                    section, field = axis.split(".")
                    context = inquiry.conditions(doc,axis,base)
                    samples.extend(variants[axis, context, digest(raw[section][field]), digest(base[section][field])])
                gain = fmean(x[0] for x in samples) if samples else 0
                risk = fmean(x[1] for x in samples) if samples else 0
                hours = fmean(x[2] for x in samples) if samples else 0
                bonus = .005*sqrt(log(2+len(history))/(1+n))
                focus = {"model":"native_model", "pretrain":"native_history", "finetune":"native_fit"}
                prior = priors.profile(focus[factor.split(".")[0]])
                # 未决复核只调整同等探索次数的次序，不改写已观测的改善。
                leads = [d for d in diagnostics if keys == (d["factor"],)
                         and d["before"] == base["finetune"][factor.split(".")[1]] and d["value"] == values[0]]
                review = bool(leads) or any(k in priorities and observed.get(
                    (k, inquiry.conditions(doc,k,raw))) for k in keys)
                # 同配方已经排重。改用同版、同背景下该因素的历史分配探索机会，
                # 不能把它填进新取值的实测收益。组合的历史边际量只供解释。
                axis_history = None
                score = bonus * (1.5 if review else 1)
                if n and len(keys) == 1:
                    axis_history = dict(gain=fmean(x[0] for x in history_rows),
                                        instability=fmean(x[1] for x in history_rows),
                                        hours=fmean(x[2] for x in history_rows),
                                        evidence=sorted(x[3] for x in history_rows))
                    score = (axis_history["gain"] - axis_history["instability"]
                             + score / sqrt(1 + axis_history["hours"]))
                # 只列出实际带入匹配消融两侧的有效组件，旧组件不能冒充新因素的收益。
                retained = []
                for component in components:
                    axis = component["factor"]
                    section, field = axis.split(".")
                    if axis != factor and raw[section][field] == component["value"]:
                        retained.append(component)
                # 相同条件下保留有效设定，避免重引反例。旧版实验不能增加本版试验次数。
                # 完全复现有局部支持的设置时不施加重复探索降权。异版仍不计入本版得分。
                related = [p["evidence"] for p in scoped if p["factor"] in keys
                           and inquiry.conditions(doc,p["factor"],raw) == p["conditions"]
                           and not (p["keep"] and p["recipe"] == digest(raw))]
                rows.append(dict(retained=retained, diagnostic_retests=leads, precedents=list(precedents),
                                 conflicts=conflicts(raw, scoped, control=control), axis_history=axis_history,
                                 marginal_only=len(keys) > 1, related=related,
                                 diagnosis=diagnosis, recovery=recovery,
                                 base_evidence=anchor and anchor["source"], basis=anchor["basis"] if anchor else "parent", recipe=raw, changes=list(keys), factor=factor, attempts=n,
                                 routine=factor.split(".")[1] in ("epochs", "batch_size", "lr", "weight_decay"), prior=prior["evidence_sha256"],
                                 review=review, gain=gain, instability=risk, hours=hours,
                                 score=score, exploration=bonus, evidence=[x[3] for x in samples]))
    selected = []
    # 04 §4。预登记推进已在构造候选时限定。其他提议，包括复验，都只经过一次策略选择。
    if retry:
        rows.append(retry)
    ranked = rows if action == "advance" else policies[strategy](rows, Random(seed))
    for row in ranked:
        if len(selected) == limit:
            break
        if row is retry:
            selected.append(row)
            continue
        try:
            effective, = native.resolve(code, task, [row["recipe"]], periods=doc["data"]["history"])
        except Blocked as exc:
            if exc.code != "SCHEMA_INVALID":
                raise
            if rejected is not None:
                rejected.append(dict(fingerprint=memory.fingerprint(row["recipe"]), reason=str(exc)))
            continue
        key = memory.fingerprint(effective)
        if key in seen:
            continue
        delta = overlay.freeze(base, effective, row["changes"])
        factor = row["factor"]
        section, field = factor.split(".")
        ablation = {section: {field: base[section][field]}}
        try:
            # 探索空间可比下一张冻结图更宽。未选中的新增取值留在宿主，不改变旧图身份。
            subset = {}
            for axis, options in axes.items():
                group, name = axis.split(".")
                registered = parent["search"].get(axis, options[:2])
                subset[axis] = [v for v in options if v in registered or v == effective[group][name]
                                or v == base[group][name]]
            search = compatible_axes(code, dict(doc,search=subset), effective, factor)
            a,b = base[section][field], effective[section][field]
            question = dict(doc["question"],
                hypothesis=f"其余条件匹配时，{factor} 从 {a} 改为 {b} 可改善 {doc['feedback']['metric']}",
                counterexample=f"匹配消融后 {doc['feedback']['metric']} 未改善，或复验方向相反")
            draft = dict(doc, recipe=effective, ablation=ablation, factor=factor, search=search,
                         question=question, feedback=decisions.successor(parent))
            kept, absorbed = recipients(doc, effective, ablation)
            study = research.register(draft, kept)
            if action == "pivot":
                require(research.respects_pivot(parent, study, recovery=recovery), "04 §4：转向后不可在其他臂继续探索原轴")
            plan = research.compile_plan(code, study)
        except Blocked as exc:
            if exc.code != "SCHEMA_INVALID":
                raise
            if rejected is not None:
                rejected.append(dict(fingerprint=key, reason=str(exc)))
            continue
        if eligible and not eligible(study):
            continue
        seen.add(key)
        selected.append(dict(**row, fingerprint=key, diff=delta["changes"], proposal=study,
                             parent_study=digest(parent), action=action, absorbed=absorbed,
                             decision_evidence=sorted(r["evidence"] for r in history),
                             inherited=inherited and inherited["evidence"],
                             study_sha256=plan["frozen"]["study_sha256"],
                             requested_resources=study["resources"], needs_hypothesis=True,
                             execution_authorized=False))
    return selected


def replicate(code, record, history, cases, *, excluded=()):
    """04 §4。只复核当前可探索题，保留精确配方和判据，仅更换完整种子组。"""
    parent = record["study"]
    if parent["schema"] != research.V2 or record["primary"]["action"] != "explore":
        return None
    # 线索可以从缺陷转入复验，原回执仍永久排除。所有消耗过的种子在下方照常去重。
    excluded = set(excluded) | {c["evidence"] for c in cases if c.get("halted") or c["state"] == "defect"}
    if record["evidence"] in excluded:
        return None
    relevant = [c for c in cases if c["evidence"] == record["evidence"]
                and c["state"] in ("open", "retest") and c["result"] != "insufficient"]
    requested = [c for c in relevant if c["state"] == "retest"]
    # 主效应成立但对随机初始化的优势不稳定时，先独立复验一次。相同问题不能无限换种子。
    disputed = [c for c in relevant if c["result"] == "disputed" and c["factor"] == "initialization"
                and c["comparison"][0].startswith("candidate-")]
    # 一致落后时直接做目标消融。跨任务有争议时先更换种子复验。
    if not requested and not disputed:
        return None
    clean = [r for r in history if r["evidence"] not in excluded]
    if any(not requested or r["provenance"] == record["provenance"]
           for r in inquiry.independent_repeats(record, clean)):
        return None
    return _repeat(code, record, history, requested or disputed)


def _repeat(code, record, history, cases):
    """复验只替换种子，保留原任务、主比较、判据与预算。"""
    parent = record["study"]
    used = {seed for r in history for seed in r["study"]["seeds"]}
    seeds = []
    for index in range(len(used)+len(parent["seeds"])):
        seed = (max(parent["seeds"])+1+index) % (2**32-1)
        if seed not in used:
            seeds.append(seed)
        if len(seeds) == len(parent["seeds"]):
            break
    doc = dict(parent, seeds=seeds)
    doc["registration"] = research.registration(doc)
    require(decisions.rule(doc) == decisions.rule(parent), "04 §4：更换种子改变了旧版主判据")
    plan = research.compile_plan(code, doc)
    return dict(factor=doc["factor"], recipe=doc["recipe"], changes=["seeds"], proposal=doc,
                study_sha256=plan["frozen"]["study_sha256"], parent_study=digest(parent),
                action="explore", evidence=[record["evidence"]], base_evidence=record["evidence"],
                basis="retest", review=True, retained=[], diagnostic_retests=[c["key"] for c in cases],
                score=0, gain=None, instability=None,
                attempts=int(record["provenance"]["source"] == plan["frozen"]["source"]),
                routine=False, execution_authorized=False)


def follow_up(code, current, history, journal, *, eligible=None):
    """04 §4。每次至多交接一张复验图。按原件重建队列，不以曾经提出过代替已复验。"""
    report = []
    excluded = set(journal["excluded"])
    clean = [r for r in history if r["evidence"] not in excluded]
    cases = defaultdict(list)
    for case in journal["cases"]:
        cases[case["evidence"]].append(case)

    def population(record):
        return sorted({(x["task"], x["training"], x["population"], x["validation"])
                       for x in record["scale"] if x["arm"] == "candidate-"+x["task"]})

    parent = current["study"]
    action = current["primary"]["action"]
    pending = []
    for r in history:
        doc = r["study"]
        key = r["evidence"]
        requested = [c for c in cases[key] if c["state"] == "retest" and c["result"] != "insufficient"]
        # 04 §4。转向当轮不重复原轴。部分任务的双指标初始化收益与主效应共用复验队列。
        retained = [c for c in cases[key] if c["result"] == "retain" and r["primary"]["action"] == "pivot"
                    and c["comparison"][0].startswith(("candidate-", "ablation-"))]
        local = [c for c in retained if c["factor"] == doc["factor"]]
        for factor in ("initialization", "control_initialization"):
            partial = [c for c in retained if c["factor"] == factor]
            if not partial or len(partial) == len(doc["data"]["tasks"]):
                continue
            # 相同对照在另一题已有独立种子时，只消去已核实的那部分自动复验。
            reviews = inquiry.initialization_review(r, clean, control=True) if factor == "control_initialization" else ()
            reviewed = {v["task"] for v in reviews}
            local.extend(c for c in partial if c["task"] not in reviewed)
        if not (requested or local):
            continue
        leads = requested or [c for c in local if c["state"] == "open"]
        row = dict(evidence=key, cases=[c["key"] for c in leads or local], voting=False,
                   requested=bool(requested), factor=doc["factor"], status="pending")
        report.append(row)
        proof = r.get("provenance")
        if key in excluded or r.get("halted"):
            row["status"] = "excluded"
        elif not leads:
            row["status"] = "deferred"
        elif (not proof or not current.get("provenance") or not r["tier"] or not r["tier"]["consider_next"]
              or r["missing"] or r["unmatched"] or r["primary"]["action"] not in ("explore","pivot")
              or doc["schema"] != research.V2 or doc["data"] != parent["data"] or doc["level"] != parent["level"]
              or doc["recipe"]["algorithm"] != parent["recipe"]["algorithm"]
              or any(proof[k] != current["provenance"][k] for k in ("inputs","evidence","env"))
              or population(r) != population(current)):
            row["status"] = "scope"
        elif peers := list(inquiry.independent_repeats(r,clean)):
            # 只指向复验原件，不替研究者作 reviewed 处置。升级不能重启换种子循环。
            row.update(status="observed", peers=sorted(p["evidence"] for p in peers))
        elif action not in ("pivot","explore") or (action == "pivot" and not research.respects_pivot(parent, doc)):
            row["status"] = "decision"
        elif key != current["evidence"]:
            pending.append((row,r,leads))

    retry = replicate(code,current,history,journal["cases"],excluded=excluded)
    if retry and (not eligible or eligible(retry["proposal"])):
        for row in report:
            if row["evidence"] == current["evidence"]:
                row.update(status="proposed", study=retry["study_sha256"])
        return retry, report
    # 明确复验优先。其余按归档次序处理，不依赖改善幅度或安装状态。
    for row, record, leads in sorted(pending,key=lambda x:not x[0]["requested"]):
        try:
            candidate = _repeat(code,record,history,leads)
        except Blocked as exc:
            if exc.code != "SCHEMA_INVALID":
                raise
            row.update(status="incompatible",reason=str(exc))
            continue
        if eligible and not eligible(candidate["proposal"]):
            row["status"] = "duplicate"
            continue
        candidate.update(parent_study=digest(parent),action=action)
        row.update(status="proposed",study=candidate["study_sha256"])
        return candidate, report
    return None, report
