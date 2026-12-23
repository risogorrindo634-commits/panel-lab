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


def adaptive(rows, rng):
    """先覆盖结构与目标，再按尝试次数、置信上界和成本排序。轮换首选因素避免独占队列。"""
    ordered = sorted(rows, key=lambda r: (r["routine"], r["attempts"], -r["score"], -len(r.get("retained", []))))
    seen = set()
    first, later = [], []
    for row in ordered:
        # 组合和单因素在最终排序中分组。组合不能提前用掉单因素的首次探索位置。
        slot = (len(row["changes"]), row["factor"])
        (later if slot in seen else first).append(row)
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
            try:
                native.resolve(code, doc["data"]["tasks"][0], [raw], source=source,
                               periods=doc["data"]["history"])
            except Blocked as error:
                if error.code != "SCHEMA_INVALID":
                    raise
                continue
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


def origin(parent, history):
    """04 §4。否定后仅回到相同人群、同一批种子下有充分证据的唯一工作对照。"""
    current = next((r for r in history if digest(r["study"]) == digest(parent)), None)
    if not current or current["primary"]["action"] != "pivot":
        return None
    comparable_rows = [r for r in history if inquiry.cohort(r) == inquiry.cohort(current)
                       and decisions.rule(r["study"])["tasks"] == decisions.rule(parent)["tasks"]]
    # 04 §4。工作对照会成为下一题的实际输入，先检查能否继承再按结果排序。
    # 不能从别题带入转向轴的第三个值，也不能把专项四臂的辅助训练带入普通消融。
    group, field = parent["factor"].split(".")
    permitted = {digest(parent["recipe"][group][field]), digest(parent["ablation"][group][field])}
    compatible = [r for r in comparable_rows
                  if not r["study"]["recipe"]["finetune"].get("history_aux", 0)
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


def transfer_priority(parent, row, precedents, action):
    """04 §4。两种单因素都有历史对照后才提组合。其后只在变化目标上做匹配调度消融。"""
    recipe = row["recipe"]
    if recipe["algorithm"]["name"] != "next" or recipe["pretrain"]["objective"] != "change":
        return False
    if parent["factor"] == "finetune.lr" and action == "pivot":
        pair = {"model.backbone": "factored", "pretrain.objective": "change"}
        return (set(row["changes"]) == set(pair) and recipe["model"]["backbone"] == "factored"
                and all(any(p["factor"] == k and p["value"] == v for p in precedents) for k, v in pair.items()))
    return (row["changes"] == ["finetune.scheduler"]
            and recipe["finetune"]["scheduler"] in ("layerwise", "progressive"))


def propose(code, doc, history, *, strategy="adaptive", limit=8, seed=17, policies=None, reference=None,
            rejected=None, priorities=(), parent=None, inherited=None, precedents=(), diagnosis=None, eligible=None):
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
    # 04 §4。已登记轴按规范键序，新轴按能力声明顺序。对象的写入顺序不属于实验设计。
    additional = set(axes) - set(parent["search"])
    declared = inquiry.capability(code, doc)["constraints"]["search_axes"] if additional else ()
    order_axes = sorted(parent["search"].keys() & axes.keys()) + [k for k in declared if k in additional]
    require(set(order_axes) == set(axes), "04 §4：未登记的搜索轴")
    axes = {k:axes[k] for k in order_axes}
    action = disposition(parent, [inherited] if inherited else history)
    anchor = origin(parent, [inherited] if inherited else history)
    if inherited and anchor and anchor["basis"] == "working":
        anchor = None
    if parent["factor"] == "finetune.history_aux" and parent["recipe"]["finetune"]["history_aux"]:
        # 04 §4。辅助因素只在专项四臂中开启，不能被下一题按普通基点继承。
        control = overlay.merge(parent["recipe"], parent["ablation"])
        anchor = dict(recipe=control, source=next((r["evidence"] for r in history if r["study"] == parent), None),
                      basis="ablation")
    if anchor:
        base = anchor["recipe"]
        axes = {k: [base[a][b]] + [v for v in vs if v != base[a][b]]
                for k, vs in axes.items() for a,b in [k.split(".")]}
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
    for item in history + ([inherited] if inherited else []):
        old = item["study"]
        require(item["evidence"] not in evidence, "04 §4：回执不能重复计票")
        evidence.add(item["evidence"])
        if item["missing"] or item["unmatched"]:
            continue
        seen.update(memory.fingerprint(x) for x in (old["recipe"], overlay.merge(old["recipe"], old["ablation"])))
        # 转向是当前问题的后继约束。旧反例按完整配置排重，不能永久关闭整个因素。
        if item["primary"]["action"] == "pivot":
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
                if "finetune.history_aux" in keys and (len(keys) != 1 or base["finetune"]["history_aux"]):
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
                                 routine=prior["priority"] == "lower" or factor in (
                                     "pretrain.epochs","pretrain.batch_size","pretrain.lr","pretrain.weight_decay"), prior=prior["evidence_sha256"],
                                 review=review, gain=gain, instability=risk, hours=hours,
                                 score=score, exploration=bonus, evidence=[x[3] for x in samples]))
    selected = []
    # 明确的推进条件优先于变异策略。先复核本题有正向证据的单因素，再拓宽邻域。
    ranked = rows if action == "advance" else policies[strategy](rows, Random(seed))
    if strategy == "adaptive" and action != "advance":
        # 保持同分时的单因素对照。已经明确的诊断优先于一般探索。
        def order(r):
            diagnostic = (diagnosis and diagnosis["prioritize_objective"]
                          and r["factor"] == "pretrain.objective" and len(r["changes"]) == 1)
            # 04 §4。迁移诊断优先新目标。改变轮数不能代替目标消融。
            new_target = (diagnostic and r["recipe"]["pretrain"]["objective"]
                          not in parent["search"].get("pretrain.objective", ()))
            preferred = (diagnostic and diagnosis.get("preferred_objective")
                         == r["recipe"]["pretrain"]["objective"])
            # 单因素历史可提出新的交互检验，不将不同配方的观测当作组合效应。
            return (not preferred, not transfer_priority(parent, r, scoped, action),
                    not new_target, not diagnostic if diagnosis else False, len(r["conflicts"]),
                    bool(r["related"]), len(r["changes"]), r["routine"])
        ranked.sort(key=order)
    if action == "pivot":
        ranked = [r for r in rows if r["diagnostic_retests"]] + [r for r in ranked if not r["diagnostic_retests"]]
    for row in ranked:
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
        if len(selected) == limit:
            break
    return selected


def local_leads(record, history):
    """04 §4。只为部分任务相对随机组稳定改善的机制追加一次独立种子复验。"""
    doc = record["study"]
    if (not inquiry.repeat_basis(record) or record.get("halted") or record.get("missing")
            or record.get("unmatched") or len(doc["seeds"]) < 3):
        return set()
    leads = set()
    for factor, prefix in (("control_initialization", "ablation-"), ("initialization", "candidate-")):
        def recipe(study):
            raw = study["recipe"]
            return overlay.merge(raw, study["ablation"]) if prefix == "ablation-" else raw
        good = {f["task"] for f in record["findings"] if f["factor"] == factor and f["attributable"]
                and f["comparison"][0] == prefix + f["task"] and f["val_auc"]["direction"] == "positive"
                and f["val_ap"]["mean"] >= 0}
        if not good or good == set(doc["data"]["tasks"]):
            continue
        # 共享对照已获得第二组种子时，不借新主候选重复申请同一验证。
        for other in history:
            if (other["study"]["data"] == doc["data"] and other["provenance"] == record["provenance"]
                    and set(other["study"]["seeds"]).isdisjoint(doc["seeds"])
                    and not other.get("halted") and recipe(other["study"]) == recipe(doc)):
                good -= {f["task"] for f in other["findings"] if f["factor"] == factor and f["attributable"]}
        leads.update((factor, task) for task in good)
    return leads


def replicate(code, record, history, cases, *, excluded=()):
    """04 §4。只复核当前可探索题，保留精确配方和判据，仅更换完整种子组。"""
    parent = record["study"]
    action = record["primary"]["action"]
    if parent["schema"] != research.V2 or action not in ("explore", "pivot"):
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
    clean = [r for r in history if r["evidence"] not in excluded]
    leads = local_leads(record, clean)
    local = [c for c in relevant if (c["factor"], c["task"]) in leads]
    if (action == "pivot" and not local) or not (requested or disputed or local):
        return None
    if any(not requested or r["provenance"] == record["provenance"]
           for r in inquiry.independent_repeats(record, clean)):
        return None
    return _repeat(code, record, history, local if action == "pivot" else requested or disputed or local,
                   action=action)


def _repeat(code, record, history, cases, *, action="explore"):
    """复验只替换种子。当前必须转向时另立解冻假设，局部线索仅作对照。"""
    parent = record["study"]
    used = {seed for r in history for seed in r["study"]["seeds"]}
    seeds = []
    for index in range(len(used)+len(parent["seeds"])):
        seed = (max(parent["seeds"])+1+index) % (2**32-1)
        if seed not in used:
            seeds.append(seed)
        if len(seeds) == len(parent["seeds"]):
            break
    if action == "pivot":
        # 04 §4。不能换种子继续被否定的轴。把有局部证据的配方固定为消融臂，
        # 另问从第一轮解冻是否改善迁移。新主比较和原局部线索分别回传。
        axis = "finetune.freeze_epochs"
        if parent["factor"] == axis or parent["variants"] or parent["recipe"]["algorithm"]["name"] != "next":
            return None
        control = any(c["factor"] == "control_initialization" for c in cases)
        base = overlay.merge(parent["recipe"], parent["ablation"]) if control else parent["recipe"]
        ft = base["finetune"]
        if not ft["freeze_epochs"] or ft["history_aux"] or ft["scheduler"] == "progressive":
            return None
        recipe = overlay.merge(base, {"finetune":{"freeze_epochs":0}})
        question = dict(parent["question"], hypothesis="对局部正向的配方，从首轮解冻能改善迁移",
                        counterexample="配对主判据未通过则不支持，原配方对随机组的收益另行复核")
        doc = research.register(dict(parent, seeds=seeds, recipe=recipe, factor=axis, question=question,
            feedback=decisions.successor(parent), search={axis:[0,ft["freeze_epochs"]]},
            ablation={"finetune":{"freeze_epochs":ft["freeze_epochs"]}}))
        if not research.respects_pivot(parent, doc):
            return None
    else:
        doc = dict(parent, seeds=seeds)
        doc["registration"] = research.registration(doc)
        require(decisions.rule(doc) == decisions.rule(parent), "04 §4：更换种子改变了旧版主判据")
    plan = research.compile_plan(code, doc)
    return dict(factor=doc["factor"], recipe=doc["recipe"], changes=["seeds"] if action == "explore" else [axis, "seeds"], proposal=doc,
                study_sha256=plan["frozen"]["study_sha256"], parent_study=digest(parent),
                action=action, evidence=[record["evidence"]], base_evidence=record["evidence"],
                basis="retest" if action == "explore" else "local_control", review=True, retained=[], diagnostic_retests=[c["key"] for c in cases],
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
        local = [c for c in cases[key] if c["result"] == "retain" and c["factor"] == doc["factor"]
                 and r["primary"]["action"] == "pivot"]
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
