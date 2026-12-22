"""04 §4。可替换的提案排序。搜索只返回待预检的问题，不派发或按原始损失排名。"""
from collections import defaultdict
from itertools import combinations, product
from math import log, sqrt, prod
from random import Random
from statistics import fmean

from rsi import memory, native, overlay, priors
from rsi.schema import Blocked, digest, number, require


def grid(rows, rng):
    return rows


def random_order(rows, rng):
    return rng.sample(rows, len(rows))


def local(rows, rng):
    return sorted((r for r in rows if len(r["changes"]) == 1), key=lambda r: -r["score"])


def adaptive(rows, rng):
    """先覆盖结构与目标，再按尝试次数、置信上界和成本排序。轮换首选因素避免独占队列。"""
    ordered = sorted(rows, key=lambda r: (r["routine"], r["attempts"], -r["score"]))
    seen = set()
    first, later = [], []
    for row in ordered:
        (later if row["factor"] in seen else first).append(row)
        seen.add(row["factor"])
    return first + later


def mutation(rows, rng):
    return adaptive([row for row in rows if len(row["changes"]) == 2], rng)


STRATEGIES = dict(grid=grid, random=random_order, local=local, adaptive=adaptive, mutation=mutation)


def propose(code, doc, history, *, strategy="adaptive", limit=8, seed=17, policies=None):
    """同范围内的差异用于排序，跨范围只作检索。候选无论如何产生都由目标版本重解码。"""
    policies = STRATEGIES if policies is None else policies
    require(strategy in policies and number(limit, integer=True, minimum=1) <= 128, "04 §4：搜索策略或数量无效")
    base, axes = doc["recipe"], doc["search"]
    task = doc["data"]["tasks"][0]
    observed = defaultdict(list)
    variants = defaultdict(list)
    seen = {memory.fingerprint(base)}
    evidence = set()
    for item in history:
        old = item["study"]
        require(item["evidence"] not in evidence, "04 §4：回执不能重复计票")
        evidence.add(item["evidence"])
        if old["data"] != doc["data"] or old["recipe"]["algorithm"] != base["algorithm"]:
            continue
        seen.update(memory.fingerprint(x) for x in (old["recipe"], overlay.merge(old["recipe"], old["ablation"])))
        for row in item["findings"]:
            if row["factor"] != old["factor"] or row["task"] != task:
                continue
            metric = row[doc["feedback"]["metric"]]
            axis = row["factor"]
            section, field = axis.split(".")
            sample = (metric["mean"], metric["spread"], item["hours"], item["evidence"])
            observed[axis].append(sample)
            # 只能把改善归到具体取值。反向替换同一对照时，增益符号必须一起翻转。
            a = digest(old["recipe"][section][field])
            b = digest(old["ablation"][section][field])
            variants[axis, a, b].append(sample)
            variants[axis, b, a].append((-sample[0], *sample[1:]))
    require(prod(map(len, axes.values())) <= 4096, "03 §4：搜索笛卡尔积过大，请拆分问题")
    rows = []
    sizes = range(1, len(axes)+1) if strategy in ("grid","random") else (1,2)
    for size in sizes:
        for keys in combinations(axes, size):
            for values in product(*(axes[k][1:] for k in keys)):
                patch = {}
                for key, value in zip(keys, values, strict=True):
                    section, field = key.split(".")
                    patch.setdefault(section, {})[field] = value
                raw = overlay.merge(base, patch)
                if memory.fingerprint(raw) in seen:
                    continue
                # 多因素候选只将新增的一个机制归因，其他变化保留在匹配消融中。
                factor = next((k for k in keys if not k.startswith("finetune.")), keys[0])
                n = len(observed[factor])
                samples = []
                for axis in keys:
                    section, field = axis.split(".")
                    samples.extend(variants[axis, digest(raw[section][field]), digest(base[section][field])])
                gain = fmean(x[0] for x in samples) if samples else 0
                risk = fmean(x[1] for x in samples) if samples else 0
                hours = fmean(x[2] for x in samples) if samples else 0
                bonus = .005*sqrt(log(2+len(history))/(1+n))
                focus = {"model":"native_model", "pretrain":"native_history", "finetune":"native_fit"}
                prior = priors.profile(focus[factor.split(".")[0]])
                score = gain-risk+bonus/sqrt(1+hours)
                rows.append(dict(recipe=raw, changes=list(keys), factor=factor, attempts=n,
                                 routine=prior["priority"] == "lower", prior=prior["evidence_sha256"],
                                 gain=gain, instability=risk, hours=hours,
                                 score=score, exploration=bonus, evidence=[x[3] for x in samples]))
    selected = []
    for row in policies[strategy](rows, Random(seed)):
        try:
            effective, = native.resolve(code, task, [row["recipe"]], periods=doc["data"]["history"])
        except Blocked as exc:
            if exc.code != "SCHEMA_INVALID":
                raise
            continue
        key = memory.fingerprint(effective)
        if key in seen:
            continue
        delta = overlay.freeze(base, effective, row["changes"])
        factor = row["factor"]
        section, field = factor.split(".")
        ablation = {section: {field: base[section][field]}}
        control = overlay.merge(effective, ablation)
        try:
            resolved, = native.resolve(code, task, [control], periods=doc["data"]["history"])
        except Blocked:
            continue
        overlay.freeze(resolved, effective, [factor])
        seen.add(key)
        search = {k: [effective[k.split(".")[0]][k.split(".")[1]]] +
                  [v for v in vs if v != effective[k.split(".")[0]][k.split(".")[1]]] for k,vs in axes.items()}
        if factor.startswith("finetune."):
            # 仅换微调条件时沿用原来的机制消融，不能把同一次预训练换名重复计票。
            ablation, factor = doc["ablation"], doc["factor"]
        study = dict(doc, recipe=effective, ablation=ablation, factor=factor, search=search)
        selected.append(dict(**row, fingerprint=key, diff=delta["changes"], proposal=study,
                             needs_hypothesis=True, execution_authorized=False))
        if len(selected) == limit:
            break
    return selected
