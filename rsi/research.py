"""00 §5.3、04 §4。研究声明编译为已有的同窗快照任务。无启动、计量或签发权限。"""
import argparse
import json
import os
from pathlib import Path

from tools.env_policy import recipe_relative
from rsi import decisions, guard, levels, native, overlay
from rsi.schema import canonical, decode, digest, fields, identifier, number, read, require, save

VERSION = "panel-research-v1"
V2 = "panel-research-v2"
STAGES = {"pretrain": [], "finetune": ["pretrain"], "inference": ["finetune"]}


def recipe_name(frozen, *, distinct=False):
    """03 §5。文件名供浏览，身份始终取完整研究摘要。"""
    from decimal import Decimal
    doc = frozen["study"]
    recipe = doc["recipe"]
    algorithm = identifier(recipe["algorithm"]["name"])
    factor = identifier(doc["factor"].split(".")[-1])
    if factor == "lr":
        factor = identifier(doc["factor"].split(".")[0])
    lr = Decimal(str(recipe["finetune"]["lr"])).normalize()
    suffix = "_"+frozen["study_sha256"][:10] if distinct else ""
    return f"research_{algorithm}_{factor}_lr{lr:e}{suffix}.json"


def _locations(root, name):
    # 兼容既有平铺安装，重复副本由 installed_recipes 拒绝。
    return tuple(dict.fromkeys((root / recipe_relative(name), root / name)))


def save_recipe(code, out, frozen):
    """03 §5。安装到源码树时按机制归档。独立开发返回件保持原有平铺接口。"""
    root = code / "recipes"
    key = frozen["study_sha256"]
    for distinct in (False, True):
        name = recipe_name(frozen, distinct=distinct)
        paths = _locations(root, name)
        target = paths[0] if out.absolute() == root.absolute() else out / name
        if any(p.exists() and read(p)["study_sha256"] != key for p in (*paths, target)):
            continue
        if out.absolute() == root.absolute():
            target = next((p for p in paths if p.exists()), target)
        save(target, frozen)
        return
    require(False, "03 §5：安装目录已有同名的其他研究")


def research_files(folder):
    """只查旧安装位置和指定的研究路线，运行期生成的 auto 不能成为候选。"""
    yield from sorted(folder.glob("research_*.json"))
    for path in sorted((folder / "transfer").rglob("research_*.json")):
        require(path == folder / recipe_relative(path.name), "00§5.3：研究配方目录和名称不匹配")
        yield path


def installed_recipes(code):
    """00 §5.3。宿主和执行端按同一规则从安装目录重建索引，不信任文件名或短摘要。"""
    folder = code/"recipes"
    recipes = {}
    for path in research_files(folder):
        frozen = read(path)
        key = digest(frozen["study"])
        require(frozen.get("study_sha256") == key and key not in recipes
                and path.name in (recipe_name(frozen), recipe_name(frozen, distinct=True)),
                "00 §5.3：研究配方与名称或摘要不符，或重复安装")
        recipes[key] = frozen
    initial = read(folder/"next_transfer.json")
    key = digest(initial["study"])
    require(initial.get("study_sha256") == key and key not in recipes,
            "00 §5.3：起始研究摘要错误或重复安装")
    recipes[key] = initial
    return recipes


def rebind(code):
    """00 §5.3。交付源码变化后刷新全部已安装研究的来源摘要。

    只替换 source，研究声明、登记和文件名保持不变。两个分支同时改动交付源码时，合并主干后
    重跑本函数即可消除冲突，不必逐份手工合并。算法兼容性仍由部署前的沙箱预检核对。
    """
    source = guard.code_digest(code)
    changed = 0
    folder = code / "recipes"
    for path in (*research_files(folder), folder / "next_transfer.json"):
        frozen = read(path)
        require(frozen.get("study_sha256") == digest(frozen["study"]), "00 §5.3：研究内容与摘要不符，拒绝刷新来源")
        if frozen["source"] != source:
            # 只换这一处摘要，保留原排版，合入差异里看得清没有动别的内容。
            raw, old = path.read_bytes(), frozen["source"].encode()
            require(raw.count(old) == 1, "00 §5.3：来源摘要在文件中不唯一，拒绝替换")
            fresh = path.with_name("." + path.name)
            fresh.write_bytes(raw.replace(old, source.encode()))
            require(read(fresh) == dict(frozen, source=source), "00 §5.3：刷新后的内容不符")
            os.replace(fresh, path)
            changed += 1
    return dict(source=source, changed=changed)


def matched_backbone(left, right):
    """04 §4。NEXT 单因素消融只变注意力或只变层数。探索和冻结采用同一口径。"""
    return (isinstance(left, str) and isinstance(right, str)
            and (left.rstrip("48") == right.rstrip("48")
                 or left[len(left.rstrip("48")):] == right[len(right.rstrip("48")):]))


def design(doc):
    """不访问模型或数据。单因素消融与随机对照从同一份完整配置派生。"""
    current = doc.get("schema") == V2
    fields(doc, "schema question data seeds resources stages recipe baseline factor ablation search feedback level"
           + (" variants registration matching" if current else ""))
    require(doc["schema"] in (VERSION, V2) and doc["stages"] == STAGES and doc["baseline"] == "random",
            "03 §5.1：研究版本、阶段依赖或初始化对照错误")
    fields(doc["question"], "hypothesis direction counterexample stop")
    structured = current and isinstance(doc["feedback"], dict) and "rule" in doc["feedback"]
    fields(doc["feedback"], "metric follow_up reject" + (" rule" if structured else ""))
    require(all(type(v) is str and v.strip() for block in ("question", "feedback") for k, v in doc[block].items() if k != "rule")
            and doc["feedback"]["metric"] in ("val_auc", "val_ap")
            and doc["question"]["direction"] == "increase", "04 §4：未登记完整假设、反例或反馈")
    data = doc["data"]
    fields(data, "dataset tasks unit granularity history anchors span available_at split")
    identifier(data["dataset"])
    tasks, anchors = data["tasks"], data["anchors"]
    require(type(tasks) is list and tasks and len(set(map(identifier, tasks))) == len(tasks)
            and data["granularity"] == "period" and data["split"] == "train"
            and data["unit"] in ("week", "month"), "01 §8：任务或周期语义错误")
    history = number(data["history"], integer=True, minimum=2)
    span = number(data["span"], integer=True, minimum=1)
    require(type(anchors) is list and anchors and all(number(e, integer=True) >= history-1 for e in anchors)
            and anchors == sorted(set(anchors)) and type(data["available_at"]) is list
            and len(data["available_at"]) == len(anchors)
            and all(number(t, integer=True) >= e+span for t, e in zip(data["available_at"], anchors, strict=True)),
            "01 §9：历史、预测跨度或监督时点无效")
    seeds = doc["seeds"]
    require(type(seeds) is list and seeds and all(number(s, integer=True) < 2**32-1 for s in seeds)
            and len(set(seeds)) == len(seeds), "03 §3：种子重复或越界")
    require(doc["level"] in ("L0", "L1", "L2", "L3", "L4", "L5")
            and (doc["level"] not in ("L3", "L4", "L5") or len(seeds) >= 3),
            "04 §4：实验级别或多种子复验不足")
    resources = doc["resources"]
    fields(resources, "seconds trials card_hours cards")
    n = trial_count(doc)
    if current:
        if doc["matching"] is not None:
            fields(doc["matching"], "axis tolerance")
            levels.match([],doc["matching"]["axis"],doc["matching"]["tolerance"])
        require(digest(doc["registration"]) == digest(registration(doc)), "04 §4：登记后研究条件或配方变化")
    seconds = number(resources["seconds"], minimum=1, integer=True)
    # 03 §4：每条训练链同一时刻至多有一个就绪节点，执行端再按设备授权取小。
    require(number(resources["cards"], integer=True, minimum=1) <= (n if current else 1),
            "03 §4：v1 仅限单卡，v2 并发上限不能超过训练链数")
    require(number(resources["trials"], integer=True) == n
            and number(resources["card_hours"]) >= 2*n*(seconds+1)/3600,
            "03 §4：未覆盖全部训练、推理与匹配对照的最坏预留")
    base = doc["recipe"]
    fields(base, "algorithm model pretrain finetune inference")
    fields(base["algorithm"], "name version")
    identifier(base["algorithm"]["name"])
    number(base["algorithm"]["version"], integer=True, minimum=1)
    ft = base["finetune"]
    aligned_aux = current and base["algorithm"]["name"] == "next" and "aux_objective" in ft
    auxiliary = current and doc["factor"] == "finetune.history_aux" and base["algorithm"]["name"] == "next"
    if auxiliary:
        require(type(ft["history_aux"]) in (int, float) and ft["history_aux"] > 0
                and (aligned_aux or not doc["variants"])
                and doc["ablation"] == {"finetune": {"history_aux": 0.}},
                "04 §4：历史辅助只接受对零权重的独立四臂消融")
    require(base["pretrain"]["enabled"] is True and ft["initialization"] == "pretrained"
            and (ft["history_aux"] == 0 or auxiliary or aligned_aux) and ft["val_fraction"] == .25
            and base["inference"] == {"predictor": "default"}, "01 §8：匹配初始化或留出设置不符")
    # 04 §4。除单独登记的历史辅助四臂问题与显式参考路径外，继续保持纯初始化对照。
    factor = doc["factor"]
    other = overlay.merge(base, doc["ablation"])
    if factor == "model.backbone" and base["algorithm"]["name"] == "next":
        # 04 §4。不能在同一消融中把层数改变解释为注意力收益。
        left, right = base["model"]["backbone"], other["model"]["backbone"]
        require(matched_backbone(left, right),
                "04 §4：容量和注意力须分开比较")
    overlay.freeze(base, other, [factor])
    prefixes = ("model.", "pretrain.", "finetune.") if current else ("model.", "pretrain.")
    require(factor.startswith(prefixes) and factor not in ("pretrain.enabled", "finetune.initialization",
            "finetune.val_fraction",)
            and type(doc["search"]) is dict and factor in doc["search"], "04 §4：缺少匹配消融轴")
    for key, values in doc["search"].items():
        require(key.count(".") == 1 and key.split(".")[0] in ("model", "pretrain", "finetune")
                and type(values) is list and 2 <= len(values) <= 32 and len(set(map(digest, values))) == len(values),
                "04 §4：搜索轴无效或重复")
        section, field = key.split(".")
        require(field in base[section] and digest(base[section][field]) == digest(values[0])
                and (key != factor or digest(other[section][field]) in set(map(digest, values))),
                "04 §4：基线或消融未在空间登记")
    decisions.validate(doc)
    return expand(doc, base, other)


def has_untrained_arm(doc):
    """04 §4。微调辅助头初始化策略（aux_init）仅对预训练有效，随机初始化无对应差异臂。"""
    return (doc["schema"] == V2 and doc["factor"].startswith(("model.", "finetune."))
            and doc["factor"] != "finetune.aux_init")


def trial_count(doc):
    variants = doc.get("variants", [])
    require(type(variants) is list, "04 §4：接收配置须逐项登记")
    groups = 3 + int(has_untrained_arm(doc))
    return (groups*len(doc["data"]["tasks"])+2*len(variants))*len(doc["seeds"])*len(doc["data"]["anchors"])


def window_replica(doc, end):
    """04 §4。只平移已登记的单窗，保持其余变量。实际覆盖与可用时点由执行端重验。"""
    data = doc["data"]
    require(doc["schema"] == V2 and len(data["anchors"]) == 1 and type(end) is int
            and data["available_at"] == [data["anchors"][0] + data["span"]],
            "01 §8：平移要求独立单窗且可用时间与预测跨度一致")
    return register(dict(doc, data=dict(data, anchors=[end], available_at=[end + data["span"]])), doc["variants"])


def registration(doc):
    """绑定分级、全部条件和独立节点预算。只描述研究意图，不能授予执行权限。"""
    data = doc["data"]
    row = dict(level=doc["level"], scope=levels.LEVELS[doc["level"]][0], dataset=[data["dataset"]],
               tasks=data["tasks"], anchors=data["anchors"], seeds=doc["seeds"],
               epochs=doc["recipe"]["finetune"]["epochs"], seconds=doc["resources"]["seconds"],
               trials=doc["resources"]["trials"], stop=doc["question"]["stop"])
    return dict(plan=row, sha256=digest(row), design=digest({k:v for k,v in doc.items() if k != "registration"}))


def register(doc, variants=(), *, cards=None):
    """派生待预检的 v2 研究草案。重新列出所需预算，不修改原件、审批或已登记图。"""
    from copy import deepcopy
    from math import ceil
    draft = deepcopy(dict(doc, schema=V2, variants=list(variants),matching=doc.get("matching")))
    # 03 §4。首任务的签名卡时含预训练，不能用自报微调秒数拆账。旧冻结图仍可复算。
    if draft["factor"].startswith("finetune.") and isinstance(draft["matching"], dict):
        require(draft["factor"] != "finetune.label_fraction", "04 §4：少样本比例变化不能声明同人群规模匹配")
        require(draft["matching"].get("axis") != "card_hours",
                "03 §4：同源微调缺独立分段卡时，请按微调步数匹配")
    check_budget_axis(draft)
    count = trial_count(draft)
    limits = draft["resources"]
    if cards is not None:
        limits["cards"] = cards
    limits.update(trials=count, card_hours=ceil(2*count*(limits["seconds"]+1)/3600))
    draft["registration"] = registration(draft)
    design(draft)
    return draft


def respects_pivot(parent, study, *, recovery=()):
    """04 §4。转向时逐任务核对实际取值。搜索空间中可选但未训练的值不是既有对照。"""
    axis = parent["factor"]
    if study["factor"] == axis:
        return False
    group, field = axis.split(".")
    # 两侧的随机初始化和快照臂继承各自配方。额外接收臂只可覆盖微调字段。
    allowed = {digest(parent["recipe"][group][field]), digest(parent["ablation"][group][field])}
    # 原消融也可能是上一场的败方。只沿宿主从实测配对恢复的连续链回到既有对照。
    # 自由提案不能自报回退路径，原轴的附加组也不能借回退引入新的取值。
    control = parent["ablation"][group][field]
    for step in recovery:
        if step["factor"] == axis:
            if digest(step["before"]) != digest(control):
                return False
            control = step["control"]
    allowed.add(digest(control))
    if field in study["recipe"][group] and digest(study["recipe"][group][field]) not in allowed:
        return False
    if group == "finetune":
        previous = {(v["task"], digest(v[group][field])) for v in parent.get("variants", []) if field in v[group]}
        for arm in study.get("variants", []):
            if field in arm[group] and (arm["task"], digest(arm[group][field])) not in previous:
                return False
    return True


def check_budget_axis(doc):
    """04 §4。固定人群和批量时，不以无效批次碰巧抵消轮次差异来设计等步数实验。"""
    match = doc.get("matching")
    if not match or match["axis"] != "updates":
        return
    if doc["factor"] in ("pretrain.epochs", "finetune.epochs", "pretrain.batch_size", "finetune.batch_size"):
        require(match["tolerance"] != 0, "04 §4：改变轮数或批量不能预定相等更新步数，请另立规模问题")


def expand(doc, base, other):
    """同窗同种子按模型和预训练配置复用主干。微调变化不触发第二次预训练。"""
    tasks, anchors = doc["data"]["tasks"], doc["data"]["anchors"]
    pair, nodes = {}, {}
    for anchor in anchors:
        sources, seen = {}, set()

        def add(arm, task, raw, random=False):
            name = arm+"-"+task + (f"-w{anchor}" if len(anchors) > 1 else "")
            ft = raw["finetune"]
            aligned_aux = doc["schema"] == V2 and raw["algorithm"]["name"] == "next" and "aux_objective" in ft
            require(ft["val_fraction"] == .25
                    and (ft["history_aux"] == 0 or doc["factor"] == "finetune.history_aux" or aligned_aux)
                    and ft["initialization"] == "pretrained", "01 §8：接收方不可更换留出、监督或初始化")
            key = digest([raw["model"], raw["pretrain"]])
            rft = dict(ft, initialization="random") if random else ft
            if random and "aux_init" in rft:
                # 03 §5：随机初始化无预训练权重可继承，固定按 reinit 初始化辅助头。
                rft["aux_init"] = "reinit"
            identity = digest([task, raw["model"], None if random else key, rft])
            require(identity not in seen and name not in nodes, "03 §4：同任务重复训练或重名")
            seen.add(identity)
            parent = None
            if random:
                recipe = dict(raw, pretrain={"enabled":False}, finetune=rft)
            elif key not in sources:
                sources[key] = name
                recipe = dict(raw, checkpoint=dict(export=True, source_task="", recipient="", source_sha256=""))
            else:
                parent = sources[key]
                recipe = dict(raw, pretrain={"enabled":False}, finetune=dict(ft, initialization="checkpoint"),
                              checkpoint=dict(export=False, source_task=nodes[parent]["task"], recipient=task))
            pair[name] = recipe
            nodes[name] = dict(task=task, arm=arm, parent=parent)
            if len(anchors) > 1 or doc["schema"] == V2:
                nodes[name]["anchor"] = anchor

        for arm, raw in (("candidate",base),("ablation",other),("random",base)):
            for task in tasks:
                add(arm, task, raw, arm == "random")
        if has_untrained_arm(doc):
            for task in tasks:
                add("untrained", task, other, True)
        for i, row in enumerate(doc.get("variants", [])):
            fields(row, "task finetune")
            task = row["task"]
            require(task in tasks and isinstance(row["finetune"],dict) and row["finetune"]
                    and set(row["finetune"]) <= base["finetune"].keys(), "04 §4：接收任务或微调参数未登记")
            raw = overlay.merge(base, {"finetune":row["finetune"]})
            add(f"variant{i}", task, raw)
            add(f"random{i}", task, raw, True)
    require(len(pair)*len(doc["seeds"]) == doc["resources"]["trials"], "03 §4：预算与实际训练图不符")
    return pair, nodes


def placeholder(recipe):
    """仅用于能力检查。实际来源由启动器从已验签的父任务注入。"""
    cp = recipe.get("checkpoint")
    return dict(recipe, checkpoint=dict(cp, source_sha256="0"*64)) if cp and not cp.get("export") else recipe


def compile_plan(code, doc):
    pair, nodes = design(doc)
    check_budget_axis(doc)
    source = guard.code_digest(code)
    identity = doc["recipe"]["algorithm"]
    catalog = decode(guard._capture(guard.argv("tools.algorithms"), code))
    entries = [entry for entry in catalog["algorithms"]
               if entry["name"] == identity["name"] and entry["version"] == identity["version"]]
    require(len(entries) == 1 and set(doc["search"]) <= set(entries[0]["constraints"].get("search_axes", ())),
            "03 §5.1：算法或搜索因素未经目标版本声明")
    constraints = entries[0]["constraints"]
    require("checkpoint" in constraints and entries[0]["inputs"] == "numeric"
            and constraints["checkpoint"]["recipient_algorithm"] == identity["name"],
            "03 §5：目标算法不具备同窗训练及接收能力")
    for task in doc["data"]["tasks"]:
        arms = [placeholder(pair[k]) for k, v in nodes.items() if v["task"] == task]
        require(canonical(native.resolve(code, task, arms, source=source, periods=doc['data']['history'])) == canonical(arms),
                "03 §5.1：需冻结所有生效字段，禁止隐式默认值或无效参数")
    axes = search_recipes(doc)
    for task in doc["data"]["tasks"]:
        require(canonical(native.resolve(code,task,axes,source=source,periods=doc["data"]["history"])) == canonical(axes),
                "03 §5.1：搜索空间与目标版本不符")
    require(guard.code_digest(code) == source, "03 §5.1：预检期间代码版本改变")
    frozen = dict(schema=doc["schema"], source=source, study=doc, study_sha256=digest(doc))
    # 展开真实训练次数，模板本身按种子复用。跨窗永不相互引用。
    trials = [dict(node=k, seed=seed, parent=v["parent"], anchor=v.get("anchor", doc["data"]["anchors"][0]))
              for seed in doc["seeds"] for k,v in nodes.items()]
    return dict(frozen=frozen, pair=pair, nodes=nodes, trials=trials,
                registrable=False, execution_authorized=False)


def search_recipes(doc):
    base = doc["recipe"]
    axes = []
    for key, values in doc["search"].items():
        section, field = key.split(".")
        axes.extend(overlay.merge(base, {section: {field: v}}) for v in values[1:])
    return axes


def receive(code, folder, *, memory=None, journal=None):
    """04 §4。接收待采纳草案时重编全部节点。宿主摘要只用于查错，不作为签发凭据。"""
    hand = read(folder/"handoff.json")
    require(hand["schema"] == "research-handoff-v1" and hand["status"] == "proposed"
            and hand["execution_authorized"] is hand["registrable"] is hand["promoted"] is False,
            "04 §4：没有可接收的待采纳研究")
    context = read(folder/"context.json")
    study = read(folder/"next"/"study.json")
    inherited = hand.get("inherited")
    if inherited:
        require(inherited == hand["evidence"] == context["inherited"]
                and any(t["reason"] == "version" and t["evidence"] == inherited for t in context["transfer_hints"]),
                "04 §4：跨版本来源错误")
    if memory:
        from rsi import cycle, inquiry
        state, history = cycle.restore(memory, None, [], journal)
        excluded = inquiry.journal(inquiry.agenda(history), state["events"])["excluded"]
        require(state.get("decision") == hand and state.get("offer") == study
                and not set([hand["evidence"], *hand["used"]]).intersection(excluded)
                and not any(digest(r["study"]) == hand["recipient"] for r in history),
                "04 §4：交接已过期、已执行或证据已隔离")
    require(hand == context["continuation"] and (inherited or hand["evidence"] in context["usable"])
            and hand["parent"] == digest(context["plan"]["frozen"]["study"])
            and hand["recipient"] == digest(study)
            and any(c["proposal"] == study and c["parent_study"] == hand["parent"] for c in context["candidates"]),
            "04 §4：交接研究与原候选或来源不一致")
    plan = compile_plan(code, study)
    require(hand["source"] == plan["frozen"]["source"]
            and hand["frozen_sha256"] == digest(plan["frozen"])
            and digest(read(folder/"next"/"next_transfer.json")) == hand["frozen_sha256"]
            and digest(read(folder/"next"/"matrix.json")) == digest(plan),
            "00 §5.3：交接实现或任务矩阵已改变，请在目标版本重新登记")
    return plan


def preview(code, path, *, attach=None):
    """04 §3–4。复用研究编译器和可选的强树编排，只预览工作量，不写入计划或账本。"""
    raw = read(path)
    plan = compile_plan(code, raw.get("study", raw))
    if "study" in raw:
        require(canonical(raw) == canonical(plan["frozen"]),
                "00 §5.3：预览的冻结件与当前版本复算结果不符")
    doc = plan["frozen"]["study"]
    jobs = plan["trials"]
    configs = [plan["pair"][j["node"]] for j in jobs]
    # 共享快照是首个训练作业里的阶段。接收方只做自己的微调，不再加一次预训练。
    sources = [cfg["pretrain"] for cfg in configs if cfg["pretrain"]["enabled"]]
    shared = sum(j["parent"] is not None for j in jobs)
    cpu = 0
    if attach is not None:
        from rsi import graphs, registry
        # 强树只做训练内对照。复用实际网格及配对检查，不能给单种子初筛凑三份种子。
        require(attach == "paired_tree" and doc["schema"] == V2 and len(doc["data"]["anchors"]) == 1,
                "04 §3：同输入强树预览需要单窗 v2 研究")
        scope = dict(task=registry.PRIMARY, train_ends=doc["data"]["anchors"])
        classes = dict(study=doc, source=plan["frozen"]["source"])
        extra = graphs.extend(code, scope, dict(classes=classes), attach)
        cpu = extra["notes"]["tree_search"]["trials"]
    return dict(study_sha256=plan["frozen"]["study_sha256"], dataset=doc["data"]["dataset"],
                level=doc["level"], anchors=doc["data"]["anchors"], tasks=doc["data"]["tasks"],
                seeds=doc["seeds"], network_trainings=len(jobs), predictions=len(jobs),
                cpu_tree_trainings=cpu,
                pretraining_runs=len(sources), checkpoint_reuses=shared,
                pretraining_epochs=sum(p["epochs"] for p in sources),
                finetuning_epochs=sum(cfg["finetune"]["epochs"] for cfg in configs),
                initially_ready=len(jobs)-shared, cards=doc["resources"]["cards"],
                execution_authorized=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--rebind", action="store_true", help="只刷新已安装研究的来源摘要，合并主干后使用")
    source.add_argument("--plan", type=Path)
    source.add_argument("--preview", type=Path, help="只读预览研究声明或冻结配方的工作量，不启动训练")
    parser.add_argument("--attach", choices=("paired_tree",), help="仅用于预览，一并计算同输入 CPU 强树")
    source.add_argument("--handoff", type=Path, help="复算科研宿主交接目录，仅接受当前版本原件")
    for key in ("code", "out"):
        parser.add_argument("--"+key, type=Path, required=key == "code")
    parser.add_argument("--memory", type=Path)
    parser.add_argument("--journal", type=Path)
    parser.add_argument("--register", action="store_true", help="以当前计划生成新的 v2 草案")
    parser.add_argument("--cards", type=int, help="新登记的 v2 图最大并发卡数，省略时保留原值")
    parser.add_argument("--variants", type=Path)
    parser.add_argument("--match", choices=("parameters","updates","card_hours"))
    parser.add_argument("--tolerance", type=float, default=0.)
    args = parser.parse_args()
    if args.preview:
        require(not (args.out or args.register or args.cards is not None or args.variants or args.match
                     or args.tolerance or args.memory or args.journal),
                "04 §4：预览不能同时改写研究条件")
        print(canonical(preview(args.code.resolve(), args.preview, attach=args.attach)).decode())
        return
    require(args.attach is None, "04 §3：本命令仅在预览时接受 --attach，实际编排交给执行端")
    if args.rebind:
        print(json.dumps(rebind(args.code.resolve())))
        return
    require(args.out is not None, "03 §1：编译研究须指定 --out")
    require(args.cards is None or args.register, "04 §4：改变并发上限须显式重新登记")
    require(not (args.handoff and args.register), "04 §4：重新登记须显式提供新问题")
    require(not args.journal or args.memory, "04 §4：复核处置须指定研究索引")
    plan = receive(args.code.resolve(), args.handoff, memory=args.memory, journal=args.journal) if args.handoff else None
    doc = plan["frozen"]["study"] if plan else read(args.plan)
    if args.register:
        variants = read(args.variants)["variants"] if args.variants else doc.get("variants", [])
        if args.match:
            doc = dict(doc, matching=dict(axis=args.match,tolerance=args.tolerance))
        doc = register(doc, variants, cards=args.cards)
    require(not ((args.variants or args.match) and not args.register) and (not args.tolerance or args.match),
            "04 §4：新接收任务和规模约束须显式重新登记")
    plan = plan or compile_plan(args.code.resolve(), doc)
    save(args.out/"study.json",doc)
    save(args.out/"next_transfer.json", plan["frozen"])
    save(args.out/"matrix.json", plan)


if __name__ == "__main__":
    main()
