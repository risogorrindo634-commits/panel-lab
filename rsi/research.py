"""00 §5.3、04 §4。研究声明编译为已有的同窗快照任务。无启动、计量或签发权限。"""
import argparse
from pathlib import Path

from rsi import guard, native, overlay
from rsi.schema import canonical, decode, digest, fields, identifier, number, read, require, save

VERSION = "panel-research-v1"
STAGES = {"pretrain": [], "finetune": ["pretrain"], "inference": ["finetune"]}


def design(doc):
    """不访问模型或数据。单因素消融与随机对照从同一份完整配置派生。"""
    fields(doc, "schema question data seeds resources stages recipe baseline factor ablation search feedback level")
    require(doc["schema"] == VERSION and doc["stages"] == STAGES and doc["baseline"] == "random",
            "03 §5.1：研究版本、阶段依赖或初始化对照错误")
    fields(doc["question"], "hypothesis direction counterexample stop")
    fields(doc["feedback"], "metric follow_up reject")
    require(all(type(v) is str and v.strip() for block in ("question", "feedback") for v in doc[block].values())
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
    n = 3*len(tasks)*len(seeds)*len(anchors)
    seconds = number(resources["seconds"], minimum=1, integer=True)
    require(seconds <= 7200 and number(resources["trials"], integer=True) == n
            and number(resources["cards"], integer=True) == 1
            and number(resources["card_hours"]) >= 2*n*(seconds+1)/3600,
            "03 §4：未覆盖全部训练、推理与匹配对照的最坏预留")
    base = doc["recipe"]
    fields(base, "algorithm model pretrain finetune inference")
    fields(base["algorithm"], "name version")
    identifier(base["algorithm"]["name"])
    number(base["algorithm"]["version"], integer=True, minimum=1)
    ft = base["finetune"]
    require(base["pretrain"]["enabled"] is True and ft["initialization"] == "pretrained"
            and ft["history_aux"] == 0 and ft["val_fraction"] == .25
            and base["inference"] == {"predictor": "default"}, "01 §8：匹配初始化或留出设置不符")
    # 明确关闭历史辅助才能把随机对照的差异限制为初始化与预训练计算。
    factor = doc["factor"]
    other = overlay.merge(base, doc["ablation"])
    overlay.freeze(base, other, [factor])
    require(factor.startswith(("model.", "pretrain.")) and factor != "pretrain.enabled"
            and type(doc["search"]) is dict and factor in doc["search"], "04 §4：缺少匹配消融轴")
    for key, values in doc["search"].items():
        require(key.count(".") == 1 and key.split(".")[0] in ("model", "pretrain", "finetune")
                and type(values) is list and 2 <= len(values) <= 32 and len(set(map(digest, values))) == len(values),
                "04 §4：搜索轴无效或重复")
        section, field = key.split(".")
        require(field in base[section] and digest(base[section][field]) == digest(values[0])
                and (key != factor or digest(other[section][field]) in set(map(digest, values))),
                "04 §4：基线或消融未在空间登记")
    random = dict(base, pretrain={"enabled": False}, finetune=dict(ft, initialization="random"))
    pair, nodes = {}, {}
    for arm, raw in (("candidate", base), ("ablation", other), ("random", random)):
        for i, task in enumerate(tasks):
            name = arm + "-" + task
            parent = None
            if arm == "random":
                recipe = raw
            elif not i:
                recipe = dict(raw, checkpoint=dict(export=True, source_task="", recipient="", source_sha256=""))
            else:
                parent = arm + "-" + tasks[0]
                recipe = dict(raw, pretrain={"enabled": False}, finetune=dict(ft, initialization="checkpoint"),
                              checkpoint=dict(export=False, source_task=tasks[0], recipient=task))
            pair[name] = recipe
            nodes[name] = dict(task=task, arm=arm, parent=parent)
    return pair, nodes


def placeholder(recipe):
    """仅用于能力检查。实际来源由启动器从已验签的父任务注入。"""
    cp = recipe.get("checkpoint")
    return dict(recipe, checkpoint=dict(cp, source_sha256="0"*64)) if cp and not cp.get("export") else recipe


def compile_plan(code, doc):
    pair, nodes = design(doc)
    source = guard.code_digest(code)
    identity = doc["recipe"]["algorithm"]
    catalog = decode(guard._capture(guard.argv("tools.algorithms"), code))
    entries = [entry for entry in catalog["algorithms"]
               if entry["name"] == identity["name"] and entry["version"] == identity["version"]]
    require(len(entries) == 1 and set(doc["search"]) <= set(entries[0]["constraints"].get("search_axes", ())),
            "03 §5.1：算法或搜索因素未经目标版本声明")
    for task in doc["data"]["tasks"]:
        arms = [placeholder(pair[k]) for k, v in nodes.items() if v["task"] == task]
        require(canonical(native.resolve(code, task, arms, source=source, periods=doc['data']['history'])) == canonical(arms),
                "03 §5.1：需冻结所有生效字段，禁止隐式默认值或无效参数")
    axes = search_recipes(doc)
    require(canonical(native.resolve(code, doc["data"]["tasks"][0], axes, source=source, periods=doc['data']['history'])) == canonical(axes)
            and guard.code_digest(code) == source, "03 §5.1：搜索空间或代码版本不符")
    frozen = dict(schema=VERSION, source=source, study=doc, study_sha256=digest(doc))
    return dict(frozen=frozen, pair=pair, nodes=nodes, registrable=False, execution_authorized=False)


def search_recipes(doc):
    base = doc["recipe"]
    axes = []
    for key, values in doc["search"].items():
        section, field = key.split(".")
        axes.extend(overlay.merge(base, {section: {field: v}}) for v in values[1:])
    return axes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("code", "plan", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    args = parser.parse_args()
    plan = compile_plan(args.code.resolve(), read(args.plan))
    save(args.out/"next_transfer.json", plan["frozen"])
    save(args.out/"matrix.json", plan)


if __name__ == "__main__":
    main()
