"""04 §4。由已登记的同窗 NEXT 问题派生单因素候选。仅编译，不申请设备或签发回执。"""
import argparse
from copy import deepcopy
from pathlib import Path

from rsi import decisions, guard, research, window_controls
from rsi.schema import digest, require, save


def designs(parent, seeds, micro=4):
    """冻结候选与匹配消融。首轮用小切片，逻辑批量、列计算分块分别保留。"""
    require(parent["recipe"]["algorithm"] == {"name": "next", "version": 1}
            and parent["data"]["dataset"] == "yambda_5b" and parent["data"]["history"] == 12
            and parent["data"]["unit"] == "week" and len(parent["data"]["anchors"]) == 1
            and type(micro) is int and micro > 0, "04 §4：需要已登记的单窗十二周 NEXT 和正切片大小")
    research.design(parent)
    base = deepcopy(parent["recipe"])
    base["model"].update(width=256, group_size=0, event_token=False, micro_batch=micro, backbone="block")
    base["pretrain"].update(objective="distribution", epochs=5)
    base["finetune"].update(epochs=2, freeze_epochs=1, history_aux=0., lr=.0003,
                            body_lr_scale=1., scheduler="constant")
    tasks = parent["data"]["tasks"]

    def compare(axis, value, reference, *, start=base, alternatives=(), variants=()):
        section, field = axis.split(".")
        recipe = deepcopy(start)
        recipe[section][field] = value
        question = dict(hypothesis=f"仅将 {axis} 从 {reference} 改为 {value} 可提高末轮留出 AUC",
                        direction="increase", counterexample="有任务未通过配对方向或 AP 非劣条件",
                        stop="固定末轮，按登记任务逐一配对，反例保留，信号不足不归因。")
        # 改变训练量不宣称等步数。其余因素按执行回传复核更新数。
        scale = field in ("epochs", "batch_size")
        doc = dict(parent, question=question, seeds=seeds, recipe=recipe, factor=axis,
                   ablation={section: {field: reference}}, search={axis: [value, reference, *alternatives]},
                   feedback=decisions.successor(parent), matching=None if scale else dict(axis="updates", tolerance=0.))
        return research.register(doc, variants, cards=min(16, 3*len(tasks)*len(seeds)))

    # 候选、匹配随机、对照、对照随机。辅助研究单独建图，保持四臂从相同初值开始。
    yield "aux", compare("finetune.history_aux", .1, 0.)
    variants = [dict(task=t, finetune=dict(lr=.002, epochs=10, freeze_epochs=0)) for t in tasks]
    yield "rate", compare("finetune.lr", .0001, .0003, alternatives=(.00003, .001, .002), variants=variants)
    for key, a, b in (("scheduler", "layerwise", "constant"), ("body_lr_scale", .2, 1.),
                      ("freeze_epochs", 0, 1), ("batch_size", 1024, base["finetune"]["batch_size"])):
        yield key, compare("finetune."+key, a, b)
    long = deepcopy(base)
    long["finetune"]["epochs"] = 10
    yield "progressive", compare("finetune.scheduler", "progressive", "layerwise", start=long)
    for value in (2, 10):
        yield f"epochs-{value}", compare("pretrain.epochs", value, 5)
    yield "pre-batch", compare("pretrain.batch_size", 2048, base["pretrain"]["batch_size"])
    yield "pre-rate", compare("pretrain.lr", .0001, .0003)
    # 横向每次只换粒度，纵向只改深度或宽度。相同单元可由不同边到达。
    for width, body in ((256, "block"), (256, "block8"), (512, "block8")):
        point = deepcopy(base)
        point["model"].update(width=width, backbone=body)
        for size in (8, 16, 32, 4) if body == "block" else (8, 16):
            yield f"group-{width}-{body}-{size}", compare("model.group_size", size, 0, start=point)
        for size in (0, 8, 16):
            point["model"]["group_size"] = size
            if body == "block8":
                change = ("model.width", 512, 256) if width == 512 else ("model.backbone", "block8", "block")
                yield f"capacity-{width}-{size}", compare(*change, start=point)
    yield "attention", compare("model.backbone", "factored", "block")
    yield "token", compare("model.event_token", True, False)
    for objective in ("events", "shift4", "occurrence", "volume4", "period_mask", "balanced", "group_mask", "block_mask"):
        yield objective, compare("pretrain.objective", objective, "distribution")
    event = deepcopy(base)
    event["pretrain"]["objective"] = "events"
    yield "event-interaction", compare("model.event_token", True, False, start=event)
    # 参考配方是单独的基点，只解释辅助项的边际效应，不与前述改动混为同一消融。
    reference = deepcopy(base)
    reference["pretrain"].update(lr=.0001, epochs=10, batch_size=2048, scheduler="warmup_hold_decay")
    reference["finetune"].update(lr=.00003, epochs=10, batch_size=1024, scheduler="warmup_hold_decay")
    yield "reference", compare("finetune.history_aux", .1, 0., start=reference)


def compile_set(code, parent, out, seeds, micro, selected=()):
    from launcher.research_plan import check_capabilities
    guard.disjoint(code, out)
    cases = dict(designs(parent, seeds, micro))
    require(not out.exists() and set(selected or ()) <= cases.keys(), "04 §4：目录已存在或未知研究问题")
    result = {}
    for name in selected or cases:
        doc = cases[name]
        graph = research.compile_plan(code, doc)
        check_capabilities([(node["task"], research.placeholder(graph["pair"][key]))
                            for key, node in graph["nodes"].items()], doc["search"])
        frozen = graph["frozen"]
        research.save_recipe(code, out, frozen)
        result[name] = dict(study=frozen["study_sha256"], factor=doc["factor"], trials=len(graph["trials"]))
    grid = window_controls._search(code, parent["data"]["anchors"])
    grid["trials"] = len(grid["grid"]) * len(seeds)
    save(out/"index.json", dict(parent=digest(parent), source=guard.code_digest(code), cases=result,
         seeds=seeds, stages=dict(A="joint_E", B="rate/random0", C="aux/untrained", D="aux/ablation",
                                  E="aux/candidate", F="tree_reference"),
         tree=dict(reference=result.get("aux", {}).get("study"), task="drop_50", grid=grid),
         execution_authorized=False, registrable=False))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--code", required=True, type=Path)
    p.add_argument("--parent", required=True)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--seeds", type=int, required=True, nargs="+")
    p.add_argument("--micro", type=int, default=4)
    p.add_argument("--only", nargs="+")
    args = p.parse_args()
    code = args.code.resolve()
    study = research.installed_recipes(code)[args.parent]["study"]
    compile_set(code, study, args.out.resolve(), args.seeds, args.micro, args.only)


if __name__ == "__main__":
    main()
