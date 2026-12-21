"""03 §5.1。开发端配方预检。只处理 JSON，不打开面板，不启动任务，不签发执行凭据。"""
import argparse
import json
from pathlib import Path

from model.algorithm import Stage
from model.algorithm_config import Finetune, Next, Pretrain, legacy, schema
from model.catalog import registry
from model.config import ConfigError, parse_recipe, recipe_payload, recipe_sha256
from rsi.overlay import freeze, merge
from rsi.schema import read, require, save


def capabilities(spec):
    nxt = spec.config_schema is Next
    stages = dict(finetune=schema(spec.finetune_schema or Finetune), inference={"predictor": ["default"]})
    if Stage.PRETRAIN in spec.stages:
        stages["pretrain"] = schema(spec.pretrain_schema or Pretrain)
        if spec.history != "distribution":
            stages["pretrain"]["objective"].update(default=spec.history, choices=[spec.history])
    else:
        stages["finetune"]["history_aux"]["max"] = 0
    if spec.objective != "bce":
        stages["finetune"]["objective"].update(default=spec.objective, choices=[spec.objective])
    if nxt:
        stages["finetune"]["initialization"]["choices"] = ["random", "pretrained"]
    model = schema(spec.config_schema)
    if spec.pooling != "default":
        model["pooling"].update(default=spec.pooling, choices=[spec.pooling])
    return dict(name=spec.name, version=spec.version, stages=spec.stages,
                inputs="numeric" if nxt else "periodic", required=["present", "pad_mask", "columns"],
                periods=[1, 64] if nxt else [1, None], fitted=["edges", "bin_count"] if nxt else ["norm"],
                external_states=[], independent_inference=Stage.INFERENCE in spec.stages,
                parameters=dict(model=model, **stages),
                constraints=dict(pretrained_requires_enabled=True, freeze_lte_epochs=True,
                                 pretrain_mode="matched" if nxt else None, single_window=True,
                                 forbidden=["external_pretrain", "cross_task_init", "test_labels"]),
                service=dict(native=False, legacy="launcher.history_training.profiles" if nxt else "rsi.plan.validate"))


def inspect(payload, task):
    recipe = parse_recipe(payload, path=None, tasks=(task,))
    settings = recipe.settings or legacy(recipe.model, recipe.train)
    effective = settings.effective()
    if settings.legacy:
        effective.update(model=recipe.model.to_json(), train=recipe.train.to_json())
    return effective


def preview(payload, task, overlay=None):
    before = inspect(payload, task)
    if overlay is None:
        result = dict(effective=before, effective_sha256=recipe_sha256(before), changes={})
    else:
        require(isinstance(overlay, dict) and set(overlay) == {"base_sha256", "factors", "patch"}
                and overlay["base_sha256"] == recipe_sha256(before), "03 §5.1：基线摘要或覆盖字段不符")
        baseline = payload
        payload = merge(payload, overlay["patch"])
        result = freeze(before, inspect(payload, task), overlay["factors"])
        if "algorithm" in payload:
            require("ablation" not in payload, "03 §5.1：禁止改写或嵌套已冻结消融")
            payload["ablation"] = dict(task=task, baseline=baseline, base_sha256=overlay["base_sha256"],
                                       changes=result["changes"])
            inspect(payload, task)
    return dict(**result, task=task, recipe=payload, recipe_sha256=recipe_sha256(payload),
                execution_authorized=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", type=Path)
    parser.add_argument("--task")
    parser.add_argument("--overlay", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    try:
        if args.recipe:
            if not args.task:
                raise ConfigError("01 §8：预检需指定主任务")
            result = preview(recipe_payload(args.recipe), args.task, read(args.overlay) if args.overlay else None)
            if args.out:
                save(args.out / "plan.json", result)
                save(args.out / "recipe.json", result["recipe"])
        elif args.overlay or args.task or args.out:
            raise ConfigError("03 §5：缺少基线配方")
        else:
            result = dict(algorithms=[capabilities(s) for s in registry()])
    except (ValueError, TypeError, OSError) as error:
        print(json.dumps(dict(valid=False, reason=str(error)), ensure_ascii=False))
        return 1
    print(json.dumps(dict(valid=True, **result), ensure_ascii=False, allow_nan=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
