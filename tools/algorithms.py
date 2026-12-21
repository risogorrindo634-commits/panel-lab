"""03 §5.1。开发端配方预检。只处理 JSON，不打开面板，不启动任务，不签发执行凭据。"""
import argparse
import json
from pathlib import Path

from model.algorithm import Stage
from model.algorithm_config import Checkpoint, Finetune, Next, Pretrain, Window, legacy, schema
from model.catalog import registry
from model.config import ConfigError, parse_recipe, recipe_payload, recipe_sha256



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
    mandatory = spec.history != "distribution"
    if nxt:
        stages["finetune"]["initialization"]["choices"] = (
            ["pretrained"] if mandatory else ["random", "pretrained", "checkpoint"])
        stages["checkpoint"] = schema(Checkpoint)
    else:
        stages["finetune"]["initialization"]["choices"] = ["random", "upstream"]
    model = schema(spec.config_schema)
    if spec.pooling != "default":
        model["pooling"].update(default=spec.pooling, choices=[spec.pooling])
    routes = {"baseline": "native-baseline", "next": "native", "focal_loss": "native-focal",
              "next_huber": "native-huber", "last_pool": "native-last"}
    route = routes.get(spec.name)
    # 一个算法可对应多份起始配方。声明只供发现，实际派发从受检版本重新建卡。
    spaces = {route: spec.name} if route else {}
    if spec.name == "next":
        spaces["native-matched"] = "matched"
    if spec.name == "baseline":
        spaces["native-combined"] = "combined"
    constraints = dict(pretrained_requires_enabled=True, freeze_lte_epochs=True,
                       pretrain_mode="matched" if nxt else None, pretrain_required=mandatory,
                       single_window=True, forbidden=["external_pretrain", "test_labels"])
    if nxt:
        if spec.name == "next":
            # 03 §5.1。只声明配对搜索维度。实际执行仍由同版启动器独立检查每份配方。
            constraints["matched_rate"] = dict(axis="finetune.lr", source="pwm_next_joint",
                                               pairs=3, pretrain_unchanged=True)
        constraints["checkpoint"] = dict(
            export="matched_pretrained", recipient_algorithm="next", depth=1,
            groups=["mix", "body"], same=["model", "seed", "anchor", "features", "train_users",
                                         "validation_users", "fitted"],
            source_cutoff_lte_recipient=True, signed_parent_required=True,
            cross_task="verified_checkpoint_only", cross_window=False, cross_domain=False)
        constraints["forbidden"].append("unverified_init")
    else:
        constraints["forbidden"].append("cross_task_init")
    if spec.config_schema is Window:
        constraints.update(single_window=False, joint=True, stream_order="shard")
        for key, value in dict(initialization="random", objective="bce", optimizer="adamw",
                               freeze_epochs=0, body_lr_scale=1.).items():
            stages["finetune"][key].update(choices=[value])
    # 只公布登记空间，具体研究问题仍由该版本执行端独立计算。轴首项固定为预登记主候选。
    windows = {}
    if spec.config_schema is Window:
        windows = dict(pwm_query_groups=["pwm_query", ["groups", "off", "mean"]],
                       pwm_analog_follow=["pwm_analog", ["follow", "off", "rotated", "binary",
                                                       "binary_rotated", "uniform"]],
                       pwm_wait_empirical=["pwm_volume", ["wait_empirical", "total", "wait_geometric"]])
    return dict(name=spec.name, version=spec.version, stages=spec.stages,
                inputs="numeric" if nxt else "periodic", required=["present", "pad_mask", "columns"],
                periods=[1, 64] if nxt else [1, None], fitted=["edges", "bin_count"] if nxt else ["norm"],
                external_states=[], independent_inference=Stage.INFERENCE in spec.stages,
                parameters=dict(model=model, **stages),
                constraints=constraints,
                service=dict(native=False, spaces=spaces,
                             registered_windows=spec.config_schema is Window, window_spaces=windows,
                             synthetic=f"rsi.cli drill --route {route}" if route else None,
                             legacy="launcher.history_training.profiles" if nxt else "rsi.plan.validate"))


def inspect(payload, task):
    recipe = parse_recipe(payload, path=None, tasks=(task,))
    settings = recipe.settings or legacy(recipe.model, recipe.train)
    effective = settings.effective()
    if settings.legacy:
        effective.update(model=recipe.model.to_json(), train=recipe.train.to_json())
    return effective


def project_window(payload, task):
    """03 §5.1。按原生解析的真实配置投影至既有执行协议，核对全部模型及训练字段。"""
    recipe = parse_recipe(payload, path=None, tasks=(task,))
    settings = recipe.settings
    if not settings or not isinstance(settings.model, Window):
        raise ConfigError("00 §5.3：只投影已登记的组均值窗口算法")
    return dict(effective_sha256=recipe_sha256(settings.effective()),
                model=recipe.model.to_json(), train=recipe.train.to_json())


def preview(payload, task, overlay=None):
    # 无覆盖的只读预检也要能在不安装 RSI 宿主的代码包中运行。
    before = inspect(payload, task)
    if overlay is None:
        result = dict(effective=before, effective_sha256=recipe_sha256(before), changes={})
    else:
        from rsi.overlay import freeze, merge
        from rsi.schema import require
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
    parser.add_argument("--resolve-json", help="03 §5.1：独立编排器传入的原生候选数组，仅展开配置")
    parser.add_argument("--project-window", action="store_true", help="只读预检已登记的窗口算法执行字段")
    parser.add_argument("--recipe", type=Path)
    parser.add_argument("--task")
    parser.add_argument("--overlay", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    try:
        if args.resolve_json is not None:
            # 交付端仅展开参数，不导入宿主 RSI，不接收面板路径或训练指令。
            if not args.task or args.recipe or args.overlay or args.out:
                raise ConfigError("03 §5.1：批量预检只接受任务与原生配方")
            from model.config import _unique_fields
            arms = json.loads(args.resolve_json, object_pairs_hook=_unique_fields)
            if not isinstance(arms, list) or not arms or not all(isinstance(a, dict) and "algorithm" in a for a in arms):
                raise ConfigError("03 §5.1：缺少原生算法声明")
            result = dict(effective=[inspect(a, args.task) for a in arms], execution_authorized=False)
            if args.project_window:
                result["projected"] = [project_window(a, args.task) for a in arms]
        elif args.project_window:
            raise ConfigError("03 §5.1：窗口执行字段须与原生预检同时生成")
        elif args.recipe:
            if args.overlay or args.out:
                from rsi.schema import read, save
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
