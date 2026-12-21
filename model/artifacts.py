"""03 §1、§5.1。记录实际组件、拟合状态和参数传递。正式可信性仍由启动器核验。"""
import torch
import hashlib
import json

from model.config import TRAIN_REPORT_FILE, WEIGHTS_FILE, parse_recipe, recipe_sha256
from model.errors import ModelError


def weight_digest(directory):
    with (directory / WEIGHTS_FILE).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def initial_digest(model):
    digest = hashlib.sha256()
    for name, value in model.named_parameters():
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().view(-1).view(dtype=torch.uint8).numpy())
    return digest.hexdigest()


def artifact(flow, recipe, model, out, config, initial, transfer):
    settings = flow.settings
    effective = settings.effective()
    if settings.legacy:
        effective.update(model=recipe.model.to_json(), train=recipe.train.to_json())
        if transfer.get("upstream"):
            effective["finetune"]["initialization"] = "upstream"
    record = dict(format=1, effective=effective, effective_sha256=recipe_sha256(effective),
                  recipe=recipe.raw, recipe_sha256=recipe.sha256,
                  model_sha256=weight_digest(out), initial_sha256=initial,
                  inputs="periodic-v1", fitted=[k for k, _ in model.named_buffers()],
                  transfer=transfer, config_sha256=recipe_sha256(config))
    return record


def restore(directory, config):
    """旧产物仍按旧配置恢复。新产物不能通过删除一边的声明回退到旧路径。"""
    from model.pipeline import Pipeline
    from model.config import TrainConfig, ModelConfig

    report = json.loads((directory/TRAIN_REPORT_FILE).read_text(encoding="utf-8"))
    payload = dict(config)
    entry = payload.pop("pipeline", None)
    if "pipeline" not in config and "pipeline" not in report:
        return Pipeline(ModelConfig.from_json(config.get("model", config)), TrainConfig())
    if (not isinstance(entry, dict) or entry.get("format") != 1 or entry != report.get("pipeline")
            or entry.get("config_sha256") != recipe_sha256(payload)
            or entry.get("model_sha256") != weight_digest(directory)
            or entry.get("recipe_sha256") != report.get("recipe_sha256")
            or entry.get("effective_sha256") != recipe_sha256(entry["effective"])):
        raise ModelError("03 §1、§5.1：训练配置、拟合状态、权重与推理产物不一致")
    recipe = parse_recipe(entry["recipe"], path=None, tasks=(config["task"],))
    flow = Pipeline.resolve(recipe)
    if (recipe.sha256 != entry["recipe_sha256"] or recipe.model.to_json() != payload["model"]
            or entry["effective"]["algorithm"] != flow.settings.effective()["algorithm"]
            or (recipe.settings and entry["effective"] != flow.settings.effective())):
        raise ModelError("03 §5.1：算法版本或模型结构与训练记录不符")
    return flow
