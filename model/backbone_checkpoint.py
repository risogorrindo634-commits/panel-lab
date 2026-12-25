"""00 §5.3、01 §8–9、03 §1.1。只传预训练结束时的共享参数。

启动器在启动子进程之前核验签名、封存副本和父链。这里再逐个接收方核实
训练范围和坐标。任何上游可见的监督都由账本继承，即使快照没有使用标签。
"""
import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from model.artifacts import restore
from model.config import CONFIG_FILE, TRAIN_REPORT_FILE, model_payload, recipe_sha256
from model.errors import TrainError

FILE = "backbone.safetensors"
GROUPS = ("mix", "body")


def _sha(path):
    if path.is_symlink() or not path.is_file():
        raise TrainError("03 §1.1：快照或上游文件缺失、含链接")
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _features(view):
    # 只比较准备端已逐文件核对过的视图回执。任务头可不同，列、拟合记录、物理内容均须相同。
    receipt = json.loads((view / "receipt.json").read_text(encoding="utf-8"))
    files = {k: v for k, v in receipt["files"].items() if k not in ("meta.json", "labels.parquet")}
    meta = json.loads((view / "meta.json").read_text(encoding="utf-8"))
    meta.pop("tasks")
    if not files or receipt["role"] != "train":
        raise TrainError("01 §8：共享参数只接受准备端的训练视图")
    return recipe_sha256([meta, files])


def _module(model, group):
    target = model
    for part in group.split("."):
        target = getattr(target, part)
    return target


def _shared(model, groups=GROUPS):
    return {f"{key}.{name}": param for key in groups
            for name, param in _module(model, key).named_parameters()}


def _export_groups(model, flow=None):
    groups = list(GROUPS)
    # 04 §4。仅显式扩展微调辅助初始化策略的配方一并导出预训练辅助头，旧配方只导 mix/body。
    if flow is not None and hasattr(flow.settings.finetune, "aux_init") and hasattr(model, "pretext"):
        groups.append("pretext.value")
        if hasattr(model.pretext, "dynamics"):
            groups.append("pretext.dynamics")
    return tuple(groups)


def _fitted(model):
    # 接收方重新拟合，不能把不同分箱或字段映射下形状相同的参数当成可直接迁移。
    state = hashlib.sha256()
    for name, tensor in sorted(model.mix.named_buffers()):
        if name == "signature":
            # 该字段包含训练阶段和任务头，分别由两侧配置及其布局核实。
            continue
        state.update(name.encode())
        state.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return state.hexdigest()


def export(model, out, view, *, flow=None):
    groups = _export_groups(model, flow)
    tensors = {name: param.detach().cpu().contiguous() for name, param in _shared(model, groups).items()}
    save_file(tensors, str(out / FILE))
    info = dict(groups=list(groups), sha256=_sha(out / FILE), features=_features(view), fitted=_fitted(model))
    if flow is not None and hasattr(flow.settings.finetune, "aux_init") and flow.settings.pretrain:
        info["pretrain_objective"] = flow.settings.pretrain.objective
    return info


def inherit(model, directory: Path, flow, view, anchor, validation, seed):
    from model.algorithm_config import aux_init_policy, aux_mode
    from model.net import InheritedUsage
    spec = flow.settings.checkpoint
    path = directory / "access_log.json"
    if _sha(path) != spec.source_sha256:
        raise TrainError("03 §1.1：上游启动记录与冻结来源不符")
    record = json.loads(path.read_text(encoding="utf-8"))
    config = model_payload(directory)
    parent = restore(directory, config)
    report = json.loads((directory / TRAIN_REPORT_FILE).read_text(encoding="utf-8"))
    signed = record.get("artifacts", {})
    entry = config.get("pipeline", {})
    checkpoint = entry.get("transfer", {}).get("checkpoint", {})
    if (record.get("role") != "train" or record.get("exit_code") != 0 or not record.get("signature")
            or record.get("parents") != [] or record.get("inherited") != []
            or record.get("self_report") != dict(checked=True, undeclared=[], not_mounted=[])
            or any(signed.get(k) != _sha(directory / k) for k in (FILE, CONFIG_FILE, TRAIN_REPORT_FILE))
            or not checkpoint or checkpoint.get("sha256") != signed.get(FILE)
            or not parent.settings.checkpoint or not parent.settings.checkpoint.export
            or parent.settings.spec.checkpoint_family != flow.settings.spec.checkpoint_family
            or parent.settings.model != flow.settings.model or not parent.settings.pretrain
            or report.get("init") or report.get("unsafe_read")
            or report.get("ledger", {}).get("unsafe_read") != []
            or not (record["seed"] == report["seed"] == seed)
            or not (record["task"] == config["task"] == report["task"] == spec.source_task)):
        raise TrainError("00 §5.3、03 §1.1：上游快照、来源链、结构或任务不符")
    origins = report["anchors"]
    pre = report["pretraining"]
    if len(origins) != 1:
        raise TrainError("00 §5.3：多窗上游尚未获得逐窗核验")
    old = origins[0]
    panel = anchor["panel"]
    # 01 §8–9。扩量视图的历史范围由接收方从同一投影独立重建。监督身份始终另行比对。
    from panel_io import taste
    dataset, _, window = panel.partition("/")
    expanded = dataset in taste.TRANSFER_PROFILES and window.startswith(("U", "V")) and window[1:].isdigit()
    history = anchor.get("history") if expanded else anchor
    if not history:
        raise TrainError("01 §8：没有扩量预训练用户摘要")
    mounted = dict(panel=panel, dataset=panel.split("/")[0], view_sha256=old["view_sha256"])
    expected = [dict(mounted, reads="features", cutoff=pre["cutoff"]),
                dict(mounted, reads="labels:" + spec.source_task, cutoff=old["cutoff"], split="train")]
    allowed_groups = {"mix", "body", "pretext.value", "pretext.dynamics"}
    exported = checkpoint.get("groups", [])
    if (old["panel"] != panel or pre["panel"] != panel or old["auxiliary"] or anchor["auxiliary"]
            or record["mounts"] != expected or old["cutoff"] > anchor["cutoff"]
            or config["meta_fingerprint"] != model.meta_fingerprint
            or pre["sha256"] != history["sha256"] or old["sha256"] != anchor["sha256"]
            or pre["n_train"] != history["n_train"] or old["n_train"] != anchor["n_train"]
            or report["val_split"]["sha256"] != validation
            or checkpoint["features"] != _features(view) or checkpoint["fitted"] != _fitted(model)
            or not isinstance(exported, list) or not set(GROUPS) <= set(exported) <= allowed_groups):
        raise TrainError("01 §8–9、05 §3：上游可见期、特征、训练用户、留出隔离或拟合状态不符")
    ft = flow.settings.finetune
    mode = aux_mode(ft)
    policy = aux_init_policy(ft, spec)
    want = list(GROUPS)
    if policy == "inherit" and mode != "none":
        if mode in ("distribution", "both"):
            if "pretext.value" not in exported:
                raise TrainError("00 §5.3、03 §5.1：上游快照未导出数值分布辅助头，禁止继承")
            want.append("pretext.value")
        if mode in ("events", "both"):
            if ("pretext.dynamics" not in exported
                    or parent.settings.pretrain.objective not in ("events", "events_no_reconstruction")):
                raise TrainError("00 §5.3、03 §5.1：上游预训练未产生兼容的行为事件辅助头，禁止继承")
            want.append("pretext.dynamics")
    want = tuple(want)
    tensors = load_file(directory / FILE)
    own = _shared(model, want)
    prefixes = tuple(g + "." for g in exported)
    if (not set(own) <= set(tensors)
            or any(not k.startswith(prefixes) for k in tensors)
            or any(tensors[k].shape != own[k].shape or tensors[k].dtype != own[k].dtype
                   or not torch.isfinite(tensors[k]).all() for k in own)):
        raise TrainError("03 §5.1：快照共享参数不全、非有限或结构不符")
    with torch.no_grad():
        for name, param in own.items():
            param.copy_(tensors[name])
    info = dict(run_id=record["run_id"], source_task=spec.source_task, recipient=spec.recipient,
                recipe=report["recipe_sha256"], weights=checkpoint["sha256"],
                source_sha256=spec.source_sha256, aux_init=policy, aux_objective=mode,
                pretrain_objective=parent.settings.pretrain.objective)
    usage = InheritedUsage(str(directory), want, loaded=tuple(own),
                           skipped=tuple(k for k, _ in model.named_parameters() if k not in own))
    return info, usage
