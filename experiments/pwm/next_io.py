"""03 §1–2。独立原型只保存张量和显式元数据。不读 pickle，不替代受保护的签名和读取回执。"""

from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file
import torch

from experiments.pwm.next_config import Options, Panel, check, read_json
from experiments.pwm.next_full import Core, NextFull
from experiments.pwm.next_tokens import validate_stats


def _canonical(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _same(expected, actual, path):
    """先指出具体错位的列、任务、分组或边界，再检查两文件相互绑定的摘要。"""
    check(type(expected) is type(actual), f"{path} 类型错误")
    if isinstance(expected, dict):
        check(expected.keys() == actual.keys(), f"{path} 缺失或新增 {sorted(expected.keys() ^ actual.keys())}")
        for key, value in expected.items():
            _same(value, actual[key], f"{path}.{key}")
    elif isinstance(expected, list):
        check(len(expected) == len(actual), f"{path} 长度差异")
        for i, value in enumerate(expected):
            _same(value, actual[i], f"{path}[{i}]")
    else:
        check(expected == actual, f"{path} 与预期不符")


def _identity(core, stage):
    t = core.tokenizer
    return dict(format="pwm-next-1", stage=stage, panel=json.loads(_canonical(asdict(core.panel))),
                config=core.options.document(), groups=t.groups, permutation=t.perm.tolist(), inverse=t.inverse.tolist())


def _stats(core):
    t = core.tokenizer
    check(t.calibrated.item(), "未校准分位数边界")
    validate_stats(t.edges, t.bin_count, len(core.panel.columns))
    return dict(edges=t.edges.tolist(), bin_count=t.bin_count.tolist())


def _finite(tensors):
    for key, t in tensors.items():
        if t.is_floating_point():
            check(t.dtype == torch.float32 and torch.isfinite(t).all(), f"{key} 须为有限 fp32 张量")


def save(model: Core | NextFull, directory: Path):
    """只写全新的目录。元数据最后落盘，未写完的目录不能加载。"""
    check(isinstance(model, (Core, NextFull)), "仅支持预训练核心或微调模型")
    core, stage = (model, "pretrain") if isinstance(model, Core) else (model.core, "sft")
    identity = dict(**_identity(core, stage), statistics=_stats(core))
    digest = hashlib.sha256(_canonical(identity).encode("utf-8")).hexdigest()
    tensors = {key: tensor.detach().cpu().contiguous() for key, tensor in model.state_dict().items()}
    _finite(tensors)
    directory.mkdir(parents=True, exist_ok=False)
    path = directory / "model.safetensors"
    save_file(tensors, path, metadata={"identity_sha256": digest})
    manifest = dict(identity=identity, tensors_sha256=_hash(path))
    (directory / "metadata.json").write_text(_canonical(manifest) + "\n", encoding="utf-8")


def load(directory: Path, panel: Panel, options: Options, *, stage: str, device="cpu") -> Core | NextFull:
    """调用者提供预期输入与读出定义。仅在独立比对统计量、索引和权重后才移动到指定设备。"""
    check(stage in ("pretrain", "sft"), "未知载入阶段")
    doc = read_json(directory / "metadata.json")
    check(type(doc) is dict and doc.keys() == {"identity", "tensors_sha256"}, "元数据字段无效")
    identity = doc["identity"]
    check(type(identity) is dict and type(identity.get("statistics")) is dict, "元数据缺少统计量")
    core = Core(panel, options)
    _same(_identity(core, stage), {k: v for k, v in identity.items() if k != "statistics"}, "identity")
    path = directory / "model.safetensors"
    check(_hash(path) == doc["tensors_sha256"], "权重文件摘要不匹配")
    prefix = "core." if stage == "sft" else ""
    with safe_open(path, framework="pt", device="cpu") as stream:
        keys = set(stream.keys())
        check({prefix + "tokenizer." + k for k in ("edges", "bin_count")} <= keys, "缺少统计量张量")
        core.tokenizer.set_stats(stream.get_tensor(prefix+"tokenizer.edges"),
                                 stream.get_tensor(prefix+"tokenizer.bin_count"))
        _same(_stats(core), identity["statistics"], "statistics")
        digest = hashlib.sha256(_canonical(identity).encode("utf-8")).hexdigest()
        check(stream.metadata() == {"identity_sha256": digest}, "权重与元数据不同源")
        model = core if stage == "pretrain" else NextFull(core)
        expected = model.state_dict()
        check(keys == expected.keys(), f"权重键差异 {sorted(keys ^ expected.keys())}")
        tensors = {}
        for key, t in expected.items():
            value = stream.get_tensor(key)
            check(value.shape == t.shape and value.dtype == t.dtype, f"{key} 形状或类型不符")
            tensors[key] = value
        # 分组的两套逆置换、剔除标志和已校准状态不允许被权重文件覆盖。
        for key, t in model.named_buffers():
            check(torch.equal(t, tensors[key]), f"{key} 与输入定义不符")
        _finite(tensors)
        model.load_state_dict(tensors, strict=True)
    return model.to(device).eval()
