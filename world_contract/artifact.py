#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
WM-Contract v1 跨项目主干权重交付与合流对账协议（CoreArtifact）。

任何遵循 WM-Contract v1 的独立项目，导出共享世界模型主干（WorldModelCore）时统一产出：
  <artifact_dir>/
    core_manifest.json          # 结构超参、core_fingerprint、训练域记录、SHA256
    core.safetensors            # 仅含 WorldModelCore 纯权重（零 frontend/head、零 pickle）
    golden_seam.safetensors     # 可选黄金对账张量（输入 SeamTensor + 期望输出 tokens）

下游或合流方调用 validate_core_artifact(..., core_builder=...) 即可在零人工核对下验证：
1. 权重文件完整无篡改（SHA256）；
2. 结构指纹与参数键名 100% 匹配（strict=True 加载）；
3. 同一黄金 SeamTensor 输入在跨仓实现下前向输出数值等价，确保主干可无损互插合流。
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Sequence, Tuple, Union

import torch
from safetensors.torch import load_file as load_safetensors
from safetensors.torch import save_file as save_safetensors

from .bundle import FileChecksum, compute_file_sha256, ensure_unique_storage
from .schema import CONTRACT_VERSION, SeamTensor
from .seam import WorldModelCore
from .validator import ContractViolation, validate_seam

CORE_MANIFEST_FILE = "core_manifest.json"
CORE_WEIGHTS_FILE = "core.safetensors"
GOLDEN_SEAM_FILE = "golden_seam.safetensors"


def compute_core_fingerprint(
    *,
    arch_name: str,
    d_model: int,
    num_slots: int,
    layers: int,
    heads: int,
    extra_config: Optional[Dict[str, Any]] = None,
) -> str:
    """计算与输入列数/数据域完全无关的共享主干确定性指纹。"""
    payload = {
        "contract_version": CONTRACT_VERSION,
        "arch_name": str(arch_name),
        "d_model": int(d_model),
        "num_slots": int(num_slots),
        "state_slot_index": int(num_slots) - 1,
        "layers": int(layers),
        "heads": int(heads),
        "extra_config": dict(extra_config or {}),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


@dataclass(frozen=True)
class CoreManifest:
    """跨项目共享主干交付清单。"""

    arch_name: str
    d_model: int
    num_slots: int
    state_slot_index: int
    layers: int
    heads: int
    core_fingerprint: str
    core_weights_file: FileChecksum
    golden_seam_file: Optional[FileChecksum] = None
    extra_config: Tuple[Tuple[str, Any], ...] = ()
    trained_domains: Tuple[str, ...] = ()
    license_id: str = "Apache-2.0"
    contract_version: str = CONTRACT_VERSION

    def extra_dict(self) -> Dict[str, Any]:
        return dict(self.extra_config)


def core_manifest_to_dict(m: CoreManifest) -> Dict[str, Any]:
    d = dataclasses.asdict(m)
    d["extra_config"] = {k: v for k, v in m.extra_config}
    return d


def core_manifest_from_dict(data: Dict[str, Any]) -> CoreManifest:
    def _chk(d: Dict[str, Any]) -> FileChecksum:
        return FileChecksum(rel_path=str(d["rel_path"]), sha256=str(d["sha256"]), size_bytes=int(d["size_bytes"]))

    raw_extra = data.get("extra_config") or {}
    extra_items = tuple(sorted((str(k), v) for k, v in raw_extra.items()))
    return CoreManifest(
        arch_name=str(data["arch_name"]),
        d_model=int(data["d_model"]),
        num_slots=int(data["num_slots"]),
        state_slot_index=int(data["state_slot_index"]),
        layers=int(data["layers"]),
        heads=int(data["heads"]),
        core_fingerprint=str(data["core_fingerprint"]),
        core_weights_file=_chk(data["core_weights_file"]),
        golden_seam_file=None if data.get("golden_seam_file") is None else _chk(data["golden_seam_file"]),
        extra_config=extra_items,
        trained_domains=tuple(str(x) for x in data.get("trained_domains") or ()),
        license_id=str(data.get("license_id", "")),
        contract_version=str(data.get("contract_version", CONTRACT_VERSION)),
    )


def save_core_artifact(
    out_dir: Union[str, Path],
    core: WorldModelCore,
    *,
    arch_name: str,
    d_model: int,
    num_slots: int,
    layers: int,
    heads: int,
    extra_config: Optional[Dict[str, Any]] = None,
    golden_input_seam: Optional[SeamTensor] = None,
    trained_domains: Sequence[str] = (),
    license_id: str = "Apache-2.0",
) -> CoreManifest:
    """导出标准共享主干交付包（core.safetensors + core_manifest.json + 可选黄金对账向量）。"""
    if num_slots < 1 or d_model < 1 or layers < 1 or heads < 1:
        raise ContractViolation("CoreArtifact 超参 (num_slots, d_model, layers, heads) 必须均 >= 1")
    if not license_id.strip():
        raise ContractViolation("CoreArtifact.license_id 不能为空")

    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    fp = compute_core_fingerprint(
        arch_name=arch_name,
        d_model=d_model,
        num_slots=num_slots,
        layers=layers,
        heads=heads,
        extra_config=extra_config,
    )

    weights_path = root / CORE_WEIGHTS_FILE
    state_dict = {k: v for k, v in core.state_dict().items()}
    save_safetensors(ensure_unique_storage(state_dict), str(weights_path), metadata={"core_fingerprint": fp})
    w_digest, w_size = compute_file_sha256(weights_path)
    weights_chk = FileChecksum(rel_path=CORE_WEIGHTS_FILE, sha256=w_digest, size_bytes=w_size)

    golden_chk: Optional[FileChecksum] = None
    if golden_input_seam is not None:
        validate_seam(golden_input_seam, expected_k=num_slots, expected_d=d_model)
        was_training = core.training
        core.eval()
        with torch.no_grad():
            golden_out = core(golden_input_seam)
        if was_training:
            core.train()
        validate_seam(golden_out, expected_k=num_slots, expected_d=d_model)

        g_path = root / GOLDEN_SEAM_FILE
        g_tensors = {
            "input_tokens": golden_input_seam.tokens,
            "step_valid": golden_input_seam.step_valid.bool(),
            "step_delta_t": golden_input_seam.step_delta_t,
            "pad_mask": golden_input_seam.pad_mask.bool(),
            "expected_output_tokens": golden_out.tokens,
        }
        g_meta = {
            "core_fingerprint": fp,
            "schema_fingerprint": golden_input_seam.schema_fingerprint,
            "stats_fingerprint": golden_input_seam.stats_fingerprint,
            "absence_mode": golden_input_seam.absence_mode,
        }
        if golden_input_seam.has_event_stream and golden_out.event_tokens is not None:
            g_tensors["event_tokens"] = golden_input_seam.event_tokens
            g_tensors["event_valid"] = golden_input_seam.event_valid.bool()
            g_tensors["event_time"] = golden_input_seam.event_time
            g_tensors["expected_event_tokens"] = golden_out.event_tokens
        save_safetensors(
            ensure_unique_storage(g_tensors),
            str(g_path),
            metadata=g_meta,
        )
        g_digest, g_size = compute_file_sha256(g_path)
        golden_chk = FileChecksum(rel_path=GOLDEN_SEAM_FILE, sha256=g_digest, size_bytes=g_size)

    manifest = CoreManifest(
        arch_name=str(arch_name),
        d_model=int(d_model),
        num_slots=int(num_slots),
        state_slot_index=int(num_slots) - 1,
        layers=int(layers),
        heads=int(heads),
        core_fingerprint=fp,
        core_weights_file=weights_chk,
        golden_seam_file=golden_chk,
        extra_config=tuple(sorted((str(k), v) for k, v in (extra_config or {}).items())),
        trained_domains=tuple(str(x) for x in trained_domains),
        license_id=str(license_id),
        contract_version=CONTRACT_VERSION,
    )
    (root / CORE_MANIFEST_FILE).write_text(
        json.dumps(core_manifest_to_dict(manifest), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifest


def validate_core_artifact(
    artifact_dir: Union[str, Path],
    *,
    core_builder: Optional[Callable[[CoreManifest], WorldModelCore]] = None,
    verify_checksums: bool = True,
    atol: float = 1e-4,
    rtol: float = 1e-4,
) -> CoreManifest:
    """校验共享主干交付包完整性，并可选使用目标项目实现做 strict 加载 + 黄金向量跨仓对账。"""
    root = Path(artifact_dir)
    m_path = root / CORE_MANIFEST_FILE
    if not m_path.exists():
        raise ContractViolation(f"缺少主干交付清单: {m_path}")
    manifest = core_manifest_from_dict(json.loads(m_path.read_text(encoding="utf-8")))

    if manifest.contract_version != CONTRACT_VERSION:
        raise ContractViolation(f"CoreManifest contract_version 不匹配: {manifest.contract_version}")
    if manifest.state_slot_index != manifest.num_slots - 1:
        raise ContractViolation("The Seam 违规：CoreManifest.state_slot_index 必须等于 num_slots - 1")
    if not manifest.license_id.strip():
        raise ContractViolation("CoreManifest.license_id 不能为空")

    expected_fp = compute_core_fingerprint(
        arch_name=manifest.arch_name,
        d_model=manifest.d_model,
        num_slots=manifest.num_slots,
        layers=manifest.layers,
        heads=manifest.heads,
        extra_config=manifest.extra_dict(),
    )
    if manifest.core_fingerprint != expected_fp:
        raise ContractViolation(
            f"红线 6 违规：core_fingerprint ({manifest.core_fingerprint}) != 计算值 ({expected_fp})"
        )

    files_to_check = [manifest.core_weights_file]
    if manifest.golden_seam_file is not None:
        files_to_check.append(manifest.golden_seam_file)
    if verify_checksums:
        for item in files_to_check:
            fp = root / item.rel_path
            if not fp.exists():
                raise ContractViolation(f"主干交付文件缺失: {item.rel_path}")
            digest, size = compute_file_sha256(fp)
            if size != item.size_bytes or digest != item.sha256:
                raise ContractViolation(f"主干交付文件 SHA256 校验失败: {item.rel_path}")

    if core_builder is not None:
        core = core_builder(manifest)
        sd = load_safetensors(str(root / manifest.core_weights_file.rel_path), device="cpu")
        try:
            core.load_state_dict(sd, strict=True)
        except Exception as exc:
            raise ContractViolation(f"跨项目主干权重 strict=True 加载失败: {exc}") from exc

        if manifest.golden_seam_file is not None:
            from safetensors import safe_open

            g_file = str(root / manifest.golden_seam_file.rel_path)
            g_data = load_safetensors(g_file, device="cpu")
            with safe_open(g_file, framework="pt", device="cpu") as sf:
                g_meta = sf.metadata() or {}
            absence_mode = str(g_meta.get("absence_mode", "zero_mask"))
            seam_in = SeamTensor(
                tokens=g_data["input_tokens"],
                step_valid=g_data["step_valid"].bool(),
                step_delta_t=g_data["step_delta_t"],
                pad_mask=g_data["pad_mask"].bool(),
                schema_fingerprint="golden_alignment",
                stats_fingerprint="golden_alignment",
                state_slot_index=manifest.state_slot_index,
                absence_mode=absence_mode,
                event_tokens=g_data.get("event_tokens"),
                event_valid=None if "event_valid" not in g_data else g_data["event_valid"].bool(),
                event_time=g_data.get("event_time"),
            )
            core.eval()
            with torch.no_grad():
                out = core(seam_in)
            validate_seam(out, expected_k=manifest.num_slots, expected_d=manifest.d_model)
            expected = g_data["expected_output_tokens"]
            if not bool(torch.allclose(out.tokens, expected, atol=atol, rtol=rtol)):
                max_diff = float((out.tokens - expected).abs().max().item())
                raise ContractViolation(f"跨项目主干黄金对账失败：最大差值 {max_diff:.3e} 超出容差 atol={atol}")
            if "expected_event_tokens" in g_data:
                if out.event_tokens is None or not bool(
                    torch.allclose(out.event_tokens, g_data["expected_event_tokens"], atol=atol, rtol=rtol)
                ):
                    raise ContractViolation("跨项目主干黄金对账失败：Event-Native 事件流输出数值不一致")

    return manifest
