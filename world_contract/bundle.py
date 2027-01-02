#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
WM-Contract v1 第 0 层：只读成品包交付契约（Bundle Storage & Governance Contract）。

架构分工：
- 独立数据工厂内部清洗、对齐与体检中间层采用 Parquet / Arrow；
- 交付给训练主仓的最终只读成品包统一采用 safetensors 分片（零拷贝 mmap、零 pickle 漏洞）
  + 按任务分目录隔离的 label_vault（支持多任务按需懒加载）
  + 可选 entity_tables/<slot_id>.safetensors（大规模外部语义向量共享查表，附 provenance 因果来源审计）
  + 可选 entity_state_tables/<slot_id>.safetensors（严格 <= step_id 因果动态实体/创作者供给状态表）
  + 不可变 bundle_manifest.json（SHA256 完整性、许可证、k-core 幸存者偏差审计、已剔除泄漏列审计）。
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
from safetensors.torch import load_file as load_safetensors
from safetensors.torch import save_file as save_safetensors

from .schema import (
    CONTRACT_VERSION,
    VALID_EMBEDDING_PROVENANCE,
    VALID_STORAGE_FORMATS,
    BackfillRecord,
    ColumnSpec,
    DomainSpec,
    EntitySlotSpec,
    EventChannelPolicy,
    SupervisionBundle,
    TaskSpec,
    TrackC,
    TrackE,
    TrackS,
    make_anchor_steps,
)
from .validator import (
    ContractViolation,
    validate_domain_spec,
    validate_task_spec,
)

DOMAIN_SPEC_FILE = "domain_spec.json"
BUNDLE_MANIFEST_FILE = "bundle_manifest.json"
TASKS_SPEC_FILE = "tasks.json"
STORAGE_FORMAT_V1 = "safetensors_v1"


@dataclass(frozen=True)
class FileChecksum:
    """不可变归档文件 SHA256 指纹项。"""

    rel_path: str
    sha256: str
    size_bytes: int


@dataclass(frozen=True)
class EntityTableEntry:
    """共享外部实体向量查表项（entity_tables/<slot_id>.safetensors），带因果来源 provenance 审计。"""

    slot_id: str
    file: FileChecksum
    num_entities: int
    emb_dim: int
    ext_emb_cutoff: int
    provenance: str = "pure_content"  # pure_content | causal_cutoff_cf


@dataclass(frozen=True)
class EntityStateTableEntry:
    """严格因果（<= step_id）动态实体/创作者供给状态表项（entity_state_tables/<slot_id>.safetensors）。

    在不破坏红线 4（零跨用户算子）的前提下，逐期离线统计实体/创作者的供给量、完播率、
    互动率及趋势变化，推理时仅按 (entity_id, step_id) 只读查表，绝不读取未来期。
    """

    slot_id: str
    file: FileChecksum
    num_entities: int
    num_steps: int
    state_dim: int
    max_step_cutoff: int


@dataclass(frozen=True)
class KCoreAudit:
    """开源数据常见的 k-core 幸存者偏差审计声明。"""

    is_k_core_filtered: bool = False
    k_min: int = 0
    forbid_churn_tasks: bool = False
    notes: str = ""


@dataclass(frozen=True)
class SplitManifest:
    """单个 split（pretrain / train / val / test / oot_*）的分片与校验清单。"""

    split: str
    num_users: int
    shard_sizes: Tuple[int, ...]
    feature_shards: Tuple[FileChecksum, ...]
    id_shards: Tuple[FileChecksum, ...]
    task_names: Tuple[str, ...] = ()
    tasks_spec_file: Optional[FileChecksum] = None
    label_files: Tuple[FileChecksum, ...] = ()


@dataclass(frozen=True)
class BundleManifest:
    """第 0 层不可变交付清单（数据工厂 -> 训练主仓的唯一磁盘契约）。"""

    domain_id: str
    schema_fingerprint: str
    license_id: str
    splits: Tuple[SplitManifest, ...]
    k_core_audit: KCoreAudit = KCoreAudit()
    raw_source_sha256: Tuple[FileChecksum, ...] = ()
    entity_tables: Tuple[EntityTableEntry, ...] = ()
    entity_state_tables: Tuple[EntityStateTableEntry, ...] = ()
    forbidden_source_cols_audit: Tuple[str, ...] = ()
    intermediate_format: str = "parquet"
    storage_format: str = STORAGE_FORMAT_V1
    contract_version: str = CONTRACT_VERSION

    def get_split(self, split: str) -> SplitManifest:
        for sp in self.splits:
            if sp.split == split:
                return sp
        raise KeyError(f"BundleManifest 中不存在 split={split!r}")

    def get_entity_table(self, slot_id: str) -> Optional[EntityTableEntry]:
        for entry in self.entity_tables:
            if entry.slot_id == slot_id:
                return entry
        return None

    def get_entity_state_table(self, slot_id: str) -> Optional[EntityStateTableEntry]:
        for entry in self.entity_state_tables:
            if entry.slot_id == slot_id:
                return entry
        return None


def compute_file_sha256(path: Union[str, Path], chunk_size: int = 1 << 20) -> Tuple[str, int]:
    """流式计算文件 SHA256 与字节大小。"""
    p = Path(path)
    h = hashlib.sha256()
    size = 0
    with p.open("rb") as f:
        while True:
            buf = f.read(chunk_size)
            if not buf:
                break
            h.update(buf)
            size += len(buf)
    return h.hexdigest(), size


def _make_checksum(root: Path, file_path: Path) -> FileChecksum:
    digest, size = compute_file_sha256(file_path)
    rel = file_path.relative_to(root).as_posix()
    return FileChecksum(rel_path=rel, sha256=digest, size_bytes=size)


def ensure_unique_storage(tensors: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """确保传给 safetensors.save_file 的张量无共享底层存储（如 unsqueeze/view 别名）。"""
    seen_ptrs = set()
    out: Dict[str, torch.Tensor] = {}
    for k, v in tensors.items():
        t = v.detach().cpu().contiguous()
        ptr = t.untyped_storage().data_ptr()
        if ptr in seen_ptrs:
            t = t.clone()
            ptr = t.untyped_storage().data_ptr()
        seen_ptrs.add(ptr)
        out[k] = t
    return out


def domain_spec_to_dict(spec: DomainSpec) -> Dict[str, Any]:
    return dataclasses.asdict(spec)


def domain_spec_from_dict(data: Dict[str, Any]) -> DomainSpec:
    return DomainSpec(
        domain_id=str(data["domain_id"]),
        step_unit=str(data["step_unit"]),
        numeric_cols=tuple(ColumnSpec(**c) for c in data.get("numeric_cols") or ()),
        categorical_cols=tuple(ColumnSpec(**c) for c in data.get("categorical_cols") or ()),
        hist_label_cols=tuple(ColumnSpec(**c) for c in data.get("hist_label_cols") or ()),
        entity_slots=tuple(EntitySlotSpec(**e) for e in data.get("entity_slots") or ()),
        event_attr_cols=tuple(ColumnSpec(**c) for c in data.get("event_attr_cols") or ()),
        event_ext_emb_dim=int(data.get("event_ext_emb_dim", 0)),
        event_entity_state_dim=int(data.get("event_entity_state_dim", 0)),
        event_channel_policies=tuple(EventChannelPolicy(**p) for p in data.get("event_channel_policies") or ()),
        context_num_cols=tuple(ColumnSpec(**c) for c in data.get("context_num_cols") or ()),
        context_cat_cols=tuple(ColumnSpec(**c) for c in data.get("context_cat_cols") or ()),
        backfilled=tuple(BackfillRecord(**b) for b in data.get("backfilled") or ()),
        forbidden_source_cols=tuple(str(x) for x in data.get("forbidden_source_cols") or ()),
        exposure_observability=str(data.get("exposure_observability", "none")),
        contract_version=str(data.get("contract_version", CONTRACT_VERSION)),
    )


def task_spec_to_dict(task: TaskSpec) -> Dict[str, Any]:
    d = dataclasses.asdict(task)
    d["task_factors"] = [[k, v] for k, v in task.task_factors]
    return d


def task_spec_from_dict(data: Dict[str, Any]) -> TaskSpec:
    raw_factors = data.get("task_factors") or ()
    factors = tuple((str(pair[0]), str(pair[1])) for pair in raw_factors)
    return TaskSpec(
        name=str(data["name"]),
        task_type=str(data["task_type"]),
        label_start_offset=int(data["label_start_offset"]),
        label_end_offset=int(data["label_end_offset"]),
        reveal_lag=int(data["reveal_lag"]),
        decision_mode=str(data.get("decision_mode", "autonomous")),
        label_origin=str(data.get("label_origin", "native")),
        num_classes=int(data.get("num_classes", 1)),
        horizon=int(data.get("horizon", 1)),
        output_dim=int(data.get("output_dim", 1)),
        transfer_scope=str(data.get("transfer_scope", "universal")),
        task_factors=factors,
    )


def manifest_to_dict(manifest: BundleManifest) -> Dict[str, Any]:
    return dataclasses.asdict(manifest)


def manifest_from_dict(data: Dict[str, Any]) -> BundleManifest:
    def _chk(d: Dict[str, Any]) -> FileChecksum:
        return FileChecksum(rel_path=str(d["rel_path"]), sha256=str(d["sha256"]), size_bytes=int(d["size_bytes"]))

    splits = []
    for sp in data.get("splits") or ():
        splits.append(
            SplitManifest(
                split=str(sp["split"]),
                num_users=int(sp["num_users"]),
                shard_sizes=tuple(int(x) for x in sp["shard_sizes"]),
                feature_shards=tuple(_chk(x) for x in sp["feature_shards"]),
                id_shards=tuple(_chk(x) for x in sp["id_shards"]),
                task_names=tuple(str(t) for t in sp.get("task_names") or ()),
                tasks_spec_file=None if sp.get("tasks_spec_file") is None else _chk(sp["tasks_spec_file"]),
                label_files=tuple(_chk(x) for x in sp.get("label_files") or ()),
            )
        )
    entity_tables = tuple(
        EntityTableEntry(
            slot_id=str(et["slot_id"]),
            file=_chk(et["file"]),
            num_entities=int(et["num_entities"]),
            emb_dim=int(et["emb_dim"]),
            ext_emb_cutoff=int(et["ext_emb_cutoff"]),
            provenance=str(et.get("provenance", "pure_content")),
        )
        for et in data.get("entity_tables") or ()
    )
    entity_state_tables = tuple(
        EntityStateTableEntry(
            slot_id=str(st["slot_id"]),
            file=_chk(st["file"]),
            num_entities=int(st["num_entities"]),
            num_steps=int(st["num_steps"]),
            state_dim=int(st["state_dim"]),
            max_step_cutoff=int(st["max_step_cutoff"]),
        )
        for st in data.get("entity_state_tables") or ()
    )
    kc = data.get("k_core_audit") or {}
    return BundleManifest(
        domain_id=str(data["domain_id"]),
        schema_fingerprint=str(data["schema_fingerprint"]),
        license_id=str(data["license_id"]),
        splits=tuple(splits),
        k_core_audit=KCoreAudit(
            is_k_core_filtered=bool(kc.get("is_k_core_filtered", False)),
            k_min=int(kc.get("k_min", 0)),
            forbid_churn_tasks=bool(kc.get("forbid_churn_tasks", False)),
            notes=str(kc.get("notes", "")),
        ),
        raw_source_sha256=tuple(_chk(x) for x in data.get("raw_source_sha256") or ()),
        entity_tables=entity_tables,
        entity_state_tables=entity_state_tables,
        forbidden_source_cols_audit=tuple(str(x) for x in data.get("forbidden_source_cols_audit") or ()),
        intermediate_format=str(data.get("intermediate_format", "parquet")),
        storage_format=str(data.get("storage_format", STORAGE_FORMAT_V1)),
        contract_version=str(data.get("contract_version", CONTRACT_VERSION)),
    )


def load_bundle_manifest(bundle_root: Union[str, Path]) -> BundleManifest:
    root = Path(bundle_root)
    path = root / BUNDLE_MANIFEST_FILE
    if not path.exists():
        raise ContractViolation(f"缺少成品包清单文件: {path}")
    return manifest_from_dict(json.loads(path.read_text(encoding="utf-8")))


def load_entity_table(
    bundle_root: Union[str, Path],
    slot_id: str,
    *,
    verify_checksum: bool = True,
) -> Tuple[torch.Tensor, EntityTableEntry]:
    """零拷贝加载共享实体向量表 entity_tables/<slot_id>.safetensors 供 EntityEncoder 在线查表。"""
    root = Path(bundle_root)
    manifest = load_bundle_manifest(root)
    entry = manifest.get_entity_table(slot_id)
    if entry is None:
        raise ContractViolation(f"BundleManifest 中不存在 entity_table(slot_id={slot_id!r})")
    fp = root / entry.file.rel_path
    if not fp.exists():
        raise ContractViolation(f"entity_table 文件缺失: {fp}")
    if verify_checksum:
        digest, size = compute_file_sha256(fp)
        if size != entry.file.size_bytes or digest != entry.file.sha256:
            raise ContractViolation(f"entity_table({slot_id}) SHA256 校验失败")
    tensors = load_safetensors(str(fp), device="cpu")
    if "embeddings" not in tensors:
        raise ContractViolation(f"entity_table({slot_id}) 缺少键 'embeddings'")
    emb = tensors["embeddings"]
    if tuple(emb.shape) != (entry.num_entities, entry.emb_dim):
        raise ContractViolation(f"entity_table({slot_id}) 维度不匹配: {tuple(emb.shape)}")
    return emb, entry


def _is_churn_task(spec: TaskSpec) -> bool:
    name_l = spec.name.lower()
    if "churn" in name_l or "lapse" in name_l:
        return True
    factors = {k.lower(): v.lower() for k, v in spec.task_factors}
    return factors.get("action") in ("churn", "lapse", "attrition")


def validate_bundle_manifest(
    bundle_root: Union[str, Path],
    *,
    verify_checksums: bool = True,
) -> Tuple[DomainSpec, BundleManifest]:
    """第 0 层成品包全量门禁校验：结构指纹、许可、k-core、实体表来源与全文件 SHA256。"""
    root = Path(bundle_root)
    spec_path = root / DOMAIN_SPEC_FILE
    if not spec_path.exists():
        raise ContractViolation(f"成品包缺少 {DOMAIN_SPEC_FILE}: {spec_path}")
    spec = domain_spec_from_dict(json.loads(spec_path.read_text(encoding="utf-8")))
    validate_domain_spec(spec)

    manifest = load_bundle_manifest(root)
    if manifest.contract_version != CONTRACT_VERSION:
        raise ContractViolation(f"BundleManifest contract_version 不匹配: {manifest.contract_version}")
    if manifest.storage_format not in VALID_STORAGE_FORMATS:
        raise ContractViolation(f"不支持的 storage_format: {manifest.storage_format}")
    if not manifest.license_id.strip():
        raise ContractViolation("红线违规：BundleManifest.license_id 不能为空")
    if manifest.domain_id != spec.domain_id:
        raise ContractViolation(f"manifest.domain_id ({manifest.domain_id}) != spec.domain_id ({spec.domain_id})")
    expected_fp = spec.schema_fingerprint()
    if manifest.schema_fingerprint != expected_fp:
        raise ContractViolation(
            f"红线 6 违规：manifest.schema_fingerprint ({manifest.schema_fingerprint}) != domain_spec ({expected_fp})"
        )
    if manifest.k_core_audit.is_k_core_filtered and manifest.k_core_audit.k_min < 2:
        raise ContractViolation("k_core_audit 声明 is_k_core_filtered=True 时必须记录 k_min >= 2")
    if not manifest.splits:
        raise ContractViolation("BundleManifest.splits 不能为空")

    all_files: List[FileChecksum] = []

    declared_slots = {s.slot_id for s in spec.entity_slots}
    seen_et_slots = set()
    for et in manifest.entity_tables:
        if et.slot_id not in declared_slots:
            raise ContractViolation(f"entity_tables 引用了未在 DomainSpec 中声明的实体槽: {et.slot_id}")
        if et.slot_id in seen_et_slots:
            raise ContractViolation(f"重复的 entity_table 槽位: {et.slot_id}")
        seen_et_slots.add(et.slot_id)
        if et.provenance not in VALID_EMBEDDING_PROVENANCE:
            raise ContractViolation(f"entity_table({et.slot_id}) provenance 非法: {et.provenance}")
        if et.num_entities <= 0 or et.emb_dim <= 0:
            raise ContractViolation(f"entity_table({et.slot_id}) 维度非法: ({et.num_entities}, {et.emb_dim})")
        if not et.file.rel_path.startswith("entity_tables/") or not et.file.rel_path.endswith(".safetensors"):
            raise ContractViolation(f"entity_table 路径不符合规范: {et.file.rel_path}")
        all_files.append(et.file)

    seen_st_slots = set()
    for st in manifest.entity_state_tables:
        if st.slot_id not in declared_slots:
            raise ContractViolation(f"entity_state_tables 引用了未在 DomainSpec 中声明的实体槽: {st.slot_id}")
        if st.slot_id in seen_st_slots:
            raise ContractViolation(f"重复的 entity_state_table 槽位: {st.slot_id}")
        seen_st_slots.add(st.slot_id)
        if st.num_entities <= 0 or st.num_steps <= 0 or st.state_dim <= 0:
            raise ContractViolation(f"entity_state_table({st.slot_id}) 维度非法")
        if not st.file.rel_path.startswith("entity_state_tables/") or not st.file.rel_path.endswith(".safetensors"):
            raise ContractViolation(f"entity_state_table 路径不符合规范: {st.file.rel_path}")
        all_files.append(st.file)

    seen_splits = set()
    for sp in manifest.splits:
        if sp.split in seen_splits:
            raise ContractViolation(f"重复 split: {sp.split}")
        seen_splits.add(sp.split)
        if sum(sp.shard_sizes) != sp.num_users:
            raise ContractViolation(f"split={sp.split} shard_sizes 之和 != num_users")
        if len(sp.feature_shards) != len(sp.shard_sizes) or len(sp.id_shards) != len(sp.shard_sizes):
            raise ContractViolation(f"split={sp.split} feature_shards / id_shards 数量与 shard_sizes 不一致")

        all_files.extend(sp.feature_shards)
        all_files.extend(sp.id_shards)
        for fc in sp.feature_shards:
            if not fc.rel_path.startswith(f"features/{sp.split}/") or not fc.rel_path.endswith(".safetensors"):
                raise ContractViolation(f"特征分片路径不符合隔离规范: {fc.rel_path}")
        for ic in sp.id_shards:
            if not ic.rel_path.startswith(f"features/{sp.split}/") or not ic.rel_path.endswith(".ids.json"):
                raise ContractViolation(f"用户 ID 分片路径不符合规范: {ic.rel_path}")

        if sp.task_names:
            if sp.tasks_spec_file is None:
                raise ContractViolation(f"split={sp.split} 含监督任务但缺少 tasks_spec_file")
            all_files.append(sp.tasks_spec_file)
            all_files.extend(sp.label_files)
            for lf in sp.label_files:
                if not lf.rel_path.startswith(f"label_vault/{sp.split}/") or not lf.rel_path.endswith(".safetensors"):
                    raise ContractViolation(f"标签分片路径不符合隔离规范: {lf.rel_path}")
            t_path = root / sp.tasks_spec_file.rel_path
            if not t_path.exists():
                raise ContractViolation(f"缺少任务定义文件: {t_path}")
            task_specs = [task_spec_from_dict(x) for x in json.loads(t_path.read_text(encoding="utf-8"))]
            if tuple(t.name for t in task_specs) != sp.task_names:
                raise ContractViolation(f"split={sp.split} tasks.json 与 manifest.task_names 不一致")
            for ts in task_specs:
                validate_task_spec(ts)
                if manifest.k_core_audit.forbid_churn_tasks and _is_churn_task(ts):
                    raise ContractViolation(
                        f"k-core 幸存者偏差门禁拦截：数据集 {spec.domain_id} 禁止构造流失任务 {ts.name}"
                    )

    if verify_checksums:
        for item in all_files:
            fp = root / item.rel_path
            if not fp.exists():
                raise ContractViolation(f"成品包文件缺失: {item.rel_path}")
            digest, size = compute_file_sha256(fp)
            if size != item.size_bytes or digest != item.sha256:
                raise ContractViolation(
                    f"SHA256 完整性校验失败: {item.rel_path}（期望 {item.sha256[:12]}，实际 {digest[:12]}）"
                )

    return spec, manifest


def write_entity_table(
    bundle_root: Union[str, Path],
    *,
    slot_id: str,
    embeddings: torch.Tensor,
    ext_emb_cutoff: int,
    provenance: str = "pure_content",
) -> BundleManifest:
    """将大规模高维实体外部向量按共享查表模式写入 entity_tables/<slot_id>.safetensors 并登记来源审计。"""
    if provenance not in VALID_EMBEDDING_PROVENANCE:
        raise ContractViolation(f"entity_table provenance 非法: {provenance}，仅允许 {VALID_EMBEDDING_PROVENANCE}")
    if embeddings.ndim != 2 or embeddings.shape[0] <= 0 or embeddings.shape[1] <= 0:
        raise ContractViolation(f"entity_table embeddings 必须为 2D 非空张量 [V, D]，实际 {tuple(embeddings.shape)}")
    if not bool(torch.isfinite(embeddings).all().item()):
        raise ContractViolation("红线 5 违规：entity_table embeddings 包含 NaN 或 Inf")

    root = Path(bundle_root)
    spec_path = root / DOMAIN_SPEC_FILE
    if not spec_path.exists():
        raise ContractViolation(f"成品包缺少 {DOMAIN_SPEC_FILE}: {spec_path}")
    spec = domain_spec_from_dict(json.loads(spec_path.read_text(encoding="utf-8")))
    declared_slots = {s.slot_id for s in spec.entity_slots}
    if str(slot_id) not in declared_slots:
        raise ContractViolation(f"entity_tables 引用了未在 DomainSpec 中声明的实体槽: {slot_id}")

    manifest = load_bundle_manifest(root)
    et_dir = root / "entity_tables"
    et_dir.mkdir(parents=True, exist_ok=True)
    et_path = et_dir / f"{slot_id}.safetensors"
    save_safetensors(
        ensure_unique_storage({"embeddings": embeddings}),
        str(et_path),
        metadata={
            "slot_id": str(slot_id),
            "ext_emb_cutoff": str(int(ext_emb_cutoff)),
            "provenance": str(provenance),
        },
    )
    entry = EntityTableEntry(
        slot_id=str(slot_id),
        file=_make_checksum(root, et_path),
        num_entities=int(embeddings.shape[0]),
        emb_dim=int(embeddings.shape[1]),
        ext_emb_cutoff=int(ext_emb_cutoff),
        provenance=str(provenance),
    )
    merged = tuple([e for e in manifest.entity_tables if e.slot_id != slot_id] + [entry])
    updated = dataclasses.replace(manifest, entity_tables=merged)
    (root / BUNDLE_MANIFEST_FILE).write_text(json.dumps(manifest_to_dict(updated), ensure_ascii=False, indent=2), encoding="utf-8")
    validate_bundle_manifest(root, verify_checksums=False)
    return updated


def write_entity_state_table(
    bundle_root: Union[str, Path],
    *,
    slot_id: str,
    states: torch.Tensor,  # [V, T_steps, D_state]
    max_step_cutoff: int,
) -> BundleManifest:
    """将严格因果（<= step_id）动态实体/创作者供给状态表写入 entity_state_tables/<slot_id>.safetensors。"""
    if states.ndim != 3 or states.shape[0] <= 0 or states.shape[1] <= 0 or states.shape[2] <= 0:
        raise ContractViolation(f"entity_state_table 必须为 3D 非空张量 [V, T, D_state]，实际 {tuple(states.shape)}")
    if not bool(torch.isfinite(states).all().item()):
        raise ContractViolation("红线 5 违规：entity_state_table 包含 NaN 或 Inf")

    root = Path(bundle_root)
    spec_path = root / DOMAIN_SPEC_FILE
    if not spec_path.exists():
        raise ContractViolation(f"成品包缺少 {DOMAIN_SPEC_FILE}: {spec_path}")
    spec = domain_spec_from_dict(json.loads(spec_path.read_text(encoding="utf-8")))
    declared_slots = {s.slot_id for s in spec.entity_slots}
    if str(slot_id) not in declared_slots:
        raise ContractViolation(f"entity_state_tables 引用了未在 DomainSpec 中声明的实体槽: {slot_id}")

    manifest = load_bundle_manifest(root)
    st_dir = root / "entity_state_tables"
    st_dir.mkdir(parents=True, exist_ok=True)
    st_path = st_dir / f"{slot_id}.safetensors"
    save_safetensors(
        ensure_unique_storage({"states": states}),
        str(st_path),
        metadata={"slot_id": str(slot_id), "max_step_cutoff": str(int(max_step_cutoff))},
    )
    entry = EntityStateTableEntry(
        slot_id=str(slot_id),
        file=_make_checksum(root, st_path),
        num_entities=int(states.shape[0]),
        num_steps=int(states.shape[1]),
        state_dim=int(states.shape[2]),
        max_step_cutoff=int(max_step_cutoff),
    )
    merged = tuple([e for e in manifest.entity_state_tables if e.slot_id != slot_id] + [entry])
    updated = dataclasses.replace(manifest, entity_state_tables=merged)
    (root / BUNDLE_MANIFEST_FILE).write_text(json.dumps(manifest_to_dict(updated), ensure_ascii=False, indent=2), encoding="utf-8")
    validate_bundle_manifest(root, verify_checksums=False)
    return updated


def write_bundle_split(
    bundle_root: Union[str, Path],
    *,
    spec: DomainSpec,
    anchor_step: Union[int, torch.Tensor],
    user_ids: Sequence[Union[int, str]],
    step_ids: torch.Tensor,
    step_delta_t: torch.Tensor,
    step_present: torch.Tensor,
    track_s: Optional[TrackS] = None,
    track_e: Optional[TrackE] = None,
    track_c: Optional[TrackC] = None,
    supervision: Optional[SupervisionBundle] = None,
    split: str = "train",
    shard_size: int = 8192,
    license_id: str = "Proprietary-Internal",
    k_core_audit: Optional[KCoreAudit] = None,
    raw_source_sha256: Sequence[FileChecksum] = (),
    forbidden_source_cols_audit: Sequence[str] = (),
    intermediate_format: str = "parquet",
) -> BundleManifest:
    """将单个 split 按 WM-Contract v1 第 0 层规范写入只读 safetensors 分片并更新 bundle_manifest.json。"""
    validate_domain_spec(spec)
    root = Path(bundle_root)
    root.mkdir(parents=True, exist_ok=True)
    n_users = len(user_ids)
    anchor_t = (
        anchor_step.detach().cpu().long()
        if isinstance(anchor_step, torch.Tensor)
        else make_anchor_steps(int(anchor_step), n_users)
    )
    if anchor_t.shape != (n_users,):
        raise ContractViolation(f"anchor_step 长度 ({tuple(anchor_t.shape)}) 与 user_ids ({n_users}) 不一致")

    spec_path = root / DOMAIN_SPEC_FILE
    if spec_path.exists():
        old_spec = domain_spec_from_dict(json.loads(spec_path.read_text(encoding="utf-8")))
        if old_spec.schema_fingerprint() != spec.schema_fingerprint():
            raise ContractViolation(
                f"同一成品包跨 split 结构指纹漂移：{old_spec.schema_fingerprint()} vs {spec.schema_fingerprint()}"
            )
    else:
        spec_path.write_text(json.dumps(domain_spec_to_dict(spec), ensure_ascii=False, indent=2), encoding="utf-8")

    feat_dir = root / "features" / split
    feat_dir.mkdir(parents=True, exist_ok=True)

    lab_dir: Optional[Path] = None
    tasks_spec_chk: Optional[FileChecksum] = None
    task_names: Tuple[str, ...] = ()
    if supervision is not None:
        lab_dir = root / "label_vault" / split
        lab_dir.mkdir(parents=True, exist_ok=True)
        for t in supervision.tasks:
            validate_task_spec(t.spec)
        task_names = tuple(t.spec.name for t in supervision.tasks)
        tasks_path = lab_dir / TASKS_SPEC_FILE
        tasks_path.write_text(
            json.dumps([task_spec_to_dict(t.spec) for t in supervision.tasks], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        tasks_spec_chk = _make_checksum(root, tasks_path)
        for name in task_names:
            (lab_dir / name).mkdir(parents=True, exist_ok=True)

    shard_sizes: List[int] = []
    feat_chks: List[FileChecksum] = []
    id_chks: List[FileChecksum] = []
    label_chks: List[FileChecksum] = []

    for idx, start in enumerate(range(0, n_users, shard_size)):
        end = min(start + shard_size, n_users)
        shard_sizes.append(end - start)
        stem = f"shard_{idx:05d}"

        tensors: Dict[str, torch.Tensor] = {
            "anchor_step": anchor_t[start:end].contiguous(),
            "step_ids": step_ids[start:end].detach().cpu().contiguous(),
            "step_delta_t": step_delta_t[start:end].detach().cpu().contiguous(),
            "step_present": step_present[start:end].detach().cpu().bool().contiguous(),
        }
        metadata: Dict[str, str] = {"split": split, "domain_id": spec.domain_id}

        if track_s is not None:
            ts = track_s.slice_users(start, end)
            tensors["track_s.numeric"] = ts.numeric.detach().cpu().contiguous()
            tensors["track_s.numeric_valid"] = ts.numeric_valid.detach().cpu().bool().contiguous()
            tensors["track_s.sub_step_present"] = ts.sub_step_present.detach().cpu().bool().contiguous()
            if ts.categorical is not None:
                tensors["track_s.categorical"] = ts.categorical.detach().cpu().contiguous()
            if ts.hist_labels is not None:
                tensors["track_s.hist_labels"] = ts.hist_labels.detach().cpu().contiguous()
            if ts.hist_label_valid is not None:
                tensors["track_s.hist_label_valid"] = ts.hist_label_valid.detach().cpu().bool().contiguous()

        if track_e is not None:
            te = track_e.slice_users(start, end)
            tensors["track_e.event_mask"] = te.event_mask.detach().cpu().bool().contiguous()
            tensors["track_e.event_type"] = te.event_type.detach().cpu().contiguous()
            tensors["track_e.sub_step_offset"] = te.sub_step_offset.detach().cpu().contiguous()
            tensors["track_e.entity_ids"] = te.entity_ids.detach().cpu().contiguous()
            tensors["track_e.num_attrs"] = te.num_attrs.detach().cpu().contiguous()
            tensors["track_e.attr_valid"] = te.attr_valid.detach().cpu().bool().contiguous()
            tensors["track_e.is_passive"] = te.is_passive.detach().cpu().bool().contiguous()
            if te.passive_observed is not None:
                tensors["track_e.passive_observed"] = te.passive_observed.detach().cpu().bool().contiguous()
            if te.ext_emb is not None:
                tensors["track_e.ext_emb"] = te.ext_emb.detach().cpu().contiguous()
            if te.ext_emb_cutoff is not None:
                if isinstance(te.ext_emb_cutoff, torch.Tensor):
                    tensors["track_e.ext_emb_cutoff"] = te.ext_emb_cutoff.detach().cpu().long().contiguous()
                else:
                    metadata["ext_emb_cutoff"] = str(int(te.ext_emb_cutoff))
            if te.entity_state is not None:
                tensors["track_e.entity_state"] = te.entity_state.detach().cpu().contiguous()
            if te.entity_state_valid is not None:
                tensors["track_e.entity_state_valid"] = te.entity_state_valid.detach().cpu().bool().contiguous()
            if te.event_delta_t is not None:
                tensors["track_e.event_delta_t"] = te.event_delta_t.detach().cpu().contiguous()

        if track_c is not None:
            tc = track_c.slice_users(start, end)
            if tc.context_num is not None:
                tensors["track_c.context_num"] = tc.context_num.detach().cpu().contiguous()
            if tc.context_valid is not None:
                tensors["track_c.context_valid"] = tc.context_valid.detach().cpu().bool().contiguous()
            if tc.context_cat is not None:
                tensors["track_c.context_cat"] = tc.context_cat.detach().cpu().contiguous()

        feat_path = feat_dir / f"{stem}.safetensors"
        save_safetensors(ensure_unique_storage(tensors), str(feat_path), metadata=metadata)
        feat_chks.append(_make_checksum(root, feat_path))

        ids_path = feat_dir / f"{stem}.ids.json"
        ids_path.write_text(json.dumps([str(u) for u in user_ids[start:end]], ensure_ascii=False), encoding="utf-8")
        id_chks.append(_make_checksum(root, ids_path))

        if supervision is not None and lab_dir is not None:
            sup_anchor = supervision.anchor_step[start:end].detach().cpu().long().contiguous()
            for tgt in supervision.tasks:
                t_tensors: Dict[str, torch.Tensor] = {
                    "anchor_step": sup_anchor,
                    "values": tgt.values[start:end].detach().cpu().contiguous(),
                    "valid_mask": tgt.valid_mask[start:end].detach().cpu().bool().contiguous(),
                }
                if tgt.candidate_entity_ids is not None:
                    t_tensors["candidate_entity_ids"] = tgt.candidate_entity_ids[start:end].detach().cpu().contiguous()
                if tgt.candidate_ext_emb is not None:
                    t_tensors["candidate_ext_emb"] = tgt.candidate_ext_emb[start:end].detach().cpu().contiguous()
                if tgt.treatment_arm is not None:
                    t_tensors["treatment_arm"] = tgt.treatment_arm[start:end].detach().cpu().long().contiguous()
                if tgt.label_start is not None:
                    t_tensors["label_start"] = tgt.label_start[start:end].detach().cpu().long().contiguous()
                if tgt.label_end is not None:
                    t_tensors["label_end"] = tgt.label_end[start:end].detach().cpu().long().contiguous()
                if tgt.available_at is not None:
                    t_tensors["available_at"] = tgt.available_at[start:end].detach().cpu().long().contiguous()
                t_path = lab_dir / tgt.spec.name / f"{stem}.safetensors"
                save_safetensors(ensure_unique_storage(t_tensors), str(t_path), metadata={"split": split, "task": tgt.spec.name})
                label_chks.append(_make_checksum(root, t_path))

    new_split = SplitManifest(
        split=split,
        num_users=n_users,
        shard_sizes=tuple(shard_sizes),
        feature_shards=tuple(feat_chks),
        id_shards=tuple(id_chks),
        task_names=task_names,
        tasks_spec_file=tasks_spec_chk,
        label_files=tuple(label_chks),
    )

    manifest_path = root / BUNDLE_MANIFEST_FILE
    existing_splits: List[SplitManifest] = []
    existing_entity_tables: Tuple[EntityTableEntry, ...] = ()
    existing_state_tables: Tuple[EntityStateTableEntry, ...] = ()
    existing_forbidden: Tuple[str, ...] = ()
    if manifest_path.exists():
        old_m = manifest_from_dict(json.loads(manifest_path.read_text(encoding="utf-8")))
        existing_splits = [sp for sp in old_m.splits if sp.split != split]
        existing_entity_tables = old_m.entity_tables
        existing_state_tables = old_m.entity_state_tables
        existing_forbidden = old_m.forbidden_source_cols_audit
        if k_core_audit is None:
            k_core_audit = old_m.k_core_audit
        if not raw_source_sha256:
            raw_source_sha256 = old_m.raw_source_sha256
        if license_id == "Proprietary-Internal" and old_m.license_id:
            license_id = old_m.license_id

    merged_forbidden = tuple(dict.fromkeys([*existing_forbidden, *spec.forbidden_source_cols, *forbidden_source_cols_audit]))
    manifest = BundleManifest(
        domain_id=spec.domain_id,
        schema_fingerprint=spec.schema_fingerprint(),
        license_id=license_id,
        splits=tuple(existing_splits + [new_split]),
        k_core_audit=k_core_audit or KCoreAudit(),
        raw_source_sha256=tuple(raw_source_sha256),
        entity_tables=existing_entity_tables,
        entity_state_tables=existing_state_tables,
        forbidden_source_cols_audit=merged_forbidden,
        intermediate_format=intermediate_format,
        storage_format=STORAGE_FORMAT_V1,
        contract_version=CONTRACT_VERSION,
    )
    manifest_path.write_text(json.dumps(manifest_to_dict(manifest), ensure_ascii=False, indent=2), encoding="utf-8")
    validate_bundle_manifest(root, verify_checksums=False)
    return manifest
