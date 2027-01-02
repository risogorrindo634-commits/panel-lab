#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
WM-Contract v1 只读 Data Bundle 读取器与事件通道优先级打包器（纯 PyTorch + safetensors）。

本模块属于普通算法层（`model/`），为「用户行为世界模型」提供零泄漏的数据加载桥接：
1. `pack_step_events`：严格按 `DomainSpec.event_channel_policies` 执行单步事件优先级排序、
   被动曝光去重（`dedup_passive`）与配额上限裁剪（`max_quota`），保证被动曝光绝不挤占高意图主动事件。
2. `WorldBundleReader`：读取通过 `validate_bundle_manifest` 核验的 `safetensors_v1` 成品包，
   物理隔离特征读取（`load_feature_shard`，绝不触碰 `label_vault/`）与监督读取（`load_supervision_shard`）；
   训练态调用 `load_supervision_shard(split="test", allow_test_labels=False)` 直接拒绝（01 §8 规则 2）。
3. `iter_world_minibatches`：按固定静态 batch 大小切分微批，尾批用 `pad_mask=False` 严格零填充（红线 3/5）。
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple, Union

import torch
from safetensors import safe_open
from safetensors.torch import load_file as load_safetensors

from world_contract import (
    CONTRACT_VERSION,
    ContractViolation,
    DomainSpec,
    EventChannelPolicy,
    EventStateBatch,
    SupervisionBundle,
    TaskSpec,
    TaskTarget,
    TrackC,
    TrackE,
    TrackS,
    load_entity_table,
    validate_batch,
    validate_bundle_manifest,
    validate_supervision,
)
from world_contract.bundle import BundleManifest, SplitManifest, task_spec_from_dict


@dataclass(frozen=True)
class RawEventRecord:
    """单用户单步内的单条原始事件记录，用于按通道策略打包进定长 TrackE。"""

    event_type: int
    sub_step_offset: float
    entity_ids: Tuple[int, ...]
    num_attrs: Tuple[float, ...] = ()
    attr_valid: Tuple[bool, ...] = ()
    is_passive: bool = False
    ext_emb: Optional[Tuple[float, ...]] = None
    entity_state: Optional[Tuple[float, ...]] = None
    entity_state_valid: Optional[Tuple[bool, ...]] = None
    event_delta_t: float = 0.0


def pack_step_events(
    events: Sequence[RawEventRecord],
    *,
    max_events: int,
    policies: Sequence[EventChannelPolicy] = (),
) -> List[RawEventRecord]:
    """按 WM-Contract v1 通道优先级、被动曝光去重与配额上限打包单步事件，返回按时间有序的定长列表（<= max_events）。

    规则：
    1. 未声明策略的 event_type 默认按 `priority=100`、无配额上限、非被动去重处理；
    2. 开启 `dedup_passive=True` 且 `is_passive=True` 的事件，在同一 `(event_type, entity_ids)` 下仅保留首条（按时间升序）；
    3. 每个通道先按 `priority` 升序（数值越小越优先）、同通道内按时间倒序保留最近 `max_quota` 条（确保不截断最新行为）；
    4. 全局总条数超 `max_events` 时优先保留高优先级（小 `priority`）事件，最终结果严格按 `sub_step_offset` 升序输出。
    """
    if max_events <= 0:
        raise ContractViolation(f"max_events 必须为正整数，实际为 {max_events}")

    policy_map: Dict[int, EventChannelPolicy] = {int(p.event_type_id): p for p in policies}

    # 先按时间升序稳定排列，确保 dedup_passive 语义确定
    chrono = sorted(enumerate(events), key=lambda kv: (float(kv[1].sub_step_offset), kv[0]))

    by_type: Dict[int, List[Tuple[int, RawEventRecord]]] = {}
    seen_passive: set[Tuple[int, Tuple[int, ...]]] = set()
    for orig_idx, ev in chrono:
        pol = policy_map.get(int(ev.event_type))
        if pol is not None and pol.dedup_passive and ev.is_passive:
            dedup_key = (int(ev.event_type), tuple(int(x) for x in ev.entity_ids))
            if dedup_key in seen_passive:
                continue
            seen_passive.add(dedup_key)
        by_type.setdefault(int(ev.event_type), []).append((orig_idx, ev))

    kept: List[Tuple[int, int, RawEventRecord]] = []
    for etype, items in by_type.items():
        pol = policy_map.get(etype)
        prio = int(pol.priority) if pol is not None else 100
        if pol is not None and pol.max_quota is not None:
            if pol.max_quota <= 0:
                items = []
            elif len(items) > pol.max_quota:
                items = items[-int(pol.max_quota) :]
        for orig_idx, ev in items:
            kept.append((prio, orig_idx, ev))

    # 全局截断：高优先级（小 prio）绝对优先；同优先级优先保留较新事件
    if len(kept) > max_events:
        kept.sort(key=lambda t: (t[0], -float(t[2].sub_step_offset), -t[1]))
        kept = kept[:max_events]

    # 输出前恢复步内因果时间升序
    kept.sort(key=lambda t: (float(t[2].sub_step_offset), t[1]))
    return [t[2] for t in kept]


class WorldBundleReader:
    """WM-Contract v1 只读 safetensors_v1 成品包读取器（红线 1/2/6 强制校验）。"""

    def __init__(
        self,
        bundle_root: Union[str, Path],
        *,
        verify_checksums: bool = True,
    ) -> None:
        self.root = Path(bundle_root)
        self.spec, self.manifest = validate_bundle_manifest(self.root, verify_checksums=verify_checksums)
        self._splits: Dict[str, SplitManifest] = {sp.split: sp for sp in self.manifest.splits}

    @property
    def contract_version(self) -> str:
        return CONTRACT_VERSION

    @property
    def splits(self) -> Tuple[str, ...]:
        return tuple(self._splits.keys())

    def split_manifest(self, split: str) -> SplitManifest:
        if split not in self._splits:
            raise ContractViolation(f"成品包 {self.spec.domain_id} 不存在 split={split}（可选：{list(self._splits)}）")
        return self._splits[split]

    def load_entity_tables(self) -> Dict[str, torch.Tensor]:
        """加载 manifest 登记的全部共享实体嵌入表，返回 `{slot_id: Tensor[V, D]}`。"""
        tables: Dict[str, torch.Tensor] = {}
        for entry in self.manifest.entity_tables:
            emb, _ = load_entity_table(self.root, entry.slot_id)
            tables[entry.slot_id] = emb
        return tables

    def load_entity_state_tables(self) -> Dict[str, torch.Tensor]:
        """加载 manifest 登记的全部因果动态实体供给状态表，返回 `{slot_id: Tensor[V, T, D_state]}`。"""
        tables: Dict[str, torch.Tensor] = {}
        for entry in self.manifest.entity_state_tables:
            path = self.root / entry.file.rel_path
            if not path.exists():
                raise ContractViolation(f"entity_state_table 文件缺失: {path}")
            raw = load_safetensors(str(path))
            if "states" not in raw:
                raise ContractViolation(f"entity_state_table 缺少 states 张量: {path}")
            states = raw["states"]
            expected = (int(entry.num_entities), int(entry.num_steps), int(entry.state_dim))
            if tuple(states.shape) != expected:
                raise ContractViolation(
                    f"entity_state_table {entry.slot_id} 形状 {tuple(states.shape)} 与 manifest 声明 {expected} 不符"
                )
            tables[entry.slot_id] = states
        return tables

    def load_feature_shard(
        self,
        split: str,
        shard_index: int,
        *,
        validate: bool = True,
    ) -> Tuple[EventStateBatch, List[str]]:
        """只读取 `features/<split>/` 特征分片与用户 ID 列表，物理上绝不触碰 `label_vault/`（01 §9）。"""
        sp = self.split_manifest(split)
        if shard_index < 0 or shard_index >= len(sp.feature_shards):
            raise ContractViolation(f"split={split} shard_index={shard_index} 越界（共 {len(sp.feature_shards)} 片）")

        feat_path = self.root / sp.feature_shards[shard_index].rel_path
        ids_path = self.root / sp.id_shards[shard_index].rel_path
        user_ids: List[str] = json.loads(ids_path.read_text(encoding="utf-8"))

        with safe_open(str(feat_path), framework="pt", device="cpu") as f:
            meta = f.metadata() or {}
            tensors = {k: f.get_tensor(k) for k in f.keys()}

        n_users = len(user_ids)
        track_s: Optional[TrackS] = None
        if "track_s.numeric" in tensors:
            track_s = TrackS(
                numeric=tensors["track_s.numeric"],
                numeric_valid=tensors["track_s.numeric_valid"].bool(),
                sub_step_present=tensors["track_s.sub_step_present"].bool(),
                categorical=tensors.get("track_s.categorical"),
                hist_labels=tensors.get("track_s.hist_labels"),
                hist_label_valid=(
                    tensors["track_s.hist_label_valid"].bool() if "track_s.hist_label_valid" in tensors else None
                ),
            )

        track_e: Optional[TrackE] = None
        if "track_e.event_mask" in tensors:
            ext_cutoff: Optional[Union[int, torch.Tensor]] = None
            if "track_e.ext_emb_cutoff" in tensors:
                ext_cutoff = tensors["track_e.ext_emb_cutoff"].long()
            elif "ext_emb_cutoff" in meta:
                ext_cutoff = int(meta["ext_emb_cutoff"])
            track_e = TrackE(
                event_mask=tensors["track_e.event_mask"].bool(),
                event_type=tensors["track_e.event_type"].long(),
                sub_step_offset=tensors["track_e.sub_step_offset"],
                entity_ids=tensors["track_e.entity_ids"].long(),
                num_attrs=tensors["track_e.num_attrs"],
                attr_valid=tensors["track_e.attr_valid"].bool(),
                is_passive=tensors["track_e.is_passive"].bool(),
                passive_observed=(
                    tensors["track_e.passive_observed"].bool() if "track_e.passive_observed" in tensors else None
                ),
                ext_emb=tensors.get("track_e.ext_emb"),
                ext_emb_cutoff=ext_cutoff,
                entity_state=tensors.get("track_e.entity_state"),
                entity_state_valid=(
                    tensors["track_e.entity_state_valid"].bool() if "track_e.entity_state_valid" in tensors else None
                ),
                event_delta_t=tensors.get("track_e.event_delta_t"),
            )

        track_c: Optional[TrackC] = None
        if any(k.startswith("track_c.") for k in tensors):
            track_c = TrackC(
                context_num=tensors.get("track_c.context_num"),
                context_valid=(
                    tensors["track_c.context_valid"].bool() if "track_c.context_valid" in tensors else None
                ),
                context_cat=tensors.get("track_c.context_cat"),
            )

        batch = EventStateBatch(
            domain_id=self.spec.domain_id,
            anchor_step=tensors["anchor_step"].long(),
            step_ids=tensors["step_ids"].long(),
            step_delta_t=tensors["step_delta_t"],
            step_present=tensors["step_present"].bool(),
            pad_mask=torch.ones(n_users, dtype=torch.bool),
            spec=self.spec,
            track_s=track_s,
            track_e=track_e,
            track_c=track_c,
        )
        if validate:
            validate_batch(batch)
        return batch, user_ids

    def load_supervision_shard(
        self,
        split: str,
        shard_index: int,
        *,
        feature_batch: Optional[EventStateBatch] = None,
        allow_test_labels: bool = False,
        task_names: Optional[Sequence[str]] = None,
    ) -> SupervisionBundle:
        """读取 `label_vault/<split>/` 监督分片。

        红线守卫（01 §8 规则 2）：默认严禁读取 `split == "test"` 标签；
        仅只读独立评测流程可显式传 `allow_test_labels=True`。
        """
        if split == "test" and not allow_test_labels:
            raise ContractViolation(
                "01 §8 规则 2 / 红线 2 违规：训练与研发流程禁止读取 split='test' 标签分片"
            )
        sp = self.split_manifest(split)
        if not sp.task_names or sp.tasks_spec_file is None:
            raise ContractViolation(f"split={split} 未登记监督任务，无法读取 label_vault")
        if shard_index < 0 or shard_index >= len(sp.feature_shards):
            raise ContractViolation(f"split={split} shard_index={shard_index} 越界")

        tasks_path = self.root / sp.tasks_spec_file.rel_path
        all_specs: Dict[str, TaskSpec] = {
            ts.name: ts for ts in (task_spec_from_dict(x) for x in json.loads(tasks_path.read_text(encoding="utf-8")))
        }
        wanted = list(sp.task_names) if task_names is None else [str(t) for t in task_names]
        stem = Path(sp.feature_shards[shard_index].rel_path).stem

        anchor_ref: Optional[torch.Tensor] = None
        targets: List[TaskTarget] = []
        for tname in wanted:
            if tname not in all_specs:
                raise ContractViolation(f"split={split} 中不存在任务 {tname}")
            lpath = self.root / "label_vault" / split / tname / f"{stem}.safetensors"
            if not lpath.exists():
                raise ContractViolation(f"缺少监督标签分片: {lpath}")
            raw = load_safetensors(str(lpath))
            anc = raw["anchor_step"].long()
            if anchor_ref is None:
                anchor_ref = anc
            elif not torch.equal(anchor_ref, anc):
                raise ContractViolation(f"任务 {tname} 的 anchor_step 与同分片其余任务不一致")
            targets.append(
                TaskTarget(
                    spec=all_specs[tname],
                    values=raw["values"],
                    valid_mask=raw["valid_mask"].bool(),
                    candidate_entity_ids=raw.get("candidate_entity_ids"),
                    candidate_ext_emb=raw.get("candidate_ext_emb"),
                    treatment_arm=raw["treatment_arm"].long() if "treatment_arm" in raw else None,
                    label_start=raw["label_start"].long() if "label_start" in raw else None,
                    label_end=raw["label_end"].long() if "label_end" in raw else None,
                    available_at=raw["available_at"].long() if "available_at" in raw else None,
                )
            )

        assert anchor_ref is not None
        sup = SupervisionBundle(anchor_step=anchor_ref, tasks=tuple(targets))
        if feature_batch is not None:
            validate_supervision(feature_batch, sup)
        return sup


def _pad_tensor_batch(t: torch.Tensor, pad_n: int, fill_value: Union[int, float, bool] = 0) -> torch.Tensor:
    if pad_n <= 0:
        return t
    pad_shape = (pad_n,) + tuple(t.shape[1:])
    pad = torch.full(pad_shape, fill_value, dtype=t.dtype, device=t.device)
    return torch.cat([t, pad], dim=0)


def pad_event_state_batch(batch: EventStateBatch, target_batch_size: int) -> EventStateBatch:
    """将尾批静态补齐至 `target_batch_size`，补位用户 `pad_mask=False` 且全部有效位严格清零（红线 3/5）。"""
    cur = batch.batch_size
    if cur == target_batch_size:
        return batch
    if cur > target_batch_size:
        raise ContractViolation(f"当前 batch_size ({cur}) 大于目标静态大小 ({target_batch_size})")
    pad_n = target_batch_size - cur

    # 补位用户的 step_ids 沿用首用户因果步序列以保持单调且 <= anchor_step，step_present 全 False
    step_ids_pad = batch.step_ids[:1].expand(pad_n, -1).clone()
    anchor_pad = batch.anchor_step[:1].expand(pad_n).clone()
    step_dt_pad = torch.ones((pad_n, batch.num_steps), dtype=batch.step_delta_t.dtype, device=batch.step_delta_t.device)

    ts = batch.track_s
    if ts is not None:
        cat_padded = None
        if ts.categorical is not None:
            # 离散缺失槽填 n_values（合法哨兵）
            cat_fill = torch.tensor(
                [int(c.n_values) for c in batch.spec.categorical_cols],
                dtype=ts.categorical.dtype,
                device=ts.categorical.device,
            ).view(1, 1, 1, -1).expand(pad_n, batch.num_steps, ts.sub_steps, -1)
            cat_padded = torch.cat([ts.categorical, cat_fill], dim=0)
        ts = TrackS(
            numeric=_pad_tensor_batch(ts.numeric, pad_n, 0.0),
            numeric_valid=_pad_tensor_batch(ts.numeric_valid, pad_n, False),
            sub_step_present=_pad_tensor_batch(ts.sub_step_present, pad_n, False),
            categorical=cat_padded,
            hist_labels=None if ts.hist_labels is None else _pad_tensor_batch(ts.hist_labels, pad_n, 0.0),
            hist_label_valid=None if ts.hist_label_valid is None else _pad_tensor_batch(ts.hist_label_valid, pad_n, False),
        )

    te = batch.track_e
    if te is not None:
        cutoff = te.ext_emb_cutoff
        if isinstance(cutoff, torch.Tensor):
            cutoff = torch.cat([cutoff, cutoff[:1].expand(pad_n).clone()], dim=0)
        te = TrackE(
            event_mask=_pad_tensor_batch(te.event_mask, pad_n, False),
            event_type=_pad_tensor_batch(te.event_type, pad_n, 0),
            sub_step_offset=_pad_tensor_batch(te.sub_step_offset, pad_n, 0.0),
            entity_ids=_pad_tensor_batch(te.entity_ids, pad_n, 0),
            num_attrs=_pad_tensor_batch(te.num_attrs, pad_n, 0.0),
            attr_valid=_pad_tensor_batch(te.attr_valid, pad_n, False),
            is_passive=_pad_tensor_batch(te.is_passive, pad_n, False),
            passive_observed=None if te.passive_observed is None else _pad_tensor_batch(te.passive_observed, pad_n, False),
            ext_emb=None if te.ext_emb is None else _pad_tensor_batch(te.ext_emb, pad_n, 0.0),
            ext_emb_cutoff=cutoff,
            entity_state=None if te.entity_state is None else _pad_tensor_batch(te.entity_state, pad_n, 0.0),
            entity_state_valid=None if te.entity_state_valid is None else _pad_tensor_batch(te.entity_state_valid, pad_n, False),
            event_delta_t=None if te.event_delta_t is None else _pad_tensor_batch(te.event_delta_t, pad_n, 0.0),
        )

    tc = batch.track_c
    if tc is not None:
        ccat = None
        if tc.context_cat is not None:
            ccat_fill = torch.tensor(
                [int(c.n_values) for c in batch.spec.context_cat_cols],
                dtype=tc.context_cat.dtype,
                device=tc.context_cat.device,
            ).view(1, 1, -1).expand(pad_n, tc.context_cat.shape[1], -1)
            ccat = torch.cat([tc.context_cat, ccat_fill], dim=0)
        tc = TrackC(
            context_num=None if tc.context_num is None else _pad_tensor_batch(tc.context_num, pad_n, 0.0),
            context_valid=None if tc.context_valid is None else _pad_tensor_batch(tc.context_valid, pad_n, False),
            context_cat=ccat,
        )

    return EventStateBatch(
        domain_id=batch.domain_id,
        anchor_step=torch.cat([batch.anchor_step, anchor_pad], dim=0),
        step_ids=torch.cat([batch.step_ids, step_ids_pad], dim=0),
        step_delta_t=torch.cat([batch.step_delta_t, step_dt_pad], dim=0),
        step_present=_pad_tensor_batch(batch.step_present, pad_n, False),
        pad_mask=_pad_tensor_batch(batch.pad_mask, pad_n, False),
        spec=batch.spec,
        track_s=ts,
        track_e=te,
        track_c=tc,
    )


def pad_supervision_bundle(sup: SupervisionBundle, target_batch_size: int) -> SupervisionBundle:
    """将监督包尾批静态补齐至 `target_batch_size`，补位用户 `valid_mask` 恒为 False（红线 3）。"""
    cur = int(sup.anchor_step.shape[0])
    if cur == target_batch_size:
        return sup
    if cur > target_batch_size:
        raise ContractViolation(f"监督包 batch_size ({cur}) 大于目标静态大小 ({target_batch_size})")
    pad_n = target_batch_size - cur
    anc_pad = sup.anchor_step[:1].expand(pad_n).clone()
    padded_tasks: List[TaskTarget] = []
    for tgt in sup.tasks:
        padded_tasks.append(
            TaskTarget(
                spec=tgt.spec,
                values=_pad_tensor_batch(tgt.values, pad_n, 0),
                valid_mask=_pad_tensor_batch(tgt.valid_mask, pad_n, False),
                candidate_entity_ids=(
                    None if tgt.candidate_entity_ids is None else _pad_tensor_batch(tgt.candidate_entity_ids, pad_n, 0)
                ),
                candidate_ext_emb=(
                    None if tgt.candidate_ext_emb is None else _pad_tensor_batch(tgt.candidate_ext_emb, pad_n, 0.0)
                ),
                treatment_arm=None if tgt.treatment_arm is None else _pad_tensor_batch(tgt.treatment_arm, pad_n, 0),
                label_start=None if tgt.label_start is None else _pad_tensor_batch(tgt.label_start, pad_n, 0),
                label_end=None if tgt.label_end is None else _pad_tensor_batch(tgt.label_end, pad_n, 0),
                available_at=None if tgt.available_at is None else _pad_tensor_batch(tgt.available_at, pad_n, 0),
            )
        )
    return SupervisionBundle(
        anchor_step=torch.cat([sup.anchor_step, anc_pad], dim=0),
        tasks=tuple(padded_tasks),
    )


def iter_world_minibatches(
    batch: EventStateBatch,
    batch_size: int,
    *,
    supervision: Optional[SupervisionBundle] = None,
    pad_last: bool = True,
) -> Iterator[Tuple[EventStateBatch, Optional[SupervisionBundle]]]:
    """按固定静态 `batch_size` 切片迭代微批（可选补齐尾批，昇腾 NPU 静态图编译友好）。"""
    if batch_size <= 0:
        raise ContractViolation(f"batch_size 必须为正整数，实际为 {batch_size}")
    n = batch.batch_size
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        sub_b = batch.slice_users(start, end)
        sub_s: Optional[SupervisionBundle] = None
        if supervision is not None:
            sub_s = SupervisionBundle(
                anchor_step=supervision.anchor_step[start:end],
                tasks=tuple(
                    TaskTarget(
                        spec=t.spec,
                        values=t.values[start:end],
                        valid_mask=t.valid_mask[start:end],
                        candidate_entity_ids=None if t.candidate_entity_ids is None else t.candidate_entity_ids[start:end],
                        candidate_ext_emb=None if t.candidate_ext_emb is None else t.candidate_ext_emb[start:end],
                        treatment_arm=None if t.treatment_arm is None else t.treatment_arm[start:end],
                        label_start=None if t.label_start is None else t.label_start[start:end],
                        label_end=None if t.label_end is None else t.label_end[start:end],
                        available_at=None if t.available_at is None else t.available_at[start:end],
                    )
                    for t in supervision.tasks
                ),
            )
        if pad_last and sub_b.batch_size < batch_size:
            sub_b = pad_event_state_batch(sub_b, batch_size)
            if sub_s is not None:
                sub_s = pad_supervision_bundle(sub_s, batch_size)
        yield sub_b, sub_s
