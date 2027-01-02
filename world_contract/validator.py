#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
WM-Contract v1 严格校验器。任何违规直接抛出 ContractViolation，不做静默修补。

性能约定：校验操作应在数据构建期、CPU 侧 DataLoader 或单元测试/首步探针调用，
不在昇腾 NPU/GPU 常规训练微批前向内逐 step 执行，避免设备到宿主同步停顿。
"""
from __future__ import annotations

from typing import Callable, Optional

import torch

from .schema import (
    CONTRACT_VERSION,
    FORBIDDEN_BATCH_ATTRS,
    VALID_ABSENCE_MODES,
    VALID_BACKFILL_ACTIONS,
    VALID_COLUMN_KINDS,
    VALID_DECISION_MODES,
    VALID_EMBEDDING_PROVENANCE,
    VALID_ENTITY_MODES,
    VALID_EXPOSURE_OBSERVABILITY,
    VALID_LABEL_ORIGINS,
    VALID_NEGATIVES,
    VALID_STEP_UNITS,
    VALID_TASK_TYPES,
    VALID_TRANSFER_SCOPES,
    VALID_TRANSFORMS,
    ColumnSpec,
    DomainSpec,
    EventStateBatch,
    SeamTensor,
    SupervisionBundle,
    TaskSpec,
    TrackC,
    TrackE,
    TrackS,
)


class ContractViolation(ValueError):
    """契约红线违规异常。"""


def _check(cond: bool, message: str) -> None:
    if not cond:
        raise ContractViolation(message)


def _check_finite(tensor: torch.Tensor, name: str) -> None:
    _check(bool(torch.isfinite(tensor).all().item()), f"红线 5 违规：{name} 包含 NaN 或 Inf")


def _validate_column(col: ColumnSpec, expected_kind: Optional[str] = None) -> None:
    _check(bool(col.col_id), "列 col_id 不能为空")
    _check(col.kind in VALID_COLUMN_KINDS, f"不支持的列类型 kind={col.kind}")
    if expected_kind is not None:
        _check(col.kind == expected_kind, f"列 {col.col_id} 期望 kind={expected_kind}，实际 {col.kind}")
    _check(col.transfer_scope in VALID_TRANSFER_SCOPES, f"列 {col.col_id} transfer_scope 非法: {col.transfer_scope}")
    if col.kind == "numeric":
        _check(col.transform in VALID_TRANSFORMS, f"数值列 {col.col_id} transform 非法: {col.transform}")
    elif col.kind == "enum":
        _check(col.n_values > 0, f"枚举列 {col.col_id} 必须指定 n_values > 0")
    elif col.kind == "hist_label":
        _check(col.window > 0, f"历史标签列 {col.col_id} 必须指定 window > 0")
        _check(col.reveal_lag >= col.window, f"红线 1 违规：历史标签 {col.col_id} reveal_lag < window")
        _check(col.negatives in VALID_NEGATIVES, f"历史标签列 {col.col_id} negatives 非法: {col.negatives}")


def validate_task_spec(spec: TaskSpec) -> None:
    _check(bool(spec.name), "TaskSpec.name 不能为空")
    _check(spec.task_type in VALID_TASK_TYPES, f"不支持的 task_type: {spec.task_type}")
    _check(spec.transfer_scope in VALID_TRANSFER_SCOPES, f"任务 {spec.name} transfer_scope 非法: {spec.transfer_scope}")
    _check(spec.decision_mode in VALID_DECISION_MODES, f"任务 {spec.name} decision_mode 非法: {spec.decision_mode}")
    _check(spec.label_origin in VALID_LABEL_ORIGINS, f"任务 {spec.name} label_origin 非法: {spec.label_origin}")
    _check(
        spec.label_start_offset >= 1,
        f"红线 1 违规：任务 {spec.name} label_start_offset ({spec.label_start_offset}) 必须 >= 1",
    )
    _check(
        spec.label_end_offset >= spec.label_start_offset,
        f"任务 {spec.name} label_end_offset ({spec.label_end_offset}) < label_start_offset ({spec.label_start_offset})",
    )
    _check(
        spec.reveal_lag >= spec.label_end_offset,
        f"红线 1 违规：任务 {spec.name} reveal_lag ({spec.reveal_lag}) < label_end_offset ({spec.label_end_offset})",
    )
    if spec.task_type == "multiclass":
        _check(spec.num_classes >= 3, f"multiclass 任务 {spec.name} num_classes 必须 >= 3")
    if spec.task_type == "continuous_dist":
        _check(spec.horizon >= 1 and spec.output_dim >= 1, f"continuous_dist 任务 {spec.name} horizon/output_dim 必须 >= 1")
    if spec.task_type == "uplift":
        _check(spec.output_dim >= 2, f"uplift 任务 {spec.name} output_dim 必须 >= 2（至少含对照组与 1 个作用组）")
    seen_keys = set()
    for k, v in spec.task_factors:
        _check(bool(k) and bool(v), f"任务 {spec.name} task_factors 键值不能为空")
        _check(k not in seen_keys, f"任务 {spec.name} task_factors 键重复: {k}")
        seen_keys.add(k)


def validate_domain_spec(spec: DomainSpec) -> None:
    _check(spec.contract_version == CONTRACT_VERSION, f"contract_version 不匹配: {spec.contract_version}")
    _check(bool(spec.domain_id), "domain_id 不能为空")
    _check(spec.step_unit in VALID_STEP_UNITS, f"step_unit 非法: {spec.step_unit}")
    _check(
        spec.exposure_observability in VALID_EXPOSURE_OBSERVABILITY,
        f"exposure_observability 非法: {spec.exposure_observability}",
    )

    seen_ids = set()
    for col in spec.numeric_cols:
        _validate_column(col, expected_kind="numeric")
        _check(col.col_id not in seen_ids, f"重复列 ID: {col.col_id}")
        seen_ids.add(col.col_id)
    for col in spec.categorical_cols:
        _validate_column(col, expected_kind="enum")
        _check(col.col_id not in seen_ids, f"重复列 ID: {col.col_id}")
        seen_ids.add(col.col_id)
    for col in spec.hist_label_cols:
        _validate_column(col, expected_kind="hist_label")
        _check(col.col_id not in seen_ids, f"重复列 ID: {col.col_id}")
        seen_ids.add(col.col_id)
    for col in spec.event_attr_cols:
        _validate_column(col, expected_kind="numeric")
    for col in spec.context_num_cols:
        _validate_column(col, expected_kind="numeric")
    for col in spec.context_cat_cols:
        _validate_column(col, expected_kind="enum")

    for slot in spec.entity_slots:
        _check(bool(slot.slot_id), "entity slot_id 不能为空")
        _check(slot.mode in VALID_ENTITY_MODES, f"实体槽 {slot.slot_id} mode 非法: {slot.mode}")
        _check(slot.provenance in VALID_EMBEDDING_PROVENANCE, f"实体槽 {slot.slot_id} provenance 非法: {slot.provenance}")
        _check(slot.transfer_scope in VALID_TRANSFER_SCOPES, f"实体槽 {slot.slot_id} transfer_scope 非法")
        if slot.mode in ("id", "hash_rq"):
            _check(slot.vocab_size > 0, f"实体槽 {slot.slot_id} ({slot.mode}) 必须指定 vocab_size > 0")
        if slot.mode == "hash_rq":
            _check(slot.num_hashes >= 1, f"实体槽 {slot.slot_id} hash_rq 必须指定 num_hashes >= 1")
        if slot.ext_emb_dim < 0:
            raise ContractViolation(f"实体槽 {slot.slot_id} ext_emb_dim 不能为负")

    _check(spec.event_ext_emb_dim >= 0, "event_ext_emb_dim 不能为负")
    _check(spec.event_entity_state_dim >= 0, "event_entity_state_dim 不能为负")
    seen_channels = set()
    for pol in spec.event_channel_policies:
        _check(pol.event_type_id >= 1, f"事件通道 ID 必须 >= 1（0 保留给 padding），收到 {pol.event_type_id}")
        _check(pol.event_type_id not in seen_channels, f"重复的事件通道策略: {pol.event_type_id}")
        seen_channels.add(pol.event_type_id)
        if pol.max_quota is not None:
            _check(pol.max_quota >= 0, f"通道 {pol.event_type_id} max_quota 不能为负")
        if pol.is_passive and spec.exposure_observability == "none":
            raise ContractViolation(
                f"环境可见度冲突：通道 {pol.event_type_id} 声明 is_passive=True，"
                "但 DomainSpec.exposure_observability='none'"
            )

    for bf in spec.backfilled:
        _check(bf.action in VALID_BACKFILL_ACTIONS, f"回填审计 action 非法: {bf.action}")
        if bf.action == "lagged":
            _check(bf.lag_steps >= 1, "回填列 action=lagged 必须记录 lag_steps >= 1")
    for fcol in spec.forbidden_source_cols:
        _check(bool(str(fcol).strip()), "forbidden_source_cols 中存在空列名")


def _validate_track_s(
    track_s: TrackS,
    batch: EventStateBatch,
    *,
    check_finite: bool,
) -> None:
    B, T = batch.batch_size, batch.num_steps
    spec = batch.spec
    _check(track_s.numeric.ndim == 4, f"TrackS.numeric 必须为 4D [B, T, L_sub, F_num]，实际 {track_s.numeric.shape}")
    _check(track_s.numeric.shape[0] == B and track_s.numeric.shape[1] == T, "TrackS.numeric 与批 [B, T] 不一致")
    L_sub, F_num = track_s.numeric.shape[2], track_s.numeric.shape[3]
    _check(L_sub >= 1, "TrackS L_sub 必须 >= 1")
    _check(F_num == len(spec.numeric_cols), f"TrackS.numeric 列数 {F_num} 与 spec.numeric_cols ({len(spec.numeric_cols)}) 不符")
    _check(track_s.numeric_valid.shape == track_s.numeric.shape and track_s.numeric_valid.dtype == torch.bool,
           "TrackS.numeric_valid 必须为同形 bool 张量")
    _check(track_s.sub_step_present.shape == (B, T, L_sub) and track_s.sub_step_present.dtype == torch.bool,
           "TrackS.sub_step_present 必须为 [B, T, L_sub] bool 张量")

    if check_finite:
        _check_finite(track_s.numeric, "TrackS.numeric")

    step_valid = batch.step_valid
    invalid_sub = track_s.sub_step_present & (~step_valid.unsqueeze(-1))
    _check(not bool(invalid_sub.any().item()), "红线 3 违规：step_valid=False 的步存在 sub_step_present=True")
    invalid_cell = track_s.numeric_valid & (~track_s.sub_step_present.unsqueeze(-1))
    _check(not bool(invalid_cell.any().item()), "红线 3 违规：sub_step_present=False 的子步存在 numeric_valid=True")
    missing_vals = track_s.numeric.masked_select(~track_s.numeric_valid)
    if missing_vals.numel() > 0:
        _check(bool((missing_vals == 0).all().item()), "红线 3 违规：numeric_valid=False 的位置必须置为 0.0")

    if track_s.categorical is not None:
        _check(track_s.categorical.ndim == 4 and track_s.categorical.shape[:3] == (B, T, L_sub),
               "TrackS.categorical 形状必须为 [B, T, L_sub, F_cat]")
        _check(track_s.categorical.dtype in (torch.int64, torch.int32, torch.int16), "TrackS.categorical 必须为整数张量")
        _check(track_s.categorical.shape[3] == len(spec.categorical_cols), "TrackS.categorical 列数与 spec 不符")
        for idx, col in enumerate(spec.categorical_cols):
            vals = track_s.categorical[..., idx]
            _check(bool(((vals >= 0) & (vals <= col.n_values)).all().item()),
                   f"枚举列 {col.col_id} 取值超出 [0, {col.n_values}]")
            absent_vals = vals.masked_select(~track_s.sub_step_present)
            if absent_vals.numel() > 0:
                _check(bool((absent_vals == col.n_values).all().item()),
                       f"红线 3 违规：枚举列 {col.col_id} 在缺席子步必须填保留编码 n_values={col.n_values}")
    else:
        _check(len(spec.categorical_cols) == 0, "spec 声明了 categorical_cols 但 TrackS.categorical 为 None")

    if track_s.hist_labels is not None or track_s.hist_label_valid is not None:
        _check(track_s.hist_labels is not None and track_s.hist_label_valid is not None,
               "TrackS.hist_labels 与 hist_label_valid 必须成对提供")
        F_hist = len(spec.hist_label_cols)
        _check(track_s.hist_labels.shape == (B, T, F_hist), "TrackS.hist_labels 形状与 spec.hist_label_cols 不符")
        _check(track_s.hist_label_valid.shape == (B, T, F_hist) and track_s.hist_label_valid.dtype == torch.bool,
               "TrackS.hist_label_valid 必须为同形 bool 张量")
        if check_finite:
            _check_finite(track_s.hist_labels, "TrackS.hist_labels")
        valid_vals = track_s.hist_labels.masked_select(track_s.hist_label_valid)
        if valid_vals.numel() > 0:
            _check(bool(((valid_vals == 0) | (valid_vals == 1)).all().item()), "历史标签有效值只能为 0 或 1")
        anchor_col = batch.anchor_step.unsqueeze(1)
        for idx, col in enumerate(spec.hist_label_cols):
            unrevealed = (batch.step_ids + col.reveal_lag) > anchor_col
            leaked = track_s.hist_label_valid[..., idx] & unrevealed
            _check(not bool(leaked.any().item()),
                   f"红线 1 违规：历史标签 {col.col_id} 在 step_id + reveal_lag > anchor_step 时未遮蔽")
    else:
        _check(len(spec.hist_label_cols) == 0, "spec 声明了 hist_label_cols 但 TrackS.hist_labels 为 None")


def _validate_cutoff(cutoff, batch: EventStateBatch, name: str) -> None:
    B = batch.batch_size
    real_anchors = batch.anchor_step.masked_select(batch.pad_mask)
    if real_anchors.numel() == 0:
        return
    if isinstance(cutoff, torch.Tensor):
        _check(cutoff.shape == (B,), f"{name} 张量形状必须为 [B]")
        real_cutoffs = cutoff.masked_select(batch.pad_mask)
        _check(bool((real_cutoffs <= real_anchors).all().item()),
               f"红线 1 违规：存在样本 {name} > anchor_step")
    else:
        _check(bool((int(cutoff) <= real_anchors).all().item()),
               f"红线 1 违规：{name} ({cutoff}) > anchor_step")


def _validate_track_e(
    track_e: TrackE,
    batch: EventStateBatch,
    *,
    check_finite: bool,
) -> None:
    B, T = batch.batch_size, batch.num_steps
    spec = batch.spec
    _check(track_e.event_mask.ndim == 3 and track_e.event_mask.shape[:2] == (B, T)
           and track_e.event_mask.dtype == torch.bool, "TrackE.event_mask 必须为 [B, T, M] bool 张量")
    M = track_e.max_events_per_step
    _check(M >= 1, "TrackE max_events_per_step 必须 >= 1")
    _check(track_e.event_type.shape == (B, T, M) and track_e.event_type.dtype in (torch.int64, torch.int32),
           "TrackE.event_type 必须为 [B, T, M] 整数张量")
    _check(track_e.sub_step_offset.shape == (B, T, M), "TrackE.sub_step_offset 必须为 [B, T, M]")
    _check(track_e.entity_ids.ndim == 4 and track_e.entity_ids.shape[:3] == (B, T, M),
           "TrackE.entity_ids 必须为 [B, T, M, E_slots]")
    _check(track_e.entity_ids.shape[3] == len(spec.entity_slots), "TrackE.entity_ids 槽数与 spec.entity_slots 不符")
    _check(track_e.num_attrs.ndim == 4 and track_e.num_attrs.shape[:3] == (B, T, M),
           "TrackE.num_attrs 必须为 [B, T, M, F_e]")
    _check(track_e.num_attrs.shape[3] == len(spec.event_attr_cols), "TrackE.num_attrs 列数与 spec.event_attr_cols 不符")
    _check(track_e.attr_valid.shape == track_e.num_attrs.shape and track_e.attr_valid.dtype == torch.bool,
           "TrackE.attr_valid 必须与 num_attrs 同形且为 bool")
    _check(track_e.is_passive.shape == (B, T, M) and track_e.is_passive.dtype == torch.bool,
           "TrackE.is_passive 必须为 [B, T, M] bool 张量")

    if check_finite:
        _check_finite(track_e.sub_step_offset, "TrackE.sub_step_offset")
        _check_finite(track_e.num_attrs, "TrackE.num_attrs")

    step_valid = batch.step_valid
    _check(not bool((track_e.event_mask & (~step_valid.unsqueeze(-1))).any().item()),
           "红线 3 违规：step_valid=False 的步存在有效事件")
    active_types = track_e.event_type.masked_select(track_e.event_mask)
    if active_types.numel() > 0:
        _check(bool((active_types >= 1).all().item()), "有效事件的 event_type 必须 >= 1（0 保留给 padding）")
    pad_types = track_e.event_type.masked_select(~track_e.event_mask)
    if pad_types.numel() > 0:
        _check(bool((pad_types == 0).all().item()), "padding 事件的 event_type 必须为 0")

    has_passive_ev = (track_e.event_mask & track_e.is_passive).any(dim=-1)
    if spec.exposure_observability == "none":
        _check(not bool(has_passive_ev.any().item()),
               "环境可见度冲突：DomainSpec.exposure_observability='none' 时不允许存在有效被动曝光事件")
    if track_e.passive_observed is not None:
        _check(track_e.passive_observed.shape == (B, T) and track_e.passive_observed.dtype == torch.bool,
               "TrackE.passive_observed 必须为 [B, T] bool 张量")
        _check(not bool((track_e.passive_observed & (~step_valid)).any().item()),
               "红线 3 违规：step_valid=False 的步存在 passive_observed=True")
        if spec.exposure_observability == "none":
            _check(not bool(track_e.passive_observed.any().item()),
                   "环境可见度冲突：DomainSpec.exposure_observability='none' 时 passive_observed 必须全为 False")
        _check(not bool((has_passive_ev & (~track_e.passive_observed)).any().item()),
               "环境可见度冲突：passive_observed=False 的步存在有效被动曝光事件")

    active_offsets = track_e.sub_step_offset.masked_select(track_e.event_mask)
    if active_offsets.numel() > 0:
        _check(bool(((active_offsets >= 0.0) & (active_offsets <= 1.0)).all().item()),
               "TrackE.sub_step_offset 必须在 [0.0, 1.0] 范围内")

    for idx, slot in enumerate(spec.entity_slots):
        ids = track_e.entity_ids[..., idx]
        _check(bool((ids >= 0).all().item()), f"实体槽 {slot.slot_id} ID 不能为负")
        if slot.mode == "id":
            _check(bool((ids < slot.vocab_size).all().item()),
                   f"实体槽 {slot.slot_id} ID 越界（要求 < {slot.vocab_size}）")

    for pol in spec.event_channel_policies:
        if pol.max_quota is not None:
            per_step_cnt = (track_e.event_mask & (track_e.event_type == pol.event_type_id)).sum(dim=-1)
            _check(bool((per_step_cnt <= pol.max_quota).all().item()),
                   f"通道 {pol.event_type_id} 单步事件数超过配额上限 max_quota={pol.max_quota}")

    has_table_ext_slot = any(s.mode == "ext_emb" for s in spec.entity_slots)
    if track_e.ext_emb is not None:
        _check(spec.event_ext_emb_dim > 0, "提供了 TrackE.ext_emb，但 spec.event_ext_emb_dim == 0")
        _check(track_e.ext_emb.shape == (B, T, M, spec.event_ext_emb_dim),
               f"TrackE.ext_emb 形状应为 {(B, T, M, spec.event_ext_emb_dim)}，实际 {tuple(track_e.ext_emb.shape)}")
        if check_finite:
            _check_finite(track_e.ext_emb, "TrackE.ext_emb")
        _check(track_e.ext_emb_cutoff is not None, "红线 1 违规：提供 TrackE.ext_emb 时必须声明 ext_emb_cutoff")
        _validate_cutoff(track_e.ext_emb_cutoff, batch, "TrackE.ext_emb_cutoff")
    else:
        if spec.event_ext_emb_dim > 0 and not has_table_ext_slot:
            raise ContractViolation(
                "spec.event_ext_emb_dim > 0 且无 mode='ext_emb' 共享查表槽位时，TrackE.ext_emb 不能为 None"
            )
        if track_e.ext_emb_cutoff is not None:
            _validate_cutoff(track_e.ext_emb_cutoff, batch, "TrackE.ext_emb_cutoff")

    if track_e.entity_state is not None or track_e.entity_state_valid is not None:
        _check(track_e.entity_state is not None and track_e.entity_state_valid is not None,
               "TrackE.entity_state 与 entity_state_valid 必须成对提供")
        _check(spec.event_entity_state_dim > 0,
               "提供了 TrackE.entity_state，但 spec.event_entity_state_dim == 0")
        _check(track_e.entity_state.shape == (B, T, M, spec.event_entity_state_dim),
               f"TrackE.entity_state 形状应为 {(B, T, M, spec.event_entity_state_dim)}")
        _check(track_e.entity_state_valid.shape == track_e.entity_state.shape
               and track_e.entity_state_valid.dtype == torch.bool,
               "TrackE.entity_state_valid 必须与 entity_state 同形且为 bool")
        if check_finite:
            _check_finite(track_e.entity_state, "TrackE.entity_state")
        invalid_st = track_e.entity_state_valid & (~track_e.event_mask.unsqueeze(-1))
        _check(not bool(invalid_st.any().item()), "红线 3 违规：padding 事件位置存在 entity_state_valid=True")
        missing_st = track_e.entity_state.masked_select(~track_e.entity_state_valid)
        if missing_st.numel() > 0:
            _check(bool((missing_st == 0).all().item()), "红线 3 违规：entity_state_valid=False 位置必须置 0.0")
    else:
        _check(spec.event_entity_state_dim == 0,
               "spec.event_entity_state_dim > 0 但 TrackE.entity_state 为 None")

    if track_e.event_delta_t is not None:
        _check(track_e.event_delta_t.shape == (B, T, M), "TrackE.event_delta_t 形状必须为 [B, T, M]")
        if check_finite:
            _check_finite(track_e.event_delta_t, "TrackE.event_delta_t")
        _check(bool((track_e.event_delta_t >= 0).all().item()), "TrackE.event_delta_t 不能为负")


def _validate_track_c(
    track_c: TrackC,
    batch: EventStateBatch,
    *,
    check_finite: bool,
) -> None:
    B, T = batch.batch_size, batch.num_steps
    spec = batch.spec
    real_anchors = batch.anchor_step.masked_select(batch.pad_mask)
    min_anchor = int(real_anchors.min().item()) if real_anchors.numel() > 0 else None

    if track_c.context_num is not None:
        _check(track_c.context_num.ndim == 3 and track_c.context_num.shape[0] == B
               and track_c.context_num.shape[1] in (1, T), "TrackC.context_num 必须为 [B, 1_or_T, F_c]")
        _check(track_c.context_num.shape[2] == len(spec.context_num_cols), "TrackC.context_num 列数与 spec 不符")
        _check(track_c.context_valid is not None and track_c.context_valid.shape == track_c.context_num.shape
               and track_c.context_valid.dtype == torch.bool, "TrackC.context_valid 必须同形且为 bool")
        if check_finite:
            _check_finite(track_c.context_num, "TrackC.context_num")
        for col in spec.context_num_cols:
            if col.available_at is not None and min_anchor is not None:
                _check(col.available_at <= min_anchor,
                       f"红线 1 违规：TrackC 连续列 {col.col_id} available_at={col.available_at} > min_anchor={min_anchor}")
    else:
        _check(len(spec.context_num_cols) == 0, "spec 声明了 context_num_cols 但 TrackC.context_num 为 None")

    if track_c.context_cat is not None:
        _check(track_c.context_cat.ndim == 3 and track_c.context_cat.shape[0] == B
               and track_c.context_cat.shape[1] in (1, T), "TrackC.context_cat 必须为 [B, 1_or_T, F_cc]")
        _check(track_c.context_cat.shape[2] == len(spec.context_cat_cols), "TrackC.context_cat 列数与 spec 不符")
        for idx, col in enumerate(spec.context_cat_cols):
            vals = track_c.context_cat[..., idx]
            _check(bool(((vals >= 0) & (vals <= col.n_values)).all().item()),
                   f"TrackC 枚举列 {col.col_id} 取值超出 [0, {col.n_values}]")
            if col.available_at is not None and min_anchor is not None:
                _check(col.available_at <= min_anchor,
                       f"红线 1 违规：TrackC 枚举列 {col.col_id} available_at={col.available_at} > min_anchor={min_anchor}")
    else:
        _check(len(spec.context_cat_cols) == 0, "spec 声明了 context_cat_cols 但 TrackC.context_cat 为 None")


def validate_batch(
    batch: EventStateBatch,
    *,
    require_tier: Optional[int] = None,
    check_finite: bool = True,
) -> None:
    """校验第 1 层 EventStateBatch 满足全部 6 条契约红线。"""
    for bad in FORBIDDEN_BATCH_ATTRS:
        _check(not hasattr(batch, bad), f"红线 2 违规：EventStateBatch 严禁挂载目标监督属性 '{bad}'")

    validate_domain_spec(batch.spec)
    _check(batch.domain_id == batch.spec.domain_id, "batch.domain_id 与 batch.spec.domain_id 不一致")
    _check(batch.pad_mask.ndim == 1 and batch.pad_mask.dtype == torch.bool, "pad_mask 必须为 1D bool [B]")
    B = batch.batch_size
    _check(B >= 1, "batch_size 必须 >= 1")
    _check(
        isinstance(batch.anchor_step, torch.Tensor)
        and batch.anchor_step.ndim == 1
        and batch.anchor_step.shape == (B,)
        and batch.anchor_step.dtype in (torch.int64, torch.int32),
        "anchor_step 必须为 1D 整数张量 [B]",
    )
    _check(batch.step_ids.ndim == 2 and batch.step_ids.shape[0] == B, "step_ids 必须为 2D [B, T]")
    T = batch.num_steps
    _check(T >= 1, "num_steps T 必须 >= 1")
    _check(batch.step_delta_t.shape == (B, T), "step_delta_t 必须为 [B, T]")
    _check(batch.step_present.shape == (B, T) and batch.step_present.dtype == torch.bool,
           "step_present 必须为 [B, T] bool 张量")
    if check_finite:
        _check_finite(batch.step_delta_t, "step_delta_t")
    _check(bool((batch.step_delta_t >= 0).all().item()), "step_delta_t 不能为负")

    pad_has_present = batch.step_present & (~batch.pad_mask.unsqueeze(1))
    _check(not bool(pad_has_present.any().item()), "红线 3 违规：pad_mask=False 的补位用户不得有 step_present=True")

    if T >= 2:
        diffs = batch.step_ids[:, 1:] - batch.step_ids[:, :-1]
        _check(bool((diffs > 0).all().item()), "step_ids 必须沿时间轴严格递增（物理时间从早到晚）")

    over_anchor = (batch.step_ids > batch.anchor_step.unsqueeze(1)) & batch.step_valid
    _check(not bool(over_anchor.any().item()), "红线 1 违规：存在样本的有效输入步 > anchor_step")

    _check(batch.track_s is not None or batch.track_e is not None,
           "Track S 与 Track E 不能同时为空（至少提供一条主行为轨）")

    if batch.track_s is not None:
        _validate_track_s(batch.track_s, batch, check_finite=check_finite)
    if batch.track_e is not None:
        _validate_track_e(batch.track_e, batch, check_finite=check_finite)
    if batch.track_c is not None:
        _validate_track_c(batch.track_c, batch, check_finite=check_finite)

    if require_tier is not None:
        _check(batch.tier >= require_tier, f"批层级 Tier-{batch.tier} 低于要求的 Tier-{require_tier}")


def validate_seam(
    seam: SeamTensor,
    *,
    expected_k: Optional[int] = None,
    expected_d: Optional[int] = None,
    expected_schema_fingerprint: Optional[str] = None,
    expected_stats_fingerprint: Optional[str] = None,
    check_finite: bool = True,
) -> None:
    """校验硬契约边界 SeamTensor（支持宏槽 + 可选 Event-Native Seam 与连续静默演化模式）。"""
    _check(seam.tokens.ndim == 4, f"SeamTensor.tokens 必须为 4D [B, T, K, d]，实际 {seam.tokens.shape}")
    B, T, K, d = seam.tokens.shape
    _check(K >= 1 and d >= 1, "SeamTensor K 和 d 必须 >= 1")
    _check(seam.state_slot_index == K - 1,
           f"The Seam 槽位契约违规：state_slot_index 必须固定为末槽 K-1={K - 1}，实际 {seam.state_slot_index}")
    _check(seam.absence_mode in VALID_ABSENCE_MODES, f"不支持的 absence_mode: {seam.absence_mode}")
    _check(seam.step_valid.shape == (B, T) and seam.step_valid.dtype == torch.bool, "step_valid 必须为 [B, T] bool")
    _check(seam.step_delta_t.shape == (B, T), "step_delta_t 必须为 [B, T]")
    _check(seam.pad_mask.shape == (B,) and seam.pad_mask.dtype == torch.bool, "pad_mask 必须为 [B] bool")
    _check(bool(seam.schema_fingerprint) and bool(seam.stats_fingerprint),
           "红线 6 违规：SeamTensor 必须携带非空 schema_fingerprint 与 stats_fingerprint")

    if expected_k is not None:
        _check(K == expected_k, f"SeamTensor 槽数 K={K} != 期望 {expected_k}")
    if expected_d is not None:
        _check(d == expected_d, f"SeamTensor 维度 d={d} != 期望 {expected_d}")
    if expected_schema_fingerprint is not None:
        _check(seam.schema_fingerprint == expected_schema_fingerprint, "红线 6 违规：schema_fingerprint 不匹配")
    if expected_stats_fingerprint is not None:
        _check(seam.stats_fingerprint == expected_stats_fingerprint, "红线 6 违规：stats_fingerprint 不匹配")

    if check_finite:
        _check_finite(seam.tokens, "SeamTensor.tokens")

    if seam.absence_mode == "zero_mask":
        invalid_tokens = seam.tokens.masked_select((~seam.step_valid).unsqueeze(-1).unsqueeze(-1))
        if invalid_tokens.numel() > 0:
            _check(bool((invalid_tokens == 0).all().item()), "The Seam 违规：zero_mask 模式下 step_valid=False 步必须严格清零")
    else:
        # continuous 模式下真实用户的缺席步可保留可学习静默演化表示，但补位用户（pad_mask=False）必须严格清零
        pad_tokens = seam.tokens.masked_select((~seam.pad_mask).view(B, 1, 1, 1))
        if pad_tokens.numel() > 0:
            _check(bool((pad_tokens == 0).all().item()), "The Seam 违规：pad_mask=False 补位用户的 tokens 必须严格清零")

    # 校验可选 Event-Native Seam
    if seam.event_tokens is not None or seam.event_valid is not None or seam.event_time is not None:
        _check(
            seam.event_tokens is not None and seam.event_valid is not None and seam.event_time is not None,
            "The Seam 违规：event_tokens / event_valid / event_time 必须成组提供",
        )
        _check(seam.event_tokens.ndim == 3 and seam.event_tokens.shape[0] == B and seam.event_tokens.shape[2] == d,
               f"SeamTensor.event_tokens 形状必须为 [B, L_e, {d}]，实际 {tuple(seam.event_tokens.shape)}")
        L_e = seam.event_tokens.shape[1]
        _check(seam.event_valid.shape == (B, L_e) and seam.event_valid.dtype == torch.bool,
               "SeamTensor.event_valid 必须为 [B, L_e] bool")
        _check(seam.event_time.shape == (B, L_e), "SeamTensor.event_time 必须为 [B, L_e]")
        if check_finite:
            _check_finite(seam.event_tokens, "SeamTensor.event_tokens")
            _check_finite(seam.event_time, "SeamTensor.event_time")
        pad_ev = seam.event_valid & (~seam.pad_mask.unsqueeze(1))
        _check(not bool(pad_ev.any().item()), "红线 3 违规：pad_mask=False 补位用户存在 event_valid=True")
        inv_ev_tok = seam.event_tokens.masked_select((~seam.event_valid).unsqueeze(-1))
        if inv_ev_tok.numel() > 0:
            _check(bool((inv_ev_tok == 0).all().item()), "The Seam 违规：event_valid=False 位置的 event_tokens 必须清零")


def validate_supervision(batch: EventStateBatch, bundle: SupervisionBundle) -> None:
    """校验与 EventStateBatch 物理隔离的 SupervisionBundle。"""
    B = batch.batch_size
    _check(
        isinstance(bundle.anchor_step, torch.Tensor)
        and bundle.anchor_step.ndim == 1
        and bundle.anchor_step.shape == (B,)
        and bundle.anchor_step.dtype in (torch.int64, torch.int32),
        "SupervisionBundle.anchor_step 必须为 1D 整数张量 [B]",
    )
    real_mask = batch.pad_mask
    if bool(real_mask.any().item()):
        _check(
            bool(torch.equal(bundle.anchor_step[real_mask].long(), batch.anchor_step[real_mask].long())),
            "SupervisionBundle.anchor_step 与 batch.anchor_step 在真实样本上不一致",
        )

    seen = set()
    for tgt in bundle.tasks:
        spec = tgt.spec
        validate_task_spec(spec)
        _check(spec.name not in seen, f"任务名重复: {spec.name}")
        seen.add(spec.name)

        if spec.decision_mode == "conditioned" and spec.task_type != "entity_ranking":
            _check(
                batch.spec.exposure_observability != "none",
                f"决策模式冲突：任务 {spec.name} 为 conditioned 但域 exposure_observability='none'",
            )

        _check(tgt.values.shape[0] == B and tgt.valid_mask.shape[0] == B, f"任务 {spec.name} batch 维不匹配")
        _check(tgt.valid_mask.dtype == torch.bool, f"任务 {spec.name} valid_mask 必须为 bool")
        pad_supervised = tgt.valid_mask & (~batch.pad_mask.view([B] + [1] * (tgt.valid_mask.ndim - 1)))
        _check(not bool(pad_supervised.any().item()), f"红线 3 违规：任务 {spec.name} 补位用户存在 valid_mask=True")

        any_valid = tgt.valid_mask.reshape(B, -1).any(dim=-1)
        if tgt.label_start is not None:
            _check(tgt.label_start.shape == (B,), f"任务 {spec.name} label_start 形状必须为 [B]")
            if bool(any_valid.any().item()):
                _check(
                    bool((tgt.label_start[any_valid] > batch.anchor_step[any_valid]).all().item()),
                    f"红线 1 违规：任务 {spec.name} 存在样本 label_start <= anchor_step",
                )
        if tgt.label_end is not None:
            _check(tgt.label_end.shape == (B,), f"任务 {spec.name} label_end 形状必须为 [B]")
            ref_start = tgt.label_start if tgt.label_start is not None else (batch.anchor_step + spec.label_start_offset)
            if bool(any_valid.any().item()):
                _check(
                    bool((tgt.label_end[any_valid] >= ref_start[any_valid]).all().item()),
                    f"红线 1 违规：任务 {spec.name} 存在样本 label_end < label_start",
                )
        if tgt.available_at is not None:
            _check(tgt.available_at.shape == (B,), f"任务 {spec.name} available_at 形状必须为 [B]")
            ref_end = tgt.label_end if tgt.label_end is not None else (batch.anchor_step + spec.label_end_offset)
            if bool(any_valid.any().item()):
                _check(
                    bool((tgt.available_at[any_valid] >= ref_end[any_valid]).all().item()),
                    f"红线 1 违规：任务 {spec.name} 存在样本 available_at < label_end",
                )

        if spec.task_type == "binary":
            _check(tgt.values.shape == (B,) and tgt.valid_mask.shape == (B,), f"binary 任务 {spec.name} 形状必须为 [B]")
            vals = tgt.values.masked_select(tgt.valid_mask)
            if vals.numel() > 0:
                _check(bool(((vals == 0) | (vals == 1)).all().item()), f"binary 任务 {spec.name} 标签值必须为 0 或 1")
        elif spec.task_type == "multiclass":
            _check(tgt.values.shape == (B,) and tgt.valid_mask.shape == (B,), f"multiclass 任务 {spec.name} 形状必须为 [B]")
            vals = tgt.values.masked_select(tgt.valid_mask)
            if vals.numel() > 0:
                _check(bool(((vals >= 0) & (vals < spec.num_classes)).all().item()),
                       f"multiclass 任务 {spec.name} 标签越界")
        elif spec.task_type == "continuous_dist":
            _check(tgt.values.shape == (B, spec.horizon, spec.output_dim),
                   f"continuous_dist 任务 {spec.name} 形状必须为 [B, horizon, output_dim]")
            _check(tgt.valid_mask.shape == tgt.values.shape, f"continuous_dist 任务 {spec.name} valid_mask 需与 values 同形")
            _check_finite(tgt.values, f"TaskTarget({spec.name}).values")
        elif spec.task_type == "entity_ranking":
            _check(tgt.values.ndim == 2 and tgt.values.shape[0] == B and tgt.valid_mask.shape == tgt.values.shape,
                   f"entity_ranking 任务 {spec.name} values/valid_mask 必须为 [B, N_cand]")
            _check(tgt.candidate_entity_ids is not None or tgt.candidate_ext_emb is not None,
                   f"entity_ranking 任务 {spec.name} 必须提供 candidate_entity_ids 或 candidate_ext_emb")
            n_cand = tgt.values.shape[1]
            if tgt.candidate_entity_ids is not None:
                _check(tgt.candidate_entity_ids.ndim == 3 and tgt.candidate_entity_ids.shape[:2] == (B, n_cand),
                       f"entity_ranking 任务 {spec.name} candidate_entity_ids 必须为 [B, N_cand, E_slots]")
            if tgt.candidate_ext_emb is not None:
                _check(tgt.candidate_ext_emb.ndim == 3 and tgt.candidate_ext_emb.shape[:2] == (B, n_cand),
                       f"entity_ranking 任务 {spec.name} candidate_ext_emb 必须为 [B, N_cand, D_ext]")
                _check_finite(tgt.candidate_ext_emb, f"TaskTarget({spec.name}).candidate_ext_emb")
        elif spec.task_type == "uplift":
            _check(tgt.values.shape == (B,) and tgt.valid_mask.shape == (B,), f"uplift 任务 {spec.name} values/valid_mask 必须为 [B]")
            _check_finite(tgt.values, f"TaskTarget({spec.name}).values")
            _check(tgt.treatment_arm is not None, f"uplift 任务 {spec.name} 必须提供 treatment_arm")
            assert tgt.treatment_arm is not None
            _check(tgt.treatment_arm.shape == (B,) and tgt.treatment_arm.dtype == torch.long,
                   f"uplift 任务 {spec.name} treatment_arm 必须为 int64 [B]")
            arms = tgt.treatment_arm.masked_select(tgt.valid_mask)
            if arms.numel() > 0:
                _check(
                    bool(((arms >= 0) & (arms < spec.output_dim)).all().item()),
                    f"uplift 任务 {spec.name} treatment_arm 越界（须在 [0, {spec.output_dim}) 内）",
                )


def _extract_tensor(out) -> torch.Tensor:
    if isinstance(out, SeamTensor):
        if out.event_tokens is not None:
            return torch.cat([out.tokens.reshape(out.tokens.shape[0], -1), out.event_tokens.reshape(out.event_tokens.shape[0], -1)], dim=-1)
        return out.tokens
    if isinstance(out, torch.Tensor):
        return out
    raise ContractViolation(f"validate_user_independence 期望输出 SeamTensor 或 Tensor，收到 {type(out)}")


def validate_user_independence(
    module_or_fn: Callable[[EventStateBatch], object],
    batch: EventStateBatch,
    *,
    atol: float = 1e-5,
    rtol: float = 1e-5,
) -> None:
    """红线 4 自动化校验：验证模型不含跨用户算子（同时校验宏槽与可选事件原生流输出）。"""
    _check(batch.batch_size >= 2, "validate_user_independence 要求 batch_size >= 2")
    with torch.no_grad():
        full = _extract_tensor(module_or_fn(batch))
        micros = [_extract_tensor(module_or_fn(batch.slice_users(i, i + 1))) for i in range(batch.batch_size)]
        cat_micro = torch.cat(micros, dim=0)
        _check(
            bool(torch.allclose(full, cat_micro, atol=atol, rtol=rtol)),
            f"红线 4 违规：微批切片与整批前向不一致（最大差值 {(full - cat_micro).abs().max().item():.3e}），疑似存在跨用户算子",
        )

        rev_idx = torch.arange(batch.batch_size - 1, -1, -1, device=batch.pad_mask.device)
        rev_out = _extract_tensor(module_or_fn(batch.select_users(rev_idx))).index_select(0, rev_idx)
        _check(
            bool(torch.allclose(full, rev_out, atol=atol, rtol=rtol)),
            f"红线 4 违规：用户行置换后输出不一致（最大差值 {(full - rev_out).abs().max().item():.3e}），疑似存在跨用户算子",
        )
