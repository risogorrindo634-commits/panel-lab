#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
WM-Contract v1 核心数据结构（纯 PyTorch + Python 标准库，零外部仓依赖）。

可作为独立目录复制到任意数据工厂或世界模型训练仓库中直接使用，
统一覆盖纯宽表（Tier-0）、步内多粒度序列（Tier-1）与高基数离散实体事件流（Tier-2）。
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple, Union

import torch

CONTRACT_VERSION = "1.0"
VALID_STEP_UNITS = ("day", "week", "month")
VALID_COLUMN_KINDS = ("numeric", "enum", "hist_label")
VALID_TRANSFORMS = ("none", "log1p", "signed_log1p")
VALID_NEGATIVES = ("explicit", "complement_of_list")
VALID_ENTITY_MODES = ("id", "hash_rq", "ext_emb")
VALID_TRANSFER_SCOPES = ("universal", "conditional", "domain_specific")
VALID_BACKFILL_ACTIONS = ("dropped", "lagged")
VALID_TASK_TYPES = ("binary", "multiclass", "continuous_dist", "entity_ranking")
VALID_EXPOSURE_OBSERVABILITY = ("none", "passive_logged", "randomized")
VALID_DECISION_MODES = ("autonomous", "conditioned")
VALID_LABEL_ORIGINS = ("native", "derived")
VALID_STORAGE_FORMATS = ("safetensors_v1",)
FORBIDDEN_BATCH_ATTRS = ("label", "labels", "target", "targets", "y", "test_labels")


def make_anchor_steps(
    anchor: int,
    batch_size: int,
    *,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """将单锚点标量构造为契约标准的逐样本 int64 [B] 锚点张量。"""
    return torch.full((int(batch_size),), int(anchor), dtype=torch.long, device=device)


@dataclass(frozen=True)
class ColumnSpec:
    """匿名列规格。模型只依赖本规格与位置，不依赖原始业务字段名。"""

    col_id: str
    kind: str = "numeric"
    group_id: int = 0
    transform: str = "none"
    n_values: int = 0
    window: int = 0
    reveal_lag: int = 0
    negatives: str = "explicit"
    available_at: Optional[int] = None
    transfer_scope: str = "universal"


@dataclass(frozen=True)
class EntitySlotSpec:
    """Track E 离散实体槽位规格，支持三模式可切换 EntityEncoder。"""

    slot_id: str
    mode: str = "id"
    vocab_size: int = 0
    num_hashes: int = 2
    transfer_scope: str = "conditional"


@dataclass(frozen=True)
class EventChannelPolicy:
    """Track E 单步事件打包通道优先级与配额策略。

    priority 越小优先级越高（0 为最高，如自主交易/高意图主动行为）；
    低优被动曝光通道通过 max_quota 和 dedup_passive 限制，绝不挤占高优事件。
    """

    event_type_id: int
    priority: int = 0
    max_quota: Optional[int] = None
    is_passive: bool = False
    dedup_passive: bool = False


@dataclass(frozen=True)
class BackfillRecord:
    """回填列审计记录（如滞后读取或整列剔除）。"""

    source_index: int
    action: str
    lag_steps: int = 0


@dataclass(frozen=True)
class DomainSpec:
    """数据域结构契约与能力声明。"""

    domain_id: str
    step_unit: str
    numeric_cols: Tuple[ColumnSpec, ...] = ()
    categorical_cols: Tuple[ColumnSpec, ...] = ()
    hist_label_cols: Tuple[ColumnSpec, ...] = ()
    entity_slots: Tuple[EntitySlotSpec, ...] = ()
    event_attr_cols: Tuple[ColumnSpec, ...] = ()
    event_ext_emb_dim: int = 0
    event_channel_policies: Tuple[EventChannelPolicy, ...] = ()
    context_num_cols: Tuple[ColumnSpec, ...] = ()
    context_cat_cols: Tuple[ColumnSpec, ...] = ()
    backfilled: Tuple[BackfillRecord, ...] = ()
    exposure_observability: str = "none"  # none | passive_logged | randomized
    contract_version: str = CONTRACT_VERSION

    def schema_fingerprint(self, *, include_domain: bool = False) -> str:
        """计算确定性结构指纹；默认不含 domain_id，满足换数据集名不变性。"""
        payload = {
            "contract_version": self.contract_version,
            "step_unit": self.step_unit,
            "exposure_observability": self.exposure_observability,
            "numeric_cols": [dataclasses.asdict(c) for c in self.numeric_cols],
            "categorical_cols": [dataclasses.asdict(c) for c in self.categorical_cols],
            "hist_label_cols": [dataclasses.asdict(c) for c in self.hist_label_cols],
            "entity_slots": [dataclasses.asdict(e) for e in self.entity_slots],
            "event_attr_cols": [dataclasses.asdict(c) for c in self.event_attr_cols],
            "event_ext_emb_dim": self.event_ext_emb_dim,
            "event_channel_policies": [dataclasses.asdict(p) for p in self.event_channel_policies],
            "context_num_cols": [dataclasses.asdict(c) for c in self.context_num_cols],
            "context_cat_cols": [dataclasses.asdict(c) for c in self.context_cat_cols],
            "backfilled": [dataclasses.asdict(b) for b in self.backfilled],
        }
        if include_domain:
            payload["domain_id"] = self.domain_id
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def transfer_scope_summary(self) -> Dict[str, int]:
        counts = {scope: 0 for scope in VALID_TRANSFER_SCOPES}
        for col in (
            self.numeric_cols
            + self.categorical_cols
            + self.hist_label_cols
            + self.event_attr_cols
            + self.context_num_cols
            + self.context_cat_cols
        ):
            counts[col.transfer_scope] = counts.get(col.transfer_scope, 0) + 1
        for slot in self.entity_slots:
            counts[slot.transfer_scope] = counts.get(slot.transfer_scope, 0) + 1
        return counts


@dataclass
class TrackS:
    """Track S：连续状态轨。

    支持 Tier-0（L_sub=1 宽表）与 Tier-1/2（L_sub>1 步内多粒度序列，如周内 7 天日序列）。
    """

    numeric: torch.Tensor  # float [B, T, L_sub, F_num]
    numeric_valid: torch.Tensor  # bool  [B, T, L_sub, F_num]
    sub_step_present: torch.Tensor  # bool  [B, T, L_sub]
    categorical: Optional[torch.Tensor] = None  # int64 [B, T, L_sub, F_cat]
    hist_labels: Optional[torch.Tensor] = None  # float [B, T, F_hist]
    hist_label_valid: Optional[torch.Tensor] = None  # bool  [B, T, F_hist]

    @property
    def sub_steps(self) -> int:
        return int(self.numeric.shape[2])

    @property
    def num_features(self) -> int:
        return int(self.numeric.shape[3])

    def slice_users(self, start: int, end: int) -> "TrackS":
        return TrackS(
            numeric=self.numeric[start:end],
            numeric_valid=self.numeric_valid[start:end],
            sub_step_present=self.sub_step_present[start:end],
            categorical=None if self.categorical is None else self.categorical[start:end],
            hist_labels=None if self.hist_labels is None else self.hist_labels[start:end],
            hist_label_valid=None if self.hist_label_valid is None else self.hist_label_valid[start:end],
        )

    def select_users(self, indices: torch.Tensor) -> "TrackS":
        return TrackS(
            numeric=self.numeric.index_select(0, indices),
            numeric_valid=self.numeric_valid.index_select(0, indices),
            sub_step_present=self.sub_step_present.index_select(0, indices),
            categorical=None if self.categorical is None else self.categorical.index_select(0, indices),
            hist_labels=None if self.hist_labels is None else self.hist_labels.index_select(0, indices),
            hist_label_valid=None if self.hist_label_valid is None else self.hist_label_valid.index_select(0, indices),
        )


@dataclass
class TrackE:
    """Track E：离散实体事件轨（步内定长打包，静态 Shape 加速器友好）。"""

    event_mask: torch.Tensor  # bool  [B, T, M]
    event_type: torch.Tensor  # int64 [B, T, M]
    sub_step_offset: torch.Tensor  # float [B, T, M] in [0, 1]
    entity_ids: torch.Tensor  # int64 [B, T, M, E_slots]
    num_attrs: torch.Tensor  # float [B, T, M, F_e]
    attr_valid: torch.Tensor  # bool  [B, T, M, F_e]
    is_passive: torch.Tensor  # bool  [B, T, M]
    passive_observed: Optional[torch.Tensor] = None  # bool [B, T]，显式区分“未观测曝光日志”与“观测到零曝光”
    ext_emb: Optional[torch.Tensor] = None  # float [B, T, M, D_ext]
    ext_emb_cutoff: Optional[Union[int, torch.Tensor]] = None  # 标量或 int64 [B]，必须 <= anchor_step

    @property
    def max_events_per_step(self) -> int:
        return int(self.event_mask.shape[2])

    @property
    def num_entity_slots(self) -> int:
        return int(self.entity_ids.shape[3])

    def slice_users(self, start: int, end: int) -> "TrackE":
        cutoff = self.ext_emb_cutoff[start:end] if isinstance(self.ext_emb_cutoff, torch.Tensor) else self.ext_emb_cutoff
        return TrackE(
            event_mask=self.event_mask[start:end],
            event_type=self.event_type[start:end],
            sub_step_offset=self.sub_step_offset[start:end],
            entity_ids=self.entity_ids[start:end],
            num_attrs=self.num_attrs[start:end],
            attr_valid=self.attr_valid[start:end],
            is_passive=self.is_passive[start:end],
            passive_observed=None if self.passive_observed is None else self.passive_observed[start:end],
            ext_emb=None if self.ext_emb is None else self.ext_emb[start:end],
            ext_emb_cutoff=cutoff,
        )

    def select_users(self, indices: torch.Tensor) -> "TrackE":
        cutoff = (
            self.ext_emb_cutoff.index_select(0, indices)
            if isinstance(self.ext_emb_cutoff, torch.Tensor)
            else self.ext_emb_cutoff
        )
        return TrackE(
            event_mask=self.event_mask.index_select(0, indices),
            event_type=self.event_type.index_select(0, indices),
            sub_step_offset=self.sub_step_offset.index_select(0, indices),
            entity_ids=self.entity_ids.index_select(0, indices),
            num_attrs=self.num_attrs.index_select(0, indices),
            attr_valid=self.attr_valid.index_select(0, indices),
            is_passive=self.is_passive.index_select(0, indices),
            passive_observed=None if self.passive_observed is None else self.passive_observed.index_select(0, indices),
            ext_emb=None if self.ext_emb is None else self.ext_emb.index_select(0, indices),
            ext_emb_cutoff=cutoff,
        )


@dataclass
class TrackC:
    """Track C：慢变与环境上下文轨（严格因果 available_at <= anchor_step）。"""

    context_num: Optional[torch.Tensor] = None  # float [B, T_or_1, F_c]
    context_valid: Optional[torch.Tensor] = None  # bool  [B, T_or_1, F_c]
    context_cat: Optional[torch.Tensor] = None  # int64 [B, T_or_1, F_cc]

    def slice_users(self, start: int, end: int) -> "TrackC":
        return TrackC(
            context_num=None if self.context_num is None else self.context_num[start:end],
            context_valid=None if self.context_valid is None else self.context_valid[start:end],
            context_cat=None if self.context_cat is None else self.context_cat[start:end],
        )

    def select_users(self, indices: torch.Tensor) -> "TrackC":
        return TrackC(
            context_num=None if self.context_num is None else self.context_num.index_select(0, indices),
            context_valid=None if self.context_valid is None else self.context_valid.index_select(0, indices),
            context_cat=None if self.context_cat is None else self.context_cat.index_select(0, indices),
        )


@dataclass
class EventStateBatch:
    """第 1 层统一输入批（严格无目标标签视图，原生支持逐样本多锚点滑窗）。"""

    domain_id: str
    anchor_step: torch.Tensor  # int64 [B]，逐样本锚点周期号（支持单锚点与多锚点混批）
    step_ids: torch.Tensor  # int64 [B, T]
    step_delta_t: torch.Tensor  # float [B, T]
    step_present: torch.Tensor  # bool  [B, T]
    pad_mask: torch.Tensor  # bool  [B]
    spec: DomainSpec
    track_s: Optional[TrackS] = None
    track_e: Optional[TrackE] = None
    track_c: Optional[TrackC] = None

    @property
    def batch_size(self) -> int:
        return int(self.pad_mask.shape[0])

    @property
    def num_steps(self) -> int:
        return int(self.step_ids.shape[1])

    @property
    def step_valid(self) -> torch.Tensor:
        return self.step_present.bool() & self.pad_mask.bool().unsqueeze(1)

    @property
    def tier(self) -> int:
        if self.track_e is not None:
            return 2
        if self.track_s is not None and self.track_s.sub_steps > 1:
            return 1
        return 0

    def slice_users(self, start: int, end: int) -> "EventStateBatch":
        return EventStateBatch(
            domain_id=self.domain_id,
            anchor_step=self.anchor_step[start:end],
            step_ids=self.step_ids[start:end],
            step_delta_t=self.step_delta_t[start:end],
            step_present=self.step_present[start:end],
            pad_mask=self.pad_mask[start:end],
            spec=self.spec,
            track_s=None if self.track_s is None else self.track_s.slice_users(start, end),
            track_e=None if self.track_e is None else self.track_e.slice_users(start, end),
            track_c=None if self.track_c is None else self.track_c.slice_users(start, end),
        )

    def select_users(self, indices: torch.Tensor) -> "EventStateBatch":
        return EventStateBatch(
            domain_id=self.domain_id,
            anchor_step=self.anchor_step.index_select(0, indices),
            step_ids=self.step_ids.index_select(0, indices),
            step_delta_t=self.step_delta_t.index_select(0, indices),
            step_present=self.step_present.index_select(0, indices),
            pad_mask=self.pad_mask.index_select(0, indices),
            spec=self.spec,
            track_s=None if self.track_s is None else self.track_s.select_users(indices),
            track_e=None if self.track_e is None else self.track_e.select_users(indices),
            track_c=None if self.track_c is None else self.track_c.select_users(indices),
        )


@dataclass
class SeamTensor:
    """硬契约边界（The Seam）：域适配层输出、世界模型主干输入与输出的唯一标准张量。

    每步固定 K 个摘要槽，且最后一个槽位 state_slot_index == K - 1 固定为 [STATE_t]。
    """

    tokens: torch.Tensor  # float [B, T, K, d]
    step_valid: torch.Tensor  # bool  [B, T]
    step_delta_t: torch.Tensor  # float [B, T]
    pad_mask: torch.Tensor  # bool  [B]
    schema_fingerprint: str
    stats_fingerprint: str
    state_slot_index: int = -1

    def __post_init__(self) -> None:
        if self.tokens.ndim == 4 and self.state_slot_index == -1:
            self.state_slot_index = int(self.tokens.shape[2]) - 1

    @property
    def num_slots(self) -> int:
        return int(self.tokens.shape[2])

    @property
    def d_model(self) -> int:
        return int(self.tokens.shape[3])

    @property
    def state_tokens(self) -> torch.Tensor:
        """返回每步全局状态槽 [STATE_t]，形状 [B, T, d]。"""
        return self.tokens[:, :, self.state_slot_index, :]

    def with_tokens(self, new_tokens: torch.Tensor) -> "SeamTensor":
        return SeamTensor(
            tokens=new_tokens,
            step_valid=self.step_valid,
            step_delta_t=self.step_delta_t,
            pad_mask=self.pad_mask,
            schema_fingerprint=self.schema_fingerprint,
            stats_fingerprint=self.stats_fingerprint,
            state_slot_index=self.state_slot_index,
        )


@dataclass(frozen=True)
class TaskSpec:
    """统一任务规格（相对视野，天然跨多锚点复用，覆盖 22->220 正交因子网格与原生/派生分账）。"""

    name: str
    task_type: str  # binary | multiclass | continuous_dist | entity_ranking
    label_start_offset: int  # 相对 anchor_step 的起始偏移，必须 >= 1
    label_end_offset: int  # 相对 anchor_step 的终止偏移，必须 >= label_start_offset
    reveal_lag: int  # 相对 anchor_step 的可观测滞后，必须 >= label_end_offset
    decision_mode: str = "autonomous"  # autonomous（自然环境自主决策） | conditioned（给定新刺激条件响应）
    label_origin: str = "native"  # native（第三方原生真实标签） | derived（燃料池按模板构造）
    num_classes: int = 1
    horizon: int = 1
    output_dim: int = 1
    transfer_scope: str = "universal"
    task_factors: Tuple[Tuple[str, str], ...] = ()

    def factor_dict(self) -> Dict[str, str]:
        return dict(self.task_factors)


@dataclass
class TaskTarget:
    """单个下游任务的监督真值包。

    label_start / label_end / available_at 可选（int64 [B]）：当标签窗口不规则时逐样本提供，
    未提供时按 anchor_step + TaskSpec 相对偏移自动确定。
    """

    spec: TaskSpec
    values: torch.Tensor
    valid_mask: torch.Tensor
    candidate_entity_ids: Optional[torch.Tensor] = None  # int64 [B, N_cand, E_slots] (entity_ranking)
    candidate_ext_emb: Optional[torch.Tensor] = None  # float [B, N_cand, D_ext] (entity_ranking)
    label_start: Optional[torch.Tensor] = None  # int64 [B]
    label_end: Optional[torch.Tensor] = None  # int64 [B]
    available_at: Optional[torch.Tensor] = None  # int64 [B]


@dataclass
class SupervisionBundle:
    """与 EventStateBatch 物理隔离的监督包，绝不传入编码器或主干。"""

    anchor_step: torch.Tensor  # int64 [B]
    tasks: Tuple[TaskTarget, ...] = ()


@dataclass(frozen=True)
class PretextMaskPlan:
    """四件套预训练目标按轨道自动启停计划。"""

    state_dist: bool
    future_entity: bool
    latent_jepa: bool
    cross_track_recon: bool

    @classmethod
    def from_batch(cls, batch: EventStateBatch) -> "PretextMaskPlan":
        has_s = batch.track_s is not None and batch.track_s.num_features > 0
        has_e = batch.track_e is not None
        has_c = batch.track_c is not None and (
            batch.track_c.context_num is not None or batch.track_c.context_cat is not None
        )
        n_groups = len({c.group_id for c in batch.spec.numeric_cols})
        active_tracks = int(has_s) + int(has_e) + int(has_c)
        return cls(
            state_dist=has_s,
            future_entity=has_e,
            latent_jepa=True,
            cross_track_recon=(active_tracks >= 2) or (has_s and n_groups >= 2),
        )


@dataclass(frozen=True)
class RawEvent:
    """打包前的单条原始事件，供数据工厂/Collator 调用 pack_events_with_priority。"""

    event_type: int
    sub_step_offset: float
    entity_ids: Tuple[int, ...]
    num_attrs: Tuple[float, ...] = ()
    attr_valid: Tuple[bool, ...] = ()
    is_passive: bool = False
    ext_emb: Optional[Tuple[float, ...]] = None


def pack_events_with_priority(
    events: Sequence[RawEvent],
    max_events: int,
    policies: Sequence[EventChannelPolicy] = (),
) -> List[RawEvent]:
    """按通道优先级、被动去重与配额上限将单步原始事件裁剪至最多 max_events 条。

    规则：
    1. 对配置了 dedup_passive=True 的被动事件，按 (round(offset, 4), event_type, entity_ids) 去重；
    2. 按通道 priority（小优先）、is_passive（主动优先）、sub_step_offset（新事件优先保留）排序；
    3. 遵守每个通道的 max_quota 上限，总条数不超过 max_events；
    4. 输出按 sub_step_offset 升序排列，保留步内真实先后顺序。
    """
    if max_events <= 0 or not events:
        return []
    policy_map: Dict[int, EventChannelPolicy] = {p.event_type_id: p for p in policies}

    deduped: List[RawEvent] = []
    seen_passive = set()
    for ev in events:
        policy = policy_map.get(ev.event_type)
        is_passive = ev.is_passive or (policy.is_passive if policy is not None else False)
        if is_passive and policy is not None and policy.dedup_passive:
            key = (round(float(ev.sub_step_offset), 4), ev.event_type, ev.entity_ids)
            if key in seen_passive:
                continue
            seen_passive.add(key)
        deduped.append(
            RawEvent(
                event_type=ev.event_type,
                sub_step_offset=ev.sub_step_offset,
                entity_ids=ev.entity_ids,
                num_attrs=ev.num_attrs,
                attr_valid=ev.attr_valid,
                is_passive=is_passive,
                ext_emb=ev.ext_emb,
            )
        )

    def _sort_key(item: Tuple[int, RawEvent]) -> Tuple[int, int, float, int]:
        idx, ev = item
        policy = policy_map.get(ev.event_type)
        prio = policy.priority if policy is not None else (1 if ev.is_passive else 0)
        return (prio, 1 if ev.is_passive else 0, -float(ev.sub_step_offset), idx)

    selected: List[Tuple[int, RawEvent]] = []
    quota_used: Dict[int, int] = {}
    for idx, ev in sorted(enumerate(deduped), key=_sort_key):
        if len(selected) >= max_events:
            break
        policy = policy_map.get(ev.event_type)
        if policy is not None and policy.max_quota is not None:
            used = quota_used.get(ev.event_type, 0)
            if used >= policy.max_quota:
                continue
            quota_used[ev.event_type] = used + 1
        selected.append((idx, ev))

    selected.sort(key=lambda item: (float(item[1].sub_step_offset), item[0]))
    return [ev for _, ev in selected]
