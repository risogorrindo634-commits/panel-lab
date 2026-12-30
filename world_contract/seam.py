#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
WM-Contract v1 硬契约边界（The Seam）抽象协议与纯 PyTorch 参考实现。

修订要点（基于 Gate 1 与用户行为世界模型实证）：
1. 双粒度 Seam：既保留宏步 K 槽（末槽 K-1 为 [STATE_t]），又支持 Event-Native Seam
   （event_tokens [B, L_e, d] 直通 WorldModelCore），消除 1 层 FrontEnd 提前压扁细粒度事件的瓶颈；
2. 连续静默演化（absence_mode="continuous"）：真实用户的缺席步携带可学习静默表示并保持历史可见，
   补位用户（pad_mask=False）仍严格清零；
3. 连续时间编码与真实 step_delta_t 衰减偏置：用周期 Fourier + log1p(Δt) 替代线性投影，
   且主干注意力真实消费 step_delta_t 与 event_time（ALiBi-Δt）；
4. 共享 entity_tables 在线查表（零内联膨胀）+ 因果动态实体供给状态 TrackE.entity_state；
5. 训练期零 D2H 同步停顿：默认 strict_runtime_validate=False，校验前移至构建期/CPU 侧/首步探针；
6. 全链路零跨用户算子（仅用 RMSNorm），支持目标-历史多头交叉注意力（query_events）。
"""
from __future__ import annotations

import abc
import hashlib
import math
from typing import Dict, Mapping, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .schema import (
    VALID_ABSENCE_MODES,
    DomainSpec,
    EntitySlotSpec,
    EventStateBatch,
    SeamTensor,
    TaskSpec,
    TrackC,
    TrackE,
    TrackS,
)
from .validator import validate_batch, validate_seam

PARAM_GROUPS = ("frontend", "core", "pretext", "readout", "head")
_HASH_PRIMES = (2654435761, 2246822519, 3266489917, 668265263)


class RMSNorm(nn.Module):
    """逐 token 归一化（无跨用户统计，不产生 batch 泄漏）。"""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x_f = x.float()
        x_f = x_f * torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f * self.weight.float()).to(dtype)


def safe_masked_softmax(scores: torch.Tensor, allowed: torch.Tensor) -> torch.Tensor:
    """安全掩码 softmax：全屏蔽行返回 0.0，绝不产生 NaN。"""
    neg_min = torch.finfo(scores.dtype).min
    masked = scores.masked_fill(~allowed, neg_min)
    weights = torch.softmax(masked.float(), dim=-1).to(scores.dtype)
    return weights.masked_fill(~allowed.any(dim=-1, keepdim=True), 0.0)


class ContinuousTimeEncoder(nn.Module):
    """周期 Fourier + Hawkes log1p(Δt) 连续时间编码器（取代单层线性时间投影）。"""

    def __init__(self, d_model: int, n_freq: int = 8):
        super().__init__()
        self.freq = nn.Parameter(torch.linspace(0.5, 8.0, n_freq))
        # 输入：offset + sin/cos(2*pi*offset*freq) + log1p(dt) + sin/cos(log1p(dt)*freq)
        in_dim = 2 * (2 * n_freq + 1)
        self.proj = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

    def forward(
        self,
        sub_step_offset: torch.Tensor,
        event_delta_t: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        off = sub_step_offset.float().unsqueeze(-1)
        ang1 = 2.0 * math.pi * off * self.freq
        if event_delta_t is None:
            ldt = torch.zeros_like(off)
        else:
            ldt = torch.log1p(event_delta_t.float().clamp_min(0.0)).unsqueeze(-1)
        ang2 = ldt * self.freq
        feat = torch.cat([off, torch.sin(ang1), torch.cos(ang1), ldt, torch.sin(ang2), torch.cos(ang2)], dim=-1)
        return self.proj(feat.to(self.proj[0].weight.dtype))


class EntityEncoder(nn.Module):
    """三模式可切换实体编码器（id | hash_rq | ext_emb），支持共享 entity_tables 在线查表。"""

    def __init__(
        self,
        slots: Sequence[EntitySlotSpec],
        d_model: int,
        ext_emb_dim: int = 0,
        external_tables: Optional[Mapping[str, torch.Tensor]] = None,
    ):
        super().__init__()
        self.slots = tuple(slots)
        self.d_model = d_model
        self.ext_emb_dim = ext_emb_dim
        ext_map = dict(external_tables or {})

        tables = nn.ModuleList()
        table_projs = nn.ModuleList()
        for slot in self.slots:
            if slot.mode == "id":
                tables.append(nn.Embedding(slot.vocab_size, d_model))
                table_projs.append(nn.Identity())
            elif slot.mode == "hash_rq":
                tables.append(nn.ModuleList([nn.Embedding(slot.vocab_size, d_model) for _ in range(slot.num_hashes)]))
                table_projs.append(nn.Identity())
            elif slot.mode == "ext_emb":
                if slot.slot_id in ext_map:
                    weight = ext_map[slot.slot_id].detach().float()
                    tables.append(nn.Embedding.from_pretrained(weight, freeze=True))
                    table_projs.append(nn.Linear(int(weight.shape[1]), d_model, bias=False))
                else:
                    tables.append(nn.Identity())
                    table_projs.append(nn.Identity())
        self.tables = tables
        self.table_projs = table_projs
        self.ext_proj = nn.Linear(ext_emb_dim, d_model, bias=False) if ext_emb_dim > 0 else None

    def forward(
        self,
        entity_ids: Optional[torch.Tensor] = None,
        ext_emb: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        out: Optional[torch.Tensor] = None
        if entity_ids is not None and len(self.slots) > 0:
            for idx, (slot, table, proj) in enumerate(zip(self.slots, self.tables, self.table_projs)):
                ids = entity_ids[..., idx].long()
                if slot.mode == "id":
                    emb = table(ids)
                elif slot.mode == "hash_rq":
                    parts = []
                    for h_i, sub_tbl in enumerate(table):
                        prime = _HASH_PRIMES[h_i % len(_HASH_PRIMES)]
                        hashed = torch.remainder(ids * prime + h_i * 1315423911, slot.vocab_size)
                        parts.append(sub_tbl(hashed))
                    emb = torch.stack(parts, dim=0).mean(dim=0)
                elif slot.mode == "ext_emb":
                    if isinstance(table, nn.Embedding):
                        raw = table(ids.clamp(0, table.num_embeddings - 1))
                        emb = proj(raw.to(proj.weight.dtype))
                    else:
                        continue
                else:
                    continue
                out = emb if out is None else (out + emb)

        if ext_emb is not None and self.ext_proj is not None:
            proj_e = self.ext_proj(ext_emb.to(self.ext_proj.weight.dtype))
            out = proj_e if out is None else (out + proj_e)

        if out is None:
            if entity_ids is not None:
                return torch.zeros(*entity_ids.shape[:-1], self.d_model, device=entity_ids.device)
            raise ValueError("EntityEncoder 需要至少提供 entity_ids 或 ext_emb")
        return out


class DomainFrontEnd(nn.Module, abc.ABC):
    """第 2 层：域适配层协议（唯一允许接触领域原始列与实体表的轻量模块）。"""

    @abc.abstractmethod
    def forward(self, batch: EventStateBatch) -> SeamTensor:
        raise NotImplementedError

    @abc.abstractmethod
    def stats_fingerprint(self) -> str:
        raise NotImplementedError


class WorldModelCore(nn.Module, abc.ABC):
    """第 3 层：零领域依赖的共享行为世界模型主干协议。"""

    @abc.abstractmethod
    def forward(self, seam: SeamTensor) -> SeamTensor:
        raise NotImplementedError


class ReferenceFrontEnd(DomainFrontEnd):
    """参考域适配层：支持 Tier-0/1/2、在线 entity_tables 查表、因果供给状态、连续静默与 Event-Native Seam。"""

    def __init__(
        self,
        spec: DomainSpec,
        *,
        num_slots: int = 4,
        d_model: int = 64,
        max_sub_steps: int = 16,
        max_event_types: int = 32,
        external_tables: Optional[Mapping[str, torch.Tensor]] = None,
        absence_mode: str = "continuous",
        preserve_event_stream: bool = False,
        strict_runtime_validate: bool = False,
    ):
        super().__init__()
        if num_slots < 1:
            raise ValueError("num_slots K 必须 >= 1")
        if absence_mode not in VALID_ABSENCE_MODES:
            raise ValueError(f"不支持的 absence_mode: {absence_mode}")
        self.spec = spec
        self.num_slots = num_slots
        self.d_model = d_model
        self.max_sub_steps = max_sub_steps
        self.absence_mode = absence_mode
        self.preserve_event_stream = preserve_event_stream
        self.strict_runtime_validate = strict_runtime_validate
        self.schema_fingerprint = spec.schema_fingerprint()

        self.num_proj = nn.Linear(2 * len(spec.numeric_cols), d_model) if spec.numeric_cols else None
        self.sub_pos_emb = nn.Embedding(max_sub_steps, d_model)
        self.cat_embs = nn.ModuleList([nn.Embedding(c.n_values + 1, d_model) for c in spec.categorical_cols])
        self.hist_proj = nn.Linear(2 * len(spec.hist_label_cols), d_model) if spec.hist_label_cols else None

        self.event_type_emb = nn.Embedding(max_event_types, d_model)
        self.passive_emb = nn.Embedding(2, d_model)
        self.time_encoder = ContinuousTimeEncoder(d_model, n_freq=8)
        self.entity_encoder = EntityEncoder(
            spec.entity_slots, d_model, ext_emb_dim=spec.event_ext_emb_dim, external_tables=external_tables
        )
        self.event_attr_proj = nn.Linear(2 * len(spec.event_attr_cols), d_model) if spec.event_attr_cols else None
        self.entity_state_proj = (
            nn.Linear(2 * spec.event_entity_state_dim, d_model) if spec.event_entity_state_dim > 0 else None
        )

        self.ctx_num_proj = nn.Linear(2 * len(spec.context_num_cols), d_model) if spec.context_num_cols else None
        self.ctx_cat_embs = nn.ModuleList([nn.Embedding(c.n_values + 1, d_model) for c in spec.context_cat_cols])

        self.slot_queries = nn.Parameter(torch.randn(num_slots, d_model) * 0.02)
        self.absence_slots = nn.Parameter(torch.randn(1, 1, num_slots, d_model) * 0.02)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.agg_norm = RMSNorm(d_model)
        self.ffn_norm = RMSNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, 2 * d_model), nn.SiLU(), nn.Linear(2 * d_model, d_model))

        stat_width = max(1, len(spec.numeric_cols))
        self.register_buffer("stat_mean", torch.zeros(stat_width))
        self.register_buffer("stat_scale", torch.ones(stat_width))

    def stats_fingerprint(self) -> str:
        h = hashlib.sha256()
        for name, buf in sorted(self.named_buffers()):
            h.update(name.encode("utf-8"))
            h.update(buf.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()

    def _encode_track_s(self, track_s: TrackS) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, L_sub, _ = track_s.numeric.shape
        tokens_list = []
        masks_list = []
        if self.num_proj is not None:
            num_in = torch.cat([track_s.numeric, track_s.numeric_valid.to(track_s.numeric.dtype)], dim=-1)
            sub_tok = self.num_proj(num_in)
            pos_ids = torch.arange(L_sub, device=track_s.numeric.device).clamp_max(self.max_sub_steps - 1)
            sub_tok = sub_tok + self.sub_pos_emb(pos_ids).view(1, 1, L_sub, self.d_model)
            if track_s.categorical is not None:
                for idx, emb in enumerate(self.cat_embs):
                    sub_tok = sub_tok + emb(track_s.categorical[..., idx].long())
            tokens_list.append(sub_tok)
            masks_list.append(track_s.sub_step_present)

        if track_s.hist_labels is not None and track_s.hist_label_valid is not None and self.hist_proj is not None:
            hist_in = torch.cat([track_s.hist_labels, track_s.hist_label_valid.to(track_s.hist_labels.dtype)], dim=-1)
            hist_tok = self.hist_proj(hist_in).unsqueeze(2)
            hist_mask = track_s.hist_label_valid.any(dim=-1, keepdim=True)
            tokens_list.append(hist_tok)
            masks_list.append(hist_mask)

        return torch.cat(tokens_list, dim=2), torch.cat(masks_list, dim=2)

    def _encode_track_e(self, track_e: TrackE) -> tuple[torch.Tensor, torch.Tensor]:
        etype = track_e.event_type.long().clamp_max(self.event_type_emb.num_embeddings - 1)
        tok = self.event_type_emb(etype)
        tok = tok + self.passive_emb(track_e.is_passive.long())
        tok = tok + self.time_encoder(track_e.sub_step_offset, track_e.event_delta_t)
        tok = tok + self.entity_encoder(track_e.entity_ids, track_e.ext_emb)
        if self.event_attr_proj is not None and track_e.num_attrs.shape[-1] > 0:
            attr_in = torch.cat([track_e.num_attrs, track_e.attr_valid.to(track_e.num_attrs.dtype)], dim=-1)
            tok = tok + self.event_attr_proj(attr_in)
        if self.entity_state_proj is not None and track_e.entity_state is not None and track_e.entity_state_valid is not None:
            st_in = torch.cat([track_e.entity_state, track_e.entity_state_valid.to(track_e.entity_state.dtype)], dim=-1)
            tok = tok + self.entity_state_proj(st_in)
        return tok, track_e.event_mask

    def _encode_track_c(self, track_c: TrackC, T: int) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
        tok: Optional[torch.Tensor] = None
        mask: Optional[torch.Tensor] = None
        if track_c.context_num is not None and self.ctx_num_proj is not None:
            c_num = track_c.context_num
            c_val = track_c.context_valid
            assert c_val is not None
            if c_num.shape[1] == 1 and T > 1:
                c_num = c_num.expand(-1, T, -1)
                c_val = c_val.expand(-1, T, -1)
            tok = self.ctx_num_proj(torch.cat([c_num, c_val.to(c_num.dtype)], dim=-1))
            mask = c_val.any(dim=-1)
        if track_c.context_cat is not None and len(self.ctx_cat_embs) > 0:
            c_cat = track_c.context_cat
            if c_cat.shape[1] == 1 and T > 1:
                c_cat = c_cat.expand(-1, T, -1)
            cat_tok = 0
            for idx, emb in enumerate(self.ctx_cat_embs):
                cat_tok = cat_tok + emb(c_cat[..., idx].long())
            tok = cat_tok if tok is None else (tok + cat_tok)
            cat_mask = torch.ones(c_cat.shape[0], T, dtype=torch.bool, device=c_cat.device)
            mask = cat_mask if mask is None else (mask | cat_mask)
        if tok is None or mask is None:
            return None
        return tok.unsqueeze(2), mask.unsqueeze(2)

    def forward(self, batch: EventStateBatch) -> SeamTensor:
        if self.strict_runtime_validate:
            validate_batch(batch)
        B, T = batch.batch_size, batch.num_steps

        step_tokens = []
        step_masks = []
        raw_ev_tok: Optional[torch.Tensor] = None
        raw_ev_mask: Optional[torch.Tensor] = None

        if batch.track_s is not None:
            s_tok, s_mask = self._encode_track_s(batch.track_s)
            step_tokens.append(s_tok)
            step_masks.append(s_mask)
        if batch.track_e is not None:
            raw_ev_tok, raw_ev_mask = self._encode_track_e(batch.track_e)
            step_tokens.append(raw_ev_tok)
            step_masks.append(raw_ev_mask)
        if batch.track_c is not None:
            c_res = self._encode_track_c(batch.track_c, T)
            if c_res is not None:
                step_tokens.append(c_res[0])
                step_masks.append(c_res[1])

        kv = torch.cat(step_tokens, dim=2)
        kv_mask = torch.cat(step_masks, dim=2) & batch.step_valid.unsqueeze(-1)

        queries = self.slot_queries.view(1, 1, self.num_slots, self.d_model).expand(B, T, -1, -1)
        q = self.q_proj(self.agg_norm(queries))
        k = self.k_proj(kv)
        v = self.v_proj(kv)
        scores = torch.matmul(q, k.transpose(-1, -2)) * (self.d_model ** -0.5)
        weights = safe_masked_softmax(scores, kv_mask.unsqueeze(2).expand(-1, -1, self.num_slots, -1))
        agg = queries + self.out_proj(torch.matmul(weights, v))
        agg = agg + self.ffn(self.ffn_norm(agg))

        if self.absence_mode == "continuous":
            # 真实用户的缺席步赋予可学习静默演化槽位；pad_mask=False 补位用户严格清零
            agg = torch.where(batch.step_valid.unsqueeze(-1).unsqueeze(-1), agg, self.absence_slots.expand_as(agg))
            agg = agg.masked_fill(~batch.pad_mask.view(B, 1, 1, 1), 0.0)
        else:
            agg = agg.masked_fill(~batch.step_valid.unsqueeze(-1).unsqueeze(-1), 0.0)

        event_tokens = None
        event_valid = None
        event_time = None
        if self.preserve_event_stream and raw_ev_tok is not None and raw_ev_mask is not None and batch.track_e is not None:
            # 展开为物理时间顺序 [B, T*M, d]，零压缩保留全量事件供 WorldModelCore 直接交互
            M = batch.track_e.max_events_per_step
            ev_v = (raw_ev_mask & batch.step_valid.unsqueeze(-1)).reshape(B, T * M)
            ev_t = raw_ev_tok.reshape(B, T * M, self.d_model).masked_fill(~ev_v.unsqueeze(-1), 0.0)
            cum_t = torch.cumsum(batch.step_delta_t.float(), dim=1)  # [B, T]
            ev_time = (cum_t.unsqueeze(-1) + batch.track_e.sub_step_offset.float()).reshape(B, T * M)
            event_tokens, event_valid, event_time = ev_t, ev_v, ev_time

        seam = SeamTensor(
            tokens=agg,
            step_valid=batch.step_valid,
            step_delta_t=batch.step_delta_t,
            pad_mask=batch.pad_mask,
            schema_fingerprint=self.schema_fingerprint,
            stats_fingerprint=self.stats_fingerprint(),
            state_slot_index=self.num_slots - 1,
            absence_mode=self.absence_mode,
            event_tokens=event_tokens,
            event_valid=event_valid,
            event_time=event_time,
        )
        if self.strict_runtime_validate:
            validate_seam(seam, expected_k=self.num_slots, expected_d=self.d_model)
        return seam


class _FactoredCausalBlock(nn.Module):
    """宏步分解因果注意力块：消费真实连续 step_delta_t 衰减偏置，并兼容连续静默演化。"""

    def __init__(self, d_model: int, heads: int, max_periods: int):
        super().__init__()
        if d_model % heads != 0:
            raise ValueError("d_model 必须能被 heads 整除")
        self.heads = heads
        self.head_dim = d_model // heads
        self.scale = self.head_dim ** -0.5
        self.attn_norm = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.period_bias = nn.Parameter(torch.zeros(heads, max_periods))
        # 可学习逐头连续时间衰减率（真实消费 step_delta_t！）
        self.time_decay = nn.Parameter(torch.linspace(0.05, 1.0, heads).view(1, heads, 1, 1, 1))

        self.ffn_norm = RMSNorm(d_model)
        inner = max(d_model, ((int(d_model * 8 / 3) + 15) // 16) * 16)
        self.w_in = nn.Linear(d_model, 2 * inner, bias=False)
        self.w_out = nn.Linear(inner, d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        step_valid: torch.Tensor,
        step_delta_t: torch.Tensor,
        pad_mask: torch.Tensor,
        state_slot_index: int,
        absence_mode: str,
    ) -> torch.Tensor:
        B, T, K, d = x.shape
        h = self.attn_norm(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = self.q_norm(q.view(B, T, K, self.heads, self.head_dim).permute(0, 3, 1, 2, 4))
        k = self.k_norm(k.view(B, T, K, self.heads, self.head_dim).permute(0, 3, 1, 2, 4))
        v = v.view(B, T, K, self.heads, self.head_dim).permute(0, 3, 1, 2, 4)

        k_state = k[:, :, :, state_slot_index, :]  # [B, H, T, hd]
        v_state = v[:, :, :, state_slot_index, :]

        local_scores = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        idx = torch.arange(T, device=x.device)
        dist = (idx.unsqueeze(1) - idx.unsqueeze(0)).clamp(0, self.period_bias.shape[1] - 1)
        # 连续物理时间间隔偏置：dt_{t, u} = cum_t[t] - cum_t[u]
        cum_t = torch.cumsum(step_delta_t.float(), dim=1)  # [B, T]
        dt_mat = (cum_t.unsqueeze(2) - cum_t.unsqueeze(1)).clamp_min(0.0)  # [B, T, T]
        dt_bias = -F.softplus(self.time_decay) * torch.log1p(dt_mat).unsqueeze(1).unsqueeze(3)  # [B, H, T, 1, T]
        hist_scores = (
            torch.einsum("bhtkd,bhud->bhtku", q, k_state) * self.scale
            + self.period_bias[:, dist].unsqueeze(0).unsqueeze(3)
            + dt_bias.to(q.dtype)
        )

        # continuous 模式下真实用户的所有步（含缺席步）均可参与静默演化注意；zero_mask 模式只允许在场步
        active_step = pad_mask.unsqueeze(1).expand(B, T) if absence_mode == "continuous" else step_valid
        valid_q = active_step.view(B, 1, T, 1, 1)
        earlier = torch.ones(T, T, dtype=torch.bool, device=x.device).tril(-1)
        local_allowed = valid_q.expand(B, 1, T, K, K)
        hist_allowed = (earlier.view(1, 1, T, 1, T) & active_step.view(B, 1, 1, 1, T) & valid_q).expand(B, 1, T, K, T)
        weights = safe_masked_softmax(
            torch.cat([local_scores, hist_scores], dim=-1),
            torch.cat([local_allowed, hist_allowed], dim=-1),
        )
        attn_out = torch.matmul(weights[..., :K], v) + torch.einsum("bhtku,bhud->bhtkd", weights[..., K:], v_state)
        x = x + self.out(attn_out.permute(0, 2, 3, 1, 4).reshape(B, T, K, d))

        gate, val = self.w_in(self.ffn_norm(x)).chunk(2, dim=-1)
        x = x + self.w_out(F.silu(gate) * val)
        return x.masked_fill(~active_step.unsqueeze(-1).unsqueeze(-1), 0.0)


class _EventCausalBlock(nn.Module):
    """Event-Native 因果注意力块（HSTU/ALiBi-Δt 风格），直接处理未压扁的原始事件流 [B, L_e, d]。"""

    def __init__(self, d_model: int, heads: int):
        super().__init__()
        if d_model % heads != 0:
            raise ValueError("d_model 必须能被 heads 整除")
        self.heads = heads
        self.head_dim = d_model // heads
        self.scale = self.head_dim ** -0.5
        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.out = nn.Linear(d_model, d_model, bias=False)
        self.time_decay = nn.Parameter(torch.linspace(0.05, 1.5, heads).view(1, heads, 1, 1))

        self.norm2 = RMSNorm(d_model)
        inner = max(d_model, ((int(d_model * 8 / 3) + 15) // 16) * 16)
        self.w_in = nn.Linear(d_model, 2 * inner, bias=False)
        self.w_out = nn.Linear(inner, d_model, bias=False)

    def forward(self, x: torch.Tensor, ev_time: torch.Tensor, ev_valid: torch.Tensor) -> torch.Tensor:
        B, L, d = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = self.q_norm(q.view(B, L, self.heads, self.head_dim).transpose(1, 2))
        k = self.k_norm(k.view(B, L, self.heads, self.head_dim).transpose(1, 2))
        v = v.view(B, L, self.heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        dt = (ev_time.unsqueeze(2) - ev_time.unsqueeze(1)).clamp_min(0.0)
        scores = scores - F.softplus(self.time_decay) * torch.log1p(dt).unsqueeze(1).to(q.dtype)

        causal = torch.ones(L, L, dtype=torch.bool, device=x.device).tril()
        allowed = causal.view(1, 1, L, L) & ev_valid.view(B, 1, 1, L) & ev_valid.view(B, 1, L, 1)
        w = safe_masked_softmax(scores, allowed)
        attn = torch.matmul(w, v).transpose(1, 2).reshape(B, L, d)
        x = x + self.out(attn)

        gate, val = self.w_in(self.norm2(x)).chunk(2, dim=-1)
        x = x + self.w_out(F.silu(gate) * val)
        return x.masked_fill(~ev_valid.unsqueeze(-1), 0.0)


class ReferenceWorldModelCore(WorldModelCore):
    """第 3 层世界模型参考主干：100% 领域无关，同时支持宏步因果与 Event-Native 事件流因果建模。"""

    def __init__(
        self,
        d_model: int = 64,
        depth: int = 2,
        heads: int = 4,
        max_periods: int = 64,
        *,
        event_layers: int = 0,
        strict_runtime_validate: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.depth = depth
        self.event_layers = event_layers
        self.heads = heads
        self.strict_runtime_validate = strict_runtime_validate
        self.layers = nn.ModuleList([_FactoredCausalBlock(d_model, heads, max_periods) for _ in range(depth)])
        self.norm = RMSNorm(d_model)
        self.event_blocks = nn.ModuleList([_EventCausalBlock(d_model, heads) for _ in range(event_layers)])
        self.event_norm = RMSNorm(d_model) if event_layers > 0 else None

    def forward(self, seam: SeamTensor) -> SeamTensor:
        if self.strict_runtime_validate:
            validate_seam(seam, expected_d=self.d_model)
        x = seam.tokens
        for layer in self.layers:
            x = layer(x, seam.step_valid, seam.step_delta_t, seam.pad_mask, seam.state_slot_index, seam.absence_mode)
        active = seam.pad_mask.unsqueeze(1).expand_as(seam.step_valid) if seam.absence_mode == "continuous" else seam.step_valid
        x = self.norm(x).masked_fill(~active.unsqueeze(-1).unsqueeze(-1), 0.0)

        ev_out = seam.event_tokens
        if seam.event_tokens is not None and seam.event_valid is not None and seam.event_time is not None and self.event_layers > 0:
            eh = seam.event_tokens
            for eblk in self.event_blocks:
                eh = eblk(eh, seam.event_time, seam.event_valid)
            assert self.event_norm is not None
            ev_out = self.event_norm(eh).masked_fill(~seam.event_valid.unsqueeze(-1), 0.0)

        out = seam.with_tokens(x, new_event_tokens=ev_out)
        if self.strict_runtime_validate:
            validate_seam(out, expected_k=seam.num_slots, expected_d=self.d_model)
        return out


class ReferenceTaskHead(nn.Module):
    """第 4 层统一任务头：支持 binary / multiclass / continuous_dist / uplift 与 Event-Native 目标-历史交叉注意力 entity_ranking。"""

    def __init__(
        self,
        task_specs: Sequence[TaskSpec],
        d_model: int,
        entity_encoder: Optional[EntityEncoder] = None,
        heads: int = 4,
    ):
        super().__init__()
        self.task_specs = {t.name: t for t in task_specs}
        self.d_model = d_model
        self.heads_count = heads
        self.entity_encoder = entity_encoder

        self.task_queries = nn.ParameterDict()
        self.heads = nn.ModuleDict()
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.readout_norm = RMSNorm(d_model)

        has_ranking = any(s.task_type == "entity_ranking" for s in task_specs)
        if has_ranking:
            self.xa_q = nn.Linear(d_model, d_model, bias=False)
            self.xa_k = nn.Linear(d_model, d_model, bias=False)
            self.xa_v = nn.Linear(d_model, d_model, bias=False)
            self.xa_out = nn.Linear(d_model, d_model, bias=False)
        else:
            self.xa_q = self.xa_k = self.xa_v = self.xa_out = None

        for spec in task_specs:
            self.task_queries[spec.name] = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
            if spec.task_type == "binary":
                self.heads[spec.name] = nn.Linear(d_model, 1)
            elif spec.task_type == "multiclass":
                self.heads[spec.name] = nn.Linear(d_model, spec.num_classes)
            elif spec.task_type == "continuous_dist":
                self.heads[spec.name] = nn.Linear(d_model, spec.horizon * spec.output_dim)
            elif spec.task_type == "entity_ranking":
                self.heads[spec.name] = nn.Linear(d_model, d_model, bias=False)
            elif spec.task_type == "uplift":
                self.heads[spec.name] = nn.Linear(d_model, spec.output_dim)

    def _readout(self, seam: SeamTensor, task_name: str) -> torch.Tensor:
        state_seq = seam.state_tokens
        B = state_seq.shape[0]
        active = seam.pad_mask.unsqueeze(1).expand_as(seam.step_valid) if seam.absence_mode == "continuous" else seam.step_valid
        q = self.task_queries[task_name].expand(B, -1, -1)
        k = self.k_proj(state_seq)
        v = self.v_proj(state_seq)
        scores = torch.matmul(q, k.transpose(-1, -2)) * (self.d_model ** -0.5)
        weights = safe_masked_softmax(scores, active.unsqueeze(1))
        pooled = torch.matmul(weights, v).squeeze(1)
        return self.readout_norm(pooled)

    def query_events(self, candidate_vecs: torch.Tensor, seam: SeamTensor) -> torch.Tensor:
        """多头目标-历史交叉注意力：候选向量 [B, N_cand, d] 直接查询未压扁事件流（无事件流时退化查询宏态）。"""
        assert self.xa_q is not None and self.xa_k is not None and self.xa_v is not None and self.xa_out is not None
        B, N_cand, d = candidate_vecs.shape
        if seam.event_tokens is not None and seam.event_valid is not None:
            mem, mem_valid = seam.event_tokens, seam.event_valid
        else:
            mem = seam.state_tokens
            mem_valid = seam.pad_mask.unsqueeze(1).expand_as(seam.step_valid) if seam.absence_mode == "continuous" else seam.step_valid
        L = mem.shape[1]
        hd = d // self.heads_count
        q = self.xa_q(candidate_vecs).view(B, N_cand, self.heads_count, hd).transpose(1, 2)
        k = self.xa_k(mem).view(B, L, self.heads_count, hd).transpose(1, 2)
        v = self.xa_v(mem).view(B, L, self.heads_count, hd).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-1, -2)) * (hd ** -0.5)
        allowed = mem_valid.view(B, 1, 1, L).expand(B, self.heads_count, N_cand, L)
        w = safe_masked_softmax(scores, allowed)
        ctx = torch.matmul(w, v).transpose(1, 2).reshape(B, N_cand, d)
        return self.xa_out(ctx)

    def forward(
        self,
        seam: SeamTensor,
        *,
        candidate_entity_ids: Optional[Dict[str, torch.Tensor]] = None,
        candidate_ext_emb: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:
        outputs: Dict[str, torch.Tensor] = {}
        for name, spec in self.task_specs.items():
            user_vec = self._readout(seam, name)
            if spec.task_type == "binary":
                outputs[name] = self.heads[name](user_vec).squeeze(-1)
            elif spec.task_type == "multiclass":
                outputs[name] = self.heads[name](user_vec)
            elif spec.task_type == "continuous_dist":
                outputs[name] = self.heads[name](user_vec).view(user_vec.shape[0], spec.horizon, spec.output_dim)
            elif spec.task_type == "entity_ranking":
                if self.entity_encoder is None:
                    raise ValueError(f"entity_ranking 任务 {name} 需要提供 entity_encoder")
                c_ids = None if candidate_entity_ids is None else candidate_entity_ids.get(name)
                c_ext = None if candidate_ext_emb is None else candidate_ext_emb.get(name)
                cand_vec = self.entity_encoder(c_ids, c_ext)  # [B, N_cand, d]
                if seam.has_event_stream:
                    # Event-Native 目标-历史交叉注意力：候选直接匹配全量事件轨迹！
                    ctx = self.query_events(cand_vec, seam)
                    q_ctx = self.heads[name](ctx + user_vec.unsqueeze(1))
                    outputs[name] = (q_ctx * cand_vec).sum(dim=-1) * (self.d_model ** -0.5)
                else:
                    q_user = self.heads[name](user_vec).unsqueeze(1)
                    outputs[name] = torch.matmul(q_user, cand_vec.transpose(-1, -2)).squeeze(1) * (self.d_model ** -0.5)
            elif spec.task_type == "uplift":
                outputs[name] = self.heads[name](user_vec)  # [B, output_dim]：对照组与各作用组预测值
        return outputs
