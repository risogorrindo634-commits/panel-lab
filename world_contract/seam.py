#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
WM-Contract v1 硬契约边界（The Seam）抽象协议与纯 PyTorch 轻量参考实现。

特点：
1. 固定末槽 slot K-1 为全局状态槽 [STATE_t]，兼容分解因果注意力与全槽因果注意力；
2. 全链路零跨用户算子（仅使用 RMSNorm），保证微批切片与用户置换逐位一致；
3. 同一个 WorldModelCore 实例可零改动处理 Tier-0 / Tier-1 / Tier-2 全部数据形态。
"""
from __future__ import annotations

import abc
import hashlib
from typing import Dict, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .schema import (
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
    weights = torch.softmax(masked, dim=-1)
    return weights.masked_fill(~allowed.any(dim=-1, keepdim=True), 0.0)


class EntityEncoder(nn.Module):
    """三模式可切换实体编码器（id | hash_rq | ext_emb）。"""

    def __init__(self, slots: Sequence[EntitySlotSpec], d_model: int, ext_emb_dim: int = 0):
        super().__init__()
        self.slots = tuple(slots)
        self.d_model = d_model
        self.ext_emb_dim = ext_emb_dim

        tables = nn.ModuleList()
        for slot in self.slots:
            if slot.mode == "id":
                tables.append(nn.Embedding(slot.vocab_size, d_model))
            elif slot.mode == "hash_rq":
                tables.append(nn.ModuleList([nn.Embedding(slot.vocab_size, d_model) for _ in range(slot.num_hashes)]))
            elif slot.mode == "ext_emb":
                tables.append(nn.Identity())
        self.tables = tables
        self.ext_proj = nn.Linear(ext_emb_dim, d_model, bias=False) if ext_emb_dim > 0 else None

    def forward(
        self,
        entity_ids: Optional[torch.Tensor] = None,
        ext_emb: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        out: Optional[torch.Tensor] = None
        if entity_ids is not None and len(self.slots) > 0:
            for idx, (slot, table) in enumerate(zip(self.slots, self.tables)):
                ids = entity_ids[..., idx].long()
                if slot.mode == "id":
                    emb = table(ids)
                elif slot.mode == "hash_rq":
                    emb = 0
                    for h_idx, sub_table in enumerate(table):
                        prime = _HASH_PRIMES[h_idx % len(_HASH_PRIMES)]
                        bucket = torch.remainder(ids * prime + (h_idx + 1) * 17, slot.vocab_size)
                        emb = emb + sub_table(bucket)
                    emb = emb / float(slot.num_hashes)
                else:
                    continue
                out = emb if out is None else (out + emb)
        if ext_emb is not None and self.ext_proj is not None:
            ext_vec = self.ext_proj(ext_emb)
            out = ext_vec if out is None else (out + ext_vec)
        if out is None:
            ref = entity_ids if entity_ids is not None else ext_emb
            assert ref is not None
            return torch.zeros(*ref.shape[:-1], self.d_model, device=ref.device, dtype=torch.float32)
        return out


class DomainFrontEnd(nn.Module, abc.ABC):
    """第 2 层域适配层抽象协议：将任意数据域 EventStateBatch 压缩为定长 SeamTensor。"""

    @abc.abstractmethod
    def forward(self, batch: EventStateBatch) -> SeamTensor:
        raise NotImplementedError


class WorldModelCore(nn.Module, abc.ABC):
    """第 3 层世界模型主干抽象协议：100% 与数据域解耦，消费并输出 SeamTensor。"""

    @abc.abstractmethod
    def forward(self, seam: SeamTensor) -> SeamTensor:
        raise NotImplementedError


class ReferenceFrontEnd(DomainFrontEnd):
    """轻量参考域适配层：同时支持 Tier-0 / Tier-1 / Tier-2 任意轨道组合。"""

    def __init__(
        self,
        spec: DomainSpec,
        *,
        num_slots: int = 4,
        d_model: int = 64,
        max_sub_steps: int = 16,
        max_event_types: int = 32,
    ):
        super().__init__()
        if num_slots < 1:
            raise ValueError("num_slots K 必须 >= 1")
        self.spec = spec
        self.num_slots = num_slots
        self.d_model = d_model
        self.max_sub_steps = max_sub_steps
        self.schema_fingerprint = spec.schema_fingerprint()

        self.num_proj = nn.Linear(2 * len(spec.numeric_cols), d_model) if spec.numeric_cols else None
        self.sub_pos_emb = nn.Embedding(max_sub_steps, d_model)
        self.cat_embs = nn.ModuleList([nn.Embedding(c.n_values + 1, d_model) for c in spec.categorical_cols])
        self.hist_proj = nn.Linear(2 * len(spec.hist_label_cols), d_model) if spec.hist_label_cols else None

        self.has_track_e_spec = bool(spec.entity_slots or spec.event_attr_cols or spec.event_ext_emb_dim > 0)
        self.event_type_emb = nn.Embedding(max_event_types, d_model)
        self.passive_emb = nn.Embedding(2, d_model)
        self.offset_proj = nn.Linear(1, d_model)
        self.entity_encoder = EntityEncoder(spec.entity_slots, d_model, ext_emb_dim=spec.event_ext_emb_dim)
        self.event_attr_proj = nn.Linear(2 * len(spec.event_attr_cols), d_model) if spec.event_attr_cols else None

        self.ctx_num_proj = nn.Linear(2 * len(spec.context_num_cols), d_model) if spec.context_num_cols else None
        self.ctx_cat_embs = nn.ModuleList([nn.Embedding(c.n_values + 1, d_model) for c in spec.context_cat_cols])

        self.slot_queries = nn.Parameter(torch.randn(num_slots, d_model) * 0.02)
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
        tok = tok + self.offset_proj(track_e.sub_step_offset.unsqueeze(-1))
        tok = tok + self.entity_encoder(track_e.entity_ids, track_e.ext_emb)
        if self.event_attr_proj is not None and track_e.num_attrs.shape[-1] > 0:
            attr_in = torch.cat([track_e.num_attrs, track_e.attr_valid.to(track_e.num_attrs.dtype)], dim=-1)
            tok = tok + self.event_attr_proj(attr_in)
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
        validate_batch(batch)
        B, T = batch.batch_size, batch.num_steps

        step_tokens = []
        step_masks = []
        if batch.track_s is not None:
            s_tok, s_mask = self._encode_track_s(batch.track_s)
            step_tokens.append(s_tok)
            step_masks.append(s_mask)
        if batch.track_e is not None:
            e_tok, e_mask = self._encode_track_e(batch.track_e)
            step_tokens.append(e_tok)
            step_masks.append(e_mask)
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

        agg = agg.masked_fill(~batch.step_valid.unsqueeze(-1).unsqueeze(-1), 0.0)
        seam = SeamTensor(
            tokens=agg,
            step_valid=batch.step_valid,
            step_delta_t=batch.step_delta_t,
            pad_mask=batch.pad_mask,
            schema_fingerprint=self.schema_fingerprint,
            stats_fingerprint=self.stats_fingerprint(),
            state_slot_index=self.num_slots - 1,
        )
        validate_seam(seam, expected_k=self.num_slots, expected_d=self.d_model)
        return seam


class _FactoredCausalBlock(nn.Module):
    """标准分解因果注意力块：期内全槽互看，跨期只看历史末槽 [STATE_t]。"""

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
        self.ffn_norm = RMSNorm(d_model)
        self.w_in = nn.Linear(d_model, 4 * d_model, bias=False)
        self.w_out = nn.Linear(2 * d_model, d_model, bias=False)
        self.max_periods = max_periods

    def forward(self, x: torch.Tensor, step_valid: torch.Tensor) -> torch.Tensor:
        B, T, K, d = x.shape
        h = self.attn_norm(x)
        q, k, v = self.qkv(h).view(B, T, K, 3, self.heads, self.head_dim).permute(3, 0, 4, 1, 2, 5)
        q, k = self.q_norm(q), self.k_norm(k)

        k_state, v_state = k[:, :, :, -1], v[:, :, :, -1]

        local_scores = torch.matmul(q, k.transpose(-1, -2)) * self.scale + self.period_bias[:, 0].view(1, -1, 1, 1, 1)
        pos = torch.arange(T, device=x.device)
        dist = (pos.unsqueeze(1) - pos.unsqueeze(0)).clamp(0, self.max_periods - 1)
        hist_scores = (
            torch.einsum("bhtkd,bhud->bhtku", q, k_state) * self.scale
            + self.period_bias[:, dist].unsqueeze(0).unsqueeze(3)
        )

        valid_q = step_valid.view(B, 1, T, 1, 1)
        earlier = torch.ones(T, T, dtype=torch.bool, device=x.device).tril(-1)
        local_allowed = valid_q.expand(B, 1, T, K, K)
        hist_allowed = (earlier.view(1, 1, T, 1, T) & step_valid.view(B, 1, 1, 1, T)).expand(B, 1, T, K, T)
        weights = safe_masked_softmax(torch.cat([local_scores, hist_scores], dim=-1),
                                      torch.cat([local_allowed, hist_allowed], dim=-1))
        attn_out = torch.matmul(weights[..., :K], v) + torch.einsum("bhtku,bhud->bhtkd", weights[..., K:], v_state)
        x = x + self.out(attn_out.permute(0, 2, 3, 1, 4).reshape(B, T, K, d))

        gate, val = self.w_in(self.ffn_norm(x)).chunk(2, dim=-1)
        x = x + self.w_out(F.silu(gate) * val)
        return x.masked_fill(~step_valid.unsqueeze(-1).unsqueeze(-1), 0.0)


class ReferenceWorldModelCore(WorldModelCore):
    """第 3 层世界模型参考主干：100% 领域无关，直接消费和输出 SeamTensor。"""

    def __init__(self, d_model: int = 64, depth: int = 2, heads: int = 4, max_periods: int = 64):
        super().__init__()
        self.d_model = d_model
        self.layers = nn.ModuleList([_FactoredCausalBlock(d_model, heads, max_periods) for _ in range(depth)])
        self.norm = RMSNorm(d_model)

    def forward(self, seam: SeamTensor) -> SeamTensor:
        validate_seam(seam, expected_d=self.d_model)
        x = seam.tokens
        for layer in self.layers:
            x = layer(x, seam.step_valid)
        x = self.norm(x).masked_fill(~seam.step_valid.unsqueeze(-1).unsqueeze(-1), 0.0)
        out = seam.with_tokens(x)
        validate_seam(out, expected_k=seam.num_slots, expected_d=self.d_model)
        return out


class ReferenceTaskHead(nn.Module):
    """第 4 层统一任务头：支持 binary / multiclass / continuous_dist（Task-Query 读出）与 entity_ranking。"""

    def __init__(self, task_specs: Sequence[TaskSpec], d_model: int, entity_encoder: Optional[EntityEncoder] = None):
        super().__init__()
        self.task_specs = {t.name: t for t in task_specs}
        self.d_model = d_model
        self.entity_encoder = entity_encoder

        self.task_queries = nn.ParameterDict()
        self.heads = nn.ModuleDict()
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.readout_norm = RMSNorm(d_model)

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

    def _readout(self, seam: SeamTensor, task_name: str) -> torch.Tensor:
        state_seq = seam.state_tokens
        B = state_seq.shape[0]
        q = self.task_queries[task_name].expand(B, -1, -1)
        k = self.k_proj(state_seq)
        v = self.v_proj(state_seq)
        scores = torch.matmul(q, k.transpose(-1, -2)) * (self.d_model ** -0.5)
        weights = safe_masked_softmax(scores, seam.step_valid.unsqueeze(1))
        pooled = torch.matmul(weights, v).squeeze(1)
        return self.readout_norm(pooled)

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
                cand_vec = self.entity_encoder(c_ids, c_ext)
                q_user = self.heads[name](user_vec).unsqueeze(1)
                outputs[name] = torch.matmul(q_user, cand_vec.transpose(-1, -2)).squeeze(1) * (self.d_model ** -0.5)
        return outputs
