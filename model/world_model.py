#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
「用户行为世界模型」生产级 V3 架构实现（严格遵循 WM-Contract v1）。

设计依据（来自双域 VK-LSVD 与 Yambda 实证消融与公平审计）：
1. 双粒度 Event-Native Seam：宏观周期槽 [B, T, K, d]（末槽 [STATE_t]）承载跨期活跃与连续缺席动力学，
   事件原生轨 [B, L_e, d] 保留细粒度行为脉冲与纯内容语义，彻底规避固定槽压缩瓶颈。
2. 零跨用户与严格因果（红线 1 & 4）：全网仅使用 RMSNorm，无任何 BatchNorm 或批内跨用户统计；
   宏观层与事件层均采用严格下三角因果注意力 + 连续时间衰减偏置。
3. V3 Pairwise-Interaction 交叉注意力：在目标-历史交叉注意力中直接注入零 dropout 的逐事件精确几何
   与交互反馈张量（精确余弦、学习度量余弦、-L2、反馈加权与连续近因衰减），同时偏置注意力 logit
   并参与事件级 Value 聚合，解决标准 Q·K^T 投影模糊精确匹配的问题。
4. 窗口内对比自监督与零样本推演（next_content_emb）：严格基于窗口内历史事件训练 InfoNCE，
   同时提供零标签 Zero-Shot 候选打分与分层学习率参数分组（PARAM_GROUPS）。

本模块不直接接触任何数据路径、标签表或 PanelReader（01 §8、03 §1）。
"""
from __future__ import annotations

import math
from typing import Dict, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from world_contract.schema import VALID_ABSENCE_MODES, EventStateBatch, SeamTensor, TaskSpec
from world_contract.seam import (
    ContinuousTimeEncoder,
    DomainFrontEnd,
    EntityEncoder,
    WorldModelCore,
)
from world_contract.validator import ContractViolation, validate_batch, validate_seam


def _last_valid_index(mask: torch.Tensor) -> torch.Tensor:
    """返回二维布尔掩码 `[B, L]` 中每行最后一个 True 的下标；全 False 时回退为 0。

    注意：TrackE 展平为 `[B, T*M]` 或 TrackS 存在中间缺席步时，有效位是非连续的，
    严禁使用 `mask.sum(dim=1) - 1`（否则会落到中间的 padding 零槽）。
    """
    L = mask.shape[1]
    idx = torch.arange(L, device=mask.device, dtype=torch.long).unsqueeze(0)
    return torch.where(mask, idx, torch.zeros_like(idx)).max(dim=1).values


def _anchor_macro_state(seam_out: SeamTensor) -> torch.Tensor:
    """提取锚点处的宏观状态向量 `[B, d]`。

    - `absence_mode == "continuous"`：末步 `T - 1` 已吸收尾部缺席演化（且补位用户 `pad_mask=False`
      已严格清零），直接取 `state_tokens[:, -1]`；
    - `absence_mode == "zero_mask"`：取 `step_valid` 最后一个有效步下标对应的状态。
    """
    state_seq = seam_out.state_tokens  # [B, T, d]
    if seam_out.absence_mode == "continuous":
        return state_seq[:, -1]
    B = state_seq.shape[0]
    last_t = _last_valid_index(seam_out.step_valid)
    return state_seq[torch.arange(B, device=state_seq.device), last_t]


class RMSNorm(nn.Module):
    """零跨用户均方根归一化（红线 4，离线/在线单条推理逐位等价）。"""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * self.weight.float()).to(x.dtype)


class PerColumnPLR(nn.Module):
    """逐列周期非线性标量嵌入（Periodic-Linear-SiLU），用于连续时间与标量分布精细编码。"""

    def __init__(self, n_cols: int, d_col: int = 16, n_freq: int = 6) -> None:
        super().__init__()
        if n_cols <= 0:
            raise ValueError(f"n_cols 必须为正整数，收到 {n_cols}")
        self.n_cols = int(n_cols)
        self.d_col = int(d_col)
        self.n_freq = int(n_freq)
        self.freq = nn.Parameter(torch.randn(self.n_cols, self.n_freq) * 0.5)
        scale = 1.0 / math.sqrt(2 * self.n_freq + 1)
        self.w = nn.Parameter(torch.randn(self.n_cols, 2 * self.n_freq + 1, self.d_col) * scale)
        self.b = nn.Parameter(torch.zeros(self.n_cols, self.d_col))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [..., n_cols] -> [..., n_cols * d_col]
        ang = 2.0 * math.pi * x.unsqueeze(-1) * self.freq
        feat = torch.cat([x.unsqueeze(-1), torch.sin(ang), torch.cos(ang)], dim=-1)
        out = torch.einsum("...cf,cfd->...cd", feat, self.w) + self.b
        return F.silu(out).flatten(-2)


class SwiGLU(nn.Module):
    """门控前馈网络，零跨用户操作。"""

    def __init__(self, d_model: int, mult: float = 2.0, dropout: float = 0.1) -> None:
        super().__init__()
        hid = max(16, int(d_model * mult))
        self.w12 = nn.Linear(d_model, 2 * hid, bias=False)
        self.w3 = nn.Linear(hid, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.drop(self.w3(F.silu(a) * b))


class CausalTimeBiasBlock(nn.Module):
    """严格因果 + 连续时间衰减 + 相对位置衰减的 HSTU/Transformer 块（零跨用户）。"""

    def __init__(self, d_model: int, heads: int = 8, dropout: float = 0.1) -> None:
        super().__init__()
        if d_model % heads != 0:
            raise ValueError(f"d_model={d_model} 必须能被 heads={heads} 整除")
        self.d_model = int(d_model)
        self.heads = int(heads)
        self.head_dim = self.d_model // self.heads
        self.scale = self.head_dim ** -0.5

        self.norm1 = RMSNorm(self.d_model)
        self.qkv = nn.Linear(self.d_model, 3 * self.d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.out_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.drop = nn.Dropout(dropout)

        # 每个注意力头拥有独立的可学习连续时间衰减与相对位置衰减率
        self.time_decay = nn.Parameter(torch.linspace(0.05, 1.2, self.heads).view(1, self.heads, 1, 1))
        self.pos_decay = nn.Parameter(torch.linspace(0.005, 0.08, self.heads).view(1, self.heads, 1, 1))

        self.norm2 = RMSNorm(self.d_model)
        self.ffn = SwiGLU(self.d_model, mult=2.0, dropout=dropout)

    def forward(
        self,
        x: torch.Tensor,          # [B, L, d]
        times: torch.Tensor,      # [B, L] 单调不减连续时间
        valid: torch.Tensor,      # [B, L] bool
    ) -> torch.Tensor:
        B, L, d = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, L, 3, self.heads, self.head_dim)
        q = self.q_norm(qkv[:, :, 0].transpose(1, 2))  # [B, H, L, Dh]
        k = self.k_norm(qkv[:, :, 1].transpose(1, 2))
        v = qkv[:, :, 2].transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # [B, H, L, L]
        dt = (times.unsqueeze(2) - times.unsqueeze(1)).clamp(min=0.0)  # [B, L, L]
        pos = torch.arange(L, device=x.device, dtype=x.dtype)
        dpos = (pos.unsqueeze(1) - pos.unsqueeze(0)).clamp(min=0.0).unsqueeze(0)  # [1, L, L]
        bias = (
            -F.softplus(self.time_decay) * torch.log1p(dt).unsqueeze(1)
            - F.softplus(self.pos_decay) * dpos.unsqueeze(1)
        )
        scores = scores + bias

        # 严格因果掩码（允许自身位，防止全 -inf 产生 NaN）；在 fp32 下计算 softmax 保障昇腾 bf16 精度
        causal = torch.tril(torch.ones(L, L, device=x.device, dtype=torch.bool))
        key_ok = valid[:, None, None, :] & causal[None, None, :, :]
        eye = torch.eye(L, device=x.device, dtype=torch.bool)[None, None, :, :]
        scores = scores.masked_fill(~(key_ok | eye), -1e4)

        attn = self.drop(torch.softmax(scores.float(), dim=-1).to(x.dtype))
        ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, L, d)
        x = x + self.drop(self.out_proj(ctx))
        x = x + self.ffn(self.norm2(x))
        return x * valid.unsqueeze(-1).to(x.dtype)


class EventNativeFrontEnd(DomainFrontEnd):
    """符合 WM-Contract v1 的多模态双粒度域适配层（支持 Tier-0/1/2 + 连续缺席 + 在线查表）。"""

    def __init__(
        self,
        spec,
        *,
        num_slots: int = 4,
        d_model: int = 128,
        external_tables: Optional[Mapping[str, torch.Tensor]] = None,
        absence_mode: str = "continuous",
        preserve_event_stream: bool = True,
        strict_runtime_validate: bool = False,
    ) -> None:
        super().__init__()
        if num_slots < 1:
            raise ValueError("num_slots K 必须 >= 1")
        if absence_mode not in VALID_ABSENCE_MODES:
            raise ContractViolation(f"absence_mode 非法: {absence_mode}（允许 {VALID_ABSENCE_MODES}）")
        self.spec = spec
        self.num_slots = int(num_slots)
        self.d_model = int(d_model)
        self.absence_mode = str(absence_mode)
        self.preserve_event_stream = bool(preserve_event_stream)
        self.strict_runtime_validate = bool(strict_runtime_validate)
        self._stats_fp = f"event_native_v3:{spec.schema_fingerprint()[:16]}"

        # 连续时间与缺席步编码
        self.step_time_enc = ContinuousTimeEncoder(d_model)
        self.absent_slots = nn.Parameter(torch.randn(1, 1, num_slots, d_model) * 0.02)

        # Track S 连续状态编码
        self.n_num = len(spec.numeric_cols)
        self.n_cat = len(spec.categorical_cols)
        self.n_hist = len(spec.hist_label_cols)
        if self.n_num > 0:
            self.num_plr = PerColumnPLR(self.n_num, d_col=12, n_freq=4)
            self.num_proj = nn.Linear(self.n_num * 12 + self.n_num, d_model)
        else:
            self.num_plr = None
            self.num_proj = None
        if self.n_cat > 0:
            self.cat_embs = nn.ModuleList([nn.Embedding(c.n_values + 1, d_model) for c in spec.categorical_cols])
        else:
            self.cat_embs = nn.ModuleList()
        self.hist_proj = nn.Linear(self.n_hist * 2, d_model) if self.n_hist > 0 else None

        # Track E 离散事件编码（含外部纯内容向量在线查表 + 因果群体状态 + 连续事件间隔）
        self.entity_encoder = EntityEncoder(
            spec.entity_slots,
            d_model=d_model,
            ext_emb_dim=spec.event_ext_emb_dim,
            external_tables=external_tables,
        )
        self.ev_type_emb = nn.Embedding(64, d_model)
        self.ev_passive_emb = nn.Embedding(2, d_model)
        self.ev_time_enc = ContinuousTimeEncoder(d_model)
        self.n_ev_attr = len(spec.event_attr_cols)
        self.ev_attr_proj = nn.Linear(self.n_ev_attr * 2, d_model) if self.n_ev_attr > 0 else None
        self.ev_state_dim = int(spec.event_entity_state_dim)
        self.ev_state_proj = nn.Linear(self.ev_state_dim * 2, d_model) if self.ev_state_dim > 0 else None
        self.ev_in_norm = RMSNorm(d_model)

        # Track C 环境上下文编码
        self.n_ctx_num = len(spec.context_num_cols)
        self.ctx_num_proj = nn.Linear(self.n_ctx_num * 2, d_model) if self.n_ctx_num > 0 else None
        self.ctx_cat_embs = nn.ModuleList([nn.Embedding(c.n_values + 1, d_model) for c in spec.context_cat_cols])

        # 步内局部聚合器：将 Track S/E/C 压入固定 K 槽（末槽 K-1 为 [STATE_t]）
        self.slot_queries = nn.Parameter(torch.randn(1, 1, num_slots, d_model) * 0.02)
        self.slot_norm = RMSNorm(d_model)
        self.slot_ffn = SwiGLU(d_model, mult=2.0, dropout=0.05)

    def stats_fingerprint(self) -> str:
        return self._stats_fp

    def _encode_track_s(self, batch: EventStateBatch) -> Optional[torch.Tensor]:
        if batch.track_s is None:
            return None
        ts = batch.track_s
        B, T, L_sub = ts.sub_step_present.shape
        device = ts.sub_step_present.device
        dtype = ts.numeric.dtype if ts.numeric is not None else torch.float32
        h = torch.zeros(B, T, L_sub, self.d_model, device=device, dtype=dtype)
        if ts.numeric is not None and self.num_plr is not None and self.num_proj is not None:
            v_f = ts.numeric_valid.to(dtype)
            clean_x = torch.where(ts.numeric_valid, ts.numeric, torch.zeros_like(ts.numeric))
            plr = self.num_plr(clean_x)
            h = h + self.num_proj(torch.cat([plr, v_f], dim=-1))
        if ts.categorical is not None and len(self.cat_embs) > 0:
            for j, emb in enumerate(self.cat_embs):
                h = h + emb(ts.categorical[..., j].clamp(min=0, max=emb.num_embeddings - 1))
        sub_m = ts.sub_step_present.unsqueeze(-1).to(dtype)
        denom = sub_m.sum(dim=2).clamp(min=1.0)
        pooled = (h * sub_m).sum(dim=2) / denom  # [B, T, d]
        if ts.hist_labels is not None and self.hist_proj is not None:
            hv = ts.hist_label_valid.to(dtype)
            hx = torch.where(ts.hist_label_valid, ts.hist_labels, torch.zeros_like(ts.hist_labels))
            pooled = pooled + self.hist_proj(torch.cat([hx, hv], dim=-1))
        return pooled

    def _encode_track_e(
        self, batch: EventStateBatch
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        if batch.track_e is None:
            return None, None, None, None
        te = batch.track_e
        B, T, M = te.event_mask.shape
        device = te.event_mask.device
        dtype = te.sub_step_offset.dtype
        ev_valid = te.event_mask & batch.step_valid.unsqueeze(-1)  # [B, T, M]
        h = self.entity_encoder(te.entity_ids, te.ext_emb).to(dtype)
        h = h + self.ev_type_emb(te.event_type.clamp(0, 63))
        h = h + self.ev_passive_emb(te.is_passive.long())

        h = h + self.ev_time_enc(te.sub_step_offset, te.event_delta_t)

        if te.num_attrs is not None and self.ev_attr_proj is not None:
            av = te.attr_valid.to(dtype)
            ax = torch.where(te.attr_valid, te.num_attrs, torch.zeros_like(te.num_attrs))
            h = h + self.ev_attr_proj(torch.cat([ax, av], dim=-1))
        if te.entity_state is not None and self.ev_state_proj is not None:
            sv = te.entity_state_valid.to(dtype)
            sx = torch.where(te.entity_state_valid, te.entity_state, torch.zeros_like(te.entity_state))
            h = h + self.ev_state_proj(torch.cat([sx, sv], dim=-1))

        h = self.ev_in_norm(h) * ev_valid.unsqueeze(-1).to(dtype)

        # 步内平均池化贡献给宏观槽
        ev_m = ev_valid.unsqueeze(-1).to(dtype)
        step_pool = (h * ev_m).sum(dim=2) / ev_m.sum(dim=2).clamp(min=1.0)  # [B, T, d]

        # 构造事件原生连续时间轴：按 step_delta_t 累积步起点 + 步内相对偏移按步长缩放（保持量纲一致且严格单调）
        step_dt = batch.step_delta_t.to(dtype)
        step_origin = torch.cumsum(step_dt, dim=1) - step_dt
        ev_time = (step_origin.unsqueeze(-1) + te.sub_step_offset.to(dtype) * step_dt.unsqueeze(-1)).reshape(B, T * M)
        ev_tokens = h.reshape(B, T * M, self.d_model)
        ev_valid_flat = ev_valid.reshape(B, T * M)
        return step_pool, ev_tokens, ev_valid_flat, ev_time

    def _encode_track_c(self, batch: EventStateBatch, T: int, dtype: torch.dtype) -> Optional[torch.Tensor]:
        if batch.track_c is None:
            return None
        tc = batch.track_c
        B = batch.batch_size
        device = batch.step_present.device
        out = torch.zeros(B, T, self.d_model, device=device, dtype=dtype)
        if tc.context_num is not None and self.ctx_num_proj is not None:
            cv = tc.context_valid.to(dtype)
            cx = torch.where(tc.context_valid, tc.context_num, torch.zeros_like(tc.context_num))
            c_h = self.ctx_num_proj(torch.cat([cx, cv], dim=-1))
            if c_h.shape[1] == 1:
                c_h = c_h.expand(B, T, -1)
            out = out + c_h
        if tc.context_cat is not None and len(self.ctx_cat_embs) > 0:
            for j, emb in enumerate(self.ctx_cat_embs):
                ce = emb(tc.context_cat[..., j].clamp(min=0, max=emb.num_embeddings - 1))
                if ce.shape[1] == 1:
                    ce = ce.expand(B, T, -1)
                out = out + ce
        return out

    def forward(self, batch: EventStateBatch, stats_fingerprint: str = "") -> SeamTensor:
        if self.strict_runtime_validate:
            validate_batch(batch)
        B, T = batch.batch_size, batch.num_steps
        device = batch.step_present.device
        dtype = batch.step_delta_t.dtype

        step_s = self._encode_track_s(batch)
        step_e, ev_tokens, ev_valid, ev_time = self._encode_track_e(batch)
        step_c = self._encode_track_c(batch, T, dtype)

        step_summary = self.step_time_enc(torch.zeros_like(batch.step_delta_t), batch.step_delta_t)
        if step_s is not None:
            step_summary = step_summary + step_s
        if step_e is not None:
            step_summary = step_summary + step_e
        if step_c is not None:
            step_summary = step_summary + step_c

        # 展开到 K 槽：槽 0..K-2 融合多轨查询，末槽 K-1 固定为 [STATE_t]
        tokens = step_summary.unsqueeze(2) + self.slot_queries.expand(B, T, self.num_slots, self.d_model)
        tokens = tokens + self.slot_ffn(self.slot_norm(tokens))

        # 缺席步处理：continuous 模式下真实用户缺席步携带可学习缺席嵌入 + 连续时间编码，仅 pad_mask=False 置零
        step_valid = batch.step_valid
        if self.absence_mode == "continuous":
            absent_real = (~batch.step_present) & batch.pad_mask.unsqueeze(1)
            absent_vec = self.absent_slots.expand(B, T, self.num_slots, self.d_model) + self.step_time_enc(
                torch.zeros_like(batch.step_delta_t), batch.step_delta_t
            ).unsqueeze(2)
            tokens = torch.where(absent_real.unsqueeze(-1).unsqueeze(-1), absent_vec, tokens)
            tokens = tokens * batch.pad_mask.view(B, 1, 1, 1).to(dtype)
        else:
            tokens = tokens * step_valid.unsqueeze(-1).unsqueeze(-1).to(dtype)

        keep_ev = self.preserve_event_stream and (ev_tokens is not None)
        seam = SeamTensor(
            tokens=tokens,
            step_valid=step_valid,
            pad_mask=batch.pad_mask,
            step_delta_t=batch.step_delta_t,
            state_slot_index=self.num_slots - 1,
            schema_fingerprint=batch.spec.schema_fingerprint(),
            stats_fingerprint=stats_fingerprint or self._stats_fp,
            absence_mode=self.absence_mode,
            event_tokens=ev_tokens if keep_ev else None,
            event_valid=ev_valid if keep_ev else None,
            event_time=ev_time if keep_ev else None,
        )
        if self.strict_runtime_validate:
            validate_seam(seam, expected_k=self.num_slots, expected_d=self.d_model)
        return seam


class PairwiseHSTUWorldModelCore(WorldModelCore):
    """100% 域无关的共享动力学主干（同时支持纯宏观模式与 Event-Native 双粒度模式）。

    - 宏观轨 [B, T, K, d]：步内跨槽混合 + 跨期严格因果时间衰减 HSTU 块（显式消费 step_delta_t）。
    - 事件原生轨 [B, L_e, d]（可选）：当 SeamTensor 携带事件流且 event_layers > 0 时，执行严格因果事件动力学演化。
    """

    def __init__(
        self,
        *,
        d_model: int = 128,
        depth: int = 4,
        event_layers: int = 4,
        heads: int = 8,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.depth = int(depth)
        self.event_layers = int(event_layers)
        self.heads = int(heads)

        self.slot_mixers = nn.ModuleList([SwiGLU(d_model, mult=1.5, dropout=dropout) for _ in range(self.depth)])
        self.slot_norms = nn.ModuleList([RMSNorm(d_model) for _ in range(self.depth)])
        self.macro_blocks = nn.ModuleList([CausalTimeBiasBlock(d_model, heads=heads, dropout=dropout) for _ in range(self.depth)])
        self.macro_out_norm = RMSNorm(d_model)

        self.event_blocks = nn.ModuleList(
            [CausalTimeBiasBlock(d_model, heads=heads, dropout=dropout) for _ in range(self.event_layers)]
        )
        self.event_out_norm = RMSNorm(d_model) if self.event_layers > 0 else None

    def forward(self, seam: SeamTensor) -> SeamTensor:
        tokens = seam.tokens
        B, T, K, d = tokens.shape
        dtype = tokens.dtype

        # 宏观轨时间轴（显式累积 step_delta_t）
        macro_times = torch.cumsum(seam.step_delta_t.to(dtype), dim=1)  # [B, T]
        macro_valid = seam.pad_mask.unsqueeze(1).expand(B, T) if seam.absence_mode == "continuous" else seam.step_valid

        h = tokens
        for s_norm, s_mix, m_blk in zip(self.slot_norms, self.slot_mixers, self.macro_blocks):
            # 步内跨槽交互（零跨步、零跨用户）
            mean_slot = h.mean(dim=2, keepdim=True)
            h = h + s_mix(s_norm(h + mean_slot))
            # 按槽独立跨期因果递推（每个槽在 T 维上执行连续时间衰减因果注意力）
            h_flat = h.permute(0, 2, 1, 3).contiguous().view(B * K, T, d)
            t_rep = macro_times.unsqueeze(1).expand(B, K, T).reshape(B * K, T)
            v_rep = macro_valid.unsqueeze(1).expand(B, K, T).reshape(B * K, T)
            h_flat = m_blk(h_flat, t_rep, v_rep)
            h = h_flat.view(B, K, T, d).permute(0, 2, 1, 3).contiguous()

        h = self.macro_out_norm(h)
        if seam.absence_mode == "continuous":
            h = h * seam.pad_mask.view(B, 1, 1, 1).to(dtype)
        else:
            h = h * seam.step_valid.unsqueeze(-1).unsqueeze(-1).to(dtype)

        ev_out = seam.event_tokens
        if seam.has_event_stream and self.event_layers > 0 and self.event_out_norm is not None:
            assert seam.event_tokens is not None and seam.event_valid is not None and seam.event_time is not None
            eh = seam.event_tokens
            for e_blk in self.event_blocks:
                eh = e_blk(eh, seam.event_time.to(dtype), seam.event_valid)
            ev_out = self.event_out_norm(eh) * seam.event_valid.unsqueeze(-1).to(dtype)

        return SeamTensor(
            tokens=h,
            step_valid=seam.step_valid,
            pad_mask=seam.pad_mask,
            step_delta_t=seam.step_delta_t,
            state_slot_index=seam.state_slot_index,
            schema_fingerprint=seam.schema_fingerprint,
            stats_fingerprint=seam.stats_fingerprint,
            absence_mode=seam.absence_mode,
            event_tokens=ev_out,
            event_valid=seam.event_valid,
            event_time=seam.event_time,
        )


class PairwiseCrossAttnBlock(nn.Module):
    """V3 逐事件精确交互交叉注意力块：同时向注意力 logit 与聚合值注入零 dropout 逐事件匹配张量。"""

    def __init__(self, d_model: int, pair_dim: int = 8, heads: int = 8, dropout: float = 0.12) -> None:
        super().__init__()
        if d_model % heads != 0:
            raise ValueError(f"d_model={d_model} 必须能被 heads={heads} 整除")
        self.d_model = int(d_model)
        self.heads = int(heads)
        self.hdim = self.d_model // self.heads
        self.nq = RMSNorm(d_model)
        self.nh = RMSNorm(d_model)
        self.qp = nn.Linear(d_model, d_model, bias=False)
        self.kp = nn.Linear(d_model, d_model, bias=False)
        self.vp = nn.Linear(d_model, d_model, bias=False)
        self.op = nn.Linear(d_model, d_model, bias=False)
        self.qn = RMSNorm(self.hdim)
        self.kn = RMSNorm(self.hdim)

        self.pair_bias = nn.Sequential(nn.Linear(pair_dim, 32), nn.SiLU(), nn.Linear(32, heads))
        self.pair_val = nn.Sequential(nn.Linear(pair_dim, 32), nn.SiLU(), nn.Linear(32, 32))
        self.pv_out = nn.Linear(32 * heads, d_model, bias=False)
        self.drop = nn.Dropout(dropout)
        self.nf = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, mult=2.0, dropout=dropout)

    def forward(
        self,
        q: torch.Tensor,         # [B, K_cand, d]
        h: torch.Tensor,         # [B, L_e, d]
        p_feat: torch.Tensor,    # [B, K_cand, L_e, pair_dim]
        ev_valid: torch.Tensor,  # [B, L_e]
    ) -> torch.Tensor:
        B, K, _ = q.shape
        Ls = h.shape[1]
        Q = self.qn(self.qp(self.nq(q)).view(B, K, self.heads, self.hdim).transpose(1, 2))
        Kv = self.kn(self.kp(self.nh(h)).view(B, Ls, self.heads, self.hdim).transpose(1, 2))
        Vv = self.vp(self.nh(h)).view(B, Ls, self.heads, self.hdim).transpose(1, 2)

        pb = self.pair_bias(p_feat).permute(0, 3, 1, 2)  # [B, H, K, L]
        sc = torch.matmul(Q, Kv.transpose(-2, -1)) / math.sqrt(self.hdim) + pb
        # 若整条历史为空，回退到第 0 位防止 softmax(-inf) 产生 NaN，再乘以 has_any
        has_any = ev_valid.any(dim=1, keepdim=True)  # [B, 1]
        safe_valid = ev_valid.clone()
        safe_valid[:, 0] = safe_valid[:, 0] | (~has_any[:, 0])
        sc = sc.masked_fill(~safe_valid[:, None, None, :], -1e4)

        attn = self.drop(torch.softmax(sc.float(), dim=-1).to(q.dtype)) * has_any[:, None, None, :].to(q.dtype)
        ctx = torch.matmul(attn, Vv).transpose(1, 2).contiguous().view(B, K, self.d_model)
        pv = self.pair_val(p_feat)
        pv_agg = torch.einsum("bhkl,bklc->bkhc", attn, pv).contiguous().view(B, K, self.heads * 32)
        q = q + self.drop(self.op(ctx) + self.pv_out(pv_agg))
        q = q + self.ffn(self.nf(q))
        return q


class NextContentSSLHead(nn.Module):
    """窗口内严格因果对比自监督头（next_content_emb InfoNCE + 零标签 Zero-Shot 候选打分）。"""

    def __init__(self, d_model: int, content_dim: int) -> None:
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(d_model, d_model), RMSNorm(d_model), nn.SiLU(), nn.Linear(d_model, content_dim))
        self.logit_scale = nn.Parameter(torch.tensor(math.log(14.0)))

    def ssl_loss(
        self,
        event_tokens: torch.Tensor,  # [B, L, d]
        event_emb: torch.Tensor,     # [B, L, D_c] 冻结纯内容向量
        event_valid: torch.Tensor,   # [B, L] bool
        max_samples: int = 2048,
    ) -> torch.Tensor:
        """严格窗口内按单用户真实因果顺序配对下一条有效事件（支持跨步与跨缺席周，绝不触碰锚点后未来事件）。"""
        B, L = event_valid.shape
        if L < 2:
            return event_tokens.sum() * 0.0
        device = event_valid.device
        pos = torch.arange(L, device=device, dtype=torch.long).unsqueeze(0).expand(B, L)
        sentinel = torch.where(event_valid, pos, torch.full_like(pos, L))
        # 对位置 j > i 求最小有效下标（反向 cummin），纯单用户向量化、零跨用户
        next_idx_rev, _ = torch.cummin(sentinel[:, 1:].flip(dims=[1]), dim=1)
        next_idx = next_idx_rev.flip(dims=[1])  # [B, L - 1]
        has_next = event_valid[:, :-1] & (next_idx < L)
        safe_next = next_idx.clamp(max=L - 1)
        tgt_emb_all = event_emb.gather(1, safe_next.unsqueeze(-1).expand(B, L - 1, event_emb.shape[-1]))
        nxt_valid = has_next & (tgt_emb_all.abs().sum(dim=-1) > 0)
        if not nxt_valid.any():
            return event_tokens.sum() * 0.0
        bi, ti = torch.nonzero(nxt_valid, as_tuple=True)
        if bi.numel() > max_samples:
            perm = torch.randperm(bi.numel(), device=device)[:max_samples]
            bi, ti = bi[perm], ti[perm]
        tj = safe_next[bi, ti]
        pred = F.normalize(self.proj(event_tokens[bi, ti]).float(), dim=-1)
        tgt = F.normalize(event_emb[bi, tj].float(), dim=-1)
        scale = self.logit_scale.float().exp().clamp(1.0, 30.0)
        logits = (pred @ tgt.T) * scale
        return F.cross_entropy(logits, torch.arange(pred.size(0), device=device))

    @torch.no_grad()
    def zero_shot_score(
        self,
        seam_out: SeamTensor,
        cand_emb: torch.Tensor,  # [B, K_cand, D_c]
    ) -> torch.Tensor:
        """0 目标标签下的 Zero-Shot 未来内容打分：cos(proj(h_last), e_cand)。"""
        if not seam_out.has_event_stream or seam_out.event_tokens is None or seam_out.event_valid is None:
            raise ContractViolation("zero_shot_score 需要 Event-Native SeamTensor（preserve_event_stream=True）")
        B = seam_out.tokens.shape[0]
        li = _last_valid_index(seam_out.event_valid)
        has_any = seam_out.event_valid.any(dim=1, keepdim=True).to(cand_emb.dtype)
        h_last = seam_out.event_tokens[torch.arange(B, device=cand_emb.device), li]
        pred_e = F.normalize(self.proj(h_last).float(), dim=-1)
        c_norm = F.normalize(cand_emb.float(), dim=-1)
        return ((c_norm * pred_e.unsqueeze(1)).sum(dim=-1).to(cand_emb.dtype)) * has_any  # [B, K_cand]


class PairwiseEntityRankingHead(nn.Module):
    """V3 候选实体交互排序头：融合 Pairwise-CrossAttn、多温度平滑池化与宏观 [STATE_t]。"""

    def __init__(
        self,
        d_model: int,
        content_dim: int,
        *,
        cand_scalar_dim: int = 1,
        n_xattn: int = 3,
        heads: int = 8,
        dropout: float = 0.12,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.content_dim = int(content_dim)
        self.sub_proj = nn.Linear(content_dim, content_dim, bias=False)
        self.cand_proj = nn.Sequential(
            nn.Linear(content_dim + cand_scalar_dim, d_model),
            RMSNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.xattn_blocks = nn.ModuleList(
            [PairwiseCrossAttnBlock(d_model, pair_dim=8, heads=heads, dropout=dropout) for _ in range(n_xattn)]
        )
        # 仅保留实际参与前向的两个温度参数，避免分布式/全参梯度检查出现未使用的死参数
        self.temp_med = nn.Parameter(torch.tensor(4.0))
        self.temp_hot = nn.Parameter(torch.tensor(12.0))
        self.stat_plr = PerColumnPLR(9, d_col=16, n_freq=6)
        self.stat_proj = nn.Linear(9 * 16, d_model)
        self.readout = nn.Sequential(
            RMSNorm(d_model * 5),
            nn.Linear(d_model * 5, d_model * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )

    def forward(
        self,
        seam_out: SeamTensor,
        *,
        hist_emb: torch.Tensor,         # [B, L_e, D_c] 历史事件纯内容向量（零 dropout）
        cand_emb: torch.Tensor,         # [B, K_cand, D_c] 候选实体纯内容向量
        cand_scalars: torch.Tensor,     # [B, K_cand, cand_scalar_dim]
        hist_feedback: Optional[torch.Tensor] = None,  # [B, L_e, 3] 可选（完播/正向/负向）
    ) -> torch.Tensor:
        if not seam_out.has_event_stream or seam_out.event_tokens is None or seam_out.event_valid is None or seam_out.event_time is None:
            raise ContractViolation("PairwiseEntityRankingHead 需要 Event-Native SeamTensor")
        h = seam_out.event_tokens
        vm = seam_out.event_valid
        th = seam_out.event_time
        B, K, _ = cand_emb.shape
        Ls = h.shape[1]
        dtype = cand_emb.dtype

        li = _last_valid_index(vm)
        t_last = th[torch.arange(B, device=h.device), li].unsqueeze(1)
        log_age = (torch.log1p((t_last - th).clamp(min=0.0)) / 8.0) * vm.to(dtype)  # [B, L]

        e_norm = F.normalize(hist_emb, dim=-1)
        c_norm = F.normalize(cand_emb, dim=-1)
        sim = torch.matmul(c_norm, e_norm.transpose(-2, -1))  # [B, K, L]
        c_sq = (cand_emb * cand_emb).sum(dim=-1, keepdim=True)
        e_sq = (hist_emb * hist_emb).sum(dim=-1).unsqueeze(1)
        l2 = torch.sqrt((c_sq + e_sq - 2.0 * torch.matmul(cand_emb, hist_emb.transpose(-2, -1))).clamp(min=1e-6))

        se = F.normalize(self.sub_proj(hist_emb), dim=-1)
        sc = F.normalize(self.sub_proj(cand_emb), dim=-1)
        sim_l = torch.matmul(sc, se.transpose(-2, -1))

        if hist_feedback is not None:
            fb0 = hist_feedback[:, :, 0].unsqueeze(1).expand(B, K, Ls)
            fb1 = hist_feedback[:, :, 1].unsqueeze(1).expand(B, K, Ls)
            fb2 = hist_feedback[:, :, 2].unsqueeze(1).expand(B, K, Ls)
        else:
            z = torch.zeros(B, K, Ls, device=h.device, dtype=dtype)
            fb0 = fb1 = fb2 = z
        age_e = log_age.unsqueeze(1).expand(B, K, Ls)

        p_feat = torch.stack(
            [sim, sim_l, -l2, sim * fb0, sim * fb1, sim * fb2, age_e, (sim > 0.995).to(dtype)],
            dim=-1,
        ) * vm[:, None, :, None].to(dtype)

        q0 = self.cand_proj(torch.cat([cand_emb, cand_scalars], dim=-1))
        q = q0
        for blk in self.xattn_blocks:
            q = blk(q, h, p_feat, vm)

        # 多温度平滑池化与精确统计（经 PerColumnPLR 编码）
        has_any = vm.any(dim=1, keepdim=True)
        safe_vm = vm.clone()
        safe_vm[:, 0] = safe_vm[:, 0] | (~has_any[:, 0])
        sim_m = sim.masked_fill(~safe_vm[:, None, :], -1e4)
        s_max = sim_m.max(dim=-1).values * has_any.to(dtype)
        s_top5 = torch.topk(sim_m, k=min(5, Ls), dim=-1).values.clamp(min=-1.0).mean(dim=-1) * has_any.to(dtype)
        s_top20 = torch.topk(sim_m, k=min(20, Ls), dim=-1).values.clamp(min=-1.0).mean(dim=-1) * has_any.to(dtype)
        s_mean = (sim * vm[:, None, :].to(dtype)).sum(dim=-1) / vm.to(dtype).sum(dim=-1, keepdim=True).clamp(min=1.0)
        w_hot = torch.softmax((sim_m * F.softplus(self.temp_hot)).float(), dim=-1).to(dtype) * has_any[:, None, :].to(dtype)
        w_med = torch.softmax((sim_m * F.softplus(self.temp_med)).float(), dim=-1).to(dtype) * has_any[:, None, :].to(dtype)
        l2_min = l2.masked_fill(~safe_vm[:, None, :], 1e4).min(dim=-1).values * has_any.to(dtype)
        stat_vec = torch.stack(
            [
                s_max,
                s_top5,
                s_top20,
                s_mean,
                (w_med * sim).sum(dim=-1),
                -l2_min,
                (w_hot * fb0).sum(dim=-1),
                (w_hot * fb1).sum(dim=-1),
                (w_hot * age_e).sum(dim=-1),
            ],
            dim=-1,
        )
        stat_h = self.stat_proj(self.stat_plr(stat_vec))

        # 融合锚点处宏观 [STATE_t]（continuous 取末步 T-1，zero_mask 取最后有效步）
        macro_state = _anchor_macro_state(seam_out).unsqueeze(1).expand(B, K, -1)

        return self.readout(torch.cat([q, q0, macro_state, q * q0, stat_h], dim=-1)).squeeze(-1)


class UserBehaviorWorldModel(nn.Module):
    """按 WM-Contract v1 标准参数组（frontend / core / pretext / head）装配的完整用户行为世界模型。"""

    def __init__(
        self,
        frontend: EventNativeFrontEnd,
        core: PairwiseHSTUWorldModelCore,
        *,
        autonomous_tasks: Sequence[TaskSpec] = (),
        content_dim: int = 0,
        ranking_heads: int = 8,
    ) -> None:
        super().__init__()
        self.frontend = frontend
        self.core = core
        d = core.d_model
        self.pretext = NextContentSSLHead(d, content_dim) if content_dim > 0 else None
        self.head = nn.ModuleDict()
        self._task_specs: Dict[str, TaskSpec] = {}
        for t in autonomous_tasks:
            self._task_specs[t.name] = t
            if t.task_type == "binary":
                self.head[t.name] = nn.Sequential(RMSNorm(d), nn.Linear(d, 1))
            elif t.task_type == "multiclass":
                self.head[t.name] = nn.Sequential(RMSNorm(d), nn.Linear(d, t.num_classes))
            elif t.task_type == "continuous_dist":
                # 严格遵循 WM-Contract v1：输出重塑为 [B, horizon, output_dim]
                self.head[t.name] = nn.Sequential(RMSNorm(d), nn.Linear(d, int(t.horizon) * int(t.output_dim)))
            elif t.task_type == "uplift":
                self.head[t.name] = nn.Sequential(RMSNorm(d), nn.Linear(d, t.output_dim))
        if content_dim > 0:
            self.head["entity_ranking"] = PairwiseEntityRankingHead(
                d, content_dim, heads=ranking_heads
            )

    def parameter_groups(self, core_lr: float = 2.5e-4, head_lr: float = 1.0e-3, weight_decay: float = 2e-2) -> list[dict]:
        """返回分层学习率优化器参数组（预训练主干低学习率防过拟合，新头高学习率快速对齐）。"""
        core_params = [p for p in self.core.parameters() if p.requires_grad]
        fe_params = [p for p in self.frontend.parameters() if p.requires_grad]
        head_params = [p for p in self.head.parameters() if p.requires_grad]
        pretext_params = [p for p in self.pretext.parameters() if p.requires_grad] if self.pretext is not None else []
        groups = []
        if core_params:
            groups.append({"name": "core", "params": core_params, "lr": core_lr, "weight_decay": weight_decay})
        if fe_params:
            groups.append({"name": "frontend", "params": fe_params, "lr": core_lr * 2.0, "weight_decay": weight_decay})
        if head_params:
            groups.append({"name": "head", "params": head_params, "lr": head_lr, "weight_decay": weight_decay})
        if pretext_params:
            groups.append({"name": "pretext", "params": pretext_params, "lr": head_lr, "weight_decay": weight_decay})
        return groups

    def forward_seam(self, batch: EventStateBatch) -> SeamTensor:
        return self.core(self.frontend(batch))

    def predict_autonomous(self, seam_out: SeamTensor) -> Dict[str, torch.Tensor]:
        B = seam_out.tokens.shape[0]
        s_last = _anchor_macro_state(seam_out)
        out: Dict[str, torch.Tensor] = {}
        for name, mod in self.head.items():
            if name == "entity_ranking":
                continue
            pred = mod(s_last)
            spec = self._task_specs.get(name)
            if spec is not None and spec.task_type == "continuous_dist":
                out[name] = pred.view(B, int(spec.horizon), int(spec.output_dim))
            elif spec is not None and spec.task_type == "binary":
                out[name] = pred.squeeze(-1)
            else:
                out[name] = pred
        return out
