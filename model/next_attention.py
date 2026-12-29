"""04 §2、01 §8。期内双向交互，禁止未来期作为键。读出只在完整观测窗末进行。"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from model.next_fields import D, PERIODS, check, embedding


HEADS = 8
WIDTH = D // HEADS
INNER = max(64, round(2.6667*D/64)*64)
DROP = 0.1


class RMSNorm(nn.Module):
    def __init__(self, width=D):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(width))

    def forward(self, x):
        value = x.float()
        normalized = value * torch.rsqrt(value.square().mean(-1, keepdim=True) + 1e-6)
        return (normalized * self.scale.float()).to(x.dtype)


def heads(x):
    return x.unflatten(-1, (HEADS, -1)).transpose(1, 2)


def _slot_valid(valid, state_valid, slots):
    """[B,T] (+ 可选 state_valid [B,T]) → [B,T,S]。字段槽按在场掩码，状态槽按 state_valid。"""
    if state_valid is None:
        return valid[:, :, None].expand(-1, -1, slots)
    return torch.cat((valid[:, :, None].expand(-1, -1, slots - 1), state_valid[:, :, None]), dim=-1)


def block_mask(valid, slots, state_valid=None):
    """[B,T] → 可见键 [B,1,T*S,T*S] 与物理期距 [T*S,T*S]。同一期的槽位等价。"""
    index = torch.arange(valid.size(1), device=valid.device).repeat_interleave(slots)
    delta = index[:, None] - index[None, :]
    keys = _slot_valid(valid, state_valid, slots).flatten(1, 2)
    return (delta >= 0) & keys[:, None, None, :], delta.clamp(0, PERIODS-1)


def factored_mask(valid, slots, state_valid=None):
    """01 §8。期内保留有效槽，跨期仅保留更早的有效状态，不能把当期状态计两次。"""
    periods = valid.size(1)
    t = torch.arange(periods, device=valid.device)
    lag = t[:, None] - t[None, :]
    same = _slot_valid(valid, state_valid, slots)
    state_ok = valid if state_valid is None else state_valid
    past = state_ok[:, None, :] & (lag > 0)
    visible = torch.cat((same, past), dim=-1)[:, None, :, None, :]
    distance = torch.cat((lag.new_zeros(periods, slots), lag.clamp(0, PERIODS-1)), dim=-1)
    return visible, distance


def masked_softmax(scores, visible):
    """空行必须精确为零。用最小有限值屏蔽可避免全负无穷导致的梯度污染。"""
    scores = scores.masked_fill(~visible, torch.finfo(scores.dtype).min)
    weights = F.softmax(scores, dim=-1, dtype=torch.float32).to(scores.dtype)
    return weights.masked_fill(~visible, 0)


class BlockAttention(nn.Module):
    def __init__(self, dim=D):
        super().__init__()
        self.qkv = nn.Linear(dim, 3*dim, bias=False)
        self.q_norm = RMSNorm(dim // HEADS)
        self.k_norm = RMSNorm(dim // HEADS)
        self.relative = nn.Parameter(torch.zeros(HEADS, PERIODS))
        self.dropout = nn.Dropout(DROP)
        self.output = nn.Linear(dim, dim, bias=False)

    def period_bias(self, distance, slots=1):
        """03 §3。在期距表上选择偏置，再按槽展开，同一物理期的槽共享期距。"""
        # 逐槽重复索引在昇腾上会把大量梯度散加回同一项。同种子重复反向时，
        # 即使启用确定性算法，累加次序仍会造成微小偏差。按期匹配后做规则归约。
        levels = torch.arange(PERIODS, device=distance.device)
        chosen = distance[..., None] == levels
        bias = torch.where(chosen, self.relative[:, None, None, :], 0.0).sum(-1)
        if slots == 1:
            return bias
        n = distance.size(0) * slots
        return bias[:, :, None, :, None].expand(-1, -1, slots, -1, slots).reshape(HEADS, n, n)

    def forward(self, x, visible, distance):
        q, k, v = (heads(t) for t in self.qkv(x).chunk(3, dim=-1))
        q, k = self.q_norm(q), self.k_norm(k)
        if visible.ndim == 5:
            context = self.factored(q, k, v, visible, distance)
        else:
            scores = q @ k.transpose(-2, -1) / math.sqrt(q.size(-1))
            bias = self.period_bias(distance, x.size(1) // distance.size(0))
            scores = scores + bias.to(scores.dtype)
            weights = self.dropout(masked_softmax(scores, visible))
            context = weights @ v
        return self.output(context.transpose(1, 2).flatten(2))

    def factored(self, q, k, v, visible, distance):
        """04 §2。每个查询只产生 S+T 个分数，两部分使用同一个归一化分母。"""
        t = distance.size(0)
        s = distance.size(1) - t
        fields = q.unflatten(2, (t, s))
        keys, values = k.unflatten(2, (t, s)), v.unflatten(2, (t, s))
        # 展平查询后取历史状态，不为每个查询期复制整段历史的键和值。
        same = fields @ keys.transpose(-2, -1)
        past = q @ keys[:, :, :, -1].transpose(-2, -1)
        scores = torch.cat((same, past.unflatten(2, (t, s))), dim=-1) / math.sqrt(q.size(-1))
        scores = scores + self.period_bias(distance).unsqueeze(-2).to(scores.dtype)
        weights = self.dropout(masked_softmax(scores, visible))
        local, memory = weights.split((s, t), dim=-1)
        return (local @ values).flatten(2, 3) + memory.flatten(2, 3) @ values[:, :, :, -1]


class DropPath(nn.Module):
    """03 §3、04 §4：严格逐样本随机深度（Stochastic Depth）。无跨用户耦合，评估态与 0 概率精确恒等。"""

    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x):
        if not self.training or self.drop_prob <= 0.0:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.size(0),) + (1,) * (x.ndim - 1)
        mask = (torch.rand(shape, device=x.device, dtype=torch.float32) < keep_prob).to(x.dtype)
        return x * (mask / keep_prob)


class Block(nn.Module):
    def __init__(self, dim=D):
        super().__init__()
        self.attn_norm = RMSNorm(dim)
        self.attn = BlockAttention(dim)
        self.ffn_norm = RMSNorm(dim)
        inner = max(64, round(2.6667 * dim / 64) * 64)
        self.gate_value = nn.Linear(dim, 2*inner, bias=False)
        self.down = nn.Linear(inner, dim, bias=False)
        self.dropout = nn.Dropout(DROP)
        self.drop_path = DropPath(0.0)

    def forward(self, x, visible, distance, keep):
        x = x + self.drop_path(self.dropout(self.attn(self.attn_norm(x), visible, distance)))
        gate, value = self.gate_value(self.ffn_norm(x)).chunk(2, dim=-1)
        x = x + self.drop_path(self.down(self.dropout(F.silu(gate) * value)))
        return x.masked_fill(~keep, 0)


class Backbone(nn.Module):
    def __init__(self, attention="joint", depth=6, dim=D):
        super().__init__()
        check(attention in ("joint", "factored"), "不支持的注意力结构")
        self.attention = attention
        check(type(depth) is int and depth in (4, 6, 8), "未登记的层数")
        self.layers = nn.ModuleList(Block(dim) for _ in range(depth))
        self.norm = RMSNorm(dim)

    def forward(self, tokens, valid, *, state_valid=None):
        slots = tokens.size(2)
        mask = factored_mask if self.attention == "factored" else block_mask
        visible, distance = mask(valid, slots, state_valid=state_valid)
        if self.attention == "joint":
            # 整个同期槽块具有相同期距。只在 T×T 上匹配，避免创建 (T·S)²×64 的表。
            distance = distance[::slots, ::slots]
        keep = _slot_valid(valid, state_valid, slots).flatten(1, 2).unsqueeze(-1)
        x = tokens.flatten(1, 2).masked_fill(~keep, 0)
        for layer in self.layers:
            x = layer(x, visible, distance, keep)
        return self.norm(x).masked_fill(~keep, 0).reshape_as(tokens)


def last_valid(states, valid):
    """按原始物理期找末个有效位置。左填充和中间缺席不改变索引定义。"""
    positions = torch.arange(1, valid.size(1)+1, device=states.device)
    last = (valid.long() * positions).amax(1, keepdim=True)
    # 03 §3。昇腾上沿时间轴 gather 曾出现前向正确、反向梯度与解析值不符的反例。
    # 每行最多选中一期，空行的 last 为 0，和任何物理期都不相等。
    # 用 where 隔离未选值，避免 0 乘非有限值污染输出。
    selected = (positions == last).unsqueeze(-1)
    return torch.where(selected, states, 0.0).sum(dim=1)


def _masked_mean_std(states, mask):
    """01 §8、03 §3。按物理有效掩码求均值与标准差；空窗精确归零，不乘非有限值。"""
    clean = torch.where(mask.unsqueeze(-1), states.float(), 0.0)
    count = mask.sum(dim=1, keepdim=True).float()
    has = count > 0
    mean = clean.sum(dim=1) / count.clamp_min(1.0)
    centered = torch.where(mask.unsqueeze(-1), states.float() - mean.unsqueeze(1), 0.0)
    var = centered.square().sum(dim=1) / count.clamp_min(1.0)
    # 平方根内加固定平滑项，确保单点或零方差窗口的反向梯度有限且跨设备稳定。
    std = torch.where(has, torch.sqrt(var + 1e-6), 0.0)
    return mean, std, count, has


class QueryReadout(nn.Module):
    def __init__(self, tasks, dim=D):
        super().__init__()
        self.queries = embedding(tasks, dim)
        self.norm = RMSNorm(dim)
        self.q = nn.Linear(dim, dim, bias=False)
        self.k = nn.Linear(dim, dim, bias=False)
        self.v = nn.Linear(dim, dim, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)
        self.final = RMSNorm(dim)

    def _base(self, hidden, valid, *, state_valid=None):
        B, _, slots, _ = hidden.shape
        x = self.norm(hidden.flatten(1, 2))
        q = heads(self.q(self.queries).expand(B, -1, -1))
        k, v = heads(self.k(x)), heads(self.v(x))
        visible = _slot_valid(valid, state_valid, slots).flatten(1, 2)[:, None, None, :]
        weights = masked_softmax(q @ k.transpose(-2, -1) / math.sqrt(q.size(-1)), visible)
        context = (weights @ v).transpose(1, 2).flatten(2)
        recent = last_valid(hidden[:, :, -1, :], valid if state_valid is None else state_valid)
        return self.out(context), recent

    def forward(self, hidden, valid, *, state_valid=None):
        context, recent = self._base(hidden, valid, state_valid=state_valid)
        return self.final(context + recent[:, None, :])


class TemporalContrastReadout(QueryReadout):
    """04 §2。纯端到端多尺度时序对比读出：在原查询读出上增加近期/前期/全窗的显式统计对比残差。

    只使用观测窗内状态槽与物理在场掩码，不依赖列名或树特征。出口零初始化，保证初始前向与
    默认读出平滑衔接、不破坏冻结期预训练表征的梯度尺度，同时允许微调阶段直接学习相对变化。
    """

    def __init__(self, tasks, dim=D, *, recent_window=4):
        super().__init__(tasks, dim)
        self.recent_window = recent_window
        self.norm_all = RMSNorm(dim)
        self.norm_rec = RMSNorm(dim)
        self.norm_diff_all = RMSNorm(dim)
        self.norm_diff_prev = RMSNorm(dim)
        self.norm_diff_last = RMSNorm(dim)
        self.norm_std = RMSNorm(dim)
        self.contrast_in = nn.Linear(6 * dim + 6, dim)
        self.contrast_drop = nn.Dropout(DROP)
        self.contrast_out = nn.Linear(dim, dim, bias=False)
        nn.init.zeros_(self.contrast_out.weight)

    def forward(self, hidden, valid, *, state_valid=None):
        slot_ok = _slot_valid(valid, state_valid, hidden.size(2))
        clean_hidden = torch.where(slot_ok[:, :, :, None], hidden, 0.0)
        context, recent = self._base(clean_hidden, valid, state_valid=state_valid)
        states = clean_hidden[:, :, -1, :]
        periods = valid.size(1)
        w = min(self.recent_window, periods)
        pos = torch.arange(periods, device=valid.device)
        m_all = valid
        m_rec = valid & (pos >= periods - w)
        if periods >= 2 * w:
            m_prev = valid & (pos >= periods - 2 * w) & (pos < periods - w)
            prev_denom = float(w)
        elif periods > w:
            m_prev = valid & (pos < periods - w)
            prev_denom = float(periods - w)
        else:
            m_prev = valid
            prev_denom = float(periods)
        mu_all, std_all, cnt_all, has_all = _masked_mean_std(states, m_all)
        mu_rec, _, cnt_rec, has_rec = _masked_mean_std(states, m_rec)
        mu_prev, _, cnt_prev, has_prev = _masked_mean_std(states, m_prev)
        diff_all = torch.where(has_rec & has_all, mu_rec - mu_all, 0.0)
        diff_prev = torch.where(has_rec & has_prev, mu_rec - mu_prev, 0.0)
        diff_last = torch.where(has_rec, recent.float() - mu_rec, 0.0)
        r_all = cnt_all / float(periods)
        r_rec = cnt_rec / float(w)
        r_prev = cnt_prev / prev_denom
        density = torch.cat((r_all, r_rec, r_prev, r_rec - r_all, r_rec - r_prev, valid[:, -1:].float()), dim=-1)
        dtype = hidden.dtype
        summary = torch.cat((
            self.norm_all(mu_all.to(dtype)),
            self.norm_rec(mu_rec.to(dtype)),
            self.norm_diff_all(diff_all.to(dtype)),
            self.norm_diff_prev(diff_prev.to(dtype)),
            self.norm_diff_last(diff_last.to(dtype)),
            self.norm_std(std_all.to(dtype)),
            density.to(dtype),
        ), dim=-1)
        delta = self.contrast_out(self.contrast_drop(F.silu(self.contrast_in(summary))))
        # 全缺席用户不注入线性偏置，保持与默认读出一致的零输出语义。
        delta = torch.where(has_all, delta, 0.0)
        return self.final(context + recent[:, None, :] + delta[:, None, :])


class MultiQueryReadout(QueryReadout):
    """04 §2。轻量多查询注意力池化读出（PMA-4）：复用原 QKV 投影增加 4 个可学习查询，经零初始化低秩瓶颈残差融合。

    只使用骨干输出与合法掩码，不引入固定窗超参或高维随机全连接，避免在短程微调中破坏尾部概率校准（AP）。
    """

    def __init__(self, tasks, dim=D, *, num_queries=4):
        super().__init__(tasks, dim)
        self.num_queries = num_queries
        self.extra_queries = embedding(num_queries, dim)
        self.pma_norm = RMSNorm(dim)
        bottleneck = max(64, dim // 4)
        self.pma_in = nn.Linear(num_queries * dim, bottleneck)
        self.pma_mid = RMSNorm(bottleneck)
        self.pma_drop = nn.Dropout(DROP)
        self.pma_out = nn.Linear(bottleneck, dim, bias=False)
        nn.init.zeros_(self.pma_out.weight)

    def forward(self, hidden, valid, *, state_valid=None):
        B, _, slots, _ = hidden.shape
        slot_ok = _slot_valid(valid, state_valid, slots)
        clean_hidden = torch.where(slot_ok[:, :, :, None], hidden, 0.0)
        x = self.norm(clean_hidden.flatten(1, 2))
        k, v = heads(self.k(x)), heads(self.v(x))
        visible = slot_ok.flatten(1, 2)[:, None, None, :]
        scale = math.sqrt(k.size(-1))

        q0 = heads(self.q(self.queries).expand(B, -1, -1))
        w0 = masked_softmax(q0 @ k.transpose(-2, -1) / scale, visible)
        context = self.out((w0 @ v).transpose(1, 2).flatten(2))
        recent = last_valid(clean_hidden[:, :, -1, :], valid if state_valid is None else state_valid)

        qp = heads(self.q(self.extra_queries).expand(B, -1, -1))
        wp = masked_softmax(qp @ k.transpose(-2, -1) / scale, visible)
        pooled = self.pma_norm((wp @ v).transpose(1, 2).flatten(2)).flatten(1)
        delta = self.pma_out(self.pma_drop(F.silu(self.pma_mid(self.pma_in(pooled)))))
        has_any = slot_ok.flatten(1, 2).any(dim=1, keepdim=True)
        delta = torch.where(has_any, delta, 0.0)
        return self.final(context + recent[:, None, :] + delta[:, None, :])


class TaskHead(nn.Sequential):
    def __init__(self, dim=D):
        super().__init__(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, 1))
