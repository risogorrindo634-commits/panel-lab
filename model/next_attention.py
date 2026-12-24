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


def block_mask(valid, slots):
    """[B,T] → 可见键 [B,1,T*S,T*S] 与物理期距 [T*S,T*S]。同一期的槽位等价。"""
    index = torch.arange(valid.size(1), device=valid.device).repeat_interleave(slots)
    delta = index[:, None] - index[None, :]
    keys = valid.repeat_interleave(slots, dim=1)
    return (delta >= 0) & keys[:, None, None, :], delta.clamp(0, PERIODS-1)


def factored_mask(valid, slots):
    """01 §8。期内保留所有槽，跨期仅保留更早的有效状态，不能把当期状态计两次。"""
    periods = valid.size(1)
    t = torch.arange(periods, device=valid.device)
    lag = t[:, None] - t[None, :]
    same = valid[:, :, None].expand(-1, -1, slots)
    past = valid[:, None, :] & (lag > 0)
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

    def forward(self, x, visible, distance, keep):
        x = x + self.dropout(self.attn(self.attn_norm(x), visible, distance))
        gate, value = self.gate_value(self.ffn_norm(x)).chunk(2, dim=-1)
        x = x + self.dropout(self.down(self.dropout(F.silu(gate) * value)))
        return x.masked_fill(~keep, 0)


class Backbone(nn.Module):
    def __init__(self, attention="joint", depth=6, dim=D):
        super().__init__()
        check(attention in ("joint", "factored"), "不支持的注意力结构")
        self.attention = attention
        check(type(depth) is int and depth in (4, 6, 8), "未登记的层数")
        self.layers = nn.ModuleList(Block(dim) for _ in range(depth))
        self.norm = RMSNorm(dim)

    def forward(self, tokens, valid):
        slots = tokens.size(2)
        mask = factored_mask if self.attention == "factored" else block_mask
        visible, distance = mask(valid, slots)
        if self.attention == "joint":
            # 整个同期槽块具有相同期距。只在 T×T 上匹配，避免创建 (T·S)²×64 的表。
            distance = distance[::slots, ::slots]
        keep = valid.repeat_interleave(slots, dim=1).unsqueeze(-1)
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


class SlotAdapter(nn.Module):
    """04 §4。对每个历史槽位共享任务内的非线性残差，不跨用户或时期混合。"""

    def __init__(self, dim, rank):
        super().__init__()
        self.down = nn.Linear(dim, rank, bias=False)
        self.up = nn.Linear(rank, dim, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, hidden):
        return hidden + self.up(F.silu(self.down(hidden)))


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

    def forward(self, hidden, valid):
        # 查询的键、值与最近状态走同一适配，空槽仍为零。
        if hasattr(self, "adapter"):
            hidden = self.adapter(hidden)
        B, _, slots, _ = hidden.shape
        x = self.norm(hidden.flatten(1, 2))
        q = heads(self.q(self.queries).expand(B, -1, -1))
        k, v = heads(self.k(x)), heads(self.v(x))
        visible = valid.repeat_interleave(slots, dim=1)[:, None, None, :]
        weights = masked_softmax(q @ k.transpose(-2, -1) / math.sqrt(q.size(-1)), visible)
        context = (weights @ v).transpose(1, 2).flatten(2)
        recent = last_valid(hidden[:, :, -1, :], valid)
        return self.final(self.out(context) + recent[:, None, :])


class TaskHead(nn.Sequential):
    def __init__(self, dim=D):
        super().__init__(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, 1))
