"""04 §2、01 §8。期内双向交互，禁止未来期作为键。读出只在完整观测窗末进行。"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from doc.pwm.next_tokens import D, PERIODS, embedding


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
    return x.unflatten(-1, (HEADS, WIDTH)).transpose(1, 2)


def block_mask(valid, slots):
    """[B,T] → 可见键 [B,1,T*S,T*S] 与物理期距 [T*S,T*S]。同一期的槽位等价。"""
    index = torch.arange(valid.size(1), device=valid.device).repeat_interleave(slots)
    delta = index[:, None] - index[None, :]
    keys = valid.repeat_interleave(slots, dim=1)
    return (delta >= 0) & keys[:, None, None, :], delta.clamp(0, PERIODS-1)


def masked_softmax(scores, visible):
    """空行必须精确为零。用最小有限值屏蔽可避免全负无穷导致的梯度污染。"""
    scores = scores.masked_fill(~visible, torch.finfo(scores.dtype).min)
    weights = F.softmax(scores, dim=-1, dtype=torch.float32).to(scores.dtype)
    return weights.masked_fill(~visible, 0)


class BlockAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(D, 3*D, bias=False)
        self.q_norm = RMSNorm(WIDTH)
        self.k_norm = RMSNorm(WIDTH)
        self.relative = nn.Parameter(torch.zeros(HEADS, PERIODS))
        self.dropout = nn.Dropout(DROP)
        self.output = nn.Linear(D, D, bias=False)

    def forward(self, x, visible, distance):
        q, k, v = (heads(t) for t in self.qkv(x).chunk(3, dim=-1))
        scores = self.q_norm(q) @ self.k_norm(k).transpose(-2, -1) / math.sqrt(WIDTH)
        scores = scores + self.relative[:, distance].to(scores.dtype)
        weights = self.dropout(masked_softmax(scores, visible))
        return self.output((weights @ v).transpose(1, 2).flatten(2))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn_norm = RMSNorm()
        self.attn = BlockAttention()
        self.ffn_norm = RMSNorm()
        self.gate_value = nn.Linear(D, 2*INNER, bias=False)
        self.down = nn.Linear(INNER, D, bias=False)
        self.dropout = nn.Dropout(DROP)

    def forward(self, x, visible, distance, keep):
        x = x + self.dropout(self.attn(self.attn_norm(x), visible, distance))
        gate, value = self.gate_value(self.ffn_norm(x)).chunk(2, dim=-1)
        x = x + self.dropout(self.down(self.dropout(F.silu(gate) * value)))
        return x.masked_fill(~keep, 0)


class Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(Block() for _ in range(6))
        self.norm = RMSNorm()

    def forward(self, tokens, valid):
        slots = tokens.size(2)
        visible, distance = block_mask(valid, slots)
        keep = valid.repeat_interleave(slots, dim=1).unsqueeze(-1)
        x = tokens.flatten(1, 2).masked_fill(~keep, 0)
        for layer in self.layers:
            x = layer(x, visible, distance, keep)
        return self.norm(x).masked_fill(~keep, 0).reshape_as(tokens)


def last_valid(states, valid):
    """按原始物理期找末个有效位置。左填充和中间缺席不改变索引定义。"""
    positions = torch.arange(1, valid.size(1)+1, device=states.device)
    last = (valid.long() * positions).amax(1)
    index = (last-1).clamp_min(0)[:, None, None].expand(-1, 1, states.size(-1))
    picked = states.gather(1, index).squeeze(1)
    return picked.masked_fill((last == 0)[:, None], 0)


class QueryReadout(nn.Module):
    def __init__(self, tasks):
        super().__init__()
        self.queries = embedding(tasks, D)
        self.norm = RMSNorm()
        self.q = nn.Linear(D, D, bias=False)
        self.k = nn.Linear(D, D, bias=False)
        self.v = nn.Linear(D, D, bias=False)
        self.out = nn.Linear(D, D, bias=False)
        self.final = RMSNorm()

    def forward(self, hidden, valid):
        B, _, slots, _ = hidden.shape
        x = self.norm(hidden.flatten(1, 2))
        q = heads(self.q(self.queries).expand(B, -1, -1))
        k, v = heads(self.k(x)), heads(self.v(x))
        visible = valid.repeat_interleave(slots, dim=1)[:, None, None, :]
        weights = masked_softmax(q @ k.transpose(-2, -1) / math.sqrt(WIDTH), visible)
        context = (weights @ v).transpose(1, 2).flatten(2)
        recent = last_valid(hidden[:, :, -1, :], valid)
        return self.final(self.out(context) + recent[:, None, :])


class TaskHead(nn.Sequential):
    def __init__(self):
        super().__init__(nn.Linear(D, D), nn.SiLU(), nn.Linear(D, 1))
