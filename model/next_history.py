"""01 §8–9、04 §2。NEXT 的历史数值分布和遮蔽重建，只在观测窗内对齐。

数值面板没有独立事件列。两个视野共享一张输出表，重建按组投影。分母保留
在设备上，到轮末才汇总，避免每个预测头为统计量单独同步。
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from model.next_attention import RMSNorm
from model.next_fields import D, K, check


class ValueHead(nn.Module):
    """两个视野共用权重。保留时间轴，输出期数是 T-h。"""

    def __init__(self, fields):
        super().__init__()
        self.horizon_embed = nn.Parameter(torch.zeros(2, D))
        self.norm = RMSNorm()
        self.output = nn.Linear(D, fields*K)

    def forward(self, states, h=1):
        check(type(h) is int and h in (1, 2), "预测视野须为 1 或 2")
        hidden = self.norm(states[:, :-h] + self.horizon_embed[h-1])
        return self.output(hidden).unflatten(-1, (self.output.out_features // K, K))


class MaskedCellHead(nn.Module):
    def __init__(self, groups):
        super().__init__()
        self.outputs = nn.ModuleList(nn.Linear(D, len(g)*K) for g in groups)
        self.register_buffer("inverse", torch.tensor([j for g in groups for j in g]).argsort())

    def forward(self, hidden):
        chunks = [proj(hidden[:, :, i]).unflatten(-1, (-1, K)) for i, proj in enumerate(self.outputs)]
        return torch.cat(chunks, dim=2).index_select(2, self.inverse)


def hl_gauss(u, count):
    """每列截断到该列真实箱，按箱边界的正态累积概率差归一化。"""
    x = torch.arange(K+1, device=u.device, dtype=torch.float32)
    cdf = 0.5 * (1 + torch.erf((x-u.float()[..., None]) / (0.75*math.sqrt(2.0))))
    live = x[:-1] < count[:, None]
    mass = (cdf[..., 1:] - cdf[..., :-1]).masked_fill(~live, 0.0)
    return mass / mass.sum(-1, keepdim=True).clamp_min(1e-12)


def _log_probs(logits, count):
    live = torch.arange(K, device=logits.device) < count[:, None]
    z = logits.float().masked_fill(~live, torch.finfo(torch.float32).min)
    return F.log_softmax(z, dim=-1), live


def expected_rank(logits, count):
    """有效箱中心的归一化秩期望，不能解释为原字段单位。"""
    log_prob, live = _log_probs(logits, count)
    centers = torch.arange(K, device=logits.device) + 0.5
    return (log_prob.exp().masked_fill(~live, 0) * centers).sum(-1) / count


def cell_loss(logits, u, count):
    """补齐箱既不分得概率，也不贡献交叉熵或梯度。"""
    log_prob, live = _log_probs(logits, count)
    return -(hl_gauss(u, count) * log_prob.masked_fill(~live, 0.0)).sum(-1)


def _term(logits, coord, eligible, bins, objective):
    if objective == "huber":
        # 05 §2。对齐每列真实箱数，在相同观察位置回归归一化秩。
        values = F.smooth_l1_loss(expected_rank(logits, bins), coord / bins, reduction="none")
    elif objective == "distribution":
        values = cell_loss(logits, coord, bins)
    else:
        raise ValueError("03 §5：未登记的历史目标")
    n = eligible.expand_as(values).sum()
    return values.masked_fill(~eligible, 0.0).sum() / n.clamp_min(1), n


class HistoryHeads(nn.Module):
    """训练阶段使用的两个头，随模型一起保存。预测不读取历史目标。"""

    def __init__(self, groups):
        super().__init__()
        self.value = ValueHead(sum(map(len, groups)))
        self.cell = MaskedCellHead(groups)

    def _load_from_state_dict(self, state, prefix, *args):
        incoming = state.get(prefix + "cell.inverse")
        if (incoming is None or incoming.dtype != torch.long
                or not torch.equal(incoming.cpu(), self.cell.inverse.cpu())):
            raise ValueError("03 §1：NEXT 遮蔽重建头的列逆置换错误")
        super()._load_from_state_dict(state, prefix, *args)

    def forward(self, hidden, valid, u, masked, bins, objective="distribution"):
        """只要求两端有效。间隔两期不压缩中间缺期；训练外不能从未来补目标。"""
        states = hidden[:, :, -1, :]
        zero = states.float().sum() * 0
        empty = (zero, zero.new_zeros((), dtype=torch.long))
        terms = {k: empty for k in ("V1", "V2", "C")}
        for h in (1, 2):
            if states.shape[1] > h:
                allowed = (valid[:, :-h] & valid[:, h:])[..., None]
                terms[f"V{h}"] = _term(self.value(states, h), u[:, h:], allowed, bins, objective)
        if masked is not None:
            terms["C"] = _term(self.cell(hidden), u, masked, bins, objective)
        total = terms["V1"][0] + 0.5*terms["V2"][0] + 0.5*terms["C"][0]
        return total, terms
