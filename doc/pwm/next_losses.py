"""01 §8、04 §2。只在同一观测窗口内部做前移和遮蔽重建，不让未来标签进入编码。"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

from doc.pwm.next_attention import RMSNorm
from doc.pwm.next_config import check
from doc.pwm.next_tokens import D, K


@dataclass
class Loss:
    loss: torch.Tensor
    terms: dict[str, torch.Tensor]
    counts: dict[str, int]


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


def _mean(values, eligible):
    n = int(eligible.sum().item())
    return values.float().masked_fill(~eligible, 0.0).sum() / max(1, n), n


def distribution_loss(logits, u, eligible, count):
    log_prob, live = _log_probs(logits, count)
    loss = -(hl_gauss(u, count) * log_prob.masked_fill(~live, 0.0)).sum(-1)
    return _mean(loss, eligible)


def auxiliary(core, output, E, *, mcm):
    """按实际参与单元分别归一化。跨一期缺席的两步预测仍保留。"""
    states, valid = output.states, output.valid
    zero = states.float().sum() * 0
    terms = {k: zero for k in ("V1", "V2", "E1", "C")}
    counts = {k: 0 for k in terms}
    count = core.tokenizer.bin_count
    for h in (1, 2):
        if states.size(1) <= h:
            continue
        allowed = (valid[:, :-h] & valid[:, h:])[..., None] & ~output.missing[:, h:]
        name = f"V{h}"
        terms[name], counts[name] = distribution_loss(core.value_head(states, h), output.u[:, h:], allowed, count)

    events = core.panel.events
    binary = [i for i, e in enumerate(events) if e.binary]
    if binary and states.size(1) > 1:
        z = core.event_head(states[:, :-1])[..., binary].float()
        y = E[:, 1:, binary].detach().float()
        pos = z.new_tensor([events[j].pos_weight for j in binary])
        scale = z.new_tensor([events[j].label_weight for j in binary])
        aligned = (valid[:, :-1] & valid[:, 1:])[..., None].expand_as(z)
        value = F.binary_cross_entropy_with_logits(z, y, reduction="none", pos_weight=pos)
        terms["E1"], counts["E1"] = _mean(value * scale, aligned)

    if mcm and output.masked.any():
        terms["C"], counts["C"] = distribution_loss(
            core.cell_head(output.hidden), output.u, output.masked, count)
    total = terms["V1"] + 0.5*terms["V2"] + terms["E1"] + core.options.mcm_weight*terms["C"]
    return Loss(total, terms, counts)


def supervision(logits, Y, tasks, length):
    """04 §2。取物理末期标签，不随用户最后一个有效特征期前移。"""
    shape = logits.shape
    check(Y.device == logits.device and not Y.is_complex() and
          (Y.shape == shape or Y.shape == (shape[0], length, shape[1])), "监督标签形状或设备不符")
    check(((Y == 0) | (Y == 1) | (Y == -1)).all(), "监督标签只能为 0、1 或 -1")
    labels = (Y[:, -1] if Y.ndim == 3 else Y).detach().float()
    terms, counts = {}, {}
    total = logits.float().sum()*0
    for j, task in enumerate(tasks):
        z = logits[:, j].float()
        known = labels[:, j] != -1
        y = labels[:, j].masked_fill(~known, 0.0)
        w0, w1 = task.weights
        if task.focal:
            # 直接计算错误类别概率，避免高置信度样本的相消。
            wrong = torch.sigmoid(torch.where(y.bool(), -z, z))
            loss = F.binary_cross_entropy_with_logits(z, y, reduction="none")
            loss = loss * wrong.square() * (w1*y + w0*(1-y))
        else:
            loss = F.binary_cross_entropy_with_logits(z, y, pos_weight=z.new_tensor(w1), reduction="none")
        key = "task." + task.name
        terms[key], counts[key] = _mean(loss, known)
        total = total + task.mission_weight * terms[key]
    return Loss(total / sum(t.mission_weight for t in tasks), terms, counts)
