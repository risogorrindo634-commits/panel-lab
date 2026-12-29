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

    def __init__(self, fields, dim=D):
        super().__init__()
        self.horizon_embed = nn.Parameter(torch.zeros(2, dim))
        self.norm = RMSNorm(dim)
        self.output = nn.Linear(dim, fields*K)

    def forward(self, states, h=1):
        check(type(h) is int and h in (1, 2), "预测视野须为 1 或 2")
        hidden = self.norm(states[:, :-h] + self.horizon_embed[h-1])
        return self.output(hidden).unflatten(-1, (self.output.out_features // K, K))


class MaskedCellHead(nn.Module):
    def __init__(self, groups, dim=D):
        super().__init__()
        self.outputs = nn.ModuleList(nn.Linear(dim, len(g)*K) for g in groups)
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


CHANGE_WEIGHT = 0.5


def change_score(logits, source, target, count):
    """04 §2。把未来分布按当期所在箱合并为下降、持平、上升，计算三分类 Brier 损失。

    只有历史分位秩参与分箱。顶端坐标等于箱数，归入最后一个真箱。
    同箱内变动由原分布损失处理。这里不增加模型参数，不改变读出或留出探针。
    """
    log_prob, live = _log_probs(logits, count)
    p = log_prob.exp().masked_fill(~live, 0.)
    last = count.float() - 1
    a = torch.minimum(source.detach().float().floor(), last)
    b = torch.minimum(target.detach().float().floor(), last)
    k = torch.arange(K, device=p.device, dtype=torch.float32)
    down = p.masked_fill(k >= a[..., None], 0.).sum(-1)
    flat = p.masked_fill(k != a[..., None], 0.).sum(-1)
    up = p.masked_fill(k <= a[..., None], 0.).sum(-1)
    return ((down - (b < a).float()).square() + (flat - (b == a).float()).square()
            + (up - (b > a).float()).square())


def change_term(logits, source, target, allowed, masked_source, bins):
    """01 §8–9。无效端点和人为遮住的起点不给方向监督。目标被遮住仍有真值。"""
    base, n = _term(logits, target, allowed, bins, "distribution")
    active = allowed & (bins > 1)
    if masked_source is not None:
        active = active & ~masked_source
    direction = change_score(logits, source, target, bins).masked_fill(~active, 0.)
    # 与绝对分布共享分母，防止少数可用列的相对权重随缺席或遮蔽率上升。
    return base + CHANGE_WEIGHT * direction.sum() / n.clamp_min(1), n


WINDOW_WEIGHT = 0.5


def window_score(first, second, u, valid, masked, bins):
    """01 §8–9。以 t 前后各连续两期为窗，分别拟合向上和向下的平均偏离幅度。

    t 从第二期开始。两个边际分布都来自 S_t，禁止借用 S_{t+1}。
    分别比较正负部分的期望，往返波动不会被平均成持平，也不假定两期独立。
    """
    n = bins.float()
    center = (torch.minimum(u.detach().float().floor(), n - 1) + .5) / n
    reference = (center[:, :-3] + center[:, 1:-2]) * .5
    grid = (torch.arange(K, device=u.device, dtype=torch.float32) + .5) / n[:, None]
    # 只在四期连续可用且两个历史参照格都可见时加监督。未来格被遮仍是真值。
    live = (valid[:, :-3] & valid[:, 1:-2] & valid[:, 2:-1] & valid[:, 3:])[..., None] & (bins > 1)
    if masked is not None:
        live = live & ~masked[:, :-3] & ~masked[:, 1:-2]
    probabilities = []
    for logits in (first[:, 1:-1], second[:, 1:]):
        logp, real = _log_probs(logits, bins)
        probabilities.append(logp.exp().masked_fill(~real, 0.))
    prob = (probabilities[0] + probabilities[1]) * .5
    loss = torch.zeros_like(reference)
    for sign in (-1., 1.):
        distance = (sign * (grid - reference[..., None])).relu()
        observed = sum((sign * (x - reference)).relu() for x in (center[:, 2:-1], center[:, 3:])) * .5
        loss = loss + ((prob * distance).sum(-1) - observed).square()
    return loss.masked_fill(~live, 0.)


def _term(logits, coord, eligible, bins, objective, weights=None):
    if objective == "huber":
        # 05 §2。对齐每列真实箱数，在相同观察位置回归归一化秩。
        values = F.smooth_l1_loss(expected_rank(logits, bins), coord / bins, reduction="none")
    elif objective == "distribution":
        values = cell_loss(logits, coord, bins)
    else:
        raise ValueError("03 §5：未登记的历史目标")
    if weights is not None:
        # 04 §4。每组总权重相等，分母仍为实际参与的格数以便跨批结算。
        values = values * weights
    n = eligible.expand_as(values).sum()
    return values.masked_fill(~eligible, 0.0).sum() / n.clamp_min(1), n


TREND4_BETA = 0.1
TREND4_SCALE = 5.0


class Trend4Head(nn.Module):
    """01 §8、04 §2。全列去偏四周行为趋势预测头：预测全部数值列未来四周与过去四周的归一化分位秩均值差。

    仅在完整周覆盖的训练窗内部构造目标，排除长度 >= 9 时完整落入末四周的入组偏置边界窗；
    缺席周归一化分位秩计零，常数列（bins <= 1）、无前缀历史及补位行不贡献损失。
    秩差 target 位于 [-1, 1]（实测均方根约 0.16），使用 beta=0.1 与 5.0 倍尺度标定，
    使加权损失与 decay4 处于同一量级，避免被分布与重建损失淹没。
    """

    def __init__(self, fields, dim=D):
        super().__init__()
        self.norm = RMSNorm(dim + 1)
        self.output = nn.Linear(dim + 1, fields)

    def forward(self, states, present, coverage, u, bins, *, continuous=False):
        from model.next_dynamics import latest
        observed = present & coverage
        if continuous:
            t = torch.arange(states.size(1), device=states.device)
            index = torch.where(observed, t, -1).cummax(1).values
            gap = (t - index).to(states.dtype).unsqueeze(-1) / 64
            x, history = torch.cat((states, gap), dim=-1), index >= 0
        else:
            x, history = latest(states, observed)
        scores = self.output(self.norm(x)).float()
        periods = scores.size(1)
        if periods < 8:
            return scores.sum() * 0, observed.new_zeros((), dtype=torch.long)
        norm_u = torch.where(observed[..., None], u.detach().float() / bins.float().clamp_min(1.0), 0.0)
        mean_w = norm_u.unfold(1, 4, 1).mean(-1)
        before, after = mean_w[:, :-4], mean_w[:, 4:]
        eligible = coverage.unfold(1, 8, 1).all(-1) & history[:, 3:-4]
        pred = scores[:, 3:-4]
        if periods >= 9:
            before, after = before[:, :-1], after[:, :-1]
            eligible = eligible[:, :-1]
            pred = pred[:, :-1]
        live = eligible[..., None] & (bins > 1)
        target = after - before
        loss = F.smooth_l1_loss(pred, target, beta=TREND4_BETA, reduction="none") * TREND4_SCALE
        n = live.expand_as(loss).sum()
        return loss.masked_fill(~live, 0.0).sum() / n.clamp_min(1), n


class HistoryHeads(nn.Module):
    """训练阶段使用的两个头，随模型一起保存。预测不读取历史目标。"""

    def __init__(self, groups, dim=D):
        super().__init__()
        self.value = ValueHead(sum(map(len, groups)), dim)
        self.cell = MaskedCellHead(groups, dim)
        self.register_buffer("weights", None, persistent=False)

    def balance(self, ids):
        """使用真实语义组，不能把宽组为分块所做的拆分误当作多个独立组。"""
        from collections import Counter
        counts = Counter(ids)
        self.weights = torch.tensor([len(ids) / (len(counts) * counts[i]) for i in ids],
                                    dtype=torch.float32, device=self.value.horizon_embed.device)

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
        window = objective == "window"
        weights = self.weights if objective == "balanced" else None
        if objective in ("occurrence", "volume4", "events", "events_no_reconstruction", "shift4", "decay4", "decay4_all",
                         "group_mask", "block_mask", "period_mask", "balanced", "no_reconstruction"):
            if objective in ("no_reconstruction", "events_no_reconstruction"):
                masked = None
            objective = "distribution"
        first = None
        for h in (1, 2):
            if states.shape[1] > h:
                allowed = (valid[:, :-h] & valid[:, h:])[..., None]
                logits = self.value(states, h)
                if window:
                    loss, n = _term(logits, u[:, h:], allowed, bins, "distribution")
                    if h == 1:
                        first = logits
                    elif states.shape[1] >= 4:
                        # 04 §2。保留逐期任务与分母。辅助项只在两步项中记一次。
                        aux = window_score(first, logits, u, valid, masked, bins)
                        loss = loss + WINDOW_WEIGHT * aux.sum() / n.clamp_min(1)
                    terms[f"V{h}"] = loss, n
                elif objective == "change":
                    start_mask = None if masked is None else masked[:, :-h]
                    terms[f"V{h}"] = change_term(logits, u[:, :-h], u[:, h:], allowed, start_mask, bins)
                else:
                    terms[f"V{h}"] = _term(logits, u[:, h:], allowed, bins, objective, weights)
        if masked is not None:
            cell = "distribution" if window or objective == "change" else objective
            terms["C"] = _term(self.cell(hidden), u, masked, bins, cell, weights)
        total = terms["V1"][0] + 0.5*terms["V2"][0] + 0.5*terms["C"][0]
        return total, terms
