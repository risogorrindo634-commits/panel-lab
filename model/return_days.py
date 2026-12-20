"""04 §2、§4。对照已完成的回访间隔与仍在延续的空白天数，仅服务于截止日读出。

日值沿用输入中已存在的有效次数。缺席周切断间隔，不能把未观察到的天数记成零。
不使用用户身份、锚点后事件、历史标签、跨用户状态或额外的预训练监督。
"""
from __future__ import annotations

import math

import torch
from torch import nn

from model.columns import return_indices
from model.config import WAIT_VIEWS
from model.errors import ModelError


DAYS = 84
LOG_SCALE = math.log1p(DAYS)


class ObservedGaps(nn.Module):
    """01 §5、§9。按已登记列位置计算完整间隔，末段只有等待时间。"""

    def __init__(self, plan):
        super().__init__()
        self.n_fields = plan.n_numeric
        self.register_buffer("indices", torch.tensor(return_indices(plan)), persistent=False)
        # 从 1 编号，0 留给尚未观测到的左端点。最后一行是截止日之后的查询位置。
        days = torch.arange(1, DAYS+1, dtype=torch.float32)
        previous = days[None, :] < torch.arange(1, DAYS+2)[:, None]
        self.register_buffer("prefix", days * previous, persistent=False)

    def intervals(self, active, observed):
        """区间 g 取两个有效日的日期差，未完成的尾段 a 只数已过去的天数。"""
        # 84 天固定上界。并行前缀最大值不需要逐日同步，也不对设备请求排序索引。
        prior = (active[:, None, :] * self.prefix).amax(-1)
        missing = ((~observed[:, None, :]) * self.prefix).amax(-1)
        known = prior > missing
        complete = known[:, :-1] & active
        gaps = (self.prefix[-1] - prior[:, :-1]) * complete
        age = (DAYS - prior[:, -1:]) * known[:, -1:]
        return gaps, complete, age, known[:, -1:]

    def observe(self, numeric, present):
        """只在连续观测段内找前驱，不把缺席期算作沉默。"""
        b = numeric.size(0)
        if numeric.shape != (b, 12, self.n_fields) or present.shape != (b, 12, 1):
            raise ModelError("01 §5、§9：回访间隔的观测窗、字段或出席掩码不匹配")
        q = numeric.index_select(-1, self.indices).reshape(b, DAYS).float()
        seen = (present > .5).expand(-1, -1, 7).reshape(b, DAYS)
        q = torch.where(seen, q, 0.)
        active = q > 0
        gaps, complete, age, known = self.intervals(active, seen)
        return q, seen, active, gaps, complete, age, known


class GapSurvival(ObservedGaps):
    """04 §4。仅在末端任务读出比较个人间隔的经验尾部与固定日回访率。"""

    def __init__(self, plan, mode):
        super().__init__(plan)
        if mode not in WAIT_VIEWS:
            raise ModelError("04 §4：未知的回访等待对照")
        self.empirical = mode == "wait_empirical"

    def forward(self, numeric, present):
        _, _, _, gaps, complete, age, known = self.observe(numeric, present)
        n = complete.float().sum(1, keepdim=True)
        mean = gaps.sum(1, keepdim=True) / n.clamp_min(1)
        if self.empirical:
            # 恰好第 a 天返回的间隔已结束，只有严格大于 a 的才计入。
            tail = (gaps > age).float().sum(1, keepdim=True) / n.clamp_min(1)
        else:
            # 与已完成间隔均值相同的几何分布。显式处理每天都回来时的 0 次方。
            q = 1 - mean.clamp_min(1).reciprocal()
            tail = torch.exp(age * torch.log(q.clamp_min(1e-12)))
            tail = torch.where((q == 0) & (age > 0), 0., tail)
        # 没有完整间隔或当前等待不可见时四格均为零，不能用假想间隔填补。
        common = torch.log1p(torch.cat((age, n, mean), dim=1)) / LOG_SCALE
        return torch.where(known & (n > 0), torch.cat((common, tail), dim=1), 0.)


class ReturnDays(ObservedGaps):
    """按同一用户的历史有效日做四头交叉注意力，最终投影从零起步。"""

    def __init__(self, plan, width, mode):
        super().__init__(plan)
        if mode not in ("both", "duration", "risk", "days", "bag"):
            raise ModelError("04 §4：无此日间隔读出方案")
        self.mode = mode
        days = self.prefix[-1]
        age = DAYS - days
        week = torch.arange(11, -1, -1, dtype=torch.float32).repeat_interleave(7)
        timing = torch.stack((week / 11, (week < 4).float(), (age - 7 * week) / 6,
                              age / 83, torch.log1p(age) / LOG_SCALE), dim=1)
        if mode == "bag":
            timing[:, 2:] = 0
        self.register_buffer("timing", timing, persistent=False)
        heads = torch.tensor([1., 1., -1., -1.]) * math.log(2)
        self.register_buffer("side", heads[None, :, None], persistent=False)
        self.query = nn.Linear(8, 32)
        self.keys_values = nn.Linear(8, 64)
        self.readout = nn.Sequential(nn.Linear(40, 64), nn.GELU(), nn.Linear(64, width))
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)

    def features(self, numeric, present):
        """返回截止日查询、逐日键值输入、有效日掩码和与当前等待的相对位置。"""
        b = numeric.size(0)
        q, seen, active, gaps, complete, age, known = self.observe(numeric, present)
        # 已经等了 a 天尚无下一次有效行为。恰在第 a 天回来的历史间隔已结束，不能计入仍未返回的一侧。
        side = ((gaps > age).float() * 2 - 1) * (complete & known)
        if self.mode not in ("both", "risk"):
            side = torch.zeros_like(side)
        if self.mode not in ("both", "duration"):
            complete = torch.zeros_like(complete)
            gaps = torch.zeros_like(gaps)
        if self.mode == "bag":
            known = torch.zeros_like(known)
            age = torch.zeros_like(age)
        daily = torch.cat((q.unsqueeze(-1) / 4, self.timing.expand(b, -1, -1),
                           complete.float().unsqueeze(-1), torch.log1p(gaps).unsqueeze(-1) / LOG_SCALE), dim=2)
        summary = torch.stack((seen.float().mean(1), active.float().mean(1),
                               active[:, -28:].float().mean(1), active[:, -7:].float().mean(1),
                               q.mean(1) / 4, q[:, -28:].mean(1) / 4,
                               known[:, 0].float(), torch.log1p(age[:, 0]) / LOG_SCALE), dim=1)
        return summary, daily, active, side

    def forward(self, numeric, present):
        summary, daily, active, side = self.features(numeric, present)
        b = numeric.size(0)
        query = self.query(summary).view(b, 4, 1, 8)
        k, v = self.keys_values(daily).reshape(b, DAYS, 2, 4, 8).unbind(2)
        scores = (query * k.transpose(1, 2)).sum(-1) / math.sqrt(8)
        scores = scores.float() + self.side * side[:, None, :]
        mask = active[:, None, :]
        weight = scores.masked_fill(~mask, torch.finfo(scores.dtype).min).softmax(-1) * mask
        context = (weight.unsqueeze(-1) * v.transpose(1, 2)).sum(2).reshape(b, 32)
        residual = self.readout(torch.cat((context, summary), dim=1))
        return residual * active.any(1, keepdim=True)
