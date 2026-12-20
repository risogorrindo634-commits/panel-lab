"""drop_50 的历史活动分支。只使用输入窗口内的对数计数和出席掩码。"""

import torch
from torch import nn

from model.columns import check_activity
from model.config import BOUNDARY_VIEWS, RHYTHM_VIEWS, WAIT_VIEWS
from model.errors import ModelError
from model.return_days import GapSurvival


def _within_window(x):
    """04 §4：四周内部保留取值的多重集合，移除它们的先后次序。五次比较，适配单卡算子。"""
    a, b, c, d = x.unbind(2)
    lo, hi = torch.minimum, torch.maximum
    a, b, c, d = lo(a, b), hi(a, b), lo(c, d), hi(c, d)
    a, b, c, d = lo(a, c), lo(b, d), hi(a, c), hi(b, d)
    return torch.stack((a, lo(b, c), hi(b, c), d), dim=2)


def _rhythm(logs, seen, mode):
    """04 §4。每次仅用前四个物理周估计个人水平和波动，缺席不压缩时间轴。"""
    # 传入单列，前四周只作历史，后八周分别得到一个偏差、一个尺度、一个比较资格。
    x, visible = logs.squeeze(-1), seen.squeeze(-1)
    history = torch.stack([x[:, i:i+8] for i in range(4)], dim=-1)
    mask = torch.stack([visible[:, i:i+8] for i in range(4)], dim=-1)
    count = mask.sum(-1)
    mean = (history * mask).sum(-1) / count.clamp_min(1)
    variance = ((history - mean.unsqueeze(-1)).square() * mask).sum(-1) / count.clamp_min(1)
    # 相同的可比集合。当前周或前一周缺席，不把错位相减当作突然下降。
    keep = visible[:, 4:] * visible[:, 3:11] * (count >= 2).to(x.dtype)
    deviation = x[:, 4:] - (x[:, 3:11] if mode.startswith("lag_") else mean)
    if mode.endswith("_scaled"):
        deviation = deviation * torch.rsqrt(1 + variance)
    elif mode == "context":
        deviation = torch.zeros_like(deviation)
    # 四个主对照都保留同一尺度和资格。只让变化量的参照点和尺度处理不同。
    present = visible.reshape(-1, 3, 4)
    zero = (x.reshape_as(present) == 0).to(x.dtype) * present
    return (deviation * keep, torch.log1p(variance) * keep, keep,
            present.mean(-1), zero.sum(-1) / present.sum(-1).clamp_min(1))


def _boundary(counts, present, view):
    """01 §8、04 §4。只比较截止前的四周段，不构造标签，不回写前缀状态。"""
    # 先逐周还原整数。先求和再取整可能使严格不等式在界线上翻转。
    values = counts.reshape(-1, 12).round()
    seen = (present[:, :, 0] > 0).to(values.dtype)

    def rolling(x):
        # 与最近四周互不相交的五个参照段。相邻段之间有重叠，不能当作五个独立样本。
        return x[:, :5] + x[:, 1:6] + x[:, 2:7] + x[:, 3:8]

    current = values[:, 8:].sum(1, keepdim=True)
    history = rolling(values)
    valid = ((rolling(seen) == 4) & (seen[:, 8:].sum(1, keepdim=True) == 4)).to(values.dtype)
    zero = torch.zeros_like(history)
    gap, step = zero, zero
    if view != "boundary_windows":
        reference = 2 * history if view in ("boundary_half_step", "boundary_half_smooth") else history
        gap = (current - reference) / (1 + current + reference)
        if view in ("boundary_half_step", "boundary_level_step"):
            step = (current > reference).to(values.dtype)
    # 保留 AV 的 36 个输入坐标，四个五维块后十项保留为零。有效零次和参照缺失有单独标志。
    return torch.cat((valid, valid * torch.log1p(history), valid * gap, valid * step, zero, zero), dim=1)


class Activity(nn.Module):
    """同一损失学习历史规模、相对变化和周内分布的联合表示，送入原任务头。"""

    def __init__(self, mode, width, dropout, *, view="off", plan=None):
        super().__init__()
        if mode not in ("qualified", "multi"):
            raise ModelError("03 §1：未知的活动分支")
        if (view not in ("off", "full", "total", "profile", "zero", "sorted", *RHYTHM_VIEWS, *BOUNDARY_VIEWS, *WAIT_VIEWS)
                or (view != "off" and mode != "qualified")):
            raise ModelError("04 §4：锚点计数消融要求已核验的有效次数支路")
        self.view = view
        if view in WAIT_VIEWS and plan is None:
            raise ModelError("01 §5、§9：等待对照需要完整日级列清单")
        self.wait = GapSurvival(plan, view) if view in WAIT_VIEWS else None
        self.start = 2 if mode == "qualified" else 0
        self.project = nn.Sequential(
            nn.Linear(36 * (3 - self.start), width),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(width, width),
        )

    def features(self, numeric, present):
        # 先屏蔽缺席期再还原计数。四周总量必须先求和再取对数。
        if self.view in RHYTHM_VIEWS or self.view in BOUNDARY_VIEWS or self.wait is not None:
            source = numeric[:, :, self.start : 3]
            logs = torch.where(present > 0, source, torch.zeros_like(source))
        else:
            logs = numeric[:, :, self.start : 3] * present
        counts = torch.expm1(logs).reshape(logs.size(0), 3, 4, 3 - self.start)
        total = counts.sum(2)
        scale = torch.log1p(total)
        change = torch.cat(
            (scale[:, 1:] - scale[:, :-1], scale[:, 2:] - scale[:, :1]), 1
        )
        if self.wait is not None:
            # 04 §4。沿用 AV 的六个总量坐标和原投影，仅启用四个原本置零的位置。
            base = torch.cat((scale.flatten(1), change.flatten(1)), dim=1)
            extra = self.wait(numeric, present)
            return torch.cat((base, extra, base.new_zeros((base.size(0), 26))), dim=1)
        if self.view in BOUNDARY_VIEWS:
            return torch.cat((scale.flatten(1), change.flatten(1), _boundary(counts, present, self.view)), dim=1)
        if self.view in RHYTHM_VIEWS:
            # 原总量读出已经有 36 个坐标。保留前六个量，用其余 30 个比较有条件的历史偏差。
            extra = _rhythm(logs, (present > 0).to(logs.dtype), self.view)
            return torch.cat((scale.flatten(1), change.flatten(1), *extra), dim=1)
        # 加一平滑让整窗无事件时仍有定义。保留周序，使末周突降与首周突降可区分。
        share = counts / (1 + total.unsqueeze(2))
        relative = logs - torch.log1p(total[:, -1:] / 4)
        zeros = (counts == 0).float().mean(2)
        concentration = share.square().sum(2)
        # 只在读出时变化。保留原四周汇总和原 36 个投影坐标，屏蔽不参与的输入。
        # 各臂参数表相同，但被屏蔽列的投影权重没有数据梯度，不能解释为有效容量匹配。
        if self.view == "sorted":
            # 两项都是同一个计数的单调变换，分别排序仍使相同周的两项对齐。
            share = _within_window(share)
            relative = _within_window(relative.reshape_as(share))
        if self.view in ("profile", "zero"):
            scale, change = torch.zeros_like(scale), torch.zeros_like(change)
        if self.view in ("total", "zero"):
            share, relative = torch.zeros_like(share), torch.zeros_like(relative)
            zeros, concentration = torch.zeros_like(zeros), torch.zeros_like(concentration)
        parts = (scale, change, share, relative, zeros, concentration)
        return torch.cat([v.flatten(1) for v in parts], dim=1)

    def forward(self, numeric, present):
        return self.project(self.features(numeric, present))


class WindowEncoder(nn.Module):
    """共享四周编码器。辅助头只看局部历史，不能看到主网络的全窗表示。"""

    def __init__(self, width):
        super().__init__()
        self.project = nn.Sequential(
            nn.Linear(40, width), nn.GELU(), nn.Linear(width, width)
        )
        self.forecast = nn.Linear(width, 1)

    def encode(self, logs, present):
        # 每个窗口独立定标，不能让用于监督的后四周进入尺度估计。
        counts = torch.expm1(logs)
        total = counts.sum(dim=-2, keepdim=True)
        relative = logs - torch.log1p(total / 4)
        share = counts / (1 + total)
        features = torch.cat((logs, relative, share, present), dim=-1)
        return self.project(features.flatten(-2))

    def forward(self, numeric, present):
        mask = present[:, -4:]
        return self.encode(numeric[:, -4:, :3] * mask, mask)

    def _pairs(self, numeric, present):
        """五对历史窗口，输入起点为第 0 至 4 周，目标最晚到第 11 周。"""
        logs = numeric[:, :, :3] * present
        x = torch.stack([logs[:, i : i + 4] for i in range(5)], dim=1)
        mask = torch.stack([present[:, i : i + 4] for i in range(5)], dim=1)
        pred = self.forecast(self.encode(x, mask)).squeeze(-1)
        future = torch.stack([logs[:, i + 4 : i + 8, 2] for i in range(5)], dim=1)
        return pred, x[..., 2].detach(), future.detach()

    def historical(self, numeric, present):
        """保留原来的连续量回归和全部五个窗口，不改变旧配方的权重与尺度。"""
        pred, past, future = self._pairs(numeric, present)
        base = torch.expm1(past).sum(-1)
        target = torch.log1p(torch.expm1(future).sum(-1)) - torch.log1p(base)
        return pred, target

    def eligible_history(self, numeric, present):
        """01 §6、04 §2：只从历史特征构造辅助目标，不推断缺席周的行为。"""
        pred, past, future = self._pairs(numeric, present)
        # 桥数据的第三列是逐周合格次数的 log1p。先逐周还原整数，防止 2F = H
        # 附近的浮点误差把负例翻成正例。资格只影响辅助损失，不改主任务人群。
        h = torch.expm1(past).round().sum(-1)
        f = torch.expm1(future).round().sum(-1)
        observed = torch.stack([present[:, i : i + 8, 0].sum(-1) for i in range(5)], dim=1)
        return pred, h, f, (observed == 8) & (h >= 20)
