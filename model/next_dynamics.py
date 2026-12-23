"""01 §8、04 §2。仅在来源已确认逐周完整的训练窗内使用。没有标签或面板访问能力。"""
import torch
from torch import nn
import torch.nn.functional as F

from model.next_fields import D


class Dynamics(nn.Module):
    """沿物理时间向前携带最近有效状态。无历史前缀、未知覆盖和整行补位不产生目标。"""

    def __init__(self):
        super().__init__()
        self.forecast = nn.Linear(D + 1, 1)

    def forward(self, states, present, coverage, *, volume=None):
        # 01 §8。只允许用本周或更早状态。间隔显式保留，不能倒填下次回访状态。
        t = torch.arange(states.size(1), device=states.device)
        observed = present & coverage
        index = torch.where(observed, t, -1).cummax(1).values
        last = states.gather(1, index.clamp_min(0).unsqueeze(-1).expand_as(states))
        gap = (t - index).to(states.dtype).unsqueeze(-1) / 64
        score = self.forecast(torch.cat((last, gap), dim=-1)).squeeze(-1).float()
        if volume is None:
            eligible = (index[:, :-1] >= 0) & coverage[:, :-1] & coverage[:, 1:]
            loss = F.binary_cross_entropy_with_logits(score[:, :-1], present[:, 1:].float(), reduction="none")
        else:
            if states.size(1) < 8:
                return score.sum() * 0, observed.sum() * 0
            # 前后四周均在可见历史内。周值已还原为计数，先累加再取对数。
            total = volume.detach().float().unfold(1, 4, 1).sum(-1)
            delta = total[:, 4:].log1p() - total[:, :-4].log1p()
            eligible = coverage.unfold(1, 8, 1).all(-1) & (index[:, 3:-4] >= 0)
            loss = F.smooth_l1_loss(score[:, 3:-4], delta, reduction="none")
        n = eligible.sum()
        return loss.masked_fill(~eligible, 0.).sum() / n.clamp_min(1), n
