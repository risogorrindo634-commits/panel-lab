"""01 §8、04 §2。仅在来源已确认逐周完整的训练窗内使用。没有标签或面板访问能力。"""
import torch
from torch import nn
import torch.nn.functional as F

from model.next_fields import D


def transitions(present, coverage):
    """仅使用存在位，分别标记本期在场、连续在场、已知缺席后回访。首期没有前序。"""
    observed = present & coverage
    previous = F.pad(observed[:, :-1], (1, 0))
    known = F.pad(coverage[:, :-1], (1, 0))
    return torch.stack((observed, observed & previous, observed & known & ~previous), -1)


def latest(states, observed):
    """03 §3。用无参数选择矩阵携带历史状态，避免重复 gather 的反向散加。"""
    t = torch.arange(states.size(1), device=states.device)
    index = torch.where(observed, t, -1).cummax(1).values
    selector = (index.unsqueeze(-1) == t).to(states.dtype)
    last = torch.bmm(selector, states)
    gap = (t - index).to(states.dtype).unsqueeze(-1) / 64
    return torch.cat((last, gap), dim=-1), index >= 0


class Dynamics(nn.Module):
    """沿物理时间向前携带最近有效状态。无历史前缀、未知覆盖和整行补位不产生目标。"""

    def __init__(self, dim=D, objective="occurrence"):
        super().__init__()
        self.objective = objective
        self.forecast = nn.Linear(dim + 1, 3 if objective == "shift4" else 2 if objective == "events" else 1)

    def forward(self, states, present, coverage, *, volume=None):
        observed = present & coverage
        x, history = latest(states, observed)
        scores = self.forecast(x).float()
        if volume is None:
            eligible = history[:, :-1] & coverage[:, :-1] & coverage[:, 1:]
            # 两类风险人群各用独立 logit。活跃者预测中断，沉默者预测回访。
            if self.objective == "events":
                active = observed[:, :-1]
                logits = torch.where(active, scores[:, :-1, 0], scores[:, :-1, 1])
                target = active ^ observed[:, 1:]
            else:
                logits, target = scores[:, :-1, 0], observed[:, 1:]
            loss = F.binary_cross_entropy_with_logits(logits, target.float(), reduction="none")
        else:
            if states.size(1) < 8:
                return scores.sum() * 0, observed.sum() * 0
            # 完整覆盖下，缺席周计零。过去与未来四周不重叠，全部位于训练历史内部。
            total = volume.detach().float().masked_fill(~observed, 0).unfold(1, 4, 1).sum(-1)
            before, after = total[:, :-4], total[:, 4:]
            eligible = coverage.unfold(1, 8, 1).all(-1) & history[:, 3:-4]
            if self.objective == "shift4":
                # 固定对称倍数边界。双零归平稳，无任意小分母。
                target = 1 + ((after > 0) & (after >= 2 * before)).long()
                target -= ((before > 0) & (before >= 2 * after)).long()
                loss = F.cross_entropy(scores[:, 3:-4].transpose(1, 2), target, reduction="none")
            else:
                delta = after.log1p() - before.log1p()
                loss = F.smooth_l1_loss(scores[:, 3:-4, 0], delta, reduction="none")
        n = eligible.sum()
        return loss.masked_fill(~eligible, 0.).sum() / n.clamp_min(1), n
