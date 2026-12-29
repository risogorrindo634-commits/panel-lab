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
        out = 5 if objective == "decay4" else 3 if objective == "shift4" else 2 if objective == "events" else 1
        self.forecast = nn.Linear(dim + 1, out)

    def _events_term(self, scores, observed, history, coverage):
        eligible = history[:, :-1] & coverage[:, :-1] & coverage[:, 1:]
        active = observed[:, :-1]
        logits = torch.where(active, scores[:, :-1, 0], scores[:, :-1, 1])
        target = active ^ observed[:, 1:]
        loss = F.binary_cross_entropy_with_logits(logits, target.float(), reduction="none")
        n = eligible.sum()
        return loss.masked_fill(~eligible, 0.).sum() / n.clamp_min(1), n

    def _decay4(self, scores, observed, history, coverage, volume):
        """01 §8、04 §2。联合逐周事件与去偏四周活跃/强度衰减目标，排除完整落入末四周的入组偏置窗。"""
        ev_loss, ev_n = self._events_term(scores, observed, history, coverage)
        if states_len := scores.size(1):
            if states_len < 8 or volume is None:
                return ev_loss, ev_n
        # 完整覆盖下，缺席周计零。长度 >= 9 时排除最后一组目标窗（恰好对应按末四周入组的边界窗）。
        active_w = observed.float().unfold(1, 4, 1).sum(-1)
        vol_w = volume.detach().float().masked_fill(~observed, 0.).unfold(1, 4, 1).sum(-1)
        act_before, act_after = active_w[:, :-4], active_w[:, 4:]
        vol_before, vol_after = vol_w[:, :-4], vol_w[:, 4:]
        eligible = coverage.unfold(1, 8, 1).all(-1) & history[:, 3:-4]
        pred = scores[:, 3:-4]
        if states_len >= 9:
            act_before, act_after = act_before[:, :-1], act_after[:, :-1]
            vol_before, vol_after = vol_before[:, :-1], vol_after[:, :-1]
            eligible = eligible[:, :-1]
            pred = pred[:, :-1]
        act_n = eligible.sum()
        act_target = (act_after - act_before) / 4.0
        act_loss = F.smooth_l1_loss(pred[..., 2], act_target, reduction="none")
        act_loss = act_loss.masked_fill(~eligible, 0.).sum() / act_n.clamp_min(1)

        # 仅按前缀当时可知的活跃资格（vol_before > 0）计算相对强度衰减与严格减半（2F < H）。
        vol_elig = eligible & (vol_before > 0)
        vol_n = vol_elig.sum()
        delta = vol_after.log1p() - vol_before.log1p()
        vol_loss = F.smooth_l1_loss(pred[..., 3], delta, reduction="none")
        vol_loss = vol_loss.masked_fill(~vol_elig, 0.).sum() / vol_n.clamp_min(1)
        drop_target = (2.0 * vol_after < vol_before).float()
        drop_loss = F.binary_cross_entropy_with_logits(pred[..., 4], drop_target, reduction="none")
        drop_loss = drop_loss.masked_fill(~vol_elig, 0.).sum() / vol_n.clamp_min(1)

        total = ev_loss + 0.5 * act_loss + 0.5 * vol_loss + 0.5 * drop_loss
        return total, ev_n + act_n + vol_n

    def forward(self, states, present, coverage, *, volume=None, continuous=False):
        observed = present & coverage
        if continuous:
            # 04 §2：连续缺席演化开启时，缺席期的状态槽已沿骨干因果更新，直接以当期状态预测未来事件与衰减。
            t = torch.arange(states.size(1), device=states.device)
            index = torch.where(observed, t, -1).cummax(1).values
            gap = (t - index).to(states.dtype).unsqueeze(-1) / 64
            x, history = torch.cat((states, gap), dim=-1), index >= 0
        else:
            x, history = latest(states, observed)
        scores = self.forecast(x).float()
        if self.objective == "decay4":
            return self._decay4(scores, observed, history, coverage, volume)
        if volume is None:
            if self.objective == "events":
                return self._events_term(scores, observed, history, coverage)
            eligible = history[:, :-1] & coverage[:, :-1] & coverage[:, 1:]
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
