"""04 §2。已有的多任务、首周、序数与历史辅助算法，同一次前向只计一次随机采样。"""
from __future__ import annotations

import torch
from torch import nn

from model.algorithm import Step
from model.errors import TrainError
from model.joint import joint_loss
from model.first_week import objective as first_week_loss
from model.ordinal import objective as ordinal_loss
from model.objectives import masked_bce, usable_mask, focal


def historical_loss(model, batch) -> torch.Tensor:
    """每个用户的五个窗口等权。补位和主任务标签未知者均不提供监督。"""
    if model.window is None:
        raise TrainError("03 §1：历史预测缺少四周编码器")
    pred, target = model.window.historical(batch.numeric, batch.present)
    per_user = nn.functional.smooth_l1_loss(pred, target, reduction="none").mean(dim=1)
    mask = usable_mask(batch)
    return (per_user * mask).sum() / mask.sum().clamp_min(1)


def eligible_history_loss(model, batch, target: str) -> tuple[torch.Tensor, torch.Tensor]:
    """04 §2、§3：两种辅助目标使用相同的历史片段、主任务训练行和权重。"""
    if model.window is None:
        raise TrainError("03 §1：历史预测缺少四周编码器")
    pred, h, f, valid = model.window.eligible_history(batch.numeric, batch.present)
    if target == "eligible_change":
        change = torch.log1p(f) - torch.log1p(h)
        loss = nn.functional.smooth_l1_loss(pred, change, reduction="none")
    elif target == "eligible_drop_50":
        loss = nn.functional.binary_cross_entropy_with_logits(pred, (2 * f < h).float(), reduction="none")
    else:
        raise TrainError("04 §2：未登记的历史衰减对照")
    # 同一行有多对相邻窗口时先在行内平均，避免对活跃期更长的人重复加权。
    # 没有有效历史对的行只参与原主损失，全空批保留可微的零辅助损失。
    mask = valid.float() * usable_mask(batch)[:, None]
    count = mask.sum(dim=1)
    per_row = (loss * mask).sum(dim=1) / count.clamp_min(1)
    return per_row.sum() / (count > 0).float().sum().clamp_min(1), count.sum()


def supervised(model, batch, ctx, cfg):
    pairs = None
    if cfg.aux_weight:
        history_only = batch._replace(label=None)
        if model.cfg.first_week != "off":
            logits, terms = model(history_only, all_tasks=True, week_terms=True)
            loss, n = first_week_loss(logits, terms, batch.label, batch.pad_mask,
                                      model.cfg.first_week, cfg.aux_weight)
        else:
            logits = model(history_only, all_tasks=True)
            if model.cfg.ordinal != "off":
                loss, n = ordinal_loss(logits, batch.label, batch.pad_mask,
                                       model.cfg.ordinal, cfg.aux_weight)
            else:
                loss, n = joint_loss(logits, batch.label, batch.pad_mask, cfg.aux_weight)
        # 沿用同一次前向的主头，不改变梯度和随机数序列。总目标还可能包含区间监督。
        main, n_main = masked_bce(logits[:, 0].detach(), batch)
        if n_main != n:
            raise TrainError("01 §8：联合监督与主任务损失的有效人数不同")
    else:
        logits = model(batch._replace(label=None))
        loss, n = masked_bce(logits, batch)
        main = loss.detach()
        if ctx.settings.spec.loss:
            loss, n = ctx.settings.spec.loss(logits, batch)
        elif ctx.settings.finetune.objective == "focal":
            loss, n = focal(logits, batch)
    if n > 0 and cfg.forecast_weight:
        if cfg.forecast_target == "log_change":
            extra = historical_loss(model, batch)
        else:
            extra, pairs = eligible_history_loss(model, batch, cfg.forecast_target)
        loss = loss + cfg.forecast_weight * extra
    return Step(loss, n, main, pairs)
