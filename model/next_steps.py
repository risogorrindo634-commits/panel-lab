"""03 §1、§3 与 04 §2。NEXT 同窗预训练和微调，含冻结期及匹配的随机对照。

一次训练内按顺序传递同一份核心权重，绝不从其他目录读取。前段只接收账本
给出的无标签读取器。后段的标签只交给主任务损失，评估始终走普通预测路径。
"""
from __future__ import annotations

import math
import time

import torch

from model.errors import TrainError


def optimizer(model, lr, weight_decay):
    """03 §3。优化器在冻结前建立，包含之后要解冻的参数。偏置、归一化不衰减。"""
    decay, plain = [], []
    for name, param in model.named_parameters():
        if param.requires_grad:
            (plain if name.endswith("bias") or param.ndim == 1 else decay).append(param)
    return torch.optim.AdamW([dict(params=decay, weight_decay=weight_decay),
                              dict(params=plain, weight_decay=0.)], lr=lr)


def freeze(model, frozen):
    """冻结期间关闭核心 dropout，仍保留读出和二分类头的梯度。"""
    modules = [model.mix, model.body]
    if hasattr(model, "pretext"):
        modules.append(model.pretext)
    for module in modules:
        module.requires_grad_(not frozen)
        module.train(not frozen)
        module.zero_grad(set_to_none=True)
    # 01 §6。数值面板不使用缺失哨兵；微调没有遮蔽，遮蔽相关参数不参与更新。
    model.mix.missing_embed.requires_grad_(False)
    model.mix.mask_embed.requires_grad_(False)
    if hasattr(model, "pretext"):
        model.pretext.cell.requires_grad_(False)


def historical_forward(model, batch, *, pretrain):
    """在同一次因果前向上计算两个视野。仅预训练采样遮蔽，微调不再运行一遍骨干。"""
    if not model.training or not model.body.training or model.cfg.pwm_backbone != "next_full":
        raise TrainError("04 §2：仅 next_full 的预训练或解冻训练可以计算历史目标")
    tokens, valid, u, masked = model.mix.encode(batch, supervise=True, mask=pretrain)
    hidden = model.body(tokens, valid)
    loss, terms = model.pretext(hidden, valid, u, masked, model.mix.bin_count)
    logits = None
    if not pretrain:
        rep = model.readout(hidden, valid)[:, 0]
        logits = model.head(rep).squeeze(-1)
    return loss, terms, logits


class HistoryTotals:
    """分子按批还原，轮末按各自分母聚合。计数保留整数，最后一批补位不占分母。"""

    def __init__(self):
        self.rows = []

    def add(self, terms):
        names = ("V1", "V2", "C")
        self.rows.append((torch.stack([terms[k][0].detach() for k in names]),
                          torch.stack([terms[k][1] for k in names])))

    def summary(self):
        if not self.rows:
            raise TrainError("01 §8：没有实际参与历史学习的批次")
        loss, mass = zip(*self.rows, strict=True)
        loss = torch.stack(loss).cpu().double()
        mass = torch.stack(mass).cpu().long()
        counts = mass.sum(dim=0)
        values = (loss * mass).sum(dim=0) / counts.clamp_min(1)
        if not torch.isfinite(values).all():
            raise TrainError("03 §3：NEXT 历史目标出现非有限损失")
        names = ("V1", "V2", "C")
        v1, v2, c = values.tolist()
        return dict(steps=len(self.rows), counts=dict(zip(names, counts.tolist(), strict=True)),
                    losses=dict(zip(names, (v1, v2, c), strict=True)), loss=v1 + 0.5*v2 + 0.5*c)


def pretrain_epochs(model, reader, cfg, device):
    """每轮只遍历预先登记的特征流。未产生有效更新时不得将随机权重记作已预训练。"""
    from model.loop import iter_tensor_batches

    if model.cfg.pwm_backbone != "next_full" or not cfg.pretrain_epochs or reader.task or reader.split:
        raise TrainError("03 §1：NEXT 预训练只接受同窗无标签特征")
    model.train()
    opt = optimizer(model, cfg.pretrain_lr, cfg.weight_decay)
    rows = []
    for epoch in range(1, cfg.pretrain_epochs + 1):
        started = time.perf_counter()
        totals = HistoryTotals()
        updates = 0
        for batch in iter_tensor_batches(reader, device):
            opt.zero_grad(set_to_none=True)
            loss, terms, _ = historical_forward(model, batch, pretrain=True)
            totals.add(terms)
            # 没有合法监督单元时也不能让动量或权重衰减改动参数。
            if not sum(n for _, n in terms.values()).item():
                continue
            loss.backward()
            opt.step()
            updates += 1
        row = totals.summary()
        if not updates or row["steps"] != math.ceil(reader.n_users / cfg.batch_size):
            raise TrainError("01 §8、03 §3：NEXT 缺少历史学习信号或未遍历完整训练人群")
        rows.append(dict(epoch=epoch, updates=updates, seconds=time.perf_counter()-started, **row))
    opt.zero_grad(set_to_none=True)
    return rows
