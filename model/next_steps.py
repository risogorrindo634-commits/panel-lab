"""03 §1、§3 与 04 §2。NEXT 同窗预训练和微调，含冻结期及匹配的随机对照。

一次训练内按顺序传递同一份核心权重，绝不从其他目录读取。前段只接收账本
给出的无标签读取器。后段的标签只交给主任务损失，评估始终走普通预测路径。
"""
from __future__ import annotations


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


def layer_optimizer(model, lr, weight_decay):
    """04 §4。读出倍率为一，从最上层向输入端每层再乘 0.8。冻结前一次性纳入参数。"""
    depth = len(model.body.layers)
    groups = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        distance = 0
        if name.startswith("body.layers."):
            distance = depth - int(name.split(".")[2])
        elif name.startswith("mix."):
            distance = depth + 1
        elif name.startswith("body."):
            distance = 1
        decay = 0. if name.endswith("bias") or param.ndim == 1 else weight_decay
        groups.setdefault((distance, decay), []).append(param)
    return torch.optim.AdamW([dict(params=params, lr_scale=.8 ** distance, weight_decay=decay)
                              for (distance, decay), params in groups.items()], lr=lr)


def release_layers(model, step):
    """04 §4。常规解冻后仅留顶层两层、四层、全部六层。最后一步才解冻字段编码。"""
    if step < 3:
        for part in (model.mix, *list(model.body.layers)[:-2 * step]):
            part.requires_grad_(False)
            part.eval()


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
        if hasattr(model.pretext, "dynamics"):
            model.pretext.dynamics.requires_grad_(False)


def historical_forward(model, batch, *, pretrain, objective="distribution"):
    """在同一次因果前向上计算两个视野。仅预训练采样遮蔽，微调不再运行一遍骨干。"""
    if not model.training or not model.body.training or not model.mix.history:
        raise TrainError("04 §2：仅 next_full 的预训练或解冻训练可以计算历史目标")
    tokens, valid, u, masked = model.mix.encode(batch, supervise=True, mask=pretrain)
    hidden = model.body(tokens, valid)
    loss, terms = model.pretext(hidden, valid, u, masked, model.mix.bin_count, objective)
    if objective in ("occurrence", "volume4", "events", "shift4"):
        # 训练入口已核实完整观测周及 c_002 为按周 log1p(合格播放次数)。
        # 还原使用原始列序，跟分词器的分组置换无关。严禁从窗口外补齐。
        coverage = (batch.pad_mask[:, None] > .5).expand_as(valid)
        volume = batch.numeric[..., 2].float().expm1().round() if objective in ("volume4", "shift4") else None
        terms[objective] = model.pretext.dynamics(hidden[:, :, -1], valid, coverage, volume=volume)
        loss = loss + (1. if objective == "events" else .5) * terms[objective][0]
    logits = None
    if not pretrain:
        rep = model.readout(hidden, valid)[:, 0]
        logits = model.head(rep).squeeze(-1)
    return loss, terms, logits


def weighted(values):
    return sum(v * (1. if k in ("V1", "events") else .5) for k, v in values)


def total_loss(terms):
    """04 §2。反向与轮末报告使用相同权重，分母逐项统计。"""
    return weighted((k, v) for k, (v, _) in terms.items())


class HistoryTotals:
    """分子按批还原，轮末按各自分母聚合。计数保留整数，最后一批补位不占分母。"""

    def __init__(self, names=("V1", "V2", "C")):
        self.names = names
        self.rows = []

    def add(self, terms):
        if not self.rows:
            self.names += tuple(k for k in terms if k not in self.names)
        names = self.names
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
        names = self.names
        scores = values.tolist()
        return dict(steps=len(self.rows), counts=dict(zip(names, counts.tolist(), strict=True)),
                    losses=dict(zip(names, scores, strict=True)), loss=weighted(zip(names, scores, strict=True)))
