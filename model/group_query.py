"""04 §2、§4。监督主任务在观测窗末端查询已经完成因果交互的各周字段组。

与同周组均值键对照时只共享打分，保留每个字段组的值和原 AV 的整条读出路径。
没有预测任务以外的输入，也不把跨全窗的读出送回逐期表示。
"""
from __future__ import annotations

import torch
from torch import nn

from model.errors import ModelError


class GroupQuery(nn.Module):
    """一个主任务，每头一个查询。输入为 (用户, 周, 组, 通道)，只给出末端残差。"""

    def __init__(self, width: int, heads: int, mode: str):
        super().__init__()
        if mode not in ("groups", "mean") or heads < 1 or width < heads or width % heads:
            raise ModelError("04 §4：末窗字段组查询需要有效的头数、宽度和已登记的键模式")
        self.mode = mode
        self.heads = heads
        self.depth = width // heads
        self.norm = nn.LayerNorm(width, elementwise_affine=False)
        self.query = nn.Parameter(torch.randn(heads, self.depth))
        self.key = nn.Linear(width, width, bias=False)
        self.value = nn.Linear(width, width, bias=False)
        self.output = nn.Linear(width, width, bias=False)
        # 04 §4。与父模型从相同预测开始，第一步只有输出矩阵收到新分支的梯度。
        nn.init.zeros_(self.output.weight)

    def attention(self, groups, present):
        """返回各头在所有有效周和组上的概率，以及形状相同但多一个深度维的值。"""
        b, p, g, d = groups.shape
        if g < 2 or present.shape != (b, p, 1) or d != self.heads * self.depth:
            raise ModelError("04 §4：末窗查询至少需要两个组，且周出席掩码和通道须与骨干一致")
        keep = (present > .5).unsqueeze(-1)
        x = self.norm(groups.masked_fill(~keep, 0))
        shape = (b, p, g, self.heads, self.depth)
        k = self.key(x).reshape(shape)
        v = self.value(x).reshape(shape)
        scores = (k.float() * self.query.float()).sum(-1) * (self.depth ** -.5)
        if self.mode == "mean":
            # 点积是线性的。在 softmax 前按周共享分数，等同于把组均值用作键。
            # 平均概率会保留组间差异对周权重的影响，因此不能在 softmax 后取均值。
            scores = scores.mean(2, keepdim=True).expand_as(scores)
        scores = scores.masked_fill(~keep, torch.finfo(scores.dtype).min)
        weights = scores.flatten(1, 2).softmax(dim=1).reshape_as(scores)
        return weights.masked_fill(~keep, 0), v

    def forward(self, groups, present):
        weights, v = self.attention(groups, present)
        mixed = (weights.unsqueeze(-1).to(v.dtype) * v).sum((1, 2))
        return self.output(mixed.flatten(1))
