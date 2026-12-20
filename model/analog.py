"""01 §3、§8、04 §4。回看同一用户以前的两周片段和它之后已经观察完的四周。

新分支只在末窗读出时使用。查询来自最近两周，所有键和后续值都在前八周内。
不跨用户检索，不构造额外监督。历史窗口重叠，不能当作独立样本。
"""
from __future__ import annotations

import math

import torch
from torch import nn

from model.columns import return_indices
from model.config import ANALOG_MODES
from model.errors import ModelError


class AnalogReadout(nn.Module):
    """四个头分别学习两周曲线的距离。只汇总键对应的后续行为，不把相似度当成分数。"""

    def __init__(self, plan, width, mode):
        super().__init__()
        if mode not in ANALOG_MODES:
            raise ModelError("04 §4：未知的历史片段后续对照")
        self.mode = mode
        self.n_fields = plan.n_numeric
        self.register_buffer("indices", torch.tensor(return_indices(plan)), persistent=False)
        # 0 到 14 日起始的十五个位置。最后一组取 14..27 为键、28..55 为值。
        spans = torch.arange(15)[:, None] + torch.arange(42)[None, :]
        self.register_buffer("spans", spans.flatten(), persistent=False)
        # 查询与键共用投影，完全相同的片段距离应为零。四头各自聚合四对后续周统计。
        self.metric = nn.Linear(28, 32, bias=False)
        self.match = nn.Sequential(nn.Linear(64, 64), nn.GELU())
        self.output = nn.Linear(64, width)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    @staticmethod
    def rotate(values, valid):
        """只在出席完整的配对内循环错开一半，保留值的多重集。仅一项时无法错开。"""
        rank = valid.float().cumsum(1)
        count = rank[:, -1:]
        take = rank + (count * .5).floor()
        take = torch.where(take > count, take - count, take)
        perm = (take[:, :, None] == rank[:, None, :]) & valid[:, :, None] & valid[:, None, :]
        return perm.to(values.dtype) @ values

    def features(self, numeric, present):
        """返回两周查询、十五个历史键、对应的四周值和完整配对掩码。"""
        b = numeric.size(0)
        if numeric.shape != (b, 12, self.n_fields) or present.shape != (b, 12, 1):
            raise ModelError("01 §5、§9：片段后续读出要求十二周、已登记日列和逐周出席标记")
        seen = (present > .5).expand(-1, -1, 7).reshape(b, 84)
        raw = numeric.index_select(-1, self.indices).reshape(b, 84).float()
        logs = torch.where(seen, raw, 0.)
        # 缺一期就丢掉与之相交的配对，不把有效的零次行为视作缺席。
        valid = seen.index_select(1, self.spans).view(b, 15, 42).all(2) & seen[:, -14:].all(1, keepdim=True)
        blocks = logs.index_select(1, self.spans).view(b, 15, 42)
        after = blocks[:, :, 14:].reshape(b, 15, 4, 7)
        weekly = torch.log1p(torch.expm1(after).sum(3)) / 4
        values = torch.cat((weekly, (after > 0).float().mean(3)), -1)
        values = values * valid[:, :, None]
        if self.mode in ("rotated", "binary_rotated"):
            values = self.rotate(values, valid)
        # 二值对照只去掉查询和键上的次数幅度，四周值、有效配对和主干都不变。
        segments = torch.cat((logs[:, None, -14:], blocks[:, :, :14]), 1)
        amplitude = torch.zeros_like(segments) if self.mode in ("binary", "binary_rotated") else segments / 4
        history = torch.cat((amplitude, (segments > 0).float()), -1)
        return history[:, 0], history[:, 1:], values, valid

    def attend(self, query, keys, values, valid):
        """四头在所有有效片段上各做一次归一化。整行缺失时，权重和上下文都为零。"""
        b = query.size(0)
        z = self.metric(torch.cat((query[:, None], keys), 1)).reshape(b, 16, 4, 8)
        delta = (z[:, :1] - z[:, 1:]).float()
        scores = -delta.square().sum(-1).transpose(1, 2) / math.sqrt(8)
        if self.mode == "uniform":
            scores = torch.zeros_like(scores)
        mask = valid[:, None, :]
        weights = scores.masked_fill(~mask, torch.finfo(scores.dtype).min).softmax(-1) * mask
        context = (weights @ values).flatten(1)
        return z[:, 0].flatten(1), context, weights

    def forward(self, numeric, present):
        query, keys, values, valid = self.features(numeric, present)
        q, context, _ = self.attend(query, keys, values, valid)
        state = self.match(torch.cat((q, context.to(q.dtype)), 1))
        return self.output(state) * valid.any(1, keepdim=True)
