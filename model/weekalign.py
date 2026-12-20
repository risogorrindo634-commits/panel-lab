"""01 §5、04 §4。用最近四周的日子查询此前八周，检验周内位置能否解释变化。

只在最终读出增加通路。列映射沿用同一日级声明，不使用自然日历、其他用户或额外标签。
"""
from __future__ import annotations

import math

import torch
from torch import nn

from model.columns import return_indices
from model.config import ALIGN_MODES
from model.errors import ModelError


class WeekAlign(nn.Module):
    """先在用户内部做四头注意力，再对出席的近期日求均值。"""

    def __init__(self, plan, width, mode):
        super().__init__()
        if mode not in ALIGN_MODES:
            raise ModelError("04 §4：未知的周内对齐方案")
        self.mode = mode
        self.n_fields = plan.n_numeric
        self.register_buffer("indices", torch.tensor(return_indices(plan)), persistent=False)
        # 只依赖物理位置。每个历史周都有七个日位，错位仍是一对一置换，不改每周的次数分布。
        old = torch.arange(56)
        slot = old % 7
        if mode in ("shift", "binary_shift"):
            slot = (slot + 1 + (old // 7) % 6) % 7
        mask = (torch.arange(28) % 7)[:, None] == slot[None, :]
        if mode == "all":
            mask.fill_(True)
        self.register_buffer("links", mask, persistent=False)
        age = (torch.arange(11, -1, -1).float() / 11).repeat_interleave(7)
        self.register_buffer("age", age, persistent=False)
        self.query = nn.Linear(3, 32)
        self.keys_values = nn.Linear(3, 64)
        self.match = nn.Sequential(nn.Linear(35, 64), nn.GELU())
        self.output = nn.Linear(64, width)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def features(self, numeric, present):
        """计数列是 log1p 值。缺席先屏蔽，真实零次日保留。"""
        b = numeric.size(0)
        if numeric.shape != (b, 12, self.n_fields) or present.shape != (b, 12, 1):
            raise ModelError("01 §5、§9：周内对齐要求十二周、已登记日列和逐周出席标记")
        raw = numeric.index_select(-1, self.indices).reshape(b, 84).float()
        seen = (present > .5).expand(-1, -1, 7).reshape(b, 84)
        q = torch.where(seen, raw, 0.)
        active = (q > 0).float()
        if self.mode in ("binary_same", "binary_shift"):
            q = torch.zeros_like(q)
        feat = torch.stack((q / 4, active, self.age.expand(b, -1)), dim=-1)
        valid = self.links & seen[:, None, :56] & seen[:, 56:, None]
        return feat, valid

    def forward(self, numeric, present):
        feat, valid = self.features(numeric, present)
        b = feat.size(0)
        today = feat[:, 56:]
        query = self.query(today).view(b, 28, 4, 8).transpose(1, 2)
        k, v = self.keys_values(feat[:, :56]).view(b, 56, 2, 4, 8).unbind(2)
        scores = (query @ k.permute(0, 2, 3, 1)).float() / math.sqrt(8)
        mask = valid[:, None, :, :]
        # 不向全屏蔽行填负无穷。乘回掩码后，无历史的查询没有权重或梯度。
        weights = scores.masked_fill(~mask, torch.finfo(scores.dtype).min).softmax(-1) * mask
        context = (weights.to(v.dtype) @ v.transpose(1, 2)).transpose(1, 2).reshape(b, 28, 32)
        pair = self.match(torch.cat((context, today), dim=-1))
        keep = valid.any(-1, keepdim=True).to(pair.dtype)
        count = keep.sum(1)
        pooled = (pair * keep).sum(1) / count.clamp_min(1)
        return self.output(pooled) * (count > 0)
