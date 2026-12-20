"""01 §8–10。独立张量原型的字段分词、分位数校准和物理期位置。"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import nn

from doc.pwm.next_config import Options, Panel, check, groups_for


D, K, FIELD, PERIODS = 256, 32, 16, 64


def embedding(*shape):
    return nn.Parameter(torch.empty(*shape).normal_(std=0.02))


@dataclass
class Tokens:
    tokens: torch.Tensor   # [B,T,S,256]
    valid: torch.Tensor    # [B,T] 布尔
    missing: torch.Tensor  # [B,T,F] 布尔
    masked: torch.Tensor   # [B,T,F] 布尔
    u: torch.Tensor        # [B,T,F] float32，未遮蔽的分箱坐标


def validate_stats(edges, count, fields):
    check(edges.shape == (fields, K+1) and edges.dtype == torch.float32
          and torch.isfinite(edges).all(), "分位数边界形状、类型或数值无效")
    check(count.shape == (fields,) and count.dtype == torch.long and count.device == edges.device
          and ((count >= 1) & (count <= K)).all(), "有效箱数不合法")
    active = torch.arange(K, device=count.device) < count[:, None]
    check(torch.where(active, edges[:, 1:] > edges[:, :-1], edges[:, 1:] == edges[:, :-1]).all(),
          "分位数边界须严格递增，补齐部分必须重复最后边界")


def ramps(x, edges, count):
    """[B,T,f] → [B,T,f,K]。极端异号边界的跨度可能超过 float32 上限。"""
    left, right = edges[:, :-1], edges[:, 1:]
    live = torch.arange(K, device=x.device) < count[:, None]
    z = x[..., None].clamp(min=left, max=right)
    scale = torch.where(torch.isinf(right - left), 0.5, 1.0)
    width = ((right * scale) - (left * scale)).clamp_min(1e-12)
    # 补齐位使用 0/1 的固定占位，不使用退化区间的宽度。
    value = torch.where(live, z * scale - left * scale, 0.0)
    return (value / torch.where(live, width, 1.0)).clamp(0, 1)


class FieldTokenizer(nn.Module):
    def __init__(self, panel: Panel, options: Options = Options()):
        super().__init__()
        self.panel, self.options = panel, options
        F, L = len(panel.columns), len(panel.events)
        check(set(options.drop_columns) <= set(panel.columns), "剔除列不在列定义中")
        self.groups = groups_for(panel.columns, single=options.grouping == "single")
        order = torch.tensor([j for g in self.groups for j in g], dtype=torch.long)
        self.slots = len(self.groups) + int(L > 0) + 1
        self.register_buffer("perm", order)
        self.register_buffer("inverse", order.argsort())
        self.register_buffer("dropped", torch.tensor([name in options.drop_columns for name in panel.columns]))
        self.register_buffer("edges", torch.zeros(F, K+1))
        self.register_buffer("bin_count", torch.zeros(F, dtype=torch.long))
        self.register_buffer("calibrated", torch.tensor(False))
        self.weight = nn.Parameter(torch.randn(F, K, FIELD) / math.sqrt(K))
        self.bias = nn.Parameter(torch.zeros(F, FIELD))
        self.field_embed = embedding(F, FIELD)
        self.missing_embed = embedding(F, FIELD)
        self.mask_embed = embedding(FIELD)
        self.group_proj = nn.ModuleList(nn.Linear(len(g)*FIELD, D) for g in self.groups)
        self.event_proj = nn.Linear(L, D) if L else None
        self.state = embedding(D)
        self.slot_embed = embedding(self.slots, D)
        self.recency_embed = embedding(PERIODS, D)

    def _features(self, X, mask):
        check(X.ndim == 3 and X.shape[-1] == len(self.panel.columns) and X.is_floating_point(),
              "数值张量须为 [B,T,F] 浮点数，列数与配置一致")
        B, T, _ = X.shape
        check(B > 0 and 1 <= T <= PERIODS, "需 B > 0 且 1 ≤ T ≤ 64")
        check(mask.shape == (B, T) and mask.device == X.device == self.edges.device
              and not mask.is_complex() and torch.isfinite(mask).all(), "有效标志形状、设备或数值错误")
        # 在原精度识别哨兵，防止邻近的合法数四舍五入成 -101。
        missing = (X == -101) | ~torch.isfinite(X) | self.dropped
        x = X.float()
        check((torch.isfinite(x) | missing).all(), "观测值超出 fp32 表示范围")
        valid = (mask > 0.5) & (~missing).any(-1)
        return x.masked_fill(missing, 0), missing, valid

    @torch.no_grad()
    def set_stats(self, edges, count):
        check(not self.calibrated.item(), "已有统计量，禁止在验证或推理时重拟合")
        validate_stats(edges, count, len(self.panel.columns))
        self.edges.copy_(edges)
        self.bin_count.copy_(count)
        self.calibrated.fill_(True)

    @torch.no_grad()
    def fit_stats(self, X, mask):
        """仅为调用者已划分的训练用户做全量统计。不给接口传入标签或验证用户。"""
        check(not self.calibrated.item(), "已有统计量，禁止重拟合")
        x, missing, valid = self._features(X, mask)
        x, eligible = x.cpu(), (valid[:, :, None] & ~missing).cpu()
        edges = torch.empty(x.shape[-1], K+1, dtype=torch.float32)
        count = torch.empty(x.shape[-1], dtype=torch.long)
        quantiles = torch.linspace(0, 1, K+1, dtype=torch.float64)
        for f in range(x.shape[-1]):
            values = x[..., f][eligible[..., f]]
            if values.numel():
                # 双精度插值后按实际存储精度去重，避免舍入制造伪区间。
                ticks = torch.quantile(values.double(), quantiles, interpolation="linear").float().unique_consecutive()
            else:
                ticks = torch.tensor([0.0, 1.0])
            if len(ticks) == 1:
                c = ticks[0]
                upper = c + 1
                if upper == c:
                    upper = torch.nextafter(c, c.new_tensor(math.inf))
                if torch.isfinite(upper):
                    ticks = torch.stack((c, upper))
                else:
                    ticks = torch.stack((torch.nextafter(c, c.new_tensor(-math.inf)), c))
            edges[f].fill_(ticks[-1])
            edges[f, :len(ticks)] = ticks
            count[f] = len(ticks)-1
        self.set_stats(edges, count)

    def _events(self, E, shape):
        L = len(self.panel.events)
        if E is None:
            check(L == 0, "缺少声明的历史事件")
            return None
        check(E.shape == (*shape, L) and E.device == self.edges.device and not E.is_complex()
              and torch.isfinite(E.float()).all(), "历史事件形状或设备不符，或含非有限值")
        for col, event in enumerate(self.panel.events):
            if event.binary:
                check(((E[..., col] == 0) | (E[..., col] == 1)).all(),
                      f"二值事件 {event.name} 出现非法取值")
        return E.float()

    def tokenize(self, X, E, mask, *, pretraining=False, masked=None):
        check(self.calibrated.item(), "未校准分位数边界")
        x, missing, valid = self._features(X, mask)
        B, T, F = x.shape
        events = self._events(E, (B, T))
        observed = valid[..., None] & ~missing
        if masked is not None:
            check(self.training and pretraining and masked.shape == X.shape and masked.device == x.device
                  and masked.dtype == torch.bool and not (masked & ~observed).any(), "固定遮蔽超出合法训练单元")
        elif self.training and pretraining and self.options.mask_prob:
            masked = (torch.rand(x.shape, device=x.device) < self.options.mask_prob) & observed
        else:
            masked = torch.zeros_like(missing)

        # 按列分块控制 [B,T,f,K] 临时值。只保留原始坐标供监督，遮蔽值没有其他残差通路。
        vectors, coordinates = [], []
        size = self.options.chunk_size
        for start in range(0, F, size):
            sl = slice(start, start + size)
            ratio = ramps(x[..., sl], self.edges[sl], self.bin_count[sl])
            coordinates.append(ratio.sum(-1).detach())
            numeric = torch.einsum("btfk,fkd->btfd", ratio, self.weight[sl]) + self.bias[sl]
            field = torch.where(missing[..., sl, None], self.missing_embed[sl], numeric)
            vectors.append(torch.where(masked[..., sl, None], self.mask_embed, field) + self.field_embed[sl])
        ordered = torch.cat(vectors, dim=2).index_select(2, self.perm)
        chunks = ordered.split([len(g) for g in self.groups], dim=2)
        slots = [proj(chunk.flatten(2)) for proj, chunk in zip(self.group_proj, chunks, strict=True)]
        if self.event_proj is not None:
            slots.append(self.event_proj(events))
        slots.append(self.state.expand(B, T, -1))
        tokens = torch.stack(slots, dim=2)
        positions = self.recency_embed[:T].flip(0)
        tokens = tokens + self.slot_embed + positions[None, :, None, :]
        tokens = tokens.masked_fill(~valid[:, :, None, None], 0.0)
        return Tokens(tokens, valid, missing, masked, torch.cat(coordinates, dim=-1))

    def forward(self, X, E, mask):
        return self.tokenize(X, E, mask).tokens
