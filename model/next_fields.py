"""01 §6、§8–10。NEXT 的列表示算子。样本选择和缺失定义交给各自的输入层。"""
from __future__ import annotations

import math

import torch
from torch import nn


D, K, FIELD, PERIODS = 256, 32, 16, 64


def embedding(*shape):
    return nn.Parameter(torch.empty(*shape).normal_(std=0.02))


def check(condition, reason):
    if not condition:
        raise ValueError("01 §8–10、04 §2：next_full " + reason)


def field_groups(keys, size=0):
    """保留声明的组序与组内序。拆分长组，超限时合并最小相邻对。"""
    # 04 §4。等宽实验使用匿名规范列序，不经过旧语义路径的 24 组归并。
    check(type(size) is int and size in (0, 4, 8, 16, 32), "未登记的分组粒度")
    if size:
        return [list(range(i, min(i + size, len(keys)))) for i in range(0, len(keys), size)]
    mapping = {}
    for i, key in enumerate(keys):
        mapping.setdefault(key, []).append(i)
    groups = [g[i:i+32] for g in mapping.values() for i in range(0, len(g), 32)]
    while len(groups) > 24:
        j = min(range(len(groups)-1), key=lambda k: len(groups[k]) + len(groups[k+1]))
        groups[j:j+2] = [groups[j] + groups[j+1]]
    check(sorted(c for g in groups for c in g) == list(range(len(keys))), "分组没有覆盖每列恰好一次")
    return groups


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


def quantile_stats(x, eligible):
    """按真实可用单元在 CPU 上拟合。相同的边界去重、空列回退与补位用于两条入口。"""
    x, eligible = x.cpu(), eligible.cpu()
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
    return edges, count


class FieldProjection(nn.Module):
    """两条路径共用字段投影和位置参数。主任务训练不产生遮蔽与未来监督坐标。"""

    def __init__(self, groups, fields, events=0, *, dropped=(), dim=D):
        super().__init__()
        F, L = fields, events
        self.groups = groups
        self.tokenizer = "piecewise"
        check(fields > 0 and all(groups) and sorted(i for g in groups for i in g) == list(range(fields)),
              "字段分组须恰好覆盖每一列")
        order = torch.tensor([j for g in self.groups for j in g], dtype=torch.long)
        self.slots = len(self.groups) + int(L > 0) + 1
        self.register_buffer("perm", order)
        self.register_buffer("inverse", order.argsort())
        self.register_buffer("dropped", torch.tensor(dropped or [False] * fields))
        self.register_buffer("edges", torch.zeros(F, K+1))
        self.register_buffer("bin_count", torch.zeros(F, dtype=torch.long))
        self.register_buffer("calibrated", torch.tensor(False))
        self.weight = nn.Parameter(torch.randn(F, K, FIELD) / math.sqrt(K))
        self.bias = nn.Parameter(torch.zeros(F, FIELD))
        self.field_embed = embedding(F, FIELD)
        self.missing_embed = embedding(F, FIELD)
        self.mask_embed = embedding(FIELD)
        self.group_proj = nn.ModuleList(nn.Linear(len(g)*FIELD, dim) for g in self.groups)
        self.event_proj = nn.Linear(L, dim) if L else None
        self.state = embedding(dim)
        self.slot_embed = embedding(self.slots, dim)
        self.recency_embed = embedding(PERIODS, dim)

    @torch.no_grad()
    def set_stats(self, edges, count):
        check(not self.calibrated.item(), "已有统计量，禁止在验证或推理时重拟合")
        validate_stats(edges, count, len(self.edges))
        self.edges.copy_(edges)
        self.bin_count.copy_(count)
        self.calibrated.fill_(True)

    def project(self, x, missing, valid, size=None, *, chunks=None, events=None, masked=None, supervise=False):
        B, T, F = x.shape
        # 按列分块控制 [B,T,f,K] 临时值。只保留原始坐标供监督，遮蔽值没有其他残差通路。
        vectors, coordinates = [], []
        if chunks is None:
            chunks = (slice(i, i + size) for i in range(0, F, size))
        for sl in chunks:
            ratio = ramps(x[..., sl], self.edges[sl], self.bin_count[sl])
            if supervise:
                coordinates.append(ratio.sum(-1).detach())
            # 只替换输入表示。历史目标始终在原始分位坐标上构造。
            if self.tokenizer == "threshold":
                ratio = (ratio >= .5).to(ratio.dtype)
            elif self.tokenizer == "sqrt":
                ratio = ratio.sqrt()
            numeric = torch.einsum("btfk,fkd->btfd", ratio, self.weight[sl]) + self.bias[sl]
            field = torch.where(missing[..., sl, None], self.missing_embed[sl], numeric)
            if masked is not None:
                field = torch.where(masked[..., sl, None], self.mask_embed, field)
            vectors.append(field + self.field_embed[sl])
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
        return tokens, torch.cat(coordinates, dim=-1) if supervise else None
