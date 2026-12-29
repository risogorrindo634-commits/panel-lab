"""01 §6、§8–10。NEXT 的列表示算子。样本选择和缺失定义交给各自的输入层。"""
from __future__ import annotations

import math

import torch
from torch import nn


D, K, FIELD, PERIODS, PLR_FREQ = 256, 32, 16, 64, 8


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


def causal_trajectory(x, obs):
    """01 §8、04 §2。按列独立计算严格因果（仅含 ≤t 有效且未遮蔽观测）的个人时序轨迹特征 [B,T,f,4]。

    先经 asinh 有界压缩再求矩与多尺度指数均值，避免极端有限数值（01 §6）在平方时溢出；
    全程使用下三角矩阵乘（无 gather/scatter，无时间循环），保证昇腾 910B3 同种子确定性与分块显存上界。
    """
    _, periods, _ = x.shape
    clean = torch.where(obs, x.float(), 0.0)
    scaled = torch.asinh(clean)
    m = obs.float()
    idx = torch.arange(periods, device=x.device)
    lag = idx[:, None] - idx[None, :]
    le = lag >= 0
    lt = lag > 0
    tril = le.float()
    k_prev = torch.where(lt, torch.pow(0.25, (lag - 1).clamp_min(0).float()), 0.0)
    k_fast = torch.where(le, torch.pow(0.5, lag.clamp_min(0).float()), 0.0)
    k_slow = torch.where(le, torch.pow(0.85, lag.clamp_min(0).float()), 0.0)

    cnt = torch.einsum("ts,bsf->btf", tril, m)
    denom = cnt.clamp_min(1.0)
    mu = torch.einsum("ts,bsf->btf", tril, scaled) / denom
    ex2 = torch.einsum("ts,bsf->btf", tril, scaled * scaled) / denom
    var = (ex2 - mu * mu).clamp_min(0.0)

    prev_mass = torch.einsum("ts,bsf->btf", k_prev, m)
    prev_val = torch.einsum("ts,bsf->btf", k_prev, scaled) / prev_mass.clamp_min(1e-6)
    fast_val = torch.einsum("ts,bsf->btf", k_fast, scaled) / torch.einsum("ts,bsf->btf", k_fast, m).clamp_min(1e-6)
    slow_val = torch.einsum("ts,bsf->btf", k_slow, scaled) / torch.einsum("ts,bsf->btf", k_slow, m).clamp_min(1e-6)

    has_hist = obs & (cnt >= 2.0)
    has_prev = obs & (prev_mass > 0.0)
    delta_mean = torch.where(has_hist, scaled - mu, 0.0)
    delta_prev = torch.where(has_prev, scaled - prev_val, 0.0)
    ema_contrast = torch.where(has_hist, fast_val - slow_val, 0.0)
    within_z = torch.where(has_hist, torch.asinh((scaled - mu) * torch.rsqrt(var + 1e-4)), 0.0)
    return torch.stack((delta_mean, delta_prev, ema_contrast, within_z), dim=-1)


def causal_silence(valid, coverage):
    """01 §8、04 §2。按严格因果（仅含 ≤t 的在场与覆盖掩码）计算用户静默演化特征 [B,T,3]。

    三通道分别为：当期已知缺席标记、此前已出现但当期静默的归一化间隔（gap / T）、以及截至当期
    是否已出现过（ever_seen）。补位行（~coverage）全零，保证跨批边界精确无关。
    """
    periods = valid.size(1)
    pos = torch.arange(periods, device=valid.device)
    obs = valid & coverage
    is_absent = (~obs) & coverage
    last_seen = torch.where(obs, pos[None, :], -1).cummax(dim=1).values
    ever_seen = (last_seen >= 0) & coverage
    gap = torch.where(
        is_absent & ever_seen,
        (pos[None, :] - last_seen).float() / float(periods),
        torch.where(is_absent, 1.0, 0.0),
    )
    return torch.stack((is_absent.float(), gap, ever_seen.float()), dim=-1)


class FieldProjection(nn.Module):
    """两条路径共用字段投影和位置参数。主任务训练不产生遮蔽与未来监督坐标。"""

    def __init__(self, groups, fields, events=0, *, dropped=(), dim=D, trajectory="off",
                 absence_state="off", tokenizer="piecewise", interaction="off"):
        super().__init__()
        F, L = fields, events
        self.groups = groups
        check(tokenizer in ("piecewise", "threshold", "sqrt", "plr"), f"未登记的列分词器 {tokenizer!r}")
        self.tokenizer = tokenizer
        check(trajectory in ("off", "causal_delta"), f"未登记的逐列时序轨迹编码 {trajectory!r}")
        check(absence_state in ("off", "continuous"), f"未登记的缺席状态演化模式 {absence_state!r}")
        check(interaction in ("off", "cross_gate"), f"未登记的期内跨槽交互模式 {interaction!r}")
        self.trajectory = trajectory
        self.absence_state = absence_state
        self.interaction = interaction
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
        # 04 §4：逐列周期+非线性嵌入（PLR-SiLU）。出口权重零初始化，初始前向与 piecewise 逐元素一致。
        if tokenizer == "plr":
            self.plr_freq = nn.Parameter(torch.empty(F, PLR_FREQ).normal_(std=0.5))
            self.plr_w1 = nn.Parameter(torch.randn(F, 2 * PLR_FREQ, FIELD) / math.sqrt(2 * PLR_FREQ))
            self.plr_b1 = nn.Parameter(torch.zeros(F, FIELD))
            self.plr_w2 = nn.Parameter(torch.zeros(F, FIELD, FIELD))
        else:
            self.plr_freq = self.plr_w1 = self.plr_b1 = self.plr_w2 = None
        # 零初始化逐列因果轨迹残差投影：初始前向与关闭轨迹编码逐元素一致，首步反向即可注入梯度。
        self.traj_weight = nn.Parameter(torch.zeros(F, 4, FIELD)) if trajectory == "causal_delta" else None
        # 04 §4：缺席状态连续演化参数（零初始化，首步反向即由状态槽注入梯度；关闭时不注册参数）。
        self.absent_state = nn.Parameter(torch.zeros(dim)) if absence_state == "continuous" else None
        self.silence_proj = nn.Linear(3, dim, bias=False) if absence_state == "continuous" else None
        if self.silence_proj is not None:
            nn.init.zeros_(self.silence_proj.weight)
        self.field_embed = embedding(F, FIELD)
        self.missing_embed = embedding(F, FIELD)
        self.mask_embed = embedding(FIELD)
        self.group_proj = nn.ModuleList(nn.Linear(len(g)*FIELD, dim) for g in self.groups)
        self.event_proj = nn.Linear(L, dim) if L else None
        self.state = embedding(dim)
        self.slot_embed = embedding(self.slots, dim)
        self.recency_embed = embedding(PERIODS, dim)
        # 04 §4：严格期内跨槽 SwiGLU 乘法交互。出口零初始化保证初始前向与关闭模式逐元素一致。
        if interaction == "cross_gate":
            self.cross_scale = nn.Parameter(torch.ones(dim))
            self.cross_gate = nn.Linear(dim, dim, bias=False)
            self.cross_ctx = nn.Linear(dim, dim, bias=False)
            self.cross_val = nn.Linear(dim, dim, bias=False)
            self.cross_out = nn.Linear(dim, dim, bias=False)
            nn.init.zeros_(self.cross_out.weight)
        else:
            self.cross_scale = self.cross_gate = self.cross_ctx = self.cross_val = self.cross_out = None

    @torch.no_grad()
    def set_stats(self, edges, count):
        check(not self.calibrated.item(), "已有统计量，禁止在验证或推理时重拟合")
        validate_stats(edges, count, len(self.edges))
        self.edges.copy_(edges)
        self.bin_count.copy_(count)
        self.calibrated.fill_(True)

    def project(self, x, missing, valid, size=None, *, chunks=None, events=None,
                masked=None, supervise=False, coverage=None):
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
            if self.plr_w2 is not None:
                # 仅在有效观测单元上对 asinh 压缩值求多频周期基，再与分位表示经逐列 SiLU 融合；
                # 严格逐单元计算，绝不跨期或跨列泄露，遮蔽单元后续被 mask_embed 完整覆盖。
                scaled_plr = torch.asinh(torch.where(~missing[..., sl], x[..., sl].float(), 0.0))
                phase = scaled_plr[..., None] * self.plr_freq[sl].float()
                periodic = torch.cat((torch.sin(phase), torch.cos(phase)), dim=-1).to(numeric.dtype)
                h_plr = nn.functional.silu(
                    numeric + torch.einsum("btfp,fpd->btfd", periodic, self.plr_w1[sl]) + self.plr_b1[sl]
                )
                numeric = numeric + torch.einsum("btfd,fde->btfe", h_plr, self.plr_w2[sl])
            if self.traj_weight is not None:
                obs = ~missing[..., sl]
                if masked is not None:
                    obs = obs & ~masked[..., sl]
                traj = causal_trajectory(x[..., sl], obs).to(numeric.dtype)
                numeric = numeric + torch.einsum("btfc,fcd->btfd", traj, self.traj_weight[sl])
            field = torch.where(missing[..., sl, None], self.missing_embed[sl], numeric)
            if masked is not None:
                field = torch.where(masked[..., sl, None], self.mask_embed, field)
            vectors.append(field + self.field_embed[sl])
        ordered = torch.cat(vectors, dim=2).index_select(2, self.perm)
        chunks = ordered.split([len(g) for g in self.groups], dim=2)
        slots = [proj(chunk.flatten(2)) for proj, chunk in zip(self.group_proj, chunks, strict=True)]
        if self.event_proj is not None:
            slots.append(self.event_proj(events))
        state_slot = self.state.expand(B, T, -1)
        if self.absence_state == "continuous" and coverage is not None:
            silence = causal_silence(valid, coverage).to(state_slot.dtype)
            is_absent = ((~valid) & coverage)[:, :, None]
            state_slot = state_slot + torch.where(is_absent, self.absent_state, 0.0)
            state_slot = state_slot + self.silence_proj(silence)
        slots.append(state_slot)
        tokens = torch.stack(slots, dim=2)
        positions = self.recency_embed[:T].flip(0)
        tokens = tokens + self.slot_embed + positions[None, :, None, :]
        if self.absence_state == "continuous" and coverage is not None:
            # 缺席期只保留状态槽参与因果演化，字段槽仍精确置零以防未观测数值泄露。
            slot_valid = torch.cat(
                (valid[:, :, None].expand(-1, -1, self.slots - 1), coverage[:, :, None]),
                dim=-1,
            )
            tokens = tokens.masked_fill(~slot_valid[:, :, :, None], 0.0)
        else:
            tokens = tokens.masked_fill(~valid[:, :, None, None], 0.0)
        if self.cross_out is not None:
            # 仅在有效在场期内沿槽轴做跨组乘法门控（严禁跨期聚合），缺席期与补位行精确零残差。
            live_tokens = torch.where(valid[:, :, None, None], tokens, 0.0)
            x_f = live_tokens.float()
            normed = (x_f * torch.rsqrt(x_f.square().mean(-1, keepdim=True) + 1e-6)
                      * self.cross_scale.float()).to(tokens.dtype)
            ctx = normed.mean(dim=2, keepdim=True)
            gate = nn.functional.silu(self.cross_gate(normed) + self.cross_ctx(ctx))
            delta = self.cross_out(gate * self.cross_val(normed))
            tokens = tokens + torch.where(valid[:, :, None, None], delta, 0.0)
        return tokens, torch.cat(coordinates, dim=-1) if supervise else None
