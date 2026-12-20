"""PWM 首阶段，单个主标签监督的周期 × 字段组模型（01 §6、§9、§10，04 §2）。

字段到组的映射只依赖不透明列标识及声明的元数据。按组累加发生在列分块内，
组间交互发生在完整组均值上。因果版的状态仅使用已揭晓信息，双向版仅作窗口末监督对照。
没有预训练入口、树信号、用户标识嵌入或数据集专用分支。
"""
from __future__ import annotations

from dataclasses import replace
from math import log

import torch
from torch import nn

from model.batch import TensorBatch
from model.column_ops import group_lookup, group_sum
from model.columns import ColumnPlan
from model.config import ModelConfig, recipe_sha256
from model.encoder import ColumnTokenEncoder
from model.errors import ModelError
from model.mixer import DomainMixer
from model.norm import MIN_BIN_WIDTH


# 04 §4：按训练标准差的倍数分段。沿用现有直方图的 ±8 范围，靠近中心时分得更细。
_GRID = (-8.0, -4.0, -2.0, -1.0, 0.0, 1.0, 2.0, 4.0, 8.0)
# 只吸收单精度下两个边界相减的误差。最小宽度由训练端的分位数拟合决定。
_TIGHT = MIN_BIN_WIDTH + 2e-6


def _select(values, indices):
    return tuple(values[i] for i in indices)


def _layout(plan: ColumnPlan):
    """按列标识而非到达顺序建参数。静态支路维持原接口和整张面板的指纹核对。"""
    if (not plan.n_tokens or len(set(plan.token_names)) != plan.n_tokens
            or len(set(plan.groups)) != plan.n_groups):
        raise ModelError("01 §5、§6：PWM 需要非空周期列轴、唯一字段标识和唯一的组名")
    if (len(plan.hist_reveal_lags) != plan.n_hist
            or any(type(i) is not int or i < 0 for i in plan.hist_reveal_lags)):
        raise ModelError("01 §10：每个历史标签都须声明非负的揭晓时延")
    names = tuple(sorted(plan.groups))
    remap = tuple(names.index(g) for g in plan.groups)
    changes = {"groups": names}
    orders = {}
    for kind in ("numeric", "enum", "hist"):
        keys = getattr(plan, kind)
        order = tuple(sorted(range(len(keys)), key=keys.__getitem__))
        orders[kind] = order
        changes[kind] = _select(keys, order)
        ids = kind + "_group_ids"
        changes[ids] = _select(remap, _select(getattr(plan, ids), order))
    changes["enum_n_values"] = _select(plan.enum_n_values, orders["enum"])
    changes["hist_reveal_lags"] = _select(plan.hist_reveal_lags, orders["hist"])
    return replace(plan, **changes), orders


def _group_ids(plan: ColumnPlan, mode: str) -> tuple[int, ...]:
    # 语义嵌入在三条臂都保留。只切换聚合方式，且不为元数据里未使用的组造空令牌。
    active = sorted(set(plan.token_group_ids))
    if mode == "single":
        return (0,) * plan.n_tokens
    if mode == "semantic":
        return tuple(active.index(i) for i in plan.token_group_ids)
    # 03 §3：同样组数、最多相差一列。用标识的稳定摘要打散相邻列，不猜测名称含义。
    count = len(active) if len(active) > 1 else min(4, plan.n_tokens)
    keys = sorted(plan.token_names, key=lambda key: recipe_sha256({"pwm_field": key}))
    mapping = {key: i % count for i, key in enumerate(keys)}
    return tuple(mapping[key] for key in plan.token_names)


class _WindowEmbedding(nn.Module):
    """01 §6、§9：相邻两个不重叠窗口，每个数值列独立映射到原令牌空间。"""

    def __init__(self, plan: ColumnPlan, cfg: ModelConfig):
        super().__init__()
        self.mode = cfg.pwm_window
        self.span = cfg.pwm_span
        if plan.n_numeric < 1 or plan.n_periods <= self.span:
            raise ModelError("01 §6、04 §4：分窗对照需要数值列，且至少能看到上一个窗口的一期")
        lag = torch.arange(plan.n_periods)
        age = lag[:, None] - lag[None, :]
        self.register_buffer("recent", ((age >= 0) & (age < self.span)).float(), persistent=False)
        # 零初始化使新增路径首次前向等于父项，也不额外消耗父项的初始化随机数。
        # 矩阵按 _layout 后的列序索引。三个模式的每列容量、可见截止和缺席处理相同。
        self.weight = nn.Parameter(torch.zeros(plan.n_numeric, 4, cfg.d_col))

    def features(self, values, present):
        """输入是按训练期位置标准化的数值。变化量描述标准化值，不能解释成原始播放降幅。"""
        # 01 §9：每一行只读截至当期的 span 个位置。前窗取完整结果向后移，不循环回绕。
        # 观察数是独立输入。全缺席与真实全零即使均值相同，也具有不同覆盖率。
        visible = present > 0
        data = torch.where(visible, values.clamp(-8.0, 8.0), 0.0)
        sums = self.recent @ torch.cat((data, visible.to(data.dtype)), dim=-1)
        counts = sums[..., -1:]
        mean = sums[..., :-1] / counts.clamp_min(1.0)
        coverage = (counts / self.span).expand_as(mean)

        def previous(x):
            return torch.cat((torch.zeros_like(x[:, :self.span]), x[:, :-self.span]), dim=1)

        older, past = previous(mean), previous(coverage)
        signal = older
        if self.mode != "level":
            change = mean - older
            if self.mode == "relative":
                change = change / (1.0 + mean.abs() + older.abs())
            # 缺一侧就不能算变动。三臂都保留相同的可见水平，不把失访解释成下降。
            signal = torch.where((coverage > 0) & (past > 0), change, older)
        return torch.stack((mean, signal, coverage, past), dim=-1)

    def forward(self, normalized, present, sl):
        features = self.features(normalized[..., sl], present)
        return torch.einsum("bpcf,cfd->bpcd", features, self.weight[sl])


class _ColumnChange(nn.Module):
    """04 §4：比较先度量列内变化再合并，和先合并再度量变化。两条路共享同一公式。"""

    def __init__(self, plan: ColumnPlan, cfg: ModelConfig):
        super().__init__()
        if cfg.pwm_lags >= plan.n_periods:
            raise ModelError("04 §4：回看期数不能超过首期之后可见的历史长度")
        self.lags = cfg.pwm_lags
        t = torch.arange(plan.n_periods)
        gap = t[:, None] - t[None, :]
        self.register_buffer("history", ((gap > 0) & (gap <= self.lags)).float(), persistent=False)
        # 不消耗随机数。与原配方的起点逐位相同，变化方向与幅度分别有可训练系数。
        self.weight = nn.Parameter(torch.zeros(2 * cfg.d_col, cfg.d_col))

    def difference(self, x: torch.Tensor, present: torch.Tensor) -> torch.Tensor:
        """01 §9：只用更早且出席的周期形成参照，分母为空时没有可比较的变化。"""
        if self.lags == 0:
            # 无额外历史的同参数对照，用同一投影提取当期水平及其绝对值。
            return x
        selected = self.history.unsqueeze(0) * present.transpose(1, 2)
        count = selected.sum(dim=-1, keepdim=True)
        weights = (selected / count.clamp_min(1)).to(x.dtype)
        reference = torch.bmm(weights, x.flatten(2)).reshape_as(x)
        return (x - reference) * (count > 0).unsqueeze(-1)

    def forward(self, x: torch.Tensor, present: torch.Tensor) -> torch.Tensor:
        change = self.difference(x, present)
        # 同一组内线性变化与均值可交换。绝对值能区分成员反向变化与所有成员不变。
        return x + torch.cat((change, change.abs()), dim=-1) @ self.weight


class _ScaleMemory(nn.Module):
    """04 §4：只对已经出席的历史做两次周距加权。各通道的参数独立。"""

    def __init__(self, plan: ColumnPlan, cfg: ModelConfig):
        super().__init__()
        # 周距沿真实面板位置计，连续缺席不能把前一次活动误当成上一周。
        axis = torch.arange(plan.n_periods, dtype=torch.float32)
        gap = axis[:, None] - axis[None, :]
        self.register_buffer("gap", gap, persistent=False)
        self.rates = tuple({"f": 1., "s": .25, "u": 0.}[k] for k in cfg.pwm_memory)
        # 正负恒等初始化使同速对照也有不同的非线性响应。零输出使首次前向与父配方一致。
        d = cfg.d_col
        self.left = nn.Parameter(torch.eye(d))
        self.right = nn.Parameter(-torch.eye(d))
        self.out = nn.Parameter(torch.zeros(2 * d, d))

    def summaries(self, x, present):
        """01 §9：以最近一次可见观测为基准，避免长空窗令所有未归一权重下溢。"""
        available = (self.gap > 0).unsqueeze(0) & present.transpose(1, 2).bool()
        distances = self.gap.unsqueeze(0).masked_fill(~available, float(self.gap.shape[0]))
        elapsed = distances - distances.amin(-1, keepdim=True)
        parts = []
        for rate in self.rates:
            raw = torch.exp(elapsed * (-0.6931471805599453 * rate)) * available
            weights = (raw / raw.sum(-1, keepdim=True).clamp_min(1.)).to(x.dtype)
            parts.append(torch.bmm(weights, x.flatten(2)).reshape_as(x))
        return tuple(parts)

    def forward(self, x, present):
        first, second = self.summaries(x, present)
        a = torch.nn.functional.gelu(first @ self.left)
        b = torch.nn.functional.gelu(second @ self.right)
        # 没有有效历史时，两个零向量经过无偏置变换仍严格为零。
        return x + torch.cat((a, b), dim=-1) @ self.out


class _WeekMatch(nn.Module):
    """04 §4：比较同一个用户内的内容匹配、时距与二者叠加。不检索其他用户。"""

    def __init__(self, plan: ColumnPlan, cfg: ModelConfig):
        super().__init__()
        step = torch.arange(plan.n_periods, dtype=torch.float32)
        self.register_buffer("gap", step[:, None] - step[None, :], persistent=False)
        self.content, self.decay = {
            "combined": (1, 1), "similar": (1, 0), "recent": (0, 1),
            "flat": (0, 0), "opposite": (-1, 1),
        }[cfg.pwm_match]
        # 与未开启路径的模型从同一个函数出发，不额外消耗随机数。
        self.projection = nn.Parameter(torch.zeros(cfg.d_col, cfg.d_col))

    def weights(self, x, present):
        """01 §9：当期只作查询，候选为有观测的严格过去。没有可见历史时得到全零。"""
        known = present.bool()
        allowed = known & known.transpose(1, 2) & (self.gap > 0)
        # 共享各组的匹配权重。每期只在自己的特征维归一化，不拿未来周做中心化。
        unit = nn.functional.normalize(x.flatten(2).float(), dim=-1, eps=1e-4)
        similarity = torch.bmm(unit, unit.transpose(1, 2)).clamp(-1., 1.)
        # 同向与正交的比值为四倍。近因半衰期与慢状态通道一致，固定四周。
        score = log(4.) * self.content * similarity - (log(2.) / 4.) * self.decay * self.gap
        # 不能用全负无穷的 softmax。先用有限值排除非法位置，再清空无历史行。
        return torch.softmax(score.masked_fill(~allowed, -1e9), dim=-1) * allowed

    def forward(self, x, present):
        weights = self.weights(x, present).to(x.dtype)
        reference = torch.bmm(weights, x.flatten(2)).reshape_as(x)
        return x + reference @ self.projection


class _WithinGroup(nn.Module):
    """04 §4：按不透明列标识学习组内权重，分离组内相对分配与整组幅度。"""

    def __init__(self, n_columns: int, cfg: ModelConfig):
        super().__init__()
        self.mode = cfg.pwm_pool
        self.slope = nn.Parameter(torch.zeros(n_columns))

    def partial(self, tokens, ids, groups, sl):
        """在分块内只累加分子与分母。先按块归一会改变跨块同组的相对权重。"""
        slope = self.slope[sl].view(1, 1, -1, 1)
        if self.mode.startswith("fixed"):
            score = slope.expand_as(tokens[..., :1])
        else:
            # 每个样本、周期、字段独立计算强度，避免按整段时间或跨用户做归一。
            rms = (tokens.float().square().mean(dim=-1, keepdim=True) + 1e-6).sqrt()
            score = slope * (2. * rms / (1. + rms))
        weights = (1. + .95 * torch.tanh(score)).to(tokens.dtype)
        # 整组缩放对照只使用平均权重，不改变组内向量的相对贡献。
        values = tokens if self.mode == "scale" else tokens * weights
        return group_sum(torch.cat((values, weights), dim=-1), ids, groups)

    def reduce(self, sums, counts):
        values, weights = sums[..., :-1], sums[..., -1:]
        if self.mode == "scale":
            return values / counts * (weights / counts)
        if self.mode.endswith("_raw"):
            return values / counts
        # 权重下限为 0.05，每个已建组至少有一列。
        return values / weights.clamp_min(1e-6)


class _FieldProjection(nn.Module):
    """04 §4：给每个数值列一个独立的投影方向。仅向同期字段组提供增量，不直达任务头。"""

    def __init__(self, assignments, groups, cfg):
        super().__init__()
        self.mode = cfg.pwm_field_projection
        self.groups = groups
        if len(set(assignments)) < 2:
            raise ModelError("01 §6、04 §4：逐列投影至少需要两个非空数值组")
        # 01 §5：传入的是按不透明列标识和组名排序后的数值列分组。枚举与历史标签只走原编码器。
        # 组内平方根缩放，防止列数多的组自然得到更长的向量。空组的全部系数保持为零。
        mask = nn.functional.one_hot(torch.tensor(assignments), num_classes=groups).float()
        scale = mask.sum(0).clamp_min(1).rsqrt()
        self.register_buffer("routing", mask * scale, persistent=False)
        # 全零起步，保留原配方的初始化与随机数流。各列的输入和梯度本身不同。
        self.weight = nn.Parameter(torch.zeros(len(assignments), cfg.d_model))

    def forward(self, normalized, present):
        """按组展开权重矩阵，不物化整个批次的列 × 模型宽度张量。"""
        # 01 §6、§9：仅用当期可见数值。出席仍由原通道单独表示，绝对值只影响附加投影。
        z = torch.where(present > 0, normalized.clamp(-8, 8), 0.)
        if self.mode in ("magnitude", "magnitude_shared"):
            z = z.abs()
        # 03 §4.1：分块只影响大容量的列令牌。这里复用规范化标量，避免预先展开到每人每列 64 维。
        w = self.routing.unsqueeze(-1) * self.weight.unsqueeze(1)
        y = (z @ w.flatten(1)).reshape(*z.shape[:2], self.groups, self.weight.shape[1])
        if self.mode in ("shared", "magnitude_shared"):
            return y.mean(dim=2, keepdim=True).expand_as(y)
        if self.mode == "rotated":
            # 同一个全局均值与完全相同的分组向量，只打乱它们和现有令牌的对应。
            return torch.cat((y[:, :, -1:], y[:, :, :-1]), dim=2)
        return y


class PwmMixer(DomainMixer):
    """保留到同期注意力之前的组令牌，形状为 (B, P, G, D)。"""

    def __init__(self, plan: ColumnPlan, cfg: ModelConfig):
        super().__init__(plan, cfg.d_model)
        self.plan, orders = _layout(plan)
        self.cfg = cfg
        for kind, order in orders.items():
            idx = None if order == tuple(range(len(order))) else torch.tensor(order, dtype=torch.long)
            self.register_buffer(kind + "_order", idx, persistent=False)
        self.assignments = _group_ids(self.plan, cfg.pwm_grouping)
        self.groups = max(self.assignments) + 1
        kinds = [0] * plan.n_numeric + [1] * plan.n_enum + [2] * plan.n_hist
        self.register_buffer("kinds", torch.tensor(kinds), persistent=False)
        self.register_buffer("ids", torch.tensor(self.assignments), persistent=False)
        # 组大小在建模时就已知，无须设备侧直方图或动态输出尺寸。
        sizes = [0.0] * self.groups
        for group in self.assignments:
            sizes[group] += 1.0
        counts = torch.tensor(sizes, dtype=torch.float32)
        self.register_buffer("counts", counts.view(1, 1, -1, 1), persistent=False)
        # 01 §10：在第 t 期送入原第 t - lag 期的标签。越界位置视为未知，不回填到发生期。
        lags = torch.tensor(self.plan.hist_reveal_lags, dtype=torch.long)
        source = torch.arange(plan.n_periods)[:, None] - lags[None, :]
        self.register_buffer("source", source.clamp_min(0), persistent=False)
        self.register_buffer("revealed", source >= 0, persistent=False)
        self.types = nn.Parameter(torch.empty(3, cfg.d_col).normal_(0, 0.02))
        self.cell = nn.Sequential(nn.Linear(cfg.d_col, cfg.d_col), nn.GELU())
        self.out = nn.Linear(cfg.d_col, cfg.d_model)
        self.presence = nn.Linear(1, cfg.d_model, bias=False)
        self.field_projection = (_FieldProjection(self.assignments[:self.plan.n_numeric], self.groups, cfg)
                                 if cfg.pwm_field_projection != "off" else None)
        self.window = _WindowEmbedding(self.plan, cfg) if cfg.pwm_span else None
        self.change = _ColumnChange(self.plan, cfg) if cfg.pwm_change != "off" else None
        self.memory = _ScaleMemory(self.plan, cfg) if cfg.pwm_memory != "off" else None
        self.match = _WeekMatch(self.plan, cfg) if cfg.pwm_match != "off" else None
        self.pool = _WithinGroup(len(self.assignments), cfg) if cfg.pwm_pool != "off" else None
        grid = None
        if cfg.pwm_grid != "default":
            if not self.plan.n_numeric:
                raise ModelError("01 §6、04 §4：分段对照必须包含数值列")
            grid = torch.tensor(_GRID, dtype=torch.float32).repeat(self.plan.n_numeric, 1)
        self.register_buffer("grid", grid, persistent=False)
        # 保存结构摘要。不把物理顺序保存成可覆盖本地输入索引的权重。
        self.register_buffer("signature", torch.tensor(list(bytes.fromhex(recipe_sha256(self.audit()))),
                                                       dtype=torch.uint8))

    def audit(self) -> dict:
        """03 §1：可从配置复核每个不透明字段的归属、类型、时延及编码表。"""
        c = self.cfg
        record = {"version": 1, "plan": self.plan.to_json(), "group_ids": list(self.assignments),
                  "grouping": c.pwm_grouping, "bridge": c.pwm, "state": c.pwm_state,
                  "causal": c.pwm_causal, "heads": c.n_heads, "norm_shrink": c.norm_shrink}
        # 03 §1：两种选择不改变权重形状。仅凭形状会把不同实验互相加载。
        if c.pwm_bridge_mean or c.pwm_readout_mean:
            record.update(version=2, bridge_mean=c.pwm_bridge_mean, readout_mean=c.pwm_readout_mean)
        if c.pwm_span:
            record.update(version=3, window=c.pwm_window, span=c.pwm_span)
        if c.pwm_grid != "default":
            record.update(version=4, grid=c.pwm_grid, fixed_edges=list(_GRID))
            if c.pwm_grid == "sparse":
                record.update(tight_width=_TIGHT, min_tight=4)
        if self.change is not None:
            record.update(version=5, change=c.pwm_change, lags=c.pwm_lags)
        if self.memory is not None:
            record.update(version=6, memory=c.pwm_memory, rates=list(self.memory.rates))
        if self.match is not None:
            record.update(version=7, match=c.pwm_match, half_life=4, cosine_ratio=4)
        if self.pool is not None:
            record.update(version=8, pool=c.pwm_pool, max_change=.95)
        if c.pwm_axis != "off":
            record.update(version=9, axis=c.pwm_axis)
        if c.pwm_volume != "off":
            # 03 §1：读出不改变字段归组。五个消融的权重形状相同，须另行绑定所选掩码。
            record.update(version=10, volume=c.pwm_volume)
        if c.pwm_paths != "off":
            record.update(version=11, paths=c.pwm_paths)
        if c.pwm_contrast != "off":
            record.update(version=12, contrast=c.pwm_contrast, recent_weeks=4)
        if c.pwm_refine != "off":
            record.update(version=13, refine=c.pwm_refine, shared_passes=2)
        if self.field_projection is not None:
            record.update(version=15, field_projection=c.pwm_field_projection)
        if c.pwm_return != "off":
            record.update(version=14, return_days=c.pwm_return)
        if c.pwm_align != "off":
            record.update(version=16, weekalign=c.pwm_align)
        if c.pwm_analog != "off":
            record.update(version=17, analog=c.pwm_analog)
        if c.pwm_query != "off":
            record.update(version=18, query=c.pwm_query)
        return record

    def _edges(self, edges):
        """01 §9：只在已经拟合的列统计上决定分段，不参考本批用户或时间后缀。"""
        if self.grid is None:
            return edges
        if self.cfg.pwm_grid == "fixed":
            return self.grid
        if edges is None or edges.shape != self.grid.shape:
            raise ModelError("01 §9、04 §4：按列回退缺少对应八段的训练分位点")
        # 至少一半的区间仅有最小宽度时，分位数可能把变化挤在少数斜坡上。
        # 一次为整列作决定，所有位置和分块共用。不能将窄区间数量解释成零值率。
        tight = (edges[:, 1:] - edges[:, :-1] <= _TIGHT).to(edges.dtype)
        return torch.where(tight.sum(1, keepdim=True) >= 4, self.grid, edges)

    def numeric(self, x: torch.Tensor) -> torch.Tensor:
        # 两次训练统计拟合、编码和捷径必须使用完全相同的排列。
        return x if self.numeric_order is None else x.index_select(2, self.numeric_order.to(x.device))

    def _visible(self, batch: TensorBatch, enc: ColumnTokenEncoder) -> TensorBatch:
        enum = batch.enum
        if self.plan.n_enum:
            if self.enum_order is not None:
                enum = enum.index_select(2, self.enum_order)
            enum = torch.where(batch.present > 0, enum, enc.enums.limits.view(1, 1, -1))
        value, known = batch.hist_value, batch.hist_known
        if self.plan.n_hist:
            if self.hist_order is not None:
                value = value.index_select(2, self.hist_order)
                known = known.index_select(2, self.hist_order)
            index = self.source.unsqueeze(0).expand_as(known)
            known = torch.gather(known, 1, index) * self.revealed
            # 01 §6：缺席期也可以有已知历史标签。屏蔽未知值，防止占位值进入算术路径。
            value = torch.where(known > 0, torch.gather(value, 1, index), 0.0)
        return batch._replace(enum=enum, hist_known=known, hist_value=value)

    def _part(self, enc, batch, normalized, edges, sl):
        x = enc.tokens(batch, normalized, edges, sl)
        if self.window is not None and sl.start < self.plan.n_numeric:
            # 01 §10：分块可能跨越数值与枚举边界。枚举和历史标签保持原来的可见性和编码。
            end = min(sl.stop, self.plan.n_numeric)
            correction = self.window(normalized, batch.present, slice(sl.start, end))
            length = end - sl.start
            updated = x[:, :, :length] + correction
            x = updated if end == sl.stop else torch.cat((updated, x[:, :, length:]), dim=2)
        tokens = self.cell(x + group_lookup(self.types, self.kinds[sl]))
        if self.cfg.pwm_change == "field":
            tokens = self.change(tokens, batch.present)
        if self.pool is not None:
            return self.pool.partial(tokens, self.ids[sl], self.groups, sl)
        return group_sum(tokens, self.ids[sl], self.groups)

    def forward(self, enc: ColumnTokenEncoder, batch: TensorBatch, normalized, edges, chunks):
        edges = self._edges(edges)
        batch = self._visible(batch, enc)
        width = self.cfg.d_col + int(self.pool is not None)
        groups = normalized.new_zeros((*normalized.shape[:2], self.groups, width))
        for sl in chunks:
            if sl.start == sl.stop:
                continue
            if self.cfg.recompute_chunks and torch.is_grad_enabled():
                from torch.utils.checkpoint import checkpoint

                # 把切片按值传给重算，避免反向时捕获循环最后一块。
                part = checkpoint(self._part, enc, batch, normalized, edges, sl, use_reentrant=False)
            else:
                part = self._part(enc, batch, normalized, edges, sl)
            groups = groups + part
        # 01 §6：真实零值与缺席分开。枚举未知有自己的保留行，数值单元不允许为空。
        means = groups / self.counts if self.pool is None else self.pool.reduce(groups, self.counts)
        if self.cfg.pwm_change == "group":
            means = self.change(means, batch.present)
        if self.memory is not None:
            means = self.memory(means, batch.present)
        if self.match is not None:
            means = self.match(means, batch.present)
        tokens = self.out(means) + self.presence(batch.present).unsqueeze(2)
        if self.field_projection is not None:
            tokens = tokens + self.field_projection(normalized, batch.present)
        return tokens

class _TemporalContrast(nn.Module):
    """04 §4：保留一半前缀头。另一半头用同一份打分分别归一化近期和其余前缀。"""

    def __init__(self, periods, mode):
        super().__init__()
        if type(periods) is not int or periods < 5:
            raise ModelError("04 §4：比较最近四周与更早历史至少需要五周")
        self.fixed = mode.startswith("fixed")
        self.sign = 1 if mode.endswith("_mean") else -1
        t = torch.arange(periods)
        prefix = t[:, None] >= t[None, :]
        active = t[:, None] >= 4
        if mode == "spaced":
            # 等距对照保留当周。同为四个位置，含首、末周和向下取整的两个三分点。
            points = (t[:, None] * torch.arange(4)[None, :]) // 3
            selected = (points[:, :, None] == t[None, None, :]).any(1)
        else:
            selected = t[:, None] - t[None, :] < 4
        # 最初四周没有完整比较。两个临时归一化都用可见前缀，避免全掩码产生非数，
        # 最后直接用原始注意力。位置只依赖前缀，缺席也是一个有标记的历史位置。
        self.register_buffer("active", active, persistent=False)
        self.register_buffer("near", prefix & (selected | ~active), persistent=False)
        self.register_buffer("past", prefix & (~selected | ~active), persistent=False)

    def forward(self, logits, ordinary):
        level, fallback = ordinary.chunk(2, dim=1)
        score = logits[:, level.size(1):]
        if self.fixed:
            score = torch.zeros_like(score)
        near = torch.softmax(score.masked_fill(~self.near, float("-inf")), dim=-1)
        past = torch.softmax(score.masked_fill(~self.past, float("-inf")), dim=-1)
        # 同一组值投影。先在权重上做加减，再过一次丢弃、一次矩阵乘。
        # 有效行在丢弃前两侧的绝对权重各为 1/2。差分抵消常量，均值对照保留常量。
        change = torch.where(self.active, (near + self.sign * past) * 0.5, fallback)
        return torch.cat((level, change), dim=1)


class _Attention(nn.Module):
    """通用算子实现，注意力分数在单精度上归一化。每个查询至少可访问自身。"""

    def __init__(self, cfg: ModelConfig, *, uniform: bool = False, contrast=None):
        super().__init__()
        self.uniform = uniform
        self.contrast = contrast
        d = cfg.d_model
        self.heads = cfg.n_heads
        self.width = d // self.heads
        self.norm = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor, blocked: torch.Tensor | None = None, *, values=None):
        b, length, d = x.shape
        if values is None:
            projected = self.qkv(self.norm(x))
        else:
            # 04 §4：复用原来同一套参数。五种对照都拆成相同的两次投影，按组独立取丢弃掩码。
            w, bias = self.qkv.weight, self.qkv.bias
            qk = nn.functional.linear(self.norm(x), w[:2 * d], bias[:2 * d])
            value = nn.functional.linear(self.norm(values), w[2 * d:], bias[2 * d:])
            projected = torch.cat((qk, value), dim=-1)
        qkv = projected.reshape(b, length, 3, self.heads, self.width)
        q, k, v = (a.transpose(1, 2) for a in qkv.unbind(2))
        score = (q.float() @ k.float().transpose(-1, -2)) * (self.width ** -0.5)
        raw = score
        if self.uniform:
            # 04 §4：先清除内容打分，再屏蔽未来。不能把已经加上负无穷的掩码抹掉。
            score = torch.zeros_like(score)
        if blocked is not None:
            score = score.masked_fill(blocked, float("-inf"))
        weights = torch.softmax(score, dim=-1)
        if self.contrast is not None:
            weights = self.contrast(raw, weights)
        y = self.drop(weights).to(v.dtype) @ v
        return self.drop(self.proj(y.transpose(1, 2).reshape(b, length, d)))


def _state(x, learned, group_mean=False):
    """04 §2：均值只含字段组。保留的末位 STATE 参与同期交互，但不占均值的分母。"""
    if not learned:
        return x.mean(dim=2)
    if group_mean:
        return x[:, :, :-1].mean(dim=2)
    return x[:, :, -1]


class _Block(nn.Module):
    """同期充分交互，再改变跨期通路。两种注意力的参数彼此独立。"""

    def __init__(self, cfg: ModelConfig, periods=None):
        super().__init__()
        self.cfg = cfg
        self.field = _Attention(cfg)
        contrast = _TemporalContrast(periods, cfg.pwm_contrast) if cfg.pwm_contrast != "off" else None
        self.bridge = _Attention(cfg, uniform=cfg.pwm_paths in ("flat", "flat_point"), contrast=contrast)
        d = cfg.d_model
        self.ff = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 4 * d), nn.GELU(),
                                nn.Linear(4 * d, d), nn.Dropout(cfg.dropout))

    def _by_group(self, x, blocked):
        """04 §4：先按组对齐历史。合并批与组两个轴，不在用户间或未来周之间传递消息。"""
        b, p, t, d = x.shape
        mode = self.cfg.pwm_axis
        own = x.transpose(1, 2).reshape(b * t, p, d)
        shared = x.mean(dim=2)[:, None].expand(b, t, p, d).reshape(b * t, p, d)
        query_key = shared if mode in ("values", "shared") else own
        values = shared if mode in ("weights", "shared") else own
        message = self.bridge(query_key, blocked, values=values).reshape(b, t, p, d).transpose(1, 2)
        # 组特有权重和内容都保留。仅在加到残差之前将各组的消息平均，作为去掉定向传递的对照。
        return message.mean(dim=2, keepdim=True) if mode == "pooled" else message

    def _second_field(self, current, original):
        """04 §4：第二次同期交互。所有臂都保留第一次输出到第二次的残差和梯度。"""
        mode = self.cfg.pwm_refine
        if mode == "global":
            # 只共享每周的平均改变量。初始组别差异仍保留，不能用更新后的均值直接替换。
            keys = values = original + (current - original).mean(dim=2, keepdim=True)
        else:
            keys = current if mode in ("both", "keys") else original
            values = current if mode in ("both", "values") else original
        b, p, t, d = current.shape
        return self.field(keys.reshape(b * p, t, d), values=values.reshape(b * p, t, d)).reshape(b, p, t, d)

    def forward(self, x, blocked, *, original=None):
        b, p, t, d = x.shape
        if original is None:
            x = x + self.field(x.reshape(b * p, t, d)).reshape(b, p, t, d)
        else:
            x = x + self._second_field(x, original)
        if self.cfg.pwm == "block":
            x = x + self.bridge(x.reshape(b, p * t, d), blocked).reshape(b, p, t, d)
        elif self.cfg.pwm_axis != "off":
            x = x + self._by_group(x, blocked)
        else:
            # 组永远拿不到另一期的组令牌。去掉 STATE 时以组均值传递同宽消息。
            summary = _state(x, self.cfg.pwm_state, self.cfg.pwm_bridge_mean)
            x = x + self.bridge(summary, blocked).unsqueeze(2)
        return x + self.ff(x)


class PwmBody(nn.Module):
    """状态序列 (B, P, D)。仅在整块注意力对照中构造 (P×T)² 掩码。"""

    def __init__(self, cfg: ModelConfig, periods: int, groups: int):
        super().__init__()
        self.cfg = cfg
        self.position = nn.Parameter(torch.zeros(periods, cfg.d_model))
        self.state = nn.Parameter(torch.zeros(cfg.d_model)) if cfg.pwm_state else None
        self.blocks = nn.ModuleList(_Block(cfg, periods) for _ in range(cfg.n_layers))
        self.final = nn.LayerNorm(cfg.d_model)
        self.tokens = groups + int(cfg.pwm_state)
        if cfg.pwm_refine != "off" and groups < 2:
            raise ModelError("04 §4：二次组间注意力至少需要两个可区分的字段组")
        axis = torch.arange(periods)
        if cfg.pwm == "block":
            axis = axis.repeat_interleave(self.tokens)
        blocked = None
        if cfg.pwm == "local" or cfg.pwm_paths in ("self", "self_point"):
            blocked = axis[:, None] != axis[None, :]
        elif cfg.pwm_causal:
            # 列下标为被访问者，同一期任意令牌可双向交互，未来整块不可达。
            blocked = axis[:, None] < axis[None, :]
        self.register_buffer("blocked", blocked, persistent=False)

    def cost(self, batch_size: int):
        """03 §4.1：主体乘加量与分数张量大小。排除逐列编码、归一化、激活、读出及反向。"""
        p, d = self.position.shape
        t = self.tokens
        length = p * t if self.cfg.pwm == "block" else p
        # 两条通路的分数都为单精度。分数求和仅供比较，前向不一定同时持有两者。
        tracks = t if self.cfg.pwm_axis != "off" else 1
        entries = p * t ** 2 + tracks * length ** 2
        cost = dict(tokens_per_period=t, bridge_length=length,
                    body_macs_per_user=self.cfg.n_layers * ((12 * p * t + 4 * tracks * length) * d ** 2 + 2 * d * entries),
                    score_bytes_per_layer=batch_size * self.cfg.n_heads * entries * 4,
                    note="理论乘加仅含主体线性层及注意力矩阵乘。分数张量字节数不能代替实测峰值。")
        if self.cfg.pwm_contrast != "off":
            # 两个半头分数阵各多一次归一化。记录其元素总量，不推算分配器峰值。
            cost["extra_softmax_cells_per_layer"] = batch_size * self.cfg.n_heads * tracks * p ** 2
        if self.cfg.pwm_refine != "off":
            cost["shared_passes"] = 2
            cost["body_macs_per_user"] *= 2
        return cost

    def forward(self, groups: torch.Tensor, *, with_tokens: bool = False):
        """04 §4。复用同一次前向的最终组表示，避免再抽一次 dropout。"""
        x = groups
        if self.state is not None:
            x = torch.cat([x, self.state.expand(*x.shape[:2], 1, -1)], dim=2)
        x = x + self.position[None, :, None, :]
        original = x if self.cfg.pwm_refine != "off" else None
        for block in self.blocks:
            x = block(x, self.blocked)
        if self.cfg.pwm_refine != "off":
            # 不复制权重，也不叠加第二份位置向量。两个深度共享同一个因果掩码。
            x = self.blocks[0](x, self.blocked, original=original)
        sequence = self.final(_state(x, self.state is not None, self.cfg.pwm_readout_mean))
        return (sequence, x) if with_tokens else sequence
