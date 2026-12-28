"""M4 的 `PanelNet`：两条轴 + 分段线性数值嵌入 + 线性捷径。

M3 这里是**骨架**（按位置归一化 → 按 `present` 加权池化 → 线性头），刻意什么都不建模。
M4 把方案 要改的（一）那一节实装成四块，对外的三样东西一字不动：

- `PanelNet.forward(batch) -> (B,) logit`；
- `PARAM_GROUPS` 的前缀（`enc.` `mix.` `body.` `readout.` `head.` `skip.`）；
- `load_init(model, init_dir, groups) -> InheritedUsage`。

一条样本从原始列走到 logit，经过这几步：

1. `norm`：按窗口内位置归一化（`model/norm.py`），顺带拟合分段线性嵌入的分段点；
2. `enc`：每一列单独变成 `d_col` 维列令牌（数值列走分段线性嵌入、枚举列查表、历史标签
   取值与是否已知两通道），加列 id 与语义组嵌入，再沿 P 过深度可分离卷积
   （`model/encoder.py`）；
3. `mix`：跨列混合，`(B, P, C, d_col)` → `(B, P, d)`，按列可加所以能分块
   （`model/mixer.py`）；
4. `body`：P 步上的 Transformer，注意力显式写 matmul + softmax，不走融合算子；
5. `readout` + `head`：锚点期与按 `present` 加权均值两个读出拼起来，接任务头；
6. `skip`：**锚点期的数值列一层线性直通 logit**，和主体的输出相加。

第 6 条是专门对着 06§2#3 的：那里说新模型真正缺的信息集中在少数几列单周数值靠近标签
阈值的位置，而捷径让这部分信息有一条不经过任何混合的通路。它还让「与 GBDT 融合」这个
必报项变得有信息：加了捷径之后融合增益明显收窄，说明模型把 GBDT 的那部分吃进去了；没有
收窄，说明差异来自别处——两种结果都是结论。

**默认主干和卷积都不做因果掩码，PWM 可逐期因果。** 窗口内全部周期都在 `feature_end` 之前（01 §9），往后看不
越截止期。截止期由读取那一层的 `UsageLedger` 守，不靠模型里的掩码。

**注意力不按 `present` 掩。** 缺席期的列令牌是学出来的「缺席」向量，而 `present` 本身是
输入（审视（三）），主体要忽略它自己学得到；按 `present` 掩反而会在「所有周期都缺席」的
用户上除以 0。

权重用 safetensors 存，不用 pickle（03 §1）。
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import torch
from torch import nn

from model.batch import TensorBatch
from model.columns import ColumnPlan
from model.config import NEVER_INHERITED, PARAM_GROUPS, WEIGHTS_FILE, ModelConfig
from model.encoder import peak_token_bytes
from model.errors import ModelError
from model.mixer import mix_columns
from model.norm import PerPositionNormalizer
from model.next_core import NextCore
from model.next_supervised import NextMixer
from model.pwm import PwmMixer
from model.panel_parts import PanelParts, shared_columns, listen_projection, add_listens

__all__ = [
    "InheritedUsage",
    "ModelError",
    "PanelBody",
    "PanelNet",
    "PerPositionNormalizer",
    "group_of",
    "load_init",
    "load_weights",
    "save_model",
]


@dataclass
class InheritedUsage:
    """`--init` 继承的结果（技术实现方案 `load_init` 的返回值）。

    `skipped` 里是刻意没继承的；`missing` 和 `unexpected` 是形状或名字对不上的，
    两者都进 `train_report.json`，因为「以为继承了其实没继承」是最难查的一类错。
    """

    init_dir: str
    groups: tuple[str, ...]
    loaded: tuple[str, ...] = ()
    skipped: tuple[str, ...] = ()
    missing: tuple[str, ...] = ()
    unexpected: tuple[str, ...] = ()
    shape_mismatch: tuple[str, ...] = field(default_factory=tuple)

    def to_json(self) -> dict:
        return {
            "init_dir": self.init_dir,
            "groups": list(self.groups),
            "n_loaded": len(self.loaded),
            "loaded": list(self.loaded),
            "skipped": list(self.skipped),
            "missing": list(self.missing),
            "unexpected": list(self.unexpected),
            "shape_mismatch": list(self.shape_mismatch),
        }


class PanelBody(nn.Module):
    """P 步上的 Transformer。注意力显式写 matmul + softmax，不用融合算子。

    为什么不用 `nn.TransformerEncoder` 或 `scaled_dot_product_attention`：方案
    昇腾四件实事（二）把这两条融合路径列为会在昇腾上静默落回主机的疑点，而一落回主机，
    03 §3 要的 1e-4 复现和单卡吞吐就都没谱了。自己写的只有 `matmul`、`softmax`、
    `layer_norm` 和逐元素运算，都是通用算子。

    前置 LayerNorm（pre-norm）：层数只有 2–4，pre-norm 不需要 warmup 也能稳。
    位置嵌入是学出来的，长度就是 P——换个窗口长度的面板，`load_init` 会把它报成
    `shape_mismatch` 而不是悄悄复用，这正是我们要的。
    """

    def __init__(self, d_model: int, n_periods: int, *, n_layers: int, n_heads: int, dropout: float) -> None:
        super().__init__()
        if n_heads <= 0 or d_model % n_heads != 0:
            raise ModelError(f"d_model = {d_model} 要能被 n_heads = {n_heads} 整除")
        if n_layers < 0:
            raise ModelError(f"n_layers 不能是负数，得到 {n_layers}")
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.n_layers = n_layers
        self.position = nn.Parameter(torch.zeros(n_periods, d_model))
        self.norm_attn = nn.ModuleList(nn.LayerNorm(d_model) for _ in range(n_layers))
        self.qkv = nn.ModuleList(nn.Linear(d_model, 3 * d_model) for _ in range(n_layers))
        self.proj = nn.ModuleList(nn.Linear(d_model, d_model) for _ in range(n_layers))
        self.norm_ff = nn.ModuleList(nn.LayerNorm(d_model) for _ in range(n_layers))
        self.ff_in = nn.ModuleList(nn.Linear(d_model, 4 * d_model) for _ in range(n_layers))
        self.ff_out = nn.ModuleList(nn.Linear(4 * d_model, d_model) for _ in range(n_layers))
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.final = nn.LayerNorm(d_model)

    def attention(self, x: torch.Tensor, layer: int) -> torch.Tensor:
        b, p, d = x.shape
        qkv = self.qkv[layer](x).view(b, p, 3, self.n_heads, self.d_head)
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]  # (B, P, H, dh)
        q = q.transpose(1, 2)  # (B, H, P, dh)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.d_head)
        weights = self.dropout(torch.softmax(scores, dim=-1))
        out = torch.matmul(weights, v)  # (B, H, P, dh)
        out = out.transpose(1, 2).reshape(b, p, d)
        return self.proj[layer](out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B, P, d) → (B, P, d)。"""
        h = x + self.position.unsqueeze(0)
        for layer in range(self.n_layers):
            h = h + self.dropout(self.attention(self.norm_attn[layer](h), layer))
            z = self.ff_out[layer](self.act(self.ff_in[layer](self.norm_ff[layer](h))))
            h = h + self.dropout(z)
        return self.final(h)


class ModelReport:
    # ------------------------------------------------------------------ 报告

    @property
    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def param_counts(self) -> dict[str, int]:
        """按 `PARAM_GROUPS` 分组的参数量，进 `train_report.json`。

        方案 要改的（一）的第二个副作用是「容量压在一个没有归纳偏置的矩阵上」，所以这一行
        要能一眼看出容量分布：`projection`（按域）不该把 `body`（共享）压下去。
        """
        out: dict[str, int] = {g: 0 for g in PARAM_GROUPS}
        out["(未分组)"] = 0
        for name, p in self.named_parameters():
            out[group_of(name) or "(未分组)"] += int(p.numel())
        return {k: v for k, v in out.items() if v or k in PARAM_GROUPS}

    def component_cost(self, batch_size):
        return {"pwm": self.body.cost(batch_size)} if self.cfg.pwm != "off" else {}

    def layout_audit(self):
        return {"pwm_layout": self.mix.audit()} if self.cfg.pwm != "off" else {}

    def memory_estimate(self, batch_size: int) -> dict[str, int | float | None]:
        """按列编码那一块中间量的估算，M4 第三条验收要的数（见 `peak_token_bytes`）。"""
        chunks = self.column_chunks
        per_chunk = max((sl.stop - sl.start for sl in chunks), default=0)
        encoded = getattr(self.enc, "plan", self.plan).n_tokens
        whole = peak_token_bytes(batch_size, self.n_periods, encoded, self.cfg.d_col, 1)
        chunked = peak_token_bytes(
            batch_size, self.n_periods, encoded, self.cfg.d_col, len(chunks)
        )
        return {
            "n_tokens": self.plan.n_tokens,
            "encoded_tokens": encoded,
            "column_chunks": len(chunks),
            "max_columns_per_chunk": int(per_chunk),
            "token_bytes_unchunked": whole,
            "token_bytes_per_chunk": chunked,
            "recompute_chunks": self.cfg.recompute_chunks,
            "note": (
                "一张列令牌张量的大小，不是峰值：编码器每层和斜坡都各要留一份给反向。"
                " 推理时分块把这一块的工作集按块数等比压下去；训练时每一块的中间量都要"
                " 留到反向，所以只省掉前向的峰值（650+40+10 列、B=64 实测两成）。"
                " 要把训练峰值也压下去得开 recompute_chunks。"
            ),
        }


class NextNetwork(ModelReport, NextCore):
    """03 §1。平台适配只保留布局、签名和资源核算，计算由可迁移核心完成。"""

    def __init__(self, cfg, meta_fingerprint, *, plan, depth=6, readout="default", **options):
        super().__init__(NextMixer(plan, cfg, depth, **options), depth, readout=readout)
        self.cfg, self.plan, self.meta_fingerprint = cfg, plan, meta_fingerprint
        self.n_periods, self.n_numeric = plan.n_periods, plan.n_numeric
        self.base_width = plan.n_numeric
        self.enc = nn.Identity()
        self.moe = self.skip = self.group_query = self.aux_head = self.first_week = None

    @property
    def column_chunks(self):
        return self.mix.chunks

    def numeric_columns(self, x):
        return self.mix.numeric(x)


class PanelNet(ModelReport, nn.Module):
    """M4 的网。子模块按 `PARAM_GROUPS` 的前缀命名。

    `meta_fingerprint` 记进 `config.json`：一份权重是按某一组列、某个窗口长度训出来的，
    拿到列定义不同的面板上装回去，形状对得上也不该用。
    """

    def __new__(cls, cfg, meta_fingerprint, *, plan, parts=None):
        # 保留旧探针构造方式。正式入口通过登记工厂直接构造相应网络。
        if cfg.pwm_backbone != "standard":
            return NextNetwork(cfg, meta_fingerprint, plan=plan)
        return super().__new__(cls)

    def __init__(self, cfg: ModelConfig, meta_fingerprint: str, *, plan: ColumnPlan, parts: PanelParts | None = None) -> None:
        super().__init__()
        self.parts = parts or PanelParts()
        self.cfg = cfg
        self.meta_fingerprint = meta_fingerprint
        self.plan = plan
        self.n_numeric = plan.n_numeric
        self.n_periods = plan.n_periods
        if plan.n_periods <= 0:
            raise ModelError("列清单里的 n_periods 要是正数")
        if cfg.input_layer not in ("columns", "projection"):
            raise ModelError(
                f"input_layer 只认 'columns'（两条轴）和 'projection'（段 1 的一次投影对照），"
                f" 得到 {cfg.input_layer!r}"
            )

        # norm.*：永远重拟合，不继承。分段点和统计量在一起（见 model/norm.py）。
        self.norm = PerPositionNormalizer(
            plan.n_numeric,
            plan.n_periods,
            shrink=cfg.norm_shrink,
            # 01 §9：固定刻度仍需拟合训练均值与标准差，不需要再扫描一次分位点。
            # 只关闭统计器的直方图，列编码器仍使用配方要求的八段和同样的参数量。
            n_bins=cfg.n_bins if cfg.input_layer == "columns" and cfg.pwm_grid != "fixed" else 0,
            n_static=plan.n_static_numeric,
        )

        shared = self.parts.columns(cfg, plan)
        self.base_width = shared.n_numeric
        self.listen_values = None
        if cfg.pwm != "off":
            self.mix = PwmMixer(shared, cfg)
            shared = self.mix.plan
        if cfg.input_layer == "columns":
            self.enc: nn.Module = self.parts.encoder(
                shared,
                d_col=cfg.d_col,
                kernel=cfg.kernel,
                n_layers=cfg.enc_layers,
                n_bins=cfg.n_bins,
                causal=cfg.pwm != "off" and cfg.pwm_causal,
                current_only=cfg.pwm_paths.endswith("_point"),
            )
            if cfg.pwm == "off":
                self.mix = self.parts.mixer(shared, d_col=cfg.d_col, d_model=cfg.d_model)
            if cfg.listen_mode != "off":
                # 四个收听对照都保留相同的平铺数值信息。曲目只能在专门的查表分支中出现。
                self.listen_values = listen_projection(cfg)
        else:
            self.enc = nn.Identity()
            self.mix = self.parts.projection(shared, d_model=cfg.d_model)

        # body.* / readout.*：共享
        self.body = self.parts.backbone(cfg, plan, self.mix)
        self.pool = self.parts.pool
        self.readout = self.parts.readout(2 * cfg.d_model, cfg.d_model)
        self.act = nn.GELU()
        self.head = self.parts.head(cfg.d_model, 1)
        self.skip = nn.Linear(self.base_width + 1, 1) if cfg.use_shortcut else None

        # 维持原有参数前缀和创建次序。注册只作用于本次实例。
        self.routes = self.parts.branches(self, cfg, plan)

    # ------------------------------------------------------------------ 前向

    @property
    def column_chunks(self) -> list[slice]:
        """列轴的分块。`column_chunks = 1` 就是方案 风险 2 要的不分块对照。"""
        if self.cfg.input_layer == "columns":
            return self.enc.chunks(self.cfg.column_chunks)
        return [slice(0, self.plan.n_tokens)]

    def normalized(self, batch: TensorBatch) -> torch.Tensor:
        """(B, P, Cn)：按位置归一化、缺席期归零的数值列。

        缺席期归零是因为归一化会把 0 推成 `−mean/std`，那是一个有意义的值；而缺席期的 0
        不是观测。`present` 本身仍然作为输入进模型（审视（三）），缺席的信息不丢。
        """
        x = self.norm(self.numeric_columns(batch.numeric))
        return x * batch.present

    def numeric_columns(self, x: torch.Tensor) -> torch.Tensor:
        """训练统计拟合和使用统计的各路径共用排列。"""
        return self.mix.numeric(x) if isinstance(self.mix, (PwmMixer, NextMixer)) else x

    def input_stage(self, batch: TensorBatch) -> torch.Tensor:
        """PWM 保留 (B, P, G, d)，其他路径输出 (B, P, d)。"""
        normalized = self.normalized(batch)
        numeric_norm = normalized[:, :, :self.base_width]
        if self.cfg.input_layer == "columns":
            edges = self.norm.bins.edges[:self.base_width] if self.norm.bins.enabled else None
            if isinstance(self.mix, PwmMixer):
                return self.mix(self.enc, batch, numeric_norm, edges, self.column_chunks)
            projected = mix_columns(
                self.enc,
                self.mix,  # type: ignore[arg-type]
                batch,
                numeric_norm,
                edges,
                self.column_chunks,
                recompute=self.cfg.recompute_chunks,
            )
            if self.listen_values is not None:
                projected = projected + add_listens(self.listen_values, normalized)
        else:
            projected = self.mix(batch, numeric_norm)  # type: ignore[operator]
            if self.hinge is not None:
                projected = projected + self.hinge(numeric_norm, batch.present)
        for name in self.routes.events:
            projected = projected + getattr(self, name)(batch)
        return projected

    def shortcut(self, batch: TensorBatch) -> torch.Tensor:
        """锚点期（period = P−1）的数值列一层线性到 logit。(B,) 。

        吃的是**归一化后**的那一行，不是原始尺度：归一化是固定仿射，线性层的函数类一点
        没变，而条件数好得多（计数列和占比列差几个数量级）。
        """
        if self.skip is None:
            return torch.zeros_like(batch.pad_mask)
        x = self.normalized(batch)[:, -1, :self.base_width]
        present = batch.present[:, -1, :]  # (B, 1)
        return self.skip(torch.cat([x, present], dim=-1)).squeeze(-1)

    def representation(self, batch: TensorBatch) -> torch.Tensor:
        """多任务共享一个用户表示。路由和专家只见截止期内的历史。"""
        inputs = self.input_stage(batch)
        tokens = None
        if self.group_query is None:
            h = self.body(inputs)  # (B, P, d)
        else:
            h, tokens = self.body(inputs, with_tokens=True)
        anchor = h[:, -1, :]  # 锚点期：窗口内最后一个位置
        pooled = self.pool(h, batch.present, dim=1)
        r = self.readout(torch.cat([anchor, pooled], dim=-1))
        static = self.mix.static(self.norm.static(batch.static_num), batch.static_enum)
        for name, signal in self.routes.signals:
            r = r + signal(getattr(self, name), batch, tokens)
        state = self.residual(r + static)
        if self.moe is not None:
            state = self.moe(state, batch.numeric, batch.present)
        return self.act(state)

    def forward(self, batch: TensorBatch, *, all_tasks: bool = False, week_terms: bool = False):
        """预测只输出主头。首周训练直接取档位参数，避免先算阈值再反解概率。"""
        return self.parts.outputs(self, batch, all_tasks=all_tasks, week_terms=week_terms)


def group_of(name: str) -> str | None:
    """参数名属于哪个组（`PARAM_GROUPS`）。认不出来的返回 None。"""
    for group, prefixes in PARAM_GROUPS.items():
        if any(name.startswith(p) for p in prefixes):
            return group
    return None


def save_model(model: PanelNet, out_dir: Path) -> Path:
    """存权重。safetensors，不用 pickle（03 §1：不得用 pickle 保存代码对象）。"""
    from safetensors.torch import save_file

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / WEIGHTS_FILE
    state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    save_file(state, str(path), metadata={"meta_fingerprint": model.meta_fingerprint})
    return path


def load_weights(model: PanelNet, model_dir: Path) -> None:
    """把 `--model` 目录里的权重全部装回去（`predict` 用）。一处对不上就报错。"""
    from safetensors.torch import load_file

    path = Path(model_dir) / WEIGHTS_FILE
    if not path.is_file():
        raise ModelError(f"03 §1：{path} 不存在")
    state = load_file(str(path))
    if isinstance(getattr(model, "mix", None), PwmMixer):
        layout = model.state_dict()
        for key in ("mix.signature", "enc.token_group_ids", "enc.enums.limits", "enc.enums.offsets"):
            # 03 §1：不能靠形状发现同宽列的归属错位或同形状的因果开关变化。
            expected = layout[key]
            if key not in state or not torch.equal(state[key], expected.cpu()):
                raise ModelError(f"03 §1、01 §10：PWM 字段或结构与训练时不一致（{key}）")
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise ModelError(
            f"{path} 和当前结构对不上：缺 {sorted(missing)}、多 {sorted(unexpected)}。"
            " config.json 和权重要是同一次 train 的产物"
        )


def load_init(
    model: PanelNet,
    init_dir: Path,
    groups: Sequence[str] = (),
) -> InheritedUsage:
    """按组从 `--init` 继承权重（技术实现方案 `PARAM_GROUPS` 一节）。

    `groups` 为空表示继承除 `norm` 以外的全部组。A1（重置主体）和 A2（重置投影）两个
    消融因此只是 recipe 里的一个字段，不用改代码——Agent 层的搜索空间必须全是配置字段。

    形状对不上的参数**不装**，记进 `shape_mismatch`，而不是悄悄跳过：换了列数的面板上
    继承投影层，正是「以为继承了其实没继承」的典型。
    """
    from safetensors.torch import load_file

    init_dir = Path(init_dir)
    path = init_dir / WEIGHTS_FILE
    if not path.is_file():
        raise ModelError(f"03 §1：--init 指向的 {init_dir} 里没有 {WEIGHTS_FILE}")

    wanted = tuple(groups) if groups else tuple(g for g in PARAM_GROUPS if g not in NEVER_INHERITED)
    bad = [g for g in wanted if g not in PARAM_GROUPS]
    if bad:
        raise ModelError(f"不存在的参数组 {bad}；有的是 {sorted(PARAM_GROUPS)}")
    never = [g for g in wanted if g in NEVER_INHERITED]
    if never:
        raise ModelError(f"{never} 永远重拟合，不继承（见 model/config.py 的 NEVER_INHERITED）")

    incoming: Mapping[str, torch.Tensor] = load_file(str(path))
    if isinstance(getattr(model, "mix", None), (PwmMixer, NextMixer)) or "mix.signature" in incoming:
        raise ModelError("04 §2：PWM 只允许同次运行内的权重衔接，禁止跨模型继承")
    own = model.state_dict()
    loaded: list[str] = []
    skipped: list[str] = []
    missing: list[str] = []
    mismatch: list[str] = []

    for name, tensor in own.items():
        group = group_of(name)
        if group not in wanted:
            skipped.append(name)
            continue
        if name not in incoming:
            missing.append(name)
            continue
        if tuple(incoming[name].shape) != tuple(tensor.shape):
            mismatch.append(
                f"{name}: 继承来的是 {tuple(incoming[name].shape)}，当前是 {tuple(tensor.shape)}"
            )
            continue
        own[name] = incoming[name].clone()
        loaded.append(name)

    model.load_state_dict(own, strict=True)
    unexpected = [n for n in incoming if n not in own]
    return InheritedUsage(
        init_dir=str(init_dir),
        groups=wanted,
        loaded=tuple(loaded),
        skipped=tuple(skipped),
        missing=tuple(missing),
        unexpected=tuple(unexpected),
        shape_mismatch=tuple(mismatch),
    )
