"""03 §5.1。原生配方使用分阶段参数。旧配方仅在边界处解码，沿用原摘要和校验。"""
from dataclasses import asdict, dataclass, field, fields, replace
from typing import get_type_hints
import math
import re

from model.algorithm import Stage
from model.config import ConfigError, ModelConfig, TrainConfig, recipe_sha256


def rule(default, low=None, high=None, choices=()):
    return field(default=default, metadata=dict(min=low, max=high, choices=choices))


def schema(cls):
    types = get_type_hints(cls)
    return {f.name: dict(dict(min=None, max=None, choices=()), default=f.default,
                         type=types[f.name].__name__, **f.metadata) for f in fields(cls)}


def strict(cls, data):
    keys = schema(cls)
    if not isinstance(data, dict) or set(data) - keys.keys():
        raise ConfigError(f"03 §5：{cls.__name__} 配置不是对象或包含未知字段 {data}")
    for key, value in data.items():
        f = keys[key]
        valid = type(value).__name__ == f["type"]
        if f["type"] == "float":
            valid = type(value) in (int, float) and abs(value) <= 1e100 and math.isfinite(value)
        if (not valid or (f["choices"] and value not in f["choices"])
                or (f["min"] is not None and value < f["min"])
                or (f["max"] is not None and value > f["max"])):
            raise ConfigError(f"03 §5：{key} 类型或范围无效 {value!r}")
    return cls(**{k: float(v) if keys[k]["type"] == "float" else v for k, v in data.items()})


@dataclass(frozen=True)
class Baseline:
    tokenizer: str = rule("piecewise", choices=("piecewise", "scalar", "projection"))
    width: int = rule(64, 1)
    depth: int = rule(2, 0)
    heads: int = rule(4, 1)
    pooling: str = rule("default", choices=("default", "last"))

    def layout(self, enabled):
        if self.width % self.heads:
            raise ConfigError("03 §5：宽度须能被头数整除")
        return dict(d_model=self.width, n_layers=self.depth, n_heads=self.heads,
                    n_bins=8 if self.tokenizer == "piecewise" else 0,
                    input_layer="projection" if self.tokenizer == "projection" else "columns",
                    use_shortcut=self.tokenizer != "projection")


@dataclass(frozen=True)
class Window:
    """04 §4。登记窗口共用的组均值骨干。每次只改变一个时序信号。"""
    pwm_query: str = rule("off", choices=("off", "groups", "mean"))
    pwm_analog: str = rule("off", choices=("off", "follow", "rotated", "binary", "binary_rotated", "uniform"))
    pwm_volume: str = rule("total", choices=("total", "wait_empirical", "wait_geometric"))

    def layout(self, enabled):
        if enabled or sum((self.pwm_query != "off", self.pwm_analog != "off", self.pwm_volume != "total")) > 1:
            raise ConfigError("04 §4：窗口组均值只接受一个登记信号和监督训练")
        return dict(d_model=64, n_heads=4, d_col=8, n_layers=1, enc_layers=1, n_bins=8,
                    column_chunks=1, recompute_chunks=False, use_shortcut=False, input_layer="columns",
                    pwm="factored", pwm_state=False, pwm_causal=True, pwm_grouping="semantic",
                    activity="qualified", pwm_query=self.pwm_query, pwm_analog=self.pwm_analog,
                    pwm_volume=self.pwm_volume)


@dataclass(frozen=True)
class Next:
    tokenizer: str = rule("piecewise", choices=("piecewise", "threshold", "sqrt"))
    backbone: str = rule("block", choices=("block", "factored"))
    column_chunks: int = rule(1, 1)
    mode: str = rule("matched", choices=("matched", "supervised"))

    def layout(self, enabled):
        if self.mode == "supervised" and enabled:
            raise ConfigError("04 §2：监督路径禁止预训练")
        kind = "next_full" if enabled else "next_sft_random" if self.mode == "matched" else "next_supervised"
        return dict(d_model=256, d_col=16, n_heads=8, n_layers=6, enc_layers=0, dropout=.1, n_bins=32,
                    use_shortcut=False, pwm_backbone=kind, pwm=self.backbone, column_chunks=self.column_chunks)


@dataclass(frozen=True)
class NextCapacity(Next):
    """04 §4。已有配方的六层骨干标识保持原样，容量消融单独登记。"""
    backbone: str = rule("block", choices=("block", "factored", "block4", "block8", "factored4", "factored8"))

    def layout(self, enabled):
        return dict(super().layout(enabled), pwm=self.backbone.rstrip("48"))

    @property
    def depth(self):
        return int(self.backbone[-1]) if self.backbone[-1].isdigit() else 6


@dataclass(frozen=True)
class NextAligned(NextCapacity):
    """04 §4。只有显式扩展的配方才加入新叶子，旧登记保持原字节语义。"""
    tokenizer: str = rule("piecewise", choices=("piecewise", "threshold", "sqrt", "plr"))
    width: int = rule(256, choices=(256, 512, 768))
    group_size: int = rule(0, choices=(0, 4, 8, 16, 32))
    event_token: bool = rule(False, choices=(False, True))
    micro_batch: int = rule(0, 0)


@dataclass(frozen=True)
class NextTrajectory(NextAligned):
    """04 §4。显式扩展逐列因果时序轨迹编码；不写 trajectory 的旧配方沿用原 schema 与摘要。"""
    trajectory: str = rule("off", choices=("off", "causal_delta"))


@dataclass(frozen=True)
class NextContinuous(NextTrajectory):
    """04 §4。显式扩展缺席期状态连续演化；不写 absence_state 的旧配方沿用原 schema 与摘要。"""
    absence_state: str = rule("off", choices=("off", "continuous"))


@dataclass(frozen=True)
class NextInteraction(NextContinuous):
    """04 §4。显式扩展期内跨槽乘法交互；不写 interaction 的旧配方沿用原 schema 与摘要。"""
    interaction: str = rule("off", choices=("off", "cross_gate"))


@dataclass(frozen=True)
class Schedule:
    epochs: int = rule(6, 1)
    batch_size: int = rule(64, 1)
    lr: float = rule(.001, 1e-12, 1)
    weight_decay: float = rule(0., 0, 1)
    dropout: float = rule(.1, 0, .999999)
    optimizer: str = rule("adamw", choices=("adamw", "adam"))
    scheduler: str = rule("constant", choices=("constant", "cosine"))


@dataclass(frozen=True)
class Pretrain(Schedule):
    enabled: bool = rule(True)
    objective: str = rule("distribution", choices=("distribution", "huber"))
    mask_ratio: float = rule(.15, 1e-9, 1)


@dataclass(frozen=True)
class NextPretrain(Pretrain):
    """03 §5。变化目标只在支持按列分位箱的 NEXT 中开放。"""
    scheduler: str = rule("constant", choices=("constant", "cosine", "warmup_hold_decay"))
    objective: str = rule("distribution", choices=("distribution", "huber", "change", "window",
                                                       "events", "events_no_reconstruction", "shift4", "decay4", "decay4_all",
                                                       "group_mask", "block_mask", "occurrence", "volume4",
                                                       "balanced", "period_mask", "no_reconstruction"))


@dataclass(frozen=True)
class Finetune(Schedule):
    initialization: str = rule("random", choices=("random", "pretrained", "upstream", "checkpoint"))
    objective: str = rule("bce", choices=("bce", "focal"))
    freeze_epochs: int = rule(0, 0)
    body_lr_scale: float = rule(1., 1e-8, 100)
    history_aux: float = rule(0., 0, 1)
    val_fraction: float = rule(.25, 1e-9, .999999)


@dataclass(frozen=True)
class NextFinetune(Finetune):
    """04 §4。逐层调度只改变微调，保留原配方的键和默认值。"""
    scheduler: str = rule("constant", choices=("constant", "layerwise", "progressive", "cosine",
                                               "warmup_hold_decay", "layerwise_cosine"))
    objective: str = rule("bce", choices=("bce", "focal", "bce_aucm"))


@dataclass(frozen=True)
class NextAlignedFinetune(NextFinetune):
    """04 §4。显式扩展微调辅助目标与辅助头初始化策略；旧配方不自动补键，保持原摘要与行为。"""
    aux_objective: str = rule("distribution", choices=("none", "distribution", "events", "both"))
    aux_init: str = rule("reinit", choices=("reinit", "inherit"))


@dataclass(frozen=True)
class NextReadoutFinetune(NextAlignedFinetune):
    """04 §4。显式扩展下游微调读出结构；不写 readout 的旧配方沿用原 schema 与摘要。"""
    readout: str = rule("default", choices=("default", "contrast", "pma4"))


@dataclass(frozen=True)
class NextEmaFinetune(NextReadoutFinetune):
    """03 §3、04 §4。显式扩展微调按有效样本数参数平均（ema_samples，0 为关闭）；旧配方不自动补键。"""
    ema_samples: int = rule(0, 0)


@dataclass(frozen=True)
class NextRegularizedFinetune(NextEmaFinetune):
    """04 §4。显式扩展骨干随机深度（drop_path，0 为关闭）；旧配方不自动补键。"""
    drop_path: float = rule(0., 0, .5)


def aux_mode(ft) -> str:
    """04 §4。解析生效的微调辅助目标：A=none，B=distribution，C=events，D=both。"""
    if not getattr(ft, "history_aux", 0.):
        return "none"
    return getattr(ft, "aux_objective", "distribution")


def aux_init_policy(ft, checkpoint=None) -> str:
    """04 §4。解析微调辅助头初始化策略；旧配方按原语义（带快照重初始化、无快照继承）。"""
    if hasattr(ft, "aux_init"):
        return ft.aux_init
    return "reinit" if checkpoint else "inherit"


@dataclass(frozen=True)
class Checkpoint:
    export: bool = False
    source_sha256: str = ""
    source_task: str = ""
    recipient: str = ""


@dataclass(frozen=True)
class Settings:
    spec: object
    model: object
    pretrain: Pretrain | None
    finetune: Finetune
    staged: bool
    legacy: bool = False
    checkpoint: Checkpoint | None = None

    def effective(self):
        return dict(algorithm=dict(name=self.spec.name, version=self.spec.version),
                    model=asdict(self.model), pretrain=asdict(self.pretrain) if self.pretrain else {"enabled": False},
                    finetune=asdict(self.finetune), inference={"predictor": "default"},
                    **({"checkpoint": asdict(self.checkpoint)} if self.checkpoint else {}))


def check_ablation(record, effective, tasks):
    """03 §5.1。独立展开原始基线，用全部生效叶子逐个复核，不能信任提案自报。"""
    if (not isinstance(record, dict) or set(record) != {"task", "baseline", "base_sha256", "changes"}
            or (tasks and tasks[0] != record["task"]) or not isinstance(record["baseline"], dict)
            or "ablation" in record["baseline"] or "algorithm" not in record["baseline"]):
        raise ConfigError("03 §5.1：消融基线、任务或字段不完整")
    before = native(record["baseline"], None, tasks).settings.effective()
    if recipe_sha256(before) != record["base_sha256"]:
        raise ConfigError("03 §5.1：基线摘要不符")

    def flatten(data, prefix=""):
        for key, value in data.items():
            name = prefix + key
            if isinstance(value, dict):
                yield from flatten(value, name + ".")
            else:
                yield name, value

    left, right = dict(flatten(before)), dict(flatten(effective))
    diff = {key: dict(before=left.get(key), after=right.get(key), added=key not in left, removed=key not in right)
            for key in left.keys() | right.keys() if left.get(key) != right.get(key) or
            type(left.get(key)) is not type(right.get(key))}
    if not diff or recipe_sha256(diff) != recipe_sha256(record["changes"]):
        raise ConfigError("03 §5.1：消融实际变化超出登记因素")


def native(payload, path, tasks):
    from model.catalog import registry
    from model.config import parse_recipe

    if set(payload) - {"algorithm", "name", "model", "pretrain", "finetune", "inference", "note", "ablation", "checkpoint"}:
        raise ConfigError("03 §5：原生配方含未知字段或混入旧训练参数")
    if any(not isinstance(payload.get(key, ""), str) for key in ("name", "note")):
        raise ConfigError("03 §5：名称与备注必须是字符串")
    spec = registry().get(payload["algorithm"])
    p = payload.get("pretrain", {"enabled": False})
    if not isinstance(p, dict) or type(p.get("enabled")) is not bool:
        raise ConfigError("03 §5：预训练须明确启用或关闭")
    enabled = p["enabled"]
    required = {Stage.INFERENCE, Stage.FINETUNE} | ({Stage.PRETRAIN} if enabled else set())
    if not required.issubset(spec.stages):
        raise ConfigError("03 §5：算法不支持请求的阶段")
    if not enabled and (len(p) != 1 or spec.history != "distribution"):
        raise ConfigError("03 §5：关闭预训练时不得遗留目标或参数")
    if payload.get("inference", {"predictor": "default"}) != {"predictor": "default"}:
        raise ConfigError("03 §5：推理组件未登记")
    raw_model = payload.get("model", {})
    cls = spec.config_schema
    if cls is NextInteraction and isinstance(raw_model, dict) and "interaction" not in raw_model:
        cls = NextContinuous
    if cls is NextContinuous and isinstance(raw_model, dict) and "absence_state" not in raw_model:
        cls = NextTrajectory
    if cls is NextTrajectory and isinstance(raw_model, dict) and "trajectory" not in raw_model:
        cls = NextAligned
    if cls is NextAligned and isinstance(raw_model, dict) and raw_model.keys() <= schema(NextCapacity).keys() and raw_model.get("tokenizer") != "plr":
        cls = NextCapacity
    model = strict(cls, raw_model)
    if isinstance(model, Baseline) and spec.pooling != "default":
        if "pooling" in payload.get("model", {}) and model.pooling != spec.pooling:
            raise ConfigError("03 §5：算法池化与配方冲突")
        model = replace(model, pooling=spec.pooling)
    pre = strict(spec.pretrain_schema or Pretrain, {"objective": spec.history, **p}) if enabled else None
    f = payload.get("finetune", {})
    if not isinstance(f, dict):
        raise ConfigError("03 §5：微调参数须为对象")
    ft_cls = spec.finetune_schema or Finetune
    if ft_cls is NextRegularizedFinetune and "drop_path" not in f:
        ft_cls = NextEmaFinetune
    if ft_cls is NextEmaFinetune and "ema_samples" not in f:
        ft_cls = NextReadoutFinetune
    if ft_cls is NextReadoutFinetune and "readout" not in f:
        ft_cls = NextAlignedFinetune
    if ft_cls is NextAlignedFinetune and f.keys() <= schema(NextFinetune).keys():
        ft_cls = NextFinetune
    ft = strict(ft_cls, {"objective": spec.objective, **f})
    if ((spec.objective != "bce" and ft.objective != spec.objective)
            or (pre and spec.history != "distribution" and pre.objective != spec.history)):
        raise ConfigError("03 §5：算法目标与配方冲突")
    if (enabled != (ft.initialization == "pretrained") or ft.freeze_epochs > ft.epochs
            or (ft.history_aux and (ft.freeze_epochs == ft.epochs or
                (not enabled and not (isinstance(model, NextCapacity) and model.mode == "matched"))))):
        raise ConfigError("03 §5：初始化来源、冻结期或历史辅助不兼容")
    mode = aux_mode(ft)
    if getattr(ft, "aux_init", "reinit") == "inherit":
        if ft.initialization == "random":
            raise ConfigError("03 §5：随机初始化没有可继承的预训练辅助头")
        if pre is not None and mode in ("events", "both") and pre.objective not in ("events", "events_no_reconstruction"):
            raise ConfigError("03 §5：继承行为事件辅助头要求预训练包含 events 目标")
    if pre is not None and pre.objective in ("occurrence", "volume4", "shift4", "decay4", "decay4_all") and mode in ("events", "both"):
        raise ConfigError("03 §5：预训练动态头与微调行为事件辅助头目标不兼容")
    if spec.validate:
        spec.validate(model, pre, ft)
    layout = model.layout(enabled)
    staged = spec.staged(layout)
    if spec.checkpoint_family and ft.initialization == "upstream":
        raise ConfigError("01 §9：NEXT 禁止外部继承")
    if ft.body_lr_scale != 1 and ft.freeze_epochs == ft.epochs:
        raise ConfigError("03 §5：全程冻结的主干不能设置差异学习率")
    if ft.initialization not in spec.initializations():
        raise ConfigError("03 §5：算法不支持该初始化方式")
    if not spec.checkpoint_family:
        layout["dropout"] = ft.dropout
    train = dict(epochs=ft.epochs, batch_size=ft.batch_size, lr=ft.lr, weight_decay=ft.weight_decay,
                 cosine_decay=ft.scheduler == "cosine", val_fraction=ft.val_fraction)
    if any(getattr(ft, key) != value for key, value in spec.fixed_finetune):
        raise ConfigError("04 §4：窗口组均值只接受配对监督配方，禁止未登记的阶段或训练因素")
    if spec.joint:
        train.update(joint=True, stream_order="shard")
    # 旧协议禁止全程冻结。原生冻结策略由阶段独立管理，不改变旧配方的通过范围。
    if staged:
        train.update(pretrain_epochs=pre.epochs if pre else 0, pretrain_lr=pre.lr if pre else 3e-4,
                     history_aux=ft.history_aux if pre else 0.)
    base = parse_recipe(dict(name=payload.get("name", spec.name), model=layout, train=train), path=path, tasks=tasks)
    checkpoint = None
    if "checkpoint" in payload:
        checkpoint = strict(Checkpoint, payload["checkpoint"])
        if not spec.checkpoint_family or not staged or "ablation" in payload:
            raise ConfigError("00 §5.3：快照只接受独立登记的 NEXT 同窗配方")
        if checkpoint.export:
            if not enabled or checkpoint != Checkpoint(export=True):
                raise ConfigError("03 §5.1：仅允许在本次预训练后导出，不得附带上游")
        elif (ft.initialization != "checkpoint" or not re.fullmatch("[a-f0-9]{64}", checkpoint.source_sha256)
              or not checkpoint.source_task or not checkpoint.recipient
              or (tasks and checkpoint.recipient != tasks[0])):
            raise ConfigError("00 §5.3：快照必须绑定来源摘要、原任务和接收任务")
    if ft.initialization == "checkpoint" and (checkpoint is None or checkpoint.export):
        raise ConfigError("00 §5.3：缺少冻结的上游快照来源")
    settings = Settings(spec, model, pre, ft, staged, checkpoint=checkpoint)
    if "ablation" in payload:
        check_ablation(payload["ablation"], settings.effective(), tasks)
    return replace(base, raw=payload, sha256=recipe_sha256(payload), settings=settings)


def legacy(model: ModelConfig, cfg: TrainConfig):
    from model.catalog import registry

    nxt = model.pwm_backbone != "standard"
    spec = registry().get(dict(name="next" if nxt else "baseline", version=1))
    staged = spec.staged(model.to_json())
    pre = Pretrain(epochs=cfg.pretrain_epochs, batch_size=cfg.batch_size, lr=cfg.pretrain_lr,
                   weight_decay=cfg.weight_decay) if cfg.pretrain_epochs else None
    ft = Finetune(epochs=cfg.epochs, batch_size=cfg.batch_size, lr=cfg.lr, weight_decay=cfg.weight_decay,
                  dropout=model.dropout, scheduler="cosine" if cfg.cosine_decay else "constant",
                  initialization="pretrained" if pre else "random", freeze_epochs=cfg.freeze_epochs,
                  history_aux=cfg.history_aux, val_fraction=cfg.val_fraction)
    return Settings(spec, model, pre, ft, staged, True)
