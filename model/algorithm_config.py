"""03 §5.1。原生配方使用分阶段参数。旧配方仅在边界处解码，沿用原摘要和校验。"""
from dataclasses import asdict, dataclass, fields
import math

from model.algorithm import Stage
from model.config import ConfigError


def rule(default, low=None, high=None, choices=()):
    from dataclasses import field
    return field(default=default, metadata=dict(min=low, max=high, choices=choices))


def schema(cls):
    return {f.name: dict(default=f.default, type=f.type.__name__, **f.metadata) for f in fields(cls)}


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
    return cls(**data)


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
class Next:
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
class Finetune(Schedule):
    initialization: str = rule("random", choices=("random", "pretrained", "upstream"))
    objective: str = rule("bce", choices=("bce", "focal"))
    freeze_epochs: int = rule(0, 0)
    body_lr_scale: float = rule(1., 1e-8, 100)
    history_aux: float = rule(0., 0, 1)
    val_fraction: float = rule(.25, 1e-9, .999999)


@dataclass(frozen=True)
class Settings:
    spec: object
    model: object
    pretrain: Pretrain | None
    finetune: Finetune
    staged: bool
    legacy: bool = False

    def effective(self):
        return dict(algorithm=dict(name=self.spec.name, version=self.spec.version),
                    model=asdict(self.model), pretrain=asdict(self.pretrain) if self.pretrain else {"enabled": False},
                    finetune=asdict(self.finetune), inference={"predictor": "default"})
