"""03 §5、05 §2。算法的静态声明。这里没有运行账号、读取器或可执行的配方字符串。"""
from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Callable, NamedTuple, Any

from model.config import ConfigError


class Stage(StrEnum):
    PRETRAIN = "pretrain"
    FINETUNE = "finetune"
    INFERENCE = "inference"


class Batch(NamedTuple):
    """05 §2。B×T×F，时间从早到晚。历史值的已知位、缺席期和补位用户相互独立。"""
    numeric: Any
    enum: Any
    hist_value: Any
    hist_known: Any
    present: Any
    static_num: Any
    static_enum: Any
    pad_mask: Any
    label: Any = None

    @property
    def batch_size(self):
        return self.pad_mask.shape[0]

    @property
    def n_periods(self):
        return self.present.shape[1]

    @classmethod
    def features(cls, batch):
        return cls(*(getattr(batch, name) for name in cls._fields[:-1]))


@dataclass(frozen=True)
class RuntimeContext:
    stage: Stage
    settings: Any
    epoch: int = 0


@dataclass(frozen=True)
class Step:
    loss: Any
    count: float
    main: Any
    pairs: Any = None
    terms: Any = None


ModelFactory = Callable[[RuntimeContext, Any, Any], Any]
TrainingStep = Callable[[Any, Batch, RuntimeContext], Step]
PredictionStep = Callable[[Any, Batch, RuntimeContext], Any]


@dataclass(frozen=True)
class AlgorithmSpec:
    """None 继承默认行为。阶段可用性独立声明，必需的覆盖在登记时检查。"""
    name: str
    version: int
    config_schema: type
    stages: tuple[Stage, ...] = (Stage.FINETUNE, Stage.INFERENCE)
    required: tuple[str, ...] = ()
    factory: ModelFactory | None = None
    inference_factory: ModelFactory | None = None
    transform: Callable | None = None
    fit: Callable | None = None
    pretrain_step: TrainingStep | None = None
    finetune_step: TrainingStep | None = None
    prediction_step: PredictionStep | None = None
    optimizer: Callable | None = None
    scheduler: Callable | None = None
    update: Callable | None = None
    loss: Callable | None = None
    pretrain_schema: type | None = None
    finetune_schema: type | None = None
    totals: Callable | None = None
    transfer: Callable | None = None
    freeze: Callable | None = None
    objective: str = "bce"
    history: str = "distribution"
    pooling: str = "default"
    panel_parts: Callable | None = None
    pretrain_report: Callable | None = None
    behavior_probe: Callable | None = None
    validate: Callable | None = None
    inputs: str = "periodic"
    periods: tuple[int, int | None] = (1, None)
    fitted: tuple[str, ...] = ("norm",)
    checkpoint_family: str = ""
    joint: bool = False
    routes: tuple[tuple[str, str], ...] = ()
    window_axes: tuple = ()
    matched_rate: bool = False
    fixed_finetune: tuple = ()
    search_axes: tuple = ()
    staged_layouts: tuple = ()
    signal_keys: Callable | None = None

    recipient: str = ""
    validate_history: Callable | None = None

    def staged(self, layout):
        return layout.get("pwm_backbone") in self.staged_layouts

    def check_history(self, settings, periods):
        low, high = self.periods
        if not low <= periods or (high is not None and periods > high):
            raise ConfigError("01 §9：物理历史长度不在算法声明范围")
        if self.validate_history:
            self.validate_history(settings, periods)

    def initializations(self):
        if self.history != "distribution":
            return ("pretrained",)
        if self.checkpoint_family:
            return ("random", "pretrained", "checkpoint")
        if self.joint:
            return ("random",)
        return ("random", "upstream") + (("pretrained",) if Stage.PRETRAIN in self.stages else ())


class AlgorithmRegistry:
    def __init__(self, specs):
        self._specs = {}
        for spec in specs:
            if (not isinstance(spec.name, str) or not spec.name or type(spec.version) is not int or spec.version < 1
                    or spec.name in self._specs):
                raise ConfigError(f"03 §5：算法重名或版本无效 {spec.name}")
            if (not spec.stages or any(not isinstance(stage, Stage) for stage in spec.stages)
                    or len(set(spec.stages)) != len(spec.stages)):
                raise ConfigError("03 §5：算法阶段为空、重复或未登记")
            if spec.panel_parts is not None and (spec.factory is not None or spec.inference_factory is not None):
                raise ConfigError("03 §5：默认模型部件不能同时指定独立整网工厂")
            if spec.checkpoint_family and (Stage.PRETRAIN not in spec.stages or spec.transfer is None):
                raise ConfigError("00 §5.3：共享主干须提供预训练与阶段传递")
            if spec.checkpoint_family and (not spec.signal_keys or not spec.totals):
                raise ConfigError("04 §4：快照研究必须声明目标有效数及汇总器")
            for key in ("factory", "inference_factory", "transform", "fit", "pretrain_step", "finetune_step",
                        "prediction_step", "optimizer", "scheduler", "update", "loss", "totals", "transfer",
                        "freeze", "panel_parts", "pretrain_report", "validate", "validate_history", "behavior_probe", "signal_keys"):
                hook = getattr(spec, key)
                if hook is not None and not callable(hook):
                    raise ConfigError(f"03 §5：算法组件 {key} 必须是可调用对象")
            required = spec.required + (("pretrain_step",) if Stage.PRETRAIN in spec.stages else ())
            if any(not callable(getattr(spec, key, None)) for key in required):
                raise ConfigError(f"03 §5：{spec.name} 缺少必需组件 {required}")
            self._specs[spec.name] = spec

    def __iter__(self):
        return iter(self._specs.values())

    def get(self, identity):
        if (not isinstance(identity, dict) or set(identity) != {"name", "version"}
                or type(identity["version"]) is not int or not isinstance(identity["name"], str)):
            raise ConfigError("03 §5：算法必须声明名称和整数版本")
        spec = self._specs.get(identity["name"])
        if spec is None or spec.version != identity["version"]:
            raise ConfigError(f"03 §5：未登记的算法或版本 {identity}")
        return spec
