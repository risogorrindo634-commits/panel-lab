"""01 §8–9、04 §2。周期状态的多尺度学习。输入只有训练窗内的匿名张量。"""
from dataclasses import dataclass, replace

from model.algorithm import Step
from model.algorithm_config import Finetune, Next, Pretrain, rule
from model.multiscale_core import future
from model.config import ConfigError


@dataclass(frozen=True)
class StateModel(Next):
    layers: int = rule(6, 1, 6)
    ffn_width: int = rule(704, 64, 2048)
    context: int = rule(0, 0, 64)


def visible(batch, ctx):
    length = ctx.settings.model.context
    if not length:
        return batch
    # 上下文截断只屏蔽早期位置，绝不把缺席期压掉。拟合也走同一个变换。
    present = batch.present.clone()
    present[:, :-length] = 0
    return batch._replace(present=present)


@dataclass(frozen=True)
class Scales(Pretrain):
    # 1 表示拿掉长视野的匹配消融。保留参数和同一遮蔽随机序列。
    horizon: int = rule(4, 1, 63)


@dataclass(frozen=True)
class Readout(Finetune):
    strategy: str = rule("full", choices=("full", "linear", "adapter"))
    label_fraction: float = rule(1., 1e-6, 1.)


def build(ctx, layout, cfg):
    import torch
    from torch import nn
    from model.catalog import build_next
    from model.next_fields import D
    from model.next_attention import last_valid

    class State(nn.Module):
        def forward(self, hidden, valid, *, state_valid=None):
            return last_valid(hidden[:, :, -1], valid if state_valid is None else state_valid)[:, None]

    net = build_next(ctx, layout, cfg)
    net.body.layers = net.body.layers[:ctx.settings.model.layers]
    validate_history(ctx.settings, layout.columns.n_periods)
    width = ctx.settings.model.ffn_width
    if width != net.body.layers[0].down.in_features:
        # 读出与历史头消耗的随机数不同。固定独立流，预训练和随机对照共享起点。
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(torch.initial_seed())
            for layer in net.body.layers:
                layer.gate_value = nn.Linear(D, 2*width, bias=False)
                layer.down = nn.Linear(width, D, bias=False)
    strategy = ctx.settings.finetune.strategy
    if strategy != "full":
        # 历史头在监督对照中不存在。独立随机流让线性探针与其随机主干对照同起点。
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(torch.initial_seed())
            net.readout = State()
            net.head = (nn.Linear(D, 1) if strategy == "linear"
                        else nn.Sequential(nn.Linear(D, 16), nn.SiLU(), nn.Linear(16, 1)))
    return net


def step(model, batch, ctx):
    from model.multiscale_core import objective
    cfg = ctx.settings.pretrain
    loss, terms = objective(model, batch, cfg.horizon, cfg.objective)
    return Step(loss, sum(n for _, n in terms.values()).item(), loss.detach(), terms=terms)


def totals():
    from model.next_steps import HistoryTotals
    return HistoryTotals(("V1", "mean", "C"))


def describe(cfg):
    return dict(objective=cfg.objective, horizon=cfg.horizon, target="period_mean_rank",
                mask_probability=cfg.mask_ratio, weights={"V1": 1., "mean": .5 if cfg.horizon > 1 else 0., "C": .5})


def validate_history(settings, periods):
    context = settings.model.context or periods
    if context > periods or (settings.pretrain and settings.pretrain.horizon >= context):
        raise ConfigError("01 §9：状态预测视野越过训练历史")


def validate(model, pre, ft):
    if model.context and pre and pre.horizon >= model.context:
        raise ConfigError("01 §9：视野须小于可见上下文")
    if model.mode != "matched" or ft.history_aux:
        raise ConfigError("04 §2：多尺度实验只接受配对主干，不混入其他历史辅助")
    if ft.strategy != "full" and ft.freeze_epochs != ft.epochs:
        raise ConfigError("04 §4：探针和小型适配头要求全程冻结主干")


def multiscale(base):
    return replace(base, name="multiscale", routes=(), matched_rate=False,
                   validate_history=validate_history, config_schema=StateModel, transform=visible, pretrain_schema=Scales, finetune_schema=Readout, factory=build,
                   signal_keys=lambda cfg: ("V1","mean","C") if cfg.horizon > 1 else ("V1","C"),
                   pretrain_step=step, behavior_probe=evaluate, totals=totals, pretrain_report=describe, validate=validate,
                   fixed_finetune=(("history_aux", 0.),), periods=(2, 64),
                   search_axes=("pretrain.horizon", "pretrain.objective", "model.tokenizer",
                                "model.backbone", "model.context", "model.layers", "model.ffn_width", "pretrain.mask_ratio",
                                "pretrain.epochs", "pretrain.batch_size", "pretrain.lr",
                                "finetune.lr", "finetune.label_fraction", "finetune.freeze_epochs",
                                "finetune.strategy", "finetune.epochs", "finetune.body_lr_scale"))


def probe_inputs(model, batch):
    """04 §4。留出用户使用不依赖观测值的固定遮蔽，全部目标在同一次前向上诊断。"""
    import torch
    from model.next_core import present
    if model.training or torch.is_grad_enabled() or batch.label is not None:
        raise ConfigError("01 §8：行为探针要求无标签、无梯度的验证批次")
    x = model.mix.numeric(batch.numeric)
    valid = present(batch)
    missing = ~valid[..., None].expand_as(x)
    # 遮蔽与值无关。固定列与物理期的轮换，不依赖批次长度和设备随机流。
    t = torch.arange(x.shape[1], device=x.device)[:, None]
    f = torch.arange(x.shape[2], device=x.device)
    mask = ((t+f) % 7 == 0) & ~missing
    coverage = (batch.pad_mask[:, None] > .5).expand_as(valid)
    events = None
    if getattr(model.mix, "event_proj", None) is not None:
        from model.next_dynamics import transitions
        events = transitions(valid, coverage).to(x.dtype)
    tok, u = model.mix.project(x.masked_fill(missing, 0), missing, valid, chunks=model.mix.chunks,
                               masked=mask, supervise=True, events=events, coverage=coverage)
    sv = model.mix.state_valid(batch)
    return model.body(tok, valid, state_valid=sv), valid, u, mask, model.mix.bin_count


def evaluate(model, batch, ctx):
    """04 §4。统一留出上的一步、四步均值与遮蔽重建。"""
    from model.next_history import _term
    hidden, valid, u, mask, bins = probe_inputs(model, batch)
    states = hidden[:, :, -1]
    terms = {"C": _term(model.pretext.cell(hidden), u, mask, bins, "huber")}
    for h, name, slot in ((1, "V1", 1), (4, "mean", 2)):
        if h >= u.size(1):
            terms[name] = (states.sum()*0, valid.sum()*0)
            continue
        target, use = future(u, valid, h)
        terms[name] = _term(model.pretext.value(states[:, :u.size(1)-h+slot], slot), target, use, bins, "huber")
    return terms
