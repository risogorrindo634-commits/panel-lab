"""03 §5。唯一的受版本控制的算法列表。导入目录和校验配方无需初始化设备。"""
from dataclasses import replace

from model.algorithm import AlgorithmRegistry, AlgorithmSpec, Stage, Step
from model.algorithm_config import Baseline, Next, NextAligned, NextAdaptation, NextPretrain, Window


def build_next(ctx, layout, cfg):
    from model.net import NextNetwork
    model = NextNetwork(cfg, layout.fingerprint, plan=layout.columns,
                        depth=getattr(ctx.settings.model, "depth", 6),
                        dim=getattr(ctx.settings.model, "width", 256),
                        group_size=getattr(ctx.settings.model, "group_size", 0),
                        event_token=getattr(ctx.settings.model, "event_token", False))
    if not ctx.settings.legacy:
        model.mix.tokenizer = ctx.settings.model.tokenizer
    if ctx.settings.pretrain:
        model.mix.mask_ratio = ctx.settings.pretrain.mask_ratio
        objective = ctx.settings.pretrain.objective
        model.mix.mask_unit = objective
        model.mix.period_mask = objective == "period_mask"
        if objective in ("occurrence", "volume4", "events", "shift4"):
            from model.next_dynamics import Dynamics
            model.pretext.dynamics = Dynamics(model.mix.dim, objective)
        if objective == "balanced":
            model.pretext.balance(model.mix.plan.numeric_group_ids)
    if not ctx.settings.legacy and ctx.settings.finetune.history_aux and (
            ctx.settings.checkpoint or not ctx.settings.pretrain):
        # 04 §4。共享的仅是输入和骨干，四臂的微调辅助头均从同种子初始值出发。
        from model.next_history import HistoryHeads
        if not hasattr(model, "pretext"):
            model.pretext = HistoryHeads(model.mix.groups, model.mix.dim)
            model.mix.history = True
        elif ctx.settings.checkpoint.export:
            # 仅保留一次过渡用的初值，不注册第二个头，也不计入参数量或推理权重。
            model.pretext.fresh = {k: v.detach().cpu().clone()
                                   for k, v in model.pretext.value.state_dict().items()}
    rank = getattr(ctx.settings.finetune, "adapter_rank", 0)
    if rank:
        import torch
        from model.next_attention import SlotAdapter
        # 03 §3。下游适配器不消耗配对训练随机流，也不进入可迁移的骨干。
        with torch.random.fork_rng(devices=[]):
            # 有无预训练头时随机流位置不同。仅重设构建期的 CPU 子流，
            # 使一体训练、骨干接收方和随机对照的适配器逐参数同起点。
            torch.random.default_generator.manual_seed(torch.initial_seed() ^ 0x534C4F54)
            model.readout.adapter = SlotAdapter(model.mix.dim, rank)
    return model


def history(model, batch, ctx):
    from model.next_batch import forward
    loss, terms, _ = forward(model, batch, getattr(ctx.settings.model, "micro_batch", 0),
                             objective=ctx.settings.pretrain.objective)
    return Step(loss, sum(n for _, n in terms.values()).item(), loss.detach(), terms=terms)


def behavior(model, batch, ctx):
    """04 §4。不同训练目标共用固定秩误差探针，不能用训练损失比较模型。"""
    from model.multiscale import probe_inputs
    hidden, valid, values, mask, bins = probe_inputs(model, batch)
    return model.pretext(hidden, valid, values, mask, bins, "huber")[1]


def downstream(model, batch, ctx):
    from model.next_batch import forward
    from model.objectives import focal, masked_bce
    ft = ctx.settings.finetune
    extra, terms, logits = forward(model, batch._replace(label=None), getattr(ctx.settings.model, "micro_batch", 0),
                                   auxiliary=ctx.epoch > ft.freeze_epochs and ft.history_aux > 0)
    main, n = masked_bce(logits, batch)
    objective = ctx.settings.spec.loss or (focal if ft.objective == "focal" else None)
    loss = objective(logits, batch)[0] if objective else main
    if terms:
        loss = loss + ft.history_aux * extra
    return Step(loss, n, main.detach(), terms=terms)


def next_freeze(model, ctx):
    from model.next_steps import freeze
    if ctx.settings.staged:
        ft = ctx.settings.finetune
        freeze(model, ctx.epoch <= ft.freeze_epochs)
        if ft.scheduler == "progressive" and ctx.epoch > ft.freeze_epochs:
            from model.next_steps import release_layers
            release_layers(model, ctx.epoch - ft.freeze_epochs)
    elif ctx.settings.finetune.freeze_epochs:
        for module in (model.mix, model.body):
            module.requires_grad_(ctx.epoch > ctx.settings.finetune.freeze_epochs)
            module.train(ctx.epoch > ctx.settings.finetune.freeze_epochs)
        model.mix.mask_embed.requires_grad_(False)
        model.mix.missing_embed.requires_grad_(False)


def last(x, present, *, dim):
    """最后一个在场期，全缺席返回零。"""
    from model.next_attention import last_valid
    return last_valid(x, present[..., 0] > .5)


def transfer(model, ctx):
    # 保留初始化时的下游头，不重采样。历史头在解冻后的辅助学习中按实际目标复用。
    aux = ctx.settings.finetune.history_aux
    if hasattr(model.pretext, "fresh"):
        model.pretext.value.load_state_dict(model.pretext.fresh)
        del model.pretext.fresh
        return model, dict(inherited=["mix", "body"], initialized=["readout", "head"],
                           reinitialized=["pretext.value"], ignored=["pretext.cell"])
    return model, dict(inherited=["mix", "body"] + (["pretext.value"] if aux else []),
                       initialized=["readout", "head"], reinitialized=[],
                       ignored=["pretext.cell"] + ([] if aux else ["pretext.value"]))


def fit_next(model, batches, ctx):
    return model.mix.fit(batches)


def history_totals():
    from model.next_steps import HistoryTotals
    return HistoryTotals()


def history_keys(cfg):
    keys = ("V1", "V2")
    if cfg.objective != "no_reconstruction":
        keys += ("C",)
    if cfg.objective in ("occurrence", "volume4", "events", "shift4"):
        keys += (cfg.objective,)
    return keys


def summary(cfg):
    if cfg.objective in ("events", "shift4", "group_mask", "block_mask", "occurrence", "volume4", "balanced", "period_mask", "no_reconstruction"):
        return dict(objective=cfg.objective, mask_probability=cfg.mask_ratio, sigma=.75,
                    weights={k: 1. if k in ("V1", "events") else .5 for k in history_keys(cfg)})
    if cfg.objective == "window":
        from model.next_history import WINDOW_WEIGHT
        return dict(objective=cfg.objective, mask_probability=cfg.mask_ratio, sigma=.75,
                    window="two_period_rank_excursions", window_weight=WINDOW_WEIGHT,
                    weights={"V1": 1., "V2": .5, "C": .5})
    if cfg.objective == "change":
        from model.next_history import CHANGE_WEIGHT
        return dict(objective=cfg.objective, mask_probability=cfg.mask_ratio, sigma=.75,
                    direction="rank_bin_brier", direction_weight=CHANGE_WEIGHT,
                    weights={"V1": 1., "V2": .5, "C": .5})
    return dict(mask_probability=cfg.mask_ratio, weights={"V1": 1., "V2": .5, "C": .5},
                **({"sigma": .75} if cfg.objective == "distribution" else {"objective": cfg.objective}))


def panel_parts(ctx):
    from model.panel_parts import PanelParts
    defaults = PanelParts()
    if getattr(ctx.settings.model, "pooling", None) == "last":
        return replace(defaults, pool=last)
    return defaults


def validate_schedule(model, pre, ft):
    if ft.scheduler in ("layerwise", "progressive"):
        from model.config import ConfigError
        if model.mode != "matched" or ft.body_lr_scale != 1 or ft.optimizer != "adamw":
            raise ConfigError("03 §5：逐层调度只支持匹配 NEXT、AdamW 和单位主干倍率")
        if ft.epochs - ft.freeze_epochs < (3 if ft.scheduler == "progressive" else 1):
            raise ConfigError("04 §4：微调剩余轮数不足以完成全部解冻")


def next_optimizer(model, ctx):
    from model.next_steps import optimizer as matched
    from model.pipeline import optimizer
    settings = ctx.settings
    cfg = settings.pretrain if ctx.stage == Stage.PRETRAIN else settings.finetune
    if ctx.stage == Stage.FINETUNE and cfg.scheduler in ("layerwise", "progressive"):
        from model.next_steps import layer_optimizer
        return layer_optimizer(model, cfg.lr, cfg.weight_decay)
    if settings.staged and cfg.optimizer == "adamw" and getattr(cfg, "body_lr_scale", 1.) == 1:
        return matched(model, cfg.lr, cfg.weight_decay)
    return optimizer(model, ctx)


def registry():
    from model.multiscale import multiscale
    base = AlgorithmSpec("baseline", 1, Baseline, routes=(("native-baseline", "baseline"),
                                                        ("native-combined", "combined")))
    nxt = AlgorithmSpec("next", 1, NextAligned, tuple(Stage), pretrain_schema=NextPretrain,
                        finetune_schema=NextAdaptation, validate=validate_schedule, factory=build_next, fit=fit_next,
                        optimizer=next_optimizer, pretrain_report=summary, inputs="numeric",
                        staged_layouts=("next_full", "next_sft_random"),
                        signal_keys=history_keys,
                        periods=(1, 64), fitted=("edges", "bin_count"), checkpoint_family="numeric-state-v1",
                        routes=(("native", "next"), ("native-matched", "matched")), matched_rate=True,
                        search_axes=("model.tokenizer", "model.backbone", "pretrain.objective",
                                     "pretrain.epochs", "finetune.lr", "finetune.scheduler", "finetune.history_aux",
                                     "finetune.freeze_epochs", "model.group_size", "model.width", "model.event_token",
                                     "finetune.body_lr_scale", "pretrain.scheduler", "pretrain.lr",
                                     "pretrain.batch_size", "finetune.batch_size", "finetune.adapter_rank"),
                        pretrain_step=history, behavior_probe=behavior, transfer=transfer, totals=history_totals, finetune_step=downstream, freeze=next_freeze)
    return AlgorithmRegistry((
        base, nxt,
        replace(base, name="focal_loss", objective="focal", routes=(("native-focal", "focal_loss"),)),
        replace(nxt, name="next_huber", recipient="next", history="huber", matched_rate=False, routes=(("native-huber", "next_huber"),)),
        replace(base, name="last_pool", pooling="last", routes=(("native-last", "last_pool"),)),
        replace(base, name="pwm_window", config_schema=Window, joint=True, routes=(),
                fixed_finetune=(("initialization", "random"), ("objective", "bce"), ("optimizer", "adamw"),
                                ("freeze_epochs", 0), ("body_lr_scale", 1.), ("history_aux", 0.)),
                window_axes=(("pwm_query_groups", "pwm_query", ("groups", "off", "mean")),
                             ("pwm_analog_follow", "pwm_analog", ("follow", "off", "rotated",
                                                                  "binary", "binary_rotated", "uniform")),
                             ("pwm_wait_empirical", "pwm_volume", ("wait_empirical", "total", "wait_geometric")))),
        multiscale(nxt),
    ))
