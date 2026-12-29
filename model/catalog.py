"""03 §5。唯一的受版本控制的算法列表。导入目录和校验配方无需初始化设备。"""
from dataclasses import replace

from model.algorithm import AlgorithmRegistry, AlgorithmSpec, Stage, Step
from model.algorithm_config import (Baseline, Next, NextAligned, NextAlignedFinetune, NextContinuous,
                                    NextEmaFinetune, NextFinetune, NextInteraction, NextPretrain, NextReadoutFinetune,
                                    NextRegularizedFinetune, NextTrajectory, Window, aux_init_policy, aux_mode)


def build_next(ctx, layout, cfg):
    from model.net import NextNetwork
    model = NextNetwork(cfg, layout.fingerprint, plan=layout.columns,
                        depth=getattr(ctx.settings.model, "depth", 6),
                        readout=getattr(ctx.settings.finetune, "readout", "default"),
                        dim=getattr(ctx.settings.model, "width", 256),
                        group_size=getattr(ctx.settings.model, "group_size", 0),
                        event_token=getattr(ctx.settings.model, "event_token", False),
                        trajectory=getattr(ctx.settings.model, "trajectory", "off"),
                        absence_state=getattr(ctx.settings.model, "absence_state", "off"),
                        tokenizer=ctx.settings.model.tokenizer if not ctx.settings.legacy else "piecewise",
                        interaction=getattr(ctx.settings.model, "interaction", "off"))
    if not ctx.settings.legacy:
        model.mix.tokenizer = ctx.settings.model.tokenizer
    ft = ctx.settings.finetune
    mode = "distribution" if ctx.settings.legacy else aux_mode(ft)
    wants_events = (not ctx.settings.legacy) and mode in ("events", "both")
    if ctx.settings.pretrain:
        model.mix.mask_ratio = ctx.settings.pretrain.mask_ratio
        objective = ctx.settings.pretrain.objective
        model.mix.mask_unit = objective
        model.mix.period_mask = objective == "period_mask"
        if objective in ("occurrence", "volume4", "events", "events_no_reconstruction", "shift4", "decay4", "decay4_all"):
            from model.next_dynamics import Dynamics
            dyn_obj = ("events" if objective == "events_no_reconstruction"
                       else "decay4" if objective == "decay4_all" else objective)
            model.pretext.dynamics = Dynamics(model.mix.dim, dyn_obj)
        elif wants_events:
            from model.next_dynamics import Dynamics
            model.pretext.dynamics = Dynamics(model.mix.dim, "events")
        if objective == "decay4_all":
            from model.next_history import Trend4Head
            model.pretext.trend4 = Trend4Head(model.mix.width, model.mix.dim)
        if objective == "balanced":
            model.pretext.balance(model.mix.plan.numeric_group_ids)
    if not ctx.settings.legacy and mode != "none" and (
            ctx.settings.checkpoint or not ctx.settings.pretrain or hasattr(ft, "aux_init")):
        # 04 §4。按辅助目标准备历史数值与事件预测头；reinit 策略保留同种子初值，inherit 保留预训练权重。
        from model.next_history import HistoryHeads
        if not hasattr(model, "pretext"):
            model.pretext = HistoryHeads(model.mix.groups, model.mix.dim)
            model.mix.history = True
        if wants_events and not hasattr(model.pretext, "dynamics"):
            from model.next_dynamics import Dynamics
            model.pretext.dynamics = Dynamics(model.mix.dim, "events")
        if ctx.settings.pretrain and aux_init_policy(ft, ctx.settings.checkpoint) == "reinit":
            # 仅保留一次过渡用的初值，不注册第二个头，也不计入参数量或推理权重。
            fresh = {"value": {k: v.detach().cpu().clone()
                               for k, v in model.pretext.value.state_dict().items()}}
            if hasattr(model.pretext, "dynamics"):
                fresh["dynamics"] = {k: v.detach().cpu().clone()
                                     for k, v in model.pretext.dynamics.state_dict().items()}
            model.pretext.fresh = fresh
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
    from model.objectives import bce_aucm, focal, masked_bce
    ft = ctx.settings.finetune
    mode = aux_mode(ft)
    extra, terms, logits = forward(model, batch._replace(label=None), getattr(ctx.settings.model, "micro_batch", 0),
                                   auxiliary=ctx.epoch > ft.freeze_epochs and mode != "none",
                                   aux_objective=mode if mode != "none" else "distribution")
    main, n = masked_bce(logits, batch)
    objective = ctx.settings.spec.loss or (focal if ft.objective == "focal" else bce_aucm if ft.objective == "bce_aucm" else None)
    loss = objective(logits, batch)[0] if objective else main
    if terms:
        loss = loss + ft.history_aux * extra
    return Step(loss, n, main.detach(), terms=terms)


def next_freeze(model, ctx):
    from model.next_steps import freeze
    if ctx.settings.staged:
        ft = ctx.settings.finetune
        mode = "distribution" if ctx.settings.legacy and ft.history_aux else aux_mode(ft)
        freeze(model, ctx.epoch <= ft.freeze_epochs, aux=mode)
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
    # 保留初始化时的下游头，不重采样。历史辅助头按 aux_objective 与 aux_init 分别继承、重初始化或忽略。
    mode = aux_mode(ctx.settings.finetune)
    has_dyn = hasattr(model.pretext, "dynamics")
    use_value = mode in ("distribution", "both")
    use_events = mode in ("events", "both")
    inherited = ["mix", "body"]
    reinitialized = []
    ignored = ["pretext.cell"]
    if hasattr(model.pretext, "fresh"):
        fresh = model.pretext.fresh
        if use_value:
            model.pretext.value.load_state_dict(fresh["value"])
            reinitialized.append("pretext.value")
        else:
            ignored.append("pretext.value")
        if has_dyn:
            if use_events and "dynamics" in fresh:
                model.pretext.dynamics.load_state_dict(fresh["dynamics"])
                reinitialized.append("pretext.dynamics")
            else:
                ignored.append("pretext.dynamics")
        del model.pretext.fresh
    else:
        if use_value:
            inherited.append("pretext.value")
        else:
            ignored.append("pretext.value")
        if has_dyn:
            if use_events:
                inherited.append("pretext.dynamics")
            else:
                ignored.append("pretext.dynamics")
    if hasattr(model.pretext, "trend4"):
        ignored.append("pretext.trend4")
    return model, dict(inherited=inherited, initialized=["readout", "head"],
                       reinitialized=reinitialized, ignored=ignored)


def fit_next(model, batches, ctx):
    return model.mix.fit(batches)


def history_totals():
    from model.next_steps import HistoryTotals
    return HistoryTotals()


def history_keys(cfg):
    keys = ("V1", "V2")
    if cfg.objective not in ("no_reconstruction", "events_no_reconstruction"):
        keys += ("C",)
    if cfg.objective == "events_no_reconstruction":
        keys += ("events",)
    elif cfg.objective == "decay4_all":
        keys += ("decay4", "trend4")
    elif cfg.objective in ("occurrence", "volume4", "events", "shift4", "decay4"):
        keys += (cfg.objective,)
    return keys


def summary(cfg):
    if cfg.objective in ("events", "events_no_reconstruction", "shift4", "decay4", "decay4_all", "group_mask", "block_mask",
                         "occurrence", "volume4", "balanced", "period_mask", "no_reconstruction"):
        return dict(objective=cfg.objective, mask_probability=cfg.mask_ratio, sigma=.75,
                    weights={k: 1. if k in ("V1", "events", "decay4") else .5 for k in history_keys(cfg)})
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
    if ft.scheduler in ("layerwise", "progressive", "layerwise_cosine"):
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
    if ctx.stage == Stage.FINETUNE and cfg.scheduler in ("layerwise", "progressive", "layerwise_cosine"):
        from model.next_steps import layer_optimizer
        return layer_optimizer(model, cfg.lr, cfg.weight_decay)
    if settings.staged and cfg.optimizer == "adamw" and getattr(cfg, "body_lr_scale", 1.) == 1:
        return matched(model, cfg.lr, cfg.weight_decay)
    return optimizer(model, ctx)


def registry():
    from model.multiscale import multiscale
    base = AlgorithmSpec("baseline", 1, Baseline, routes=(("native-baseline", "baseline"),
                                                        ("native-combined", "combined")))
    nxt = AlgorithmSpec("next", 1, NextInteraction, tuple(Stage), pretrain_schema=NextPretrain,
                        finetune_schema=NextRegularizedFinetune, validate=validate_schedule, factory=build_next, fit=fit_next,
                        optimizer=next_optimizer, pretrain_report=summary, inputs="numeric",
                        staged_layouts=("next_full", "next_sft_random"),
                        signal_keys=history_keys,
                        periods=(1, 64), fitted=("edges", "bin_count"), checkpoint_family="numeric-state-v1",
                        routes=(("native", "next"), ("native-matched", "matched")), matched_rate=True,
                        search_axes=("model.tokenizer", "model.backbone", "pretrain.objective",
                                     "pretrain.epochs", "finetune.lr", "finetune.scheduler", "finetune.history_aux",
                                     "finetune.freeze_epochs", "model.group_size", "model.width", "model.event_token",
                                     "model.trajectory", "model.absence_state", "model.interaction",
                                     "finetune.body_lr_scale", "pretrain.scheduler", "pretrain.lr",
                                     "pretrain.batch_size", "finetune.batch_size",
                                     "finetune.aux_objective", "finetune.aux_init",
                                     "finetune.epochs", "finetune.weight_decay", "finetune.readout",
                                     "finetune.ema_samples", "finetune.drop_path", "finetune.objective"),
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
