"""03 §1、§5。每次运行独立组合工厂和阶段。算法只处理匿名布局与张量。"""
from dataclasses import dataclass
import math
import time

import torch

from model.algorithm import Batch, RuntimeContext, Stage
from model.algorithm_config import legacy
from model.errors import TrainError
from model.supervised import supervised


@dataclass(frozen=True)
class Layout:
    columns: object
    fingerprint: str


def rate(schedule, epoch):
    if schedule.scheduler == "constant" or schedule.epochs == 1:
        return schedule.lr
    phase = math.pi * (epoch - 1) / (schedule.epochs - 1)
    return schedule.lr * (.55 + .45 * math.cos(phase))


def optimizer(model, ctx):
    s = ctx.settings
    cfg = s.pretrain if ctx.stage == Stage.PRETRAIN else s.finetune
    scale = getattr(cfg, "body_lr_scale", 1.)
    if s.staged and cfg.optimizer == "adamw" and scale == 1:
        from model.next_steps import optimizer as staged_optimizer
        return staged_optimizer(model, cfg.lr, cfg.weight_decay)
    cls = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}[cfg.optimizer]
    if scale == 1 and not s.staged:
        return cls(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    groups = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        decay = 0. if s.staged and (param.ndim == 1 or name.endswith("bias")) else cfg.weight_decay
        factor = scale if name.startswith("body.") else 1.
        groups.setdefault((factor, decay), []).append(param)
    if scale != 1 and not any(f == scale for f, _ in groups):
        raise TrainError("03 §5：差异学习率没有匹配到主干参数")
    return cls([dict(params=params, weight_decay=w, lr_scale=f) for (f, w), params in groups.items()], lr=cfg.lr)


class Pipeline:
    def __init__(self, model_cfg, train_cfg, settings=None):
        self.cfg = model_cfg
        self.train = train_cfg
        self.settings = settings or legacy(model_cfg, train_cfg)
        self.spec = self.settings.spec
        self.freeze_log = []

    @classmethod
    def resolve(cls, recipe):
        return cls(recipe.model, recipe.train, recipe.settings)

    def context(self, stage, epoch=0):
        if stage not in self.spec.stages:
            raise TrainError(f"03 §5：不支持阶段 {stage}")
        if stage == Stage.PRETRAIN and not self.settings.pretrain:
            raise TrainError("03 §5：预训练已关闭")
        return RuntimeContext(stage, self.settings, epoch)

    def build(self, columns, fingerprint, *, inference=False):
        from model.net import PanelNet
        stage = Stage.INFERENCE if inference else Stage.PRETRAIN if self.settings.pretrain else Stage.FINETUNE
        ctx = self.context(stage)
        factory = (self.spec.inference_factory if inference else None) or self.spec.factory
        if factory:
            model = factory(ctx, Layout(columns, fingerprint), self.cfg)
        else:
            model = PanelNet(self.cfg, fingerprint, plan=columns)
            if getattr(self.settings.model, "pooling", None) == "last":
                from model.catalog import last
                model.pool = last
        model.meta_fingerprint = fingerprint
        return model

    def features(self, batch, ctx):
        x = Batch.features(batch)
        if self.spec.transform:
            x = self.spec.transform(x, ctx)
        if x.label is not None:
            raise TrainError("01 §8：变换不得注入标签")
        return x

    def predict(self, model, batch):
        ctx = self.context(Stage.INFERENCE)
        x = self.features(batch, ctx)
        fn = self.spec.prediction_step
        logits = fn(model, x, ctx) if fn else model(x)
        if logits.shape != batch.pad_mask.shape:
            raise TrainError("02 §1：主任务须每用户一个分数")
        return logits

    def step(self, model, batch, epoch):
        ctx = self.context(Stage.FINETUNE, epoch)
        data = self.features(batch, ctx)._replace(label=batch.label)
        if self.spec.finetune_step:
            return self.spec.finetune_step(model, data, ctx)
        return supervised(model, data, ctx, self.train)

    def fit(self, model, readers, device):
        from model.loop import fit_normalizer, iter_tensor_batches
        if not self.spec.fit:
            return fit_normalizer(model, readers, device)
        stage = Stage.PRETRAIN if self.settings.pretrain else Stage.FINETUNE
        ctx = self.context(stage)
        batches = (self.features(b, ctx) for r in readers for b in iter_tensor_batches(r, torch.device("cpu")))
        return self.spec.fit(model, batches, ctx)

    def start(self, model, stage):
        ctx = self.context(stage)
        schedule = self.settings.pretrain if stage == Stage.PRETRAIN else self.settings.finetune
        if not self.settings.legacy:
            for module in model.modules():
                if isinstance(module, torch.nn.Dropout):
                    module.p = schedule.dropout
        return (self.spec.optimizer or optimizer)(model, ctx)

    def epoch(self, model, opt, stage, epoch):
        ctx = self.context(stage, epoch)
        model.train()
        schedule = self.settings.pretrain if stage == Stage.PRETRAIN else self.settings.finetune
        lr = (self.spec.scheduler or rate)(schedule, epoch)
        for group in opt.param_groups:
            group["lr"] = lr * group.get("lr_scale", 1.)
        if stage == Stage.FINETUNE:
            if self.spec.freeze:
                self.spec.freeze(model, ctx)
            elif schedule.freeze_epochs:
                for key in ("enc", "mix", "body"):
                    layer = getattr(model, key)
                    layer.train(epoch > schedule.freeze_epochs)
                    layer.requires_grad_(epoch > schedule.freeze_epochs)
            if epoch == 1 or epoch == schedule.freeze_epochs + 1 or self.spec.freeze:
                frozen = [name for name, value in model.named_parameters() if not value.requires_grad]
                if not self.freeze_log or self.freeze_log[-1]["parameters"] != frozen:
                    self.freeze_log.append(dict(epoch=epoch, parameters=frozen))
        return ctx

    def update(self, opt, step, ctx):
        if self.spec.update:
            self.spec.update(opt, step, ctx)
        else:
            step.loss.backward()
            opt.step()

    def pretrain(self, model, reader, device):
        """平台掌管读取、更新和实际步数。零有效单元的批次也不更新动量。"""
        from model.loop import iter_tensor_batches
        if reader.task or reader.split:
            raise TrainError("01 §8：预训练仅允许无标签特征流")
        opt = self.start(model, Stage.PRETRAIN)
        cfg = self.settings.pretrain
        rows = []
        for epoch in range(1, cfg.epochs + 1):
            started = time.perf_counter()
            ctx = self.epoch(model, opt, Stage.PRETRAIN, epoch)
            totals = self.spec.totals() if self.spec.totals else None
            updates = steps = mass = 0
            total = 0.
            for batch in iter_tensor_batches(reader, device):
                if batch.label is not None:
                    raise TrainError("01 §8：预训练批次含标签")
                steps += 1
                opt.zero_grad(set_to_none=True)
                step = self.spec.pretrain_step(model, self.features(batch, ctx), ctx)
                if totals:
                    totals.add(step.terms)
                else:
                    total += step.loss.item() * step.count
                    mass += step.count
                if not step.count:
                    continue
                self.update(opt, step, ctx)
                updates += 1
            if not updates or steps != math.ceil(reader.n_users / cfg.batch_size):
                raise TrainError("01 §8、03 §3：历史信号不足或未遍历完整人群")
            result = totals.summary() if totals else dict(loss=total/mass, steps=steps)
            if not math.isfinite(result["loss"]):
                raise TrainError("03 §3：预训练损失非有限")
            rows.append(dict(epoch=epoch, updates=updates, seconds=time.perf_counter()-started, **result))
        opt.zero_grad(set_to_none=True)
        return rows

    def transition(self, model):
        """同次预训练沿用对象；自定义工厂可在此显式映射主干，禁止接收业务目录。"""
        ctx = self.context(Stage.FINETUNE)
        if self.spec.transfer:
            return self.spec.transfer(model, ctx)
        return model, dict(inherited=[], reinitialized=[], ignored=[])

    def describe(self, model):
        from model.net import group_of
        groups = {}
        for name, p in model.named_parameters():
            key = group_of(name) or "custom"
            groups[key] = groups.get(key, 0) + p.numel()
        return dict(n_params=sum(groups.values()),
                    params_by_group=model.param_counts() if hasattr(model, "param_counts") else groups)

    def resources(self, model, batch_size):
        info = {}
        if hasattr(model, "memory_estimate"):
            info["column_tokens"] = model.memory_estimate(batch_size)
        if self.cfg.pwm != "off":
            info["pwm"] = model.body.cost(batch_size)
        return info

    def pretrain_description(self):
        cfg = self.settings.pretrain
        if not self.settings.staged:
            return dict(objective=cfg.objective)
        return dict(mask_probability=cfg.mask_ratio, weights={"V1": 1., "V2": .5, "C": .5},
                    **({"sigma": .75} if cfg.objective == "distribution" else {"objective": cfg.objective}))

    def layout_audit(self, model):
        return {"pwm_layout": model.mix.audit()} if self.cfg.pwm != "off" else {}
