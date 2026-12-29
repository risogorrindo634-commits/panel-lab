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
    if schedule.scheduler in ("constant", "layerwise", "progressive") or schedule.epochs == 1:
        return schedule.lr
    if schedule.scheduler == "warmup_hold_decay":
        # 04 §4。以完整轮为单位，前 20% 线性预热，保持至 60%，余弦衰减至十分之一。
        warm = max(1, math.ceil(.2 * schedule.epochs))
        hold = min(schedule.epochs - 1, math.ceil(.6 * schedule.epochs))
        if epoch <= hold:
            return schedule.lr * min(1., epoch / warm)
        phase = math.pi * (epoch - hold) / (schedule.epochs - hold)
        return schedule.lr * (.55 + .45 * math.cos(phase))
    phase = math.pi * (epoch - 1) / (schedule.epochs - 1)
    return schedule.lr * (.55 + .45 * math.cos(phase))


def optimizer(model, ctx):
    s = ctx.settings
    cfg = s.pretrain if ctx.stage == Stage.PRETRAIN else s.finetune
    scale = getattr(cfg, "body_lr_scale", 1.)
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
            from model.catalog import panel_parts
            from model.panel_parts import PanelParts
            parts = (self.spec.panel_parts or panel_parts)(ctx)
            if not isinstance(parts, PanelParts):
                raise TrainError("03 §5：基线构造器须返回完整的面板部件")
            model = PanelNet(self.cfg, fingerprint, plan=columns, parts=parts)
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
        size = getattr(self.settings.model, "micro_batch", 0)
        if size:
            from model.next_batch import slices
            logits = torch.cat([model(part) for part in slices(x, size)])
        else:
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
            dp = getattr(schedule, "drop_path", 0.0) if stage == Stage.FINETUNE else 0.0
            if hasattr(model, "body") and hasattr(model.body, "layers"):
                depth = len(model.body.layers)
                for idx, layer in enumerate(model.body.layers):
                    if hasattr(layer, "drop_path"):
                        layer.drop_path.drop_prob = dp * (idx / max(1, depth - 1)) if depth > 1 else dp
        if hasattr(self.settings.model, "micro_batch"):
            from model.next_batch import preflight
            preflight(model, schedule.batch_size, self.settings.model.micro_batch)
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

    @torch.no_grad()
    def probe(self, model, reader, device):
        """04 §4：仅在历史学习结束后诊断，不更新参数、拟合状态或选择轮次。"""
        from model.loop import iter_tensor_batches
        ctx = self.context(Stage.PRETRAIN)
        totals = self.spec.totals()
        model.eval()
        for batch in iter_tensor_batches(reader, device):
            from model.next_batch import slices
            for part in slices(self.features(batch, ctx), getattr(self.settings.model, "micro_batch", 0)):
                totals.add(self.spec.behavior_probe(model, part, ctx))
        summary = totals.summary()
        return dict(counts=summary["counts"], losses={k: v if summary["counts"][k] else None
                    for k, v in summary["losses"].items()}, users=reader.n_users)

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
        if hasattr(model, "component_cost"):
            info.update(model.component_cost(batch_size))
        if hasattr(self.settings.model, "micro_batch"):
            from model.next_batch import estimate
            info["next_batches"] = {
                stage: estimate(model, cfg.batch_size, self.settings.model.micro_batch)
                for stage, cfg in (("pretrain", self.settings.pretrain), ("finetune", self.settings.finetune))
                if cfg is not None}
        return info

    def signals(self, epochs):
        """04 §4。保留空目标，整轮无有效信号的机制不得获得成败归因。"""
        required = self.spec.signal_keys(self.settings.pretrain)
        counts = {key: sum(row["counts"][key] for row in epochs) for key in epochs[0]["counts"]}
        if not required or not set(required) <= counts.keys():
            raise TrainError("04 §4：登记的自监督目标缺少有效数")
        return dict(required=list(required), counts=counts,
                    missing=[k for k in required if not counts[k]])

    def pretrain_description(self):
        cfg = self.settings.pretrain
        if self.spec.pretrain_report:
            return self.spec.pretrain_report(cfg)
        return dict(objective=cfg.objective)

    def layout_audit(self, model):
        return model.layout_audit() if hasattr(model, "layout_audit") else {}
