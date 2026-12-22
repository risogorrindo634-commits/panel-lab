"""03 §1、04 §2。next_full 合成 CPU 验收。只生成合成张量，不接收业务输入或输出正式判定。"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path

import torch

from experiments.pwm.next_attention import RMSNorm
from experiments.pwm.next_config import Event, Options, Panel, Task, check
from experiments.pwm.next_full import Core, NextFull
from experiments.pwm.next_io import load, save


PANEL = Panel(("a__x", "b__x", "a__y", "c", "b__y"),
              (Event("play", True, 0), Event("save", True, 0)), (Task("inactive"), Task("upgrade")))


@dataclass(frozen=True)
class Schedule:
    seed: int = 17
    users: int = 64
    train_users: int = 48
    periods: int = 4
    batch: int = 8
    pre_epochs: int = 2
    pre_lr: float = 3e-4
    sft_epochs: int = 2
    frozen_epochs: int = 1
    sft_lr: float = 1e-4
    weight_decay: float = 0.01


def sample(spec):
    """先按用户划分。窗口外一期的潜变量只用于构造两个监督标签。"""
    g = torch.Generator().manual_seed(spec.seed)
    users = torch.randperm(spec.users, generator=g)
    latent = torch.randn(spec.users, spec.periods+1, 2, generator=g)
    for t in range(1, spec.periods+1):
        latent[:, t] = 0.8*latent[:, t-1] + 0.6*latent[:, t]
    a, b = latent[:, :-1].unbind(-1)
    features = torch.stack((a, b, a-b, a*b, b.square()), dim=-1)
    X = features + 0.15*torch.randn(features.shape, generator=g)
    E = (latent[:, :-1] > 0).float()
    mask = torch.ones(spec.users, spec.periods, dtype=torch.bool)
    Y = torch.stack((latent[:, -1, 0] < 0, latent[:, -1, 1] > 0), dim=-1).float()

    def split(indices):
        return tuple(v[indices] for v in (X, E, mask, Y))

    return split(users[:spec.train_users]), split(users[spec.train_users:])


def optimizer(model, lr, decay):
    # 包含冻结参数，解冻后保留原任务头的动量。期距是按头学习的加法偏置。
    excluded = {id(p) for layer in model.modules() if isinstance(layer, RMSNorm) for p in layer.parameters()}
    groups = {True: [], False: []}
    for key, param in model.named_parameters():
        groups[id(param) in excluded or key.endswith((".bias", ".relative"))].append(param)
    return torch.optim.AdamW([{"params": groups[False], "weight_decay": decay},
                              {"params": groups[True], "weight_decay": 0.0}], lr=lr)


def _step(loss):
    return dict(loss=loss.loss.item(), means={k: v.item() for k, v in loss.terms.items()}, counts=loss.counts)


def _has_gradient(module):
    return any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in module.parameters())


def _stage(model, train, valid, spec):
    pre = isinstance(model, Core)
    fun = model.pretrain_loss if pre else model.sft_loss
    opt = optimizer(model, spec.pre_lr if pre else spec.sft_lr, spec.weight_decay)
    generator = torch.Generator().manual_seed(spec.seed + int(not pre))
    records = []
    heads = ({"value": model.value_head, "event": model.event_head, "cell": model.cell_head} if pre
             else {"readout": model.readout, **{t.name: h for t, h in zip(PANEL.tasks, model.heads, strict=True)}})
    for i in range(spec.pre_epochs if pre else spec.sft_epochs):
        frozen = not pre and i < spec.frozen_epochs
        model.train()
        if not pre:
            model.freeze_core(frozen)
        core = model if pre else model.core
        probe = core.backbone.layers[0].attn.qkv.weight
        before = probe.detach().clone()
        steps = []
        gradients = {k: False for k in heads}
        for ids in torch.randperm(spec.train_users, generator=generator).split(spec.batch):
            batch = [v[ids] for v in train[:3 if pre else 4]]
            opt.zero_grad(set_to_none=True)
            result = fun(*batch)
            result.loss.backward()
            check(all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()), "出现非有限梯度")
            if frozen:
                check(all(p.grad is None for p in core.parameters()), "冻结时核心仍有梯度")
            for name, head in heads.items():
                gradients[name] |= _has_gradient(head)
            opt.step()
            steps.append(_step(result))
        changed = not torch.equal(before, probe)
        check(changed != frozen, "冻结或解冻后骨干更新状态不符")
        model.eval()
        with torch.inference_mode():
            metrics = _step(fun(*valid[:3 if pre else 4]))
        records.append(dict(epoch=i+1, frozen=frozen, backbone_updated=changed, gradients=gradients,
                            batches=steps, train_step_mean=sum(s["loss"] for s in steps)/len(steps),
                            validation=metrics))
    return records


def smoke(options: Options, out: Path, *, shared_core: Path | None = None):
    """只在同批合成反例中复用基线预训练，随机对照从同一统计量开始。"""
    spec = Schedule()
    torch.set_num_threads(1)
    torch.manual_seed(spec.seed)
    train, valid = sample(spec)
    out.mkdir(parents=True, exist_ok=False)
    if shared_core is None:
        core = Core(PANEL, options)
        core.fit_stats(train[0], train[2])
        pre = _stage(core, train, valid, spec) if options.init != "random" else []
        save(core, out / "pretrain")
        trained = load(out / "pretrain", PANEL, options, stage="pretrain")
    else:
        pre = []
        trained = load(shared_core, PANEL, Options(), stage="pretrain")
        # 防止使用其他人群的统计量，尤其是悄悄改了合成划分的对照。
        check_spec = Core(PANEL)
        check_spec.fit_stats(train[0], train[2])
        check(torch.equal(check_spec.tokenizer.edges, trained.tokenizer.edges) and
              torch.equal(check_spec.tokenizer.bin_count, trained.tokenizer.bin_count), "合成统计边界不符")
    # 单独重置微调阶段的随机流，便于做相同头初始化和批次顺序的对照。
    torch.manual_seed(spec.seed + 1)
    model = NextFull.initialize(trained, options)
    sft = _stage(model, train, valid, spec)
    save(model, out / "sft")
    restored = load(out / "sft", PANEL, options, stage="sft")
    error = (model.predict(*valid[:3])-restored.predict(*valid[:3])).abs().max().item()
    check(error <= 1e-6, "重载前后概率差超过 1e-6")
    report = dict(synthetic=True, device="cpu", dtype="float32", threads=1, optimizer="AdamW",
                  schedule=asdict(spec), config=options.document(), panel=asdict(PANEL),
                  initialization="statistics" if options.init == "random" else ("shared" if shared_core else "pretrained"),
                  torch=str(torch.__version__), total_parameters=sum(p.numel() for p in model.parameters()),
                  pretrain=pre, sft=sft, max_reload_error=error)
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+"\n",
                                    encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = smoke(Options.load(args.config), args.out)
    for key, stage in (("pretrain", "预训练"), ("sft", "微调")):
        for row in report[key]:
            print(f"{stage} {row['epoch']}  批均值 {row['train_step_mean']:.7f}  验证 {row['validation']['loss']:.7f}"
                  f"  骨干更新 {row['backbone_updated']}  验证分母 {row['validation']['counts']}")
    print(f"合成验收  总参数 {report['total_parameters']}  最大重载误差 {report['max_reload_error']:.3g}")


if __name__ == "__main__":
    main()
