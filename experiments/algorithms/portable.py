"""05 §2。独立训练器。把清单中的核心文件复制到空 model 包后可单独执行。"""
import json
from typing import NamedTuple

import torch

from model.next_core import NextCore, NumericMixer
from model.next_steps import historical_forward, optimizer, freeze
from model.objectives import masked_bce


class ExternalBatch(NamedTuple):
    numeric: torch.Tensor
    present: torch.Tensor
    pad_mask: torch.Tensor
    label: torch.Tensor | None = None


def inputs():
    # 原列顺序 c、a、b。第二人中间缺席，第三人无可见期，第四人补位。零值与 -101 均有效。
    values = torch.arange(48, dtype=torch.float32).reshape(4, 4, 3) - 5
    values[0, 2] = 0
    values[1, 0, 1] = -101
    present = torch.tensor([[1., 1., 1., 1.], [1., 0., 1., 1.], [0., 0., 0., 0.], [1., 1., 1., 1.]])
    return ExternalBatch(values, present[..., None], torch.tensor([1., 1., 1., 0.]))


def build(attention="joint", tokenizer="piecewise"):
    mixer = NumericMixer([0, 1, 0], 4, [1, 2, 0], [slice(0, 3)], attention, True)
    mixer.tokenizer = tokenizer
    return NextCore(mixer)


def vector(t):
    return t.detach().flatten()[:12].tolist()


def exercise(factory=build, flow=None, *, horizon=None):
    """相同初值、样本、阶段随机种子与更新。平台侧走实际步骤，外部侧只调用核心。"""
    torch.set_num_threads(1)
    torch.manual_seed(17)
    model = factory()
    x = inputs()
    if flow:
        from model.algorithm import Batch
        x = Batch(x.numeric, None, None, None, x.present, None, None, x.pad_mask)
    model.mix.fit([x])
    model.train()
    torch.manual_seed(23)
    tokens, valid, coords, mask = model.mix.encode(x, supervise=True, mask=True)
    hidden = model.body(tokens, valid)
    result = dict(initial=vector(model.head[0].weight), edges=vector(model.mix.edges),
                  coords=coords.tolist(), valid=valid.tolist(), mask=mask.tolist(),
                  token=vector(tokens), hidden=vector(hidden))
    torch.manual_seed(23)
    if flow:
        from model.algorithm import Stage
        opt = flow.start(model, Stage.PRETRAIN)
        ctx = flow.epoch(model, opt, Stage.PRETRAIN, 1)
        step = flow.spec.pretrain_step(model, flow.features(x, ctx), ctx)
        loss, terms = step.loss, step.terms
    else:
        opt = optimizer(model, .0003, .0001)
        if horizon:
            from model.multiscale_core import objective
            loss, terms = objective(model, x, horizon, "distribution")
        else:
            loss, terms, _ = historical_forward(model, x, pretrain=True)
    result.update(pretrain=loss.item(), components={k: [v.item(), n.item()] for k, (v, n) in terms.items()})
    loss.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    result["update"] = vector(model.body.layers[0].attn.qkv.weight)
    if flow:
        model, _ = flow.transition(model)
        opt = flow.start(model, Stage.FINETUNE)
    else:
        opt = optimizer(model, .0001, .0001)
    target = torch.tensor([1., 0., float("nan"), 1.])
    result["epochs"] = []
    for epoch in (1, 2):
        if flow:
            flow.epoch(model, opt, Stage.FINETUNE, epoch)
        else:
            model.train()
            freeze(model, epoch == 1)
        before = model.body.layers[0].attn.qkv.weight.detach().clone()
        torch.manual_seed(40+epoch)
        logits = model(x)
        torch.manual_seed(40+epoch)
        if flow:
            step = flow.step(model, x._replace(label=target), epoch)
            loss, count = step.loss, step.count
        else:
            loss, count = masked_bce(logits, x._replace(label=target))
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        changed = not torch.equal(before, model.body.layers[0].attn.qkv.weight)
        result["epochs"].append(dict(logits=vector(logits), loss=loss.item(), count=count,
                                     changed=changed, head=vector(model.head[0].weight)))
    restored = factory()
    restored.load_state_dict(model.state_dict(), strict=True)
    restored.eval()
    with torch.no_grad():
        score = flow.predict(restored, x) if flow else restored(x)
        result["scores"] = vector(score.sigmoid()[:3])
    return result


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--multiscale", action="store_true")
    args = parser.parse_args()
    result = exercise(lambda: build("factored", "sqrt"), horizon=3) if args.multiscale else exercise()
    print(json.dumps(result, allow_nan=False, indent=2))
