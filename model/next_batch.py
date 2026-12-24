"""03 §3–4。按用户切片，重算激活。每个逻辑批只反向一次、只更新一次。"""
import torch
from torch.utils.checkpoint import checkpoint

from model.algorithm import Batch
from model.errors import TrainError


def slices(batch, size):
    if not size or size >= batch.batch_size:
        yield batch
        return
    for i in range(0, batch.batch_size, size):
        yield Batch(*(x[i:i+size] if x is not None else None for x in batch))


def combine(rows):
    """各头独立恢复分子与分母。不能按切片数平均，尤其是缺席多或尾批有补位时。"""
    combined = {}
    for key in rows[0]:
        values = [row[key] for row in rows]
        mass = sum(n for _, n in values)
        combined[key] = sum(v * n for v, n in values) / mass.clamp_min(1), mass
    return combined


def forward(model, batch, size, *, objective=None, auxiliary=False, aux_objective="distribution"):
    from model.next_steps import historical_forward, total_loss

    if batch.label is not None:
        raise TrainError("01 §8：预训练及骨干编码只能接收无标签视图")
    batch = Batch.features(batch)
    pre = objective is not None
    active = objective if pre else aux_objective

    def run(*tensors):
        part = Batch(*tensors)
        if not (pre or auxiliary):
            return None, model(part)
        _, terms, logits = historical_forward(model, part, pretrain=pre, objective=active)
        return terms, logits

    # 显式传入设备张量，让重算在原设备恢复遮蔽、dropout 随机流。无跨用户算子。
    pieces = []
    for part in slices(batch, size):
        if part is batch or not torch.is_grad_enabled():
            pieces.append(run(*part))
        else:
            pieces.append(checkpoint(run, *part, use_reentrant=False, preserve_rng_state=True))
    terms = None
    if pre or auxiliary:
        terms = pieces[0][0] if len(pieces) == 1 else combine([t for t, _ in pieces])
    logits = None if pre else torch.cat([x for _, x in pieces])
    return total_loss(terms) if terms else None, terms, logits


def estimate(model, batch, size):
    """FP32 训练规划值。包含权重、梯度、两份动量，另计注意力、前馈、分布头和整批输入。"""
    mix, body = model.mix, model.body
    b = min(size or batch, batch)
    p, s, d, f = mix.periods, mix.slots, mix.dim, mix.width
    parameters = sum(x.numel() for x in model.parameters())
    scores = body.cost(b)["score_bytes_per_layer"]
    hidden = b * p * s * (14*d + 4*body.layers[0].down.in_features) * 4
    heads = b * p * f * 32 * 4 * 16
    peak = 16*parameters + 4*batch*p*(f+1) + heads + len(body.layers)*(4*scores + hidden)
    return dict(logical_batch=batch, micro_batch=b, width=d, depth=len(body.layers), groups=len(mix.groups),
                slots=s, score_bytes_per_layer=scores, estimated_train_bytes=peak)


def preflight(model, batch, size):
    info = estimate(model, batch, size)
    device = next(model.parameters()).device
    if device.type == "npu":
        _, total = torch.npu.mem_get_info(device.index)
        if not total or info["estimated_train_bytes"] > .9 * total:
            raise TrainError(f"03 §4.1：NEXT 训练显存预估超限或容量未知，请减小 micro_batch，{info}")
    return info
