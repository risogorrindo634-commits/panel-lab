"""01 §8、04 §2。只在同一观测窗口内部做前移和遮蔽重建，不让未来标签进入编码。"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.nn import functional as F

from model.next_history import MaskedCellHead, ValueHead, cell_loss, expected_rank, hl_gauss
from experiments.pwm.next_config import check


@dataclass
class Loss:
    loss: torch.Tensor
    terms: dict[str, torch.Tensor]
    counts: dict[str, int]


def _mean(values, eligible):
    n = int(eligible.sum().item())
    return values.float().masked_fill(~eligible, 0.0).sum() / max(1, n), n


def distribution_loss(logits, u, eligible, count):
    return _mean(cell_loss(logits, u, count), eligible)


def auxiliary(core, output, E, *, mcm):
    """按实际参与单元分别归一化。跨一期缺席的两步预测仍保留。"""
    states, valid = output.states, output.valid
    zero = states.float().sum() * 0
    terms = {k: zero for k in ("V1", "V2", "E1", "C")}
    counts = {k: 0 for k in terms}
    count = core.tokenizer.bin_count
    for h in (1, 2):
        if states.size(1) <= h:
            continue
        allowed = (valid[:, :-h] & valid[:, h:])[..., None] & ~output.missing[:, h:]
        name = f"V{h}"
        terms[name], counts[name] = distribution_loss(core.value_head(states, h), output.u[:, h:], allowed, count)

    events = core.panel.events
    binary = [i for i, e in enumerate(events) if e.binary]
    if binary and states.size(1) > 1:
        z = core.event_head(states[:, :-1])[..., binary].float()
        y = E[:, 1:, binary].detach().float()
        pos = z.new_tensor([events[j].pos_weight for j in binary])
        scale = z.new_tensor([events[j].label_weight for j in binary])
        aligned = (valid[:, :-1] & valid[:, 1:])[..., None].expand_as(z)
        value = F.binary_cross_entropy_with_logits(z, y, reduction="none", pos_weight=pos)
        terms["E1"], counts["E1"] = _mean(value * scale, aligned)

    if mcm and output.masked.any():
        terms["C"], counts["C"] = distribution_loss(
            core.cell_head(output.hidden), output.u, output.masked, count)
    total = terms["V1"] + 0.5*terms["V2"] + terms["E1"] + core.options.mcm_weight*terms["C"]
    return Loss(total, terms, counts)


def supervision(logits, Y, tasks, length):
    """04 §2。取物理末期标签，不随用户最后一个有效特征期前移。"""
    shape = logits.shape
    check(Y.device == logits.device and not Y.is_complex() and
          (Y.shape == shape or Y.shape == (shape[0], length, shape[1])), "监督标签形状或设备不符")
    check(((Y == 0) | (Y == 1) | (Y == -1)).all(), "监督标签只能为 0、1 或 -1")
    labels = (Y[:, -1] if Y.ndim == 3 else Y).detach().float()
    terms, counts = {}, {}
    total = logits.float().sum()*0
    for j, task in enumerate(tasks):
        z = logits[:, j].float()
        known = labels[:, j] != -1
        y = labels[:, j].masked_fill(~known, 0.0)
        w0, w1 = task.weights
        if task.focal:
            # 直接计算错误类别概率，避免高置信度样本的相消。
            wrong = torch.sigmoid(torch.where(y.bool(), -z, z))
            loss = F.binary_cross_entropy_with_logits(z, y, reduction="none")
            loss = loss * wrong.square() * (w1*y + w0*(1-y))
        else:
            loss = F.binary_cross_entropy_with_logits(z, y, pos_weight=z.new_tensor(w1), reduction="none")
        key = "task." + task.name
        terms[key], counts[key] = _mean(loss, known)
        total = total + task.mission_weight * terms[key]
    return Loss(total / sum(t.mission_weight for t in tasks), terms, counts)
