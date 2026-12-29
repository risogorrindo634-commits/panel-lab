"""05 §2。二分类主任务的张量损失。补位与未知标签不计入分母。"""
from __future__ import annotations

import math

import torch
from torch import nn

def usable_mask(batch) -> torch.Tensor:
    """(B,) 0/1：这条样本该不该贡献梯度。

    两件事一起掩：补位行（`pad_mask = 0`）和标签未知（01 §8 规则 3，不在该任务人群内）。
    这里只检查主任务。辅助任务是否已经发布由各锚点的读取器逐一决定。
    """
    if batch.label is None:
        return torch.zeros_like(batch.pad_mask)
    label = batch.label[:, 0] if batch.label.ndim == 2 else batch.label
    known = torch.isfinite(label).float()
    return batch.pad_mask * known


def masked_bce(logit: torch.Tensor, batch) -> tuple[torch.Tensor, float]:
    """按 `usable` 掩码的 BCE。返回 (loss, 参与的样本数)。

    一批里一个样本都用不上时返回 0 和 0：这一批不贡献梯度，但也不该让 loss 变成 nan。
    """
    mask = usable_mask(batch)
    n = float(mask.sum().item())
    if n <= 0:
        return logit.sum() * 0.0, 0.0
    target = batch.label[:, 0] if batch.label.ndim == 2 else batch.label
    label = torch.nan_to_num(target, nan=0.0)
    per_sample = nn.functional.binary_cross_entropy_with_logits(logit, label, reduction="none")
    return (per_sample * mask).sum() / n, n


def focal(logit, batch):
    """仅调整难例权重，沿用 BCE 的分母。"""
    mask = usable_mask(batch)
    n = float(mask.sum().item())
    if not n:
        return logit.sum() * 0., 0.
    target = batch.label[:, 0] if batch.label.ndim == 2 else batch.label
    bce = nn.functional.binary_cross_entropy_with_logits(logit, torch.nan_to_num(target), reduction="none")
    return ((1 - torch.exp(-bce)).square() * bce * mask).sum() / n, n


_AUCM_THRESHOLDS = (0.15, 0.30, 0.50, 0.70)
_AUCM_WEIGHT = 0.25


def bce_aucm(logit, batch):
    """03 §3、04 §2：BCE 与逐样本可分解多阈值排序边界复合损失。

    完全逐用户可加，无跨用户耦合，保证 micro_batch 切片与整批梯度严格等价；
    在保持概率校准的同时直接拉大 ROC-AUC 与高阈值 PR-AUC（AP）的排序边界。
    """
    mask = usable_mask(batch)
    n = float(mask.sum().item())
    if not n:
        return logit.sum() * 0., 0.
    target = batch.label[:, 0] if batch.label.ndim == 2 else batch.label
    label = torch.nan_to_num(target, nan=0.0)
    bce = nn.functional.binary_cross_entropy_with_logits(logit, label, reduction="none")
    rank = torch.zeros_like(bce)
    for c in _AUCM_THRESHOLDS:
        offset = math.log(c / (1.0 - c))
        margin = logit - offset
        pos_pen = (1.0 - c) * nn.functional.softplus(0.5 - margin)
        neg_pen = c * nn.functional.softplus(0.5 + margin)
        rank = rank + torch.where(label > 0.5, pos_pen, neg_pen)
    per_sample = bce + _AUCM_WEIGHT * (rank / len(_AUCM_THRESHOLDS))
    return (per_sample * mask).sum() / n, n
