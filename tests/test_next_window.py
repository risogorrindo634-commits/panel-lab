"""01 §8–9、04 §4。多期变化目标的对齐与迁移反例。"""
from copy import deepcopy

import pytest
import torch

from model.next_fields import D, K
from model.next_history import HistoryHeads, window_score
from rsi import inquiry


def test_excursions_do_not_cancel_and_cannot_read_future_states():
    # 两个历史格都在中箱。未来一降一升，均值不变，但两侧偏离各为 1/6。
    u = torch.tensor([[[1.], [1.], [0.], [3.]]], requires_grad=True)
    valid = torch.ones(1, 4, dtype=torch.bool)
    bins = torch.tensor([3])
    z = torch.full((1, 3, 1, K), -100.)
    z[..., 1] = 0
    two = z[:, :-1].clone()
    loss = window_score(z, two, u, valid, None, bins)
    torch.testing.assert_close(loss, torch.full((1, 1, 1), 2/36))
    # t=1 的两个分布一起命中。t=2 的一步预测不参与。
    z[:, 1, :, 0], z[:, 1, :, 1] = 0, -100
    two[:, 1, :, 2], two[:, 1, :, 1] = 0, -100
    z[:, 2] = 100.
    assert window_score(z, two, u, valid, None, bins).max() < 1e-12


def test_gaps_masks_and_padding_in_window():
    valid = torch.ones(1, 4, dtype=torch.bool)
    u = torch.zeros(1, 4, 2, requires_grad=True)
    z = torch.zeros(1, 3, 2, K, requires_grad=True)
    bins = torch.tensor([1, 3])
    for t in range(4):
        mask = torch.zeros_like(u, dtype=torch.bool)
        mask[:, t] = True
        def score(present):
            return window_score(z, z[:, :-1], u, present, mask, bins)
        assert not score(valid & ~mask[..., 0]).any()
        value = score(valid)
        assert not value[..., 0].any() and bool(value[..., 1].item()) == (t >= 2)
    value.sum().backward()
    assert u.grad is None and z.grad.isfinite().all() and not z.grad[..., 3:].any()
    assert not z.grad[:, (0, 2)].any() and z.grad[:, 1].abs().sum() > 0


@pytest.mark.parametrize("length", [1, 2, 3, 4, 6])
def test_window_keeps_base_and_denominators(length):
    heads = HistoryHeads([[0]])
    h = torch.randn(2, length, 2, D, requires_grad=True)
    valid = torch.ones(2, length, dtype=torch.bool)
    valid[1] = False
    args = (h, valid, torch.zeros(2, length, 1), torch.zeros(2, length, 1, dtype=torch.bool), torch.tensor([3]))
    base, ref = heads(*args)
    loss, terms = heads(*args, objective="window")
    assert terms["V2"][1] == ref["V2"][1] == max(0, length - 2)
    assert terms["V1"] == ref["V1"] and terms["C"] == ref["C"]
    assert (loss > base) if length >= 4 else (loss == base)
    loss.backward()
    assert h.grad.isfinite().all() and not h.grad[1].any()


def test_transfer_gap_requires_an_attributable_paired_signal():
    doc = dict(primary=dict(rule=dict(tasks=["a"]), metric="val_auc", action="pivot"),
               study=dict(factor="model.backbone"), evidence="a"*64, missing=[], unmatched=[],
               findings=[dict(task="a", factor="model.backbone", attributable=True,
                              val_auc=dict(direction="positive")),
                         dict(task="a", factor="initialization", attributable=True, comparison=["candidate-a"],
                              val_auc=dict(mean=.01), val_ap=dict(mean=-.02))])
    assert inquiry.diagnosis(doc)["ap_gap"] == ["a"]
    for patch in [dict(attributable=False), dict(val_ap=dict(mean=.01))]:
        other = deepcopy(doc)
        other["findings"][1].update(patch)
        assert inquiry.diagnosis(other) is None
    assert inquiry.diagnosis(dict(doc, missing=["a"])) is None
