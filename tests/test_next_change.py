"""01 §8–9、04 §4。方向监督的分箱、遮蔽、配对、选择与反例。"""
from copy import deepcopy

import pytest
import torch

from model.next_history import HistoryHeads, change_score, change_term, _term
from model.next_fields import D, K
from rsi import inquiry, research, schema
from test_research_learning import ROOT, current, observation


def test_signed_bins_endpoints_and_padding():
    logits = torch.zeros(1, 1, 3, K, requires_grad=True)
    bins = torch.tensor([1, 2, 3])
    start = torch.tensor([[[1., 2., 1.]]], requires_grad=True)
    end = torch.tensor([[[0., 0., 3.]]], requires_grad=True)
    score = change_score(logits, start, end, bins)
    torch.testing.assert_close(score, torch.tensor([[[0., .5, 2/3]]]))
    score.sum().backward()
    assert start.grad is end.grad is None
    assert logits.grad[0,0,1,0] < 0 and logits.grad[0,0,2,2] < 0
    assert not logits.grad[..., 3:].any()
    assert not logits.grad[..., 0, :].any()


def test_masked_anchor_and_missing_transition():
    z = torch.randn(1, 2, 1, K, requires_grad=True)
    start = torch.tensor([[[0.], [2.]]])
    end = 2-start
    bins = torch.tensor([3])
    allowed = torch.tensor([[[True], [False]]])
    base, _ = _term(z, end, allowed, bins, "distribution")
    loss, n = change_term(z, start, end, allowed, allowed, bins)
    assert n == 1 and loss == base
    assert change_term(z, start.flip(1), end, allowed, allowed, bins)[0] == loss
    assert change_term(z, start, end, allowed, None, bins)[0] > loss
    loss.backward()
    assert not z.grad[:, 1].any()


@pytest.mark.parametrize("empty", [False, True])
def test_two_horizon_alignment_and_backward(empty):
    heads = HistoryHeads([[0, 1]])
    hidden = torch.randn(1, 4, 2, D, requires_grad=True)
    valid = torch.tensor([[True, False, True, True]]) & (not empty)
    u = torch.tensor([[[0., 1.], [1., 1.], [2., 0.], [1., 1.]]])
    mask = torch.zeros_like(u, dtype=torch.bool)
    mask[:, 2, 1] = not empty
    bins = torch.tensor([3, 2])
    loss, terms = heads(hidden, valid, u, mask, bins, "change")
    assert [int(n) for _, n in terms.values()] == ([0,0,0] if empty else [2,2,1])
    assert terms["C"][0] == heads(hidden,valid,u,mask,bins)[1]["C"][0]
    assert torch.equal(loss, heads(hidden, valid, u.index_fill(1, torch.tensor([1]), 0.), mask, bins, "change")[0])
    loss.backward()
    assert hidden.grad.isfinite().all() and not hidden.grad[:, 1].any()
    assert not hidden.grad[:, 3].any()
    assert bool(heads.value.output.weight.grad.abs().sum()) != empty
    assert bool(heads.cell.outputs[0].weight.grad.abs().sum()) != empty


def test_matched_negative_transfer_and_missing_evidence():
    def fill(row):
        value = {"candidate": .55, "ablation": .6, "random": .7, "untrained": .65}[row["arm"].split("-")[0]]
        row.update(val_auc=value, val_ap=value)
    report = observation(current(), configure=fill)
    assert report["primary"]["action"] == "pivot"
    assert inquiry.diagnosis(report)["reason"] == "matched_transfer_gap"
    for f in report["findings"]:
        if f["factor"] == "control_initialization":
            f["attributable"] = False
            break
    assert not inquiry.diagnosis(report)


def test_effective_search_and_random_control():
    doc = current()
    doc.update(factor="pretrain.objective", ablation={"pretrain":{"objective":"distribution"}},
               search={"pretrain.objective":["change","distribution"]})
    doc["recipe"]["pretrain"]["objective"] = "change"
    doc = research.register(doc, [])
    pair, nodes = research.design(doc)
    assert len(nodes)==9
    for task in doc["data"]["tasks"]:
        assert pair["candidate-"+task]["finetune"] == pair["ablation-"+task]["finetune"]
    assert research.compile_plan(ROOT, doc)["frozen"]["study"] == doc
    bad = deepcopy(doc)
    bad["recipe"]["pretrain"]["objective"] = "unknown"
    with pytest.raises(schema.Blocked):
        research.compile_plan(ROOT, research.register(bad, []))
