"""01 §8–10、04 §2。逐期信息边界、分词和数值损失的反例。"""

from dataclasses import replace
import math

import pytest
import torch

from experiments.pwm.next_attention import INNER, RMSNorm, block_mask, last_valid, masked_softmax
from experiments.pwm.next_config import Event, Options, Panel, Task, groups_for
from experiments.pwm.next_full import Core, NextFull
from experiments.pwm.next_losses import distribution_loss, expected_rank, hl_gauss
from experiments.pwm.next_smoke import PANEL
from experiments.pwm.next_tokens import FieldTokenizer, ramps


@pytest.fixture(autouse=True, scope="module")
def _cpu():
    threads = torch.get_num_threads()
    with torch.random.fork_rng(devices=[]):
        torch.set_num_threads(1)
        yield
    torch.set_num_threads(threads)


@pytest.fixture()
def example():
    torch.manual_seed(17)
    core = Core(PANEL)
    core.tokenizer.set_stats(torch.linspace(0, 1, 33).repeat(5, 1), torch.full((5,), 32))
    x, e = torch.rand(3, 4, 5), torch.randint(2, (3, 4, 2)).float()
    mask = torch.tensor([[1, 1, 1, 1], [0, 1, 0, 1], [0, 0, 0, 0]])
    return NextFull(core).eval(), x, e, mask


def test_exact_layout_and_independent_heads(example):
    model, x, e, mask = example
    core, tok = model.core, model.core.tokenizer
    assert tok.groups == [[0, 2], [1, 4], [3]] and tok.slots == 5
    assert tok.perm.tolist() == [0, 2, 1, 4, 3]
    assert torch.equal(tok.perm[tok.inverse], torch.arange(5))
    modules = [tok, core.backbone, core.value_head, core.cell_head, model.readout, *model.heads, core.event_head]
    assert [sum(p.numel() for p in m.parameters()) for m in modules] == [
        42752, 4823680, 41888, 41120, 263168, 66049, 66049, 514]
    assert sum(p.numel() for p in model.parameters()) == 5345220
    assert len({id(m.attn.qkv.weight) for m in core.backbone.layers}) == 6 and INNER == 704
    assert not any(isinstance(m, torch.nn.modules.batchnorm._BatchNorm) for m in model.modules())
    assert not any(m.relative.count_nonzero() for m in (b.attn for b in core.backbone.layers))
    assert tok(x, e, mask).shape == (3, 4, 5, 256)
    out = core.encode(x, e, mask)
    assert out.hidden.flatten(1, 2).shape == (3, 20, 256)
    assert out.hidden.shape == (3, 4, 5, 256) and out.states.shape == (3, 4, 256)
    assert core.value_head(out.states, 1).shape == (3, 3, 5, 32)
    assert core.value_head(out.states, 2).shape == (3, 2, 5, 32)
    assert core.cell_head(out.hidden).shape == (3, 4, 5, 32)
    p, rep = model.predict(x, e, mask, representations="all")
    with torch.inference_mode():
        assert rep.shape == (3, 2, 256) and model.heads[0](rep[:, 0]).shape == (3, 1)
    assert p.shape == (3, 2) and not p.requires_grad
    assert rep[2].count_nonzero() == out.hidden[~out.valid].count_nonzero() == 0
    assert torch.equal(rep[:, 0], model.predict(x, e, mask, representations="first")[1])
    with torch.no_grad():
        for head in model.heads:
            head[-1].weight.zero_()
            head[-1].bias.fill_(1.0)
    torch.testing.assert_close(model.predict(x, e, mask), torch.ones(3, 2).sigmoid())


def test_block_causality_by_perturbation_and_gradient(example):
    model, x, e, mask = example
    x.requires_grad_()
    e.requires_grad_()
    encode = model.core.encode
    out = encode(x, e, mask)
    visible, distances = block_mask(out.valid, 5)
    assert visible.shape == (3, 1, 20, 20)
    assert visible[0, 0, :5, :5].all() and not visible[0, 0, :5, 5:].any()
    assert distances[19, 5] == 2 and distances[2, 4] == 0
    assert not visible[1, 0, :, 10:15].any()
    assert not visible[2].any()
    changed_x, changed_e = x.detach().clone(), e.detach().clone()
    changed_x[:, 2:] = torch.nan
    changed_e[:, 2:] = 1-changed_e[:, 2:]
    changed = encode(changed_x, changed_e, mask)
    torch.testing.assert_close(out.hidden[:, :2], changed.hidden[:, :2], rtol=0, atol=1e-6)
    assert not torch.equal(out.hidden[:, 2:], changed.hidden[:, 2:])
    out.states[0, 1, 0].backward()
    for g in (x.grad, e.grad):
        assert g[0, :2].abs().sum() > 0
        assert g[:, 2:].count_nonzero() == g[1:].count_nonzero() == 0
    changed_x[0], changed_e[0] = x.detach()[0], e.detach()[0]
    other = encode(changed_x, changed_e, 1-mask*(torch.arange(3)[:, None] > 0))
    torch.testing.assert_close(other.hidden[0], out.hidden[0], rtol=0, atol=1e-6)


def test_padding_empty_attention_and_physical_recency(example):
    model, x, e, mask = example
    mask[1, -1] = 0
    base = model.core.encode(x, e, mask)
    pad = lambda t: torch.cat((torch.zeros_like(t[:, :3]), t), dim=1)
    padded = model.core.encode(pad(x), pad(e), pad(mask))
    torch.testing.assert_close(base.hidden, padded.hidden[:, 3:], rtol=0, atol=1e-5)
    assert padded.hidden[:, :3].count_nonzero() == 0
    picked = last_valid(base.states, base.valid)
    assert torch.equal(picked[1], base.states[1, 1]) and not picked[2].any()
    tok = model.core.tokenizer
    torch.testing.assert_close(tok(x, e, mask)[1, 1, -1], tok.state+tok.slot_embed[-1]+tok.recency_embed[2])
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        scores = torch.randn(3, 8, 20, 20, dtype=dtype, requires_grad=True)
        visible, _ = block_mask(base.valid, 5)
        w = masked_softmax(scores, visible)
        assert not w[2].any() and not w[1, :, :5].any() and torch.isfinite(w).all()
        w.square().sum().backward()
        assert torch.isfinite(scores.grad).all()
        assert RMSNorm(20)(scores).dtype == dtype


@pytest.mark.parametrize("value", [0.0, -101.0, torch.inf, -torch.inf, torch.nan])
def test_smallest_history_and_no_events(value):
    panel = Panel(("x",), (), (Task("task"),), "month")
    x, mask = torch.full((1, 1, 1), value), torch.ones(1, 1)
    core = Core(panel)
    core.fit_stats(x, mask)
    net = NextFull(core)
    encoded = core.encode(x, None, mask)
    assert encoded.valid.item() == (value == 0)
    assert encoded.hidden.shape == (1, 1, 2, 256)
    assert core.value_head(encoded.states).shape == (1, 0, 1, 32)
    zero = core.pretrain_loss(x, None, mask, masked=torch.zeros_like(x, dtype=torch.bool))
    assert zero.loss.item() == 0 and not any(zero.counts.values())
    zero.loss.backward()
    task = net.sft_loss(x, x[:, :, :0], mask, torch.tensor([[-1]]))
    assert task.loss.item() == 0 and torch.isfinite(net.predict(x, None, mask)).all()
    task.loss.backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in net.parameters())


def test_order_group_limits_and_inverse_projection(example):
    assert groups_for(["x__a", "b", "x__z__d", "c"]) == [[0, 2], [1, 3]]
    assert groups_for([f"g__{i}" for i in range(33)]) == [list(range(32)), [32]]
    assert groups_for([f"{i}__x" for i in range(26)])[:3] == [[0, 1], [2, 3], [4]]
    wide = groups_for([f"{i}__{j}" for i in range(25) for j in range(32)])
    assert len(wide) == 24 and len(wide[0]) == 64
    model, x, e, mask = example
    head = model.core.cell_head
    with torch.no_grad():
        for indices, proj in zip(model.core.tokenizer.groups, head.outputs, strict=True):
            proj.weight.zero_()
            proj.bias.copy_(torch.tensor(indices).repeat_interleave(32))
    values = head(model.core.encode(x, e, mask).hidden)
    assert torch.equal(values, torch.arange(5)[:, None].expand_as(values))


def test_quantiles_exclude_ineligible_cells_and_fit_once():
    tok = FieldTokenizer(PANEL, Options(drop_columns=("b__y",)))
    x = torch.tensor([[[3., -101., 0., 1., 5.], [3., torch.nan, 0., 2., 6.],
                       [3., torch.inf, 1., 3., 7.], [10., 300., 1., 999., 8.]]])
    mask = torch.tensor([[1., 1., 1., 0.5]])
    with pytest.raises(ValueError, match="未校准"):
        tok(x, None, mask)
    tok.fit_stats(x, mask)
    assert tok.edges.dtype == torch.float32 and tok.bin_count.dtype == torch.int64
    assert tok.bin_count.tolist() == [1, 1, 16, 32, 1]
    assert tok.edges[0].tolist() == [3.]+[4.]*32
    assert tok.edges[1].tolist() == tok.edges[4].tolist() == [0.]+[1.]*32
    torch.testing.assert_close(tok.edges[3], torch.linspace(1, 3, 33))
    with pytest.raises(ValueError, match="重拟合"):
        tok.fit_stats(x, mask)


def test_ple_hand_example_extreme_range_and_degenerate_edges():
    count = torch.tensor([2])
    edges = torch.tensor([[0., 2.] + [6.]*31])
    x = torch.tensor([[[-1e35], [0.], [2.], [3.], [6.], [1e35]]])
    ratio = ramps(x, edges, count)
    assert ratio[0, 3, 0].tolist() == [1.0, 0.25]+[0.0]*30
    assert ratio.sum(-1).flatten().tolist() == [0., 0., 1., 1.25, 2., 2.]
    limit = torch.finfo(torch.float32).max
    extreme = torch.tensor([[[-limit, limit, -limit], [limit, limit, -limit]]])
    tok = FieldTokenizer(Panel(("x", "y", "z"), (), (Task("label"),)))
    tok.fit_stats(extreme, torch.ones(1, 2))
    value = tok.tokenize(extreme, None, torch.ones(1, 2))
    assert torch.isfinite(value.tokens).all() and torch.isfinite(value.u).all()
    ratio = ramps(x, torch.tensor([[-limit]+[limit]*32]), torch.tensor([1]))
    assert ratio[0, 1, 0, 0].item() == pytest.approx(0.5)
    for c in [0, 1, 3, 33]:
        with pytest.raises(ValueError, match="分位数|有效箱"):
            FieldTokenizer(Panel(("x",), (), (Task("label"),))).set_stats(edges, torch.tensor([c]))


def test_hl_gauss_truncation_and_numerics():
    count = torch.tensor([2, 1, 32])
    u = torch.tensor([[1.25, 0., 32.], [0., 1., 0.]])
    target = hl_gauss(u, count)
    torch.testing.assert_close(target.sum(-1), torch.ones_like(u))
    assert not target[:, 0, 2:].any() and not target[:, 1, 1:].any()
    cdf = lambda x: math.erf((x-1.25)/(math.sqrt(2)*0.75))
    assert target[0, 0, 0].item() == pytest.approx((cdf(1)-cdf(0))/(cdf(2)-cdf(0)), abs=1e-6)
    logits = torch.zeros(2, 3, 32)
    logits[:, 0, 2:] = 1e5
    logits.requires_grad_()
    loss, n = distribution_loss(logits, u, torch.ones_like(u, dtype=torch.bool), count)
    assert n == 6 and loss.item() == pytest.approx((math.log(2)+math.log(32))/3)
    loss.backward()
    assert not logits.grad[:, 0, 2:].any() and not logits.grad[:, 1, :].any()
    torch.testing.assert_close(expected_rank(logits, count), torch.full_like(u, 0.5))


def test_no_leakage_from_masked_value_or_unseen_cells(example):
    model, x, e, mask = example
    tok = model.core.tokenizer.train()
    masked = torch.zeros_like(x, dtype=torch.bool)
    masked[0, 2, 0] = True
    changed = x.clone()
    changed[masked] = 1.0
    original, perturbed = (tok.tokenize(a, e, mask, pretraining=True, masked=masked) for a in (x, changed))
    assert torch.equal(original.tokens, perturbed.tokens)
    assert torch.equal(original.valid, perturbed.valid)
    assert not torch.equal(original.u[masked], perturbed.u[masked])
    assert not tok.tokenize(x, e, mask).masked.any()
    masked[2, 1, 1] = True
    with pytest.raises(ValueError, match="固定遮蔽"):
        tok.tokenize(x, e, mask, pretraining=True, masked=masked)
    tok.eval()
    with pytest.raises(ValueError, match="固定遮蔽"):
        tok.tokenize(x, e, mask, pretraining=True, masked=torch.zeros_like(masked))
    always = FieldTokenizer(PANEL, Options(mask_prob=1.0))
    always.load_state_dict(tok.state_dict())
    x[0, 0, :3] = -101
    y = always.tokenize(x, e, mask, pretraining=True)
    assert torch.equal(y.masked, mask.bool()[..., None] & (x != -101))


def test_dropped_column_and_chunk_equivalence(example):
    _, x, e, mask = example
    options = Options(drop_columns=("a__y",))
    main = Core(PANEL, options)
    main.fit_stats(x, mask)
    net = NextFull(main).eval()
    alt = NextFull.initialize(main, options).eval()
    alt.load_state_dict(net.state_dict())
    changed = x.clone()
    changed[..., 2] = -torch.inf
    assert torch.equal(net.predict(x, e, mask), alt.predict(changed, e, mask))
    for values in (x, changed):
        enc = main.encode(values, e, mask)
        assert enc.missing[..., 2].all()
        assert main.pretrain_loss(values, e, mask).counts == dict(V1=12, V2=12, E1=6, C=0)
    assert torch.equal(main.pretrain_loss(x, e, mask).loss, main.pretrain_loss(changed, e, mask).loss)
    small = FieldTokenizer(PANEL, replace(options, chunk_size=1))
    small.load_state_dict(main.tokenizer.state_dict())
    torch.testing.assert_close(small(x, e, mask), main.tokenizer(x, e, mask), rtol=0, atol=1e-6)


def test_schema_and_event_rejections(example):
    model, x, e, mask = example
    with pytest.raises(ValueError, match="尚不可见"):
        Event("not_available_yet", True, 1)
    with pytest.raises(ValueError, match="重名"):
        replace(PANEL, tasks=(Task("play"),))
    with pytest.raises(ValueError, match="剔除列"):
        FieldTokenizer(PANEL, Options(drop_columns=("unknown",)))
    for invalid in (None, e[..., :1], torch.full_like(e, 2), torch.full_like(e, torch.nan)):
        with pytest.raises(ValueError, match="事件"):
            model.predict(x, invalid, mask)
    for t in (0, 65):
        with pytest.raises(ValueError, match="64"):
            model.predict(torch.zeros(1, t, 5), torch.zeros(1, t, 2), torch.zeros(1, t))
