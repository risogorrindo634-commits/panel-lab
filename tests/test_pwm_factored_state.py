"""01 §8、04 §2。只传过去状态的注意力要与受限的联合注意力逐项一致。"""
from dataclasses import replace

import pytest
import torch

from model import next_attention as attn
from experiments.pwm.next_config import Options
from experiments.pwm.next_full import Core, NextFull
from experiments.pwm.next_io import load, save
from experiments.pwm.next_smoke import PANEL


@pytest.fixture(autouse=True, scope="module")
def _threads():
    n = torch.get_num_threads()
    with torch.random.fork_rng(devices=[]):
        torch.set_num_threads(1)
        yield
    torch.set_num_threads(n)


def _reference(valid, slots, mask=attn.block_mask):
    visible, lag = mask(valid, slots)
    # 独立地在原有完整注意力图上删除历史字段、事件键。保留各个过去期的末槽。
    state = torch.arange(lag.size(1)) % slots == slots - 1
    return visible & ((lag == 0) | state), lag


@pytest.mark.parametrize("periods,slots", [(1, 2), (4, 5), (9, 7)])
def test_compressed_scores_match_restricted_joint_and_gradients(periods, slots, monkeypatch):
    torch.manual_seed(17)
    valid = torch.ones(3, periods, dtype=torch.bool)
    valid[1, ::2] = False
    valid[2] = False
    source = torch.randn(3, periods, slots, 256)
    probe = torch.randn_like(source)
    full = attn.Backbone().eval()
    compact = attn.Backbone("factored").eval()
    with torch.no_grad():
        for block in full.layers:
            block.attn.relative.normal_(std=0.2)
    compact.load_state_dict(full.state_dict())
    target = source.clone().requires_grad_()
    with monkeypatch.context() as patch:
        patch.setattr(attn, "block_mask", _reference)
        expected = full(target, valid)
    (expected*probe).sum().backward()

    widths = []
    orig = attn.masked_softmax

    def audited(scores, visible):
        widths.append(scores.shape)
        return orig(scores, visible)

    monkeypatch.setattr(attn, "masked_softmax", audited)
    monkeypatch.setattr(attn, "block_mask", lambda *_: pytest.fail("04 §2：分解注意力构造了全量联合图"))
    test_input = source.clone().requires_grad_()
    actual = compact(test_input, valid)
    (actual*probe).sum().backward()
    assert widths == [(3, 8, periods, slots, slots+periods)] * 6
    assert not actual[~valid].count_nonzero()
    torch.testing.assert_close(actual, expected, atol=4e-6, rtol=2e-5)
    torch.testing.assert_close(test_input.grad, target.grad, atol=5e-6, rtol=2e-5)
    for (name, p), (other, q) in zip(full.named_parameters(), compact.named_parameters(), strict=True):
        assert name == other
        torch.testing.assert_close(p.grad, q.grad, atol=7e-5, rtol=5e-5)


def test_one_softmax_and_physical_history():
    valid = torch.tensor([[True, False, True, True], [False]*4])
    slots = 5
    visible, lag = attn.factored_mask(valid, slots)
    assert visible.shape == (2, 1, 4, 1, 9)
    assert lag[-1].tolist() == [0]*5 + [3, 2, 1, 0]
    assert visible[0, 0, 3, 0].tolist() == [True]*5 + [True, False, True, False]
    assert visible[0, 0, 0, 0].tolist() == [True]*5 + [False]*4
    mass = attn.masked_softmax(torch.zeros(2, 8, 4, 5, 9), visible)
    assert not mass[1].count_nonzero()
    torch.testing.assert_close(mass[0, 0, 3, 0, :5].sum(), torch.tensor(5/7))
    assert not mass[0, :, 3, :, -1].count_nonzero()


def test_history_fields_reach_next_period_only_after_state_update():
    torch.manual_seed(111)
    slots = 5
    x = torch.randn(1, 4, slots, 256)
    y = x.clone()
    y[0, 0, 0] *= -1
    valid = torch.tensor([[True, False, True, True]])
    backbone = attn.Backbone("factored").eval()
    saved = []
    hook = backbone.layers[0].register_forward_hook(lambda layer, args, out: saved.append(out.detach()))
    with torch.inference_mode():
        a = backbone(x, valid)
        b = backbone(y, valid)
        y.copy_(x)
        y[:, 2:] *= -1
        c = backbone(y, valid)
    hook.remove()
    torch.testing.assert_close(saved[0][:, slots:], saved[1][:, slots:], atol=0, rtol=0)
    assert not torch.equal(a[:, 2:], b[:, 2:])
    torch.testing.assert_close(a[:, :2], c[:, :2], atol=1e-6, rtol=0)


def test_long_sequence_score_allocation_and_padding():
    torch.manual_seed(181)
    backbone = attn.Backbone("factored").eval()
    valid = torch.ones(1, 64, dtype=torch.bool)
    valid[:, :58] = False
    x = torch.randn(1, 64, 26, 256)
    with torch.inference_mode():
        out = backbone(x, valid)
        small = backbone(x[:, -6:], valid[:, -6:])
    assert torch.isfinite(out).all() and not out[:, :58].count_nonzero()
    torch.testing.assert_close(out[:, -6:], small, atol=1e-5, rtol=1e-5)
    assert 8*64*26*(64+26) < 8*(64*26)**2/18


def test_sft_and_reload_bind_attention(tmp_path):
    torch.manual_seed(17)
    options = Options(attention="factored")
    core = Core(PANEL, options)
    features = torch.rand(3, 4, 5)
    events = torch.randint(2, (3, 4, 2)).float()
    mask = torch.ones(3, 4)
    core.fit_stats(features, mask)
    with pytest.raises(ValueError, match="定义不一致"):
        NextFull.initialize(core, replace(options, attention="joint"))
    model = NextFull.initialize(core, options).eval()
    out = tmp_path / "trained"
    save(model, out)
    restored = load(out, PANEL, options, stage="sft")
    torch.testing.assert_close(model.predict(features, events, mask), restored.predict(features, events, mask))
    with pytest.raises(ValueError):
        load(out, PANEL, Options(), stage="sft")
    with pytest.raises(ValueError):
        attn.Backbone("unknown")


def test_probe_counts_only_scores_and_rejects_unsupported_shapes():
    from experiments.pwm.next_attention_probe import compare

    result = compare(4, 5, 1)
    assert result["synthetic"] and not result["training"] and not result["registrable"]
    assert result["joint_scores"] == 3200
    assert result["factored_scores"] == 1440
    assert all(value > 0 for value in result["median_seconds"].values())
    for dims in ((65, 5, 1), (1, 27, 2), (4, 1, 2), (4, 5, 0)):
        with pytest.raises(ValueError, match="测量规模越界"):
            compare(*dims)
