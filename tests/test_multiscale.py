"""01 §8–9、04 §4。因果、遮蔽和实际物理周期。"""
from pathlib import Path
import pytest
import torch

from model.config import parse_recipe, ConfigError
from model.pipeline import Pipeline
from model.algorithm import Stage
from model.multiscale_core import future
from rsi import continuous, schema
from test_next_history import PLAN, _batch

ROOT = Path(__file__).resolve().parents[1]
RECIPE = schema.read(ROOT/"doc/algorithms/recipes/multiscale.json")


def test_priority():
    history = [dict(graph="root", floor=0, moe_floor=1)]
    for i, (field, gain, cost) in enumerate([("residual", .02, 4), ("n_layers", .02, 1), ("hinge", -.1, .01),
                                              ("d_model", .5, .5), ("d_model", .6, 1)]):
        history.append(dict(graph=str(i), floor=gain, own_hours=cost,
                            proposal=dict(parent="root", change=["model", field, i])))
    axes = [a[1] for a in continuous._search(history, history[0])]
    assert axes[-4:] == ["n_layers", "residual", "hinge", "d_model"]


def test_physical_mean():
    u = torch.tensor([[[1.], [0.], [4.], [6.], [8.]]], requires_grad=True)
    values, mask = future(u, torch.tensor([[True, True, True, False, True]]), 2)
    assert not values.requires_grad and values.flatten().tolist() == [2, 5, 7]
    assert mask.flatten().tolist() == [True, False, False]
    with pytest.raises(ValueError):
        future(u, mask, 5)


@pytest.mark.parametrize("backbone", ["factored", "block"])
def test_causal_and_masked(backbone):
    torch.manual_seed(42)
    recipe = dict(RECIPE, model=dict(RECIPE["model"], backbone=backbone),
                  pretrain=dict(RECIPE["pretrain"], horizon=2))
    flow = Pipeline.resolve(parse_recipe(recipe, path=None))
    net = flow.build(PLAN, "test")
    batch = _batch(8, PLAN)._replace(label=None)
    net.mix.fit([batch])
    net.eval()
    changed = batch.numeric.clone()
    changed[:, 2:] += 100
    def hidden(x):
        tok, valid, _, _ = net.mix.encode(x)
        return net.body(tok, valid)
    torch.testing.assert_close(hidden(batch)[:, :2], hidden(batch._replace(numeric=changed))[:, :2], rtol=0, atol=0)
    net.train()
    torch.manual_seed(41)
    tok, valid, u, mask = net.mix.encode(batch, supervise=True, mask=True)
    torch.manual_seed(41)
    new, _, other, _ = net.mix.encode(batch._replace(numeric=batch.numeric.masked_fill(mask, 100.)),
                                      supervise=True, mask=True)
    assert torch.equal(tok, new) and not torch.equal(u, other)
    result = flow.spec.pretrain_step(net, batch, flow.context(Stage.PRETRAIN))
    result.loss.backward()
    assert result.terms["mean"][1] > 0 and torch.isfinite(result.loss)
    assert net.pretext.value.horizon_embed.grad[1].abs().sum() > 0
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in net.parameters())


def test_scaled_body():
    cfg = dict(RECIPE, pretrain=dict(RECIPE["pretrain"], horizon=2))
    full = Pipeline.resolve(parse_recipe(cfg, path=None)).build(PLAN, "test")
    small = dict(cfg, model=dict(cfg["model"], layers=3, ffn_width=384))
    reduced = Pipeline.resolve(parse_recipe(small, path=None)).build(PLAN, "test")
    assert len(reduced.body.layers) == 3 and reduced.body.layers[0].down.in_features == 384
    assert reduced.body.cost(2)["body_macs_per_user"] < full.body.cost(2)["body_macs_per_user"]/2
