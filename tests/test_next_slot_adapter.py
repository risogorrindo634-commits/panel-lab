"""03 §3、04 §4。真实问题只复算登记图，梯度和推理仅使用合成输入。"""
from copy import deepcopy

import pytest
import torch
from safetensors.torch import load, save

from model.algorithm import Batch
from model.config import ConfigError
from model.next_steps import freeze
from rsi import research, schema
from test_next_boundaries import net
from test_research_learning import ROOT


def study():
    return schema.read(ROOT / "recipes/research_next_adapter_rank_lr3e-4.json")["study"]


def test_adapter_registration():
    registered = research.installed_recipes(ROOT)
    for anchor in (11, 15):
        doc = research.window_replica(study(), anchor)
        plan = research.compile_plan(ROOT, doc)
        assert registered[schema.digest(doc)] == plan["frozen"]
        assert len(plan["trials"]) == 36
        for name, row in plan["pair"].items():
            assert row["finetune"]["adapter_rank"] == (16 if name.startswith(("candidate-", "random-")) else 0)
            assert row["finetune"]["freeze_epochs"] == 2


@pytest.mark.parametrize("bad", [True, -1, 1, 32])
def test_bad_rank(bad):
    row = study()["recipe"]
    row["finetune"]["adapter_rank"] = bad
    with pytest.raises(ConfigError):
        net(row)


def test_slot_adapter_frozen_and_reload():
    row = study()["recipe"]
    old = deepcopy(row)
    del old["finetune"]["adapter_rank"]
    _, base, _ = net(old)
    rng = torch.get_rng_state()
    flow, model, raw = net(row)
    assert torch.equal(rng, torch.get_rng_state())
    batch = Batch.features(raw)
    model.eval()
    base.eval()
    with torch.no_grad():
        before = base(batch)
        torch.testing.assert_close(model(batch), before, rtol=0, atol=0)
    adapter = model.readout.adapter
    random = deepcopy(row)
    random["pretrain"] = {"enabled": False}
    random["finetune"]["initialization"] = "random"
    _, control, _ = net(random)
    assert torch.equal(adapter.down.weight, control.readout.adapter.down.weight)
    assert sum(p.numel() for p in adapter.parameters()) == 8192
    freeze(model, True)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    for layer in (adapter.up, adapter.down):
        opt.zero_grad(set_to_none=True)
        model(batch).sum().backward()
        assert layer.weight.grad.abs().sum() > 0
        assert all(p.grad is None for mod in (model.mix, model.body) for p in mod.parameters())
        opt.step()
    empty = torch.zeros(2, 4, 3, 256)
    assert not adapter(empty).count_nonzero()
    copy = flow.build(model.plan, "test", inference=True).eval()
    copy.load_state_dict(load(save(model.state_dict())))
    with torch.no_grad():
        assert not torch.equal(model(batch), before)
        torch.testing.assert_close(flow.predict(copy, batch), model(batch), rtol=0, atol=1e-6)
