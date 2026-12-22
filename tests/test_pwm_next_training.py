"""01 §8–10、03 §1、04 §2。独立原型的目标对齐、梯度、存取和消融验证。"""

from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path

import pytest
from safetensors import safe_open
from safetensors.torch import save_file
import torch

from experiments.pwm.next_attention import RMSNorm
from experiments.pwm.next_config import Event, Options, Task
from experiments.pwm.next_full import Core, NextFull
from experiments.pwm.next_io import load, save
from experiments.pwm.next_losses import supervision
from experiments.pwm.next_smoke import PANEL, Schedule, optimizer, sample, smoke


@pytest.fixture(autouse=True, scope="module")
def _one_thread():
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
    return core, x, e, mask


def test_masked_cells_remain_targets_and_horizon_alignment(example):
    core, x, e, mask = example
    masked = torch.zeros_like(x, dtype=torch.bool)
    masked[0, 2, 3] = masked[1, 3, 1] = True
    loss = core.pretrain_loss(x, e, mask, masked=masked)
    assert loss.counts == dict(V1=15, V2=15, E1=6, C=2)
    t = loss.terms
    torch.testing.assert_close(loss.loss, t["V1"]+0.5*t["V2"]+t["E1"]+0.5*t["C"])
    loss.loss.backward()
    for head in [core.value_head.output, core.event_head, *core.cell_head.outputs]:
        assert head.weight.grad is not None and torch.isfinite(head.weight.grad).all()
    assert core.event_head.weight.grad.abs().sum() > 0 and core.value_head.output.weight.grad.abs().sum() > 0
    assert core.value_head.horizon_embed.grad.abs().sum(1).gt(0).all()
    assert not core.cell_head.outputs[0].weight.grad.any()
    assert all(p.weight.grad.abs().sum() > 0 for p in core.cell_head.outputs[1:])
    core.eval()
    x[1, 3, 0] = -101
    ev = core.pretrain_loss(x, e, mask)
    assert ev.counts == dict(V1=15, V2=14, E1=6, C=0)
    assert not core.encode(x, e, mask, pretraining=True).masked.any()
    assert ev.terms["C"].item() == 0
    gap = core.pretrain_loss(x[1:2], e[1:2], mask[1:2])
    assert gap.counts == dict(V1=0, V2=4, E1=0, C=0)


def test_next_event_pos_weight_and_exclusion_of_categorical(example):
    _, x, e, mask = example
    p = replace(PANEL, events=(Event("play", True, 0, 3., 2.), Event("category", False, -1)))
    core = Core(p).eval()
    core.fit_stats(x, mask)
    e[..., 1] = 3
    e[0, :, 0] = torch.tensor([0, 1, 0, 1])
    with torch.no_grad():
        core.event_head.weight.zero_()
        core.event_head.bias.zero_()
    loss = core.pretrain_loss(x, e, mask)
    assert loss.counts["E1"] == 3
    assert loss.terms["E1"].item() == pytest.approx(2*(3+1+3)*math.log(2)/3)
    loss.terms["E1"].backward()
    assert core.event_head.bias.grad[1] == 0 and core.event_head.bias.grad[0] != 0


def test_label_location_is_independent_of_last_valid_period(example):
    core, x, e, mask = example
    net = NextFull(core).eval()
    mask[0, -1] = 0
    labels = torch.ones(3, 4, 2)
    labels[:, -1] = torch.tensor([[0, 1], [1, -1], [-1, -1]])
    before = net.predict(x, e, mask)
    loss = net.sft_loss(x, e, mask, labels)
    assert loss.counts == {"task.inactive": 2, "task.upgrade": 1}
    assert torch.equal(loss.loss, net.sft_loss(x, e, mask, labels[:, -1]).loss)
    labels[:, :-1] = 0
    assert torch.equal(loss.loss, net.sft_loss(x, e, mask, labels).loss)
    labels[:, -1] = 1
    net.sft_loss(x, e, mask, labels)
    assert torch.equal(before, net.predict(x, e, mask))
    for bad in (labels[:, :-1], torch.full_like(labels, 2), torch.full_like(labels, torch.nan)):
        with pytest.raises(ValueError, match="监督标签"):
            net.sft_loss(x, e, mask, bad)


def test_focal_and_missing_task_keeps_denominator():
    tasks = (Task("a", (9, 4), 2), Task("b", (3, 5), 1, True), Task("c", mission_weight=7))
    logits = torch.zeros(3, 3, requires_grad=True)
    y = torch.tensor([[0, 1, -1], [1, 0, -1], [-1, -1, -1]])
    result = supervision(logits, y, tasks, 4)
    assert result.counts == {"task.a": 2, "task.b": 2, "task.c": 0}
    assert result.loss.item() == pytest.approx((2*(1+4)/2 + (3+5)*0.25/2)*math.log(2)/10)
    result.loss.backward()
    assert logits.grad[y == -1].count_nonzero() == 0


def test_frozen_unfrozen_and_single_pass(example):
    core, x, e, mask = example
    net = NextFull(core)
    net.freeze_core()
    net.train()
    y = torch.ones(3, 2)
    opt = optimizer(net, 1e-4, 0.01)
    excluded = {id(p) for g in opt.param_groups if g["weight_decay"] == 0 for p in g["params"]}
    for layer in net.modules():
        if isinstance(layer, RMSNorm):
            assert id(layer.scale) in excluded
        if isinstance(layer, torch.nn.Linear) and layer.bias is not None:
            assert id(layer.bias) in excluded
    assert not core.training and net.readout.training
    first = net.sft_loss(x, e, mask, y)
    assert first.loss is first.terms["L_task"] and "L_pre" not in first.terms
    first.loss.backward()
    assert all(p.grad is None for p in core.parameters())
    assert net.readout.queries.grad.abs().sum() > 0 and all(h[-1].bias.grad.abs().sum() > 0 for h in net.heads)
    opt.step()
    opt.zero_grad(set_to_none=True)
    net.freeze_core(False)
    assert core.training
    before = core.backbone.layers[0].attn.qkv.weight.detach().clone()
    calls = []
    handle = core.backbone.register_forward_hook(lambda *args: calls.append(True))
    second = net.sft_loss(x, e, mask, y)
    handle.remove()
    assert len(calls) == 1
    t = second.terms
    assert second.counts["C"] == 0 and t["V2"] > 0
    torch.testing.assert_close(second.loss, t["L_task"]+0.1*(t["V1"]+0.5*t["V2"]+t["E1"]))
    second.loss.backward()
    assert core.value_head.horizon_embed.grad[1].abs().sum() > 0
    assert all(p.grad is None for p in core.cell_head.parameters())
    opt.step()
    assert not torch.equal(core.backbone.layers[0].attn.qkv.weight, before)
    assert "L_pre" not in net.eval().sft_loss(x, e, mask, y).terms


def test_controlled_variants(example):
    core, x, e, mask = example
    original = core.backbone.layers[0].attn.qkv.weight
    for init in ("pretrained", "random"):
        model = NextFull.initialize(core, Options(init=init, auxiliary=0))
        assert torch.equal(model.core.tokenizer.edges, core.tokenizer.edges)
        assert torch.equal(original, model.core.backbone.layers[0].attn.qkv.weight) == (init == "pretrained")
        assert "L_pre" not in model.sft_loss(x, e, mask, torch.ones(3, 2)).terms
    for mode in ("last_state", "mean_state"):
        model = NextFull.initialize(core, Options(readout=mode)).eval()
        states = model.core.encode(x, e, mask).states
        _, rep = model.predict(x, e, mask, representations="all")
        expected = states[1, 3] if mode == "last_state" else states[1, [1, 3]].mean(0)
        torch.testing.assert_close(rep[1, 0], expected)
        assert torch.equal(rep[:, 0], rep[:, 1]) and not rep[2].any()
    single = Options(grouping="single", mask_prob=0, mcm_weight=0)
    with pytest.raises(ValueError, match="定义不一致"):
        NextFull.initialize(core, single)
    baseline = Core(PANEL, single)
    baseline.fit_stats(x, mask)
    assert baseline.tokenizer.slots == 3 and baseline.pretrain_loss(x, e, mask).counts["C"] == 0


def test_metadata_schema_validation_and_strict_replay(tmp_path, example):
    core, x, e, mask = example
    net = NextFull(core)
    path = tmp_path / "model"
    save(net, path)
    assert {p.name for p in path.iterdir()} == {"model.safetensors", "metadata.json"}
    with pytest.raises(FileExistsError):
        save(net, path)
    restored = load(path, PANEL, Options(), stage="sft")
    assert not restored.training
    torch.testing.assert_close(net.predict(x, e, mask), restored.predict(x, e, mask), rtol=0, atol=1e-6)
    with pytest.raises(ValueError, match="重拟合"):
        restored.core.fit_stats(x, mask)
    with pytest.raises(ValueError, match="未校准"):
        save(Core(PANEL), tmp_path / "empty")
    for field in ("columns", "events", "tasks"):
        swapped = replace(PANEL, **{field: getattr(PANEL, field)[::-1]})
        with pytest.raises(ValueError, match=field):
            load(path, swapped, Options(), stage="sft")
    with pytest.raises(ValueError, match="readout"):
        load(path, PANEL, Options(readout="last_state"), stage="sft")
    with pytest.raises(ValueError, match="stage"):
        load(path, PANEL, Options(), stage="pretrain")
    meta = path / "metadata.json"
    raw = meta.read_text()
    for keys, value in [(("groups", 0, 0), 3), (("statistics", "edges", 0, 0), -9.0),
                        (("statistics", "bin_count", 1), 31), (("config", "arch", "missing_value"), -100),
                        (("config", "arch", "layers"), 5), (("panel", "events", 0, "available_offset"), 2)]:
        doc = json.loads(raw)
        obj = doc["identity"]
        for k in keys[:-1]:
            obj = obj[k]
        obj[keys[-1]] = value
        meta.write_text(json.dumps(doc))
        with pytest.raises(ValueError, match=str(keys[0])):
            load(path, PANEL, Options(), stage="sft")
    meta.write_text(raw)
    w = path / "model.safetensors"
    with safe_open(w, framework="pt") as f:
        values = {k: f.get_tensor(k).clone() for k in f.keys()}
        info = f.metadata()
    values["core.cell_head.inverse"] = torch.arange(5)
    save_file(values, w, metadata=info)
    with pytest.raises(ValueError, match="摘要"):
        load(path, PANEL, Options(), stage="sft")
    doc = json.loads(raw)
    doc["tensors_sha256"] = hashlib.sha256(w.read_bytes()).hexdigest()
    meta.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="cell_head.inverse"):
        load(path, PANEL, Options(), stage="sft")


def test_exact_json_and_unsupported_nondefaults(tmp_path):
    path = Path(__file__).resolve().parents[1] / "doc" / "pwm" / "next_full.json"
    assert Options.load(path) == Options()
    assert json.loads(path.read_text()) == Options().document()
    bad = tmp_path / "options.json"
    for section, name, value in [("arch", "calendar", 0), ("arch", "attention", "unrestricted"),
                                 ("arch", "d_model", 512), ("pretrain", "w_jepa", 1),
                                 ("sft", "rank_weight", 1), ("train", "bf16", True),
                                 ("sft", "supervision", "each")]:
        doc = Options().document()
        doc[section][name] = value
        bad.write_text(json.dumps(doc))
        with pytest.raises(ValueError, match=name):
            Options.load(bad)
    bad.write_text('{"arch": {}, "arch": {}}')
    with pytest.raises(ValueError, match="重复"):
        Options.load(bad)


def test_smoke_acceptance(tmp_path):
    out = tmp_path / "smoke"
    report = smoke(Options(), out)
    assert report["synthetic"] and report["max_reload_error"] <= 1e-6
    assert [r["backbone_updated"] for r in report["sft"]] == [False, True]
    assert all(all(r["gradients"].values()) for r in report["pretrain"]+report["sft"])
    assert report["pretrain"][0]["validation"]["counts"] == dict(V1=240, V2=160, E1=96, C=0)
    assert not any("L_pre" in r["validation"]["means"] for r in report["sft"])
    train, val = sample(Schedule())
    assert train[0].shape == (48, 4, 5) and val[0].shape == (16, 4, 5)
    trained = load(out / "pretrain", PANEL, Options(), stage="pretrain")
    # 独立核对统计只取训练用户，确保未用验证用户拟合。
    limits = trained.tokenizer.edges[:, [0, -1]]
    torch.testing.assert_close(limits, torch.stack((train[0].amin((0, 1)), train[0].amax((0, 1))), 1))
    q = torch.linspace(0, 1, 33, dtype=torch.float64)
    def quantiles(users):
        return torch.quantile(users.flatten(0, 1).double(), q, dim=0).T.float()

    torch.testing.assert_close(trained.tokenizer.edges, quantiles(train[0]), rtol=0, atol=0)
    assert not torch.equal(trained.tokenizer.edges, quantiles(torch.cat((train[0], val[0]))))


def test_control_costs_and_shared_initialization(tmp_path, example):
    from experiments.pwm.next_controls import CONTROLS

    assert [name for name, *_ in CONTROLS] == ["full", "no_aux", "random", "last", "mean", "single", "no_mask", "factored"]
    config = {k: c for k, _, _, c, _ in CONTROLS}
    assert config["random"] == replace(config["no_aux"], init="random")
    assert config["no_aux"] == replace(config["full"], auxiliary=0)
    out = tmp_path / "base"
    base = smoke(config["full"], out)
    for key in ("no_aux", "random"):
        data = smoke(config[key], tmp_path / key, shared_core=out / "pretrain")
        assert not data["pretrain"] and len(data["sft"]) == 2
        assert all("L_pre" not in b["means"] for stage in data["sft"] for b in stage["batches"])
        assert data["initialization"] == ("statistics" if key == "random" else "shared")
        if key == "no_aux":
            assert base["sft"][0] == data["sft"][0]
    core = example[0]
    save(core, tmp_path / "other")
    with pytest.raises(ValueError, match="统计边界不符"):
        smoke(config["no_aux"], tmp_path / "bad", shared_core=tmp_path / "other")
