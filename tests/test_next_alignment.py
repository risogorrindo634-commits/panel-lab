"""01 §8、03 §3、04 §4。只用人工张量及合成的训练投影，对齐算子与研究登记。"""
from copy import deepcopy
from dataclasses import replace

import pytest
import torch

from experiments.pwm.bridge_probe import _batch
from model.algorithm import Batch, Stage
from model.algorithm_config import NextPretrain
from model.config import ConfigError
from model.next_batch import estimate
from model.next_dynamics import Dynamics, transitions
from model.next_fields import field_groups
from model.next_steps import HistoryTotals
from model.pipeline import rate
from test_next_boundaries import net
from test_research_learning import current


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    former = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(former)


def aligned(**changes):
    row = current()["recipe"]
    row["model"].update(dict(width=256, group_size=8, event_token=False, micro_batch=2) | changes)
    row["pretrain"].update(objective="distribution", dropout=0.)
    row["finetune"].update(epochs=2, freeze_epochs=1, dropout=0.)
    return row


@pytest.mark.parametrize("size", [4, 8, 16, 32])
def test_width_without_merging(size):
    keys = list(range(701))
    groups = field_groups(keys, size)
    assert len(groups) == (len(keys)+size-1)//size
    assert max(map(len, groups)) == size and sum(groups, []) == keys
    assert len(field_groups(keys)) == 24


@pytest.mark.parametrize("invalid", [dict(width=384), dict(group_size=5), dict(event_token=1), dict(micro_batch=-1)])
def test_invalid(invalid):
    with pytest.raises(ConfigError):
        net(aligned(**invalid))


@pytest.mark.parametrize("backbone", ["block8", "factored8"])
def test_wide_causal_gradients_and_reload(backbone):
    flow, model, raw = net(aligned(width=512, backbone=backbone, event_token=True, group_size=4), 4)
    batch = Batch.features(raw)
    model.eval()
    hidden = model.body(model.mix(batch), batch.present[..., 0].bool())
    assert hidden.shape == (4, 4, 4, 512) and len(model.body.layers) == 8
    other = deepcopy(batch)
    other.numeric[:, 2:] += 100
    other.present[:, 2:] = 1
    again = model.body(model.mix(other), other.present[..., 0].bool())
    torch.testing.assert_close(hidden[:, :2], again[:, :2], rtol=0, atol=1e-6)
    model(batch).sum().backward()
    assert model.body.layers[0].attn.relative.grad.abs().sum() > 0
    assert model.mix.event_proj.weight.grad.abs().sum() > 0
    assert model.body.layers[0].down.in_features == 1344
    copy = flow.build(model.plan, "test", inference=True).eval()
    copy.load_state_dict(model.state_dict())
    with torch.no_grad():
        torch.testing.assert_close(flow.predict(copy, batch), model(batch), rtol=0, atol=1e-5)
    plan = estimate(model, 2048, 4)
    assert plan["score_bytes_per_layer"] == model.body.cost(4)["score_bytes_per_layer"]
    assert plan["estimated_train_bytes"] < estimate(model, 2048, 32)["estimated_train_bytes"]


def test_coverage_and_no_future_gradient():
    mask = torch.tensor([[1,0,1,1,0,1,0,1]], dtype=torch.bool)
    cover = torch.ones_like(mask)
    cover[0, 4] = False
    events = transitions(mask, cover)
    assert events[0].int().tolist() == [[1,0,0],[0,0,0],[1,0,1],[1,1,0],[0,0,0],[1,0,0],[0,0,0],[1,0,1]]
    states = torch.randn(1, 8, 256, requires_grad=True)
    head = Dynamics(256, "events")
    loss, n = head(states, mask, cover)
    assert n == 5
    loss.backward()
    assert not states.grad[~mask].any() and not states.grad[:, -1].any()
    assert head.forecast.weight.grad.abs().sum(1).gt(0).all()
    shift = Dynamics(256, "shift4")
    volume = torch.ones_like(mask).float()
    assert shift(states, mask, cover, volume=volume)[1] == 0
    states.grad = None
    loss, n = shift(states, mask, torch.ones_like(mask), volume=volume)
    loss.backward()
    assert n == 1 and not states.grad[:, 4:].any() and states.grad[:, 3].abs().sum() > 0


@pytest.mark.parametrize("objective", ["events", "shift4", "group_mask", "block_mask"])
def test_signals_and_masks(objective):
    row = aligned(event_token=True, group_size=4)
    row["pretrain"]["objective"] = objective
    flow, model, batch = net(row)
    # 原样例全部隔周缺席，只有 V2。补一行连续在场使 V1 也有监督。
    batch.present[-1] = 1
    model.train()
    step = flow.spec.pretrain_step(model, batch, flow.context(Stage.PRETRAIN))
    step.loss.backward()
    totals = HistoryTotals()
    totals.add(step.terms)
    result = totals.summary()
    assert result["loss"] == pytest.approx(float(step.loss.detach()), abs=1e-5)
    assert not flow.signals([result])["missing"]
    if objective in ("events", "shift4"):
        assert model.pretext.dynamics.forecast.weight.grad.abs().sum() > 0
        assert flow.pretrain_description()["weights"][objective] == (1. if objective == "events" else .5)
    else:
        batch = batch._replace(present=torch.ones_like(batch.present))
        model.mix.mask_ratio = .5
        _, _, _, masked = model.mix.encode(batch, supervise=True, mask=True)
        if objective == "group_mask":
            assert (masked[..., :4] == masked[..., :1]).all()
        else:
            assert (masked[:, ::2] == masked[:, 1::2]).all()
    model.eval()
    with torch.no_grad():
        assert flow.spec.behavior_probe(model, batch, flow.context(Stage.PRETRAIN))["V1"][1] > 0


@pytest.mark.parametrize("stage", [Stage.PRETRAIN, Stage.FINETUNE])
def test_one_update_uneven_slices(stage):
    recipe = aligned(micro_batch=0, event_token=True, group_size=4)
    recipe["pretrain"]["objective"] = "events"
    recipe["finetune"]["history_aux"] = .1
    flow, model, _ = net(recipe)
    batch = Batch.features(_batch(7, model.plan))
    batch.pad_mask[-1] = 0
    if stage == Stage.FINETUNE:
        batch = batch._replace(label=torch.tensor([float("nan"), 1., 0., 1., 0., 1., 0.]))
    results = []
    for size in (0, 3):
        arm = deepcopy(model)
        arm.mix.mask_ratio = 1.
        flow.settings = replace(flow.settings, model=replace(flow.settings.model, micro_batch=size))
        opt = flow.start(arm, stage)
        ctx = flow.epoch(arm, opt, stage, 2)
        step = flow.spec.pretrain_step(arm, batch, ctx) if stage == Stage.PRETRAIN else flow.step(arm, batch, 2)
        flow.update(opt, step, ctx)
        assert all(state["step"] == 1 for state in opt.state.values())
        results.append((step, {k:p.grad for k,p in arm.named_parameters() if p.grad is not None}))
    (a, left), (b, right) = results
    assert a.count == b.count and left.keys() == right.keys()
    torch.testing.assert_close(a.loss, b.loss)
    for key in left:
        torch.testing.assert_close(left[key], right[key], rtol=1e-3, atol=3e-6)
    for key in a.terms:
        assert a.terms[key][1] == b.terms[key][1]


def test_schedule():
    cfg = NextPretrain(epochs=10, scheduler="warmup_hold_decay")
    scales = [rate(cfg, i) / cfg.lr for i in range(1, 11)]
    assert scales[:6] == [.5, 1., 1., 1., 1., 1.] and scales[-1] == pytest.approx(.1)
    assert all(x > y for x,y in zip(scales[5:], scales[6:]))


def test_design_and_matching():
    from experiments.algorithms.next_alignment import designs
    from launcher.research_plan import check_capabilities
    from rsi import research, schema
    from test_research_learning import ROOT
    frozen = schema.read(ROOT/"recipes/research_next_group_size_lr3e-4.json")
    doc = frozen["study"]
    cases = dict(designs(doc, doc["seeds"]))
    assert cases["group-256-block-8"] == doc
    assert research.compile_plan(ROOT, doc)["frozen"] == frozen
    capacity = set()
    for name, study in cases.items():
        pair, nodes = research.design(study)
        check_capabilities([(node["task"], research.placeholder(pair[key])) for key,node in nodes.items()],
                           study["search"])
        if name.startswith(("group-", "capacity-")):
            for key in ("candidate-drop_50", "ablation-drop_50"):
                m = pair[key]["model"]
                capacity.add((m["width"], m["backbone"], m["group_size"]))
        if name == "aux":
            assert nodes["ablation-drop_50"]["parent"] == "candidate-drop_50"
            assert pair["untrained-drop_50"]["finetune"]["history_aux"] == 0
        assert not any(node["parent"] for key,node in nodes.items() if key.startswith("random-"))
    assert all((width, body, size) in capacity for width,body in
               ((256, "block"), (256, "block8"), (512, "block8")) for size in (0, 8, 16))


def test_registered_training_and_inference(tmp_path):
    import train
    import predict
    from adapters import transfer_export
    from rsi import schema
    from test_yambda_transfer import example, candidate
    export = tmp_path/"data"
    transfer_export.project([example()], dict(candidate(15), dataset="yambda_5b"),
                            dict(name="item_context", max_period=11, sha256="1"*64), export)
    view = export/"views/W11/drop_50"
    row = aligned(event_token=True, micro_batch=3)
    row["pretrain"].update(epochs=1, objective="events", batch_size=8)
    row["finetune"].update(batch_size=8, history_aux=.1)
    schema.save(tmp_path/"recipe.json", row)
    path = tmp_path/"net"
    common = ["--task", "drop_50", "--quiet"]
    assert train.main(common + ["--panel", str(view/"train"), "--seed", "17", "--recipe",
                               str(tmp_path/"recipe.json"), "--out", str(path)]) == 0
    report = schema.read(path/"train_report.json")
    assert report["pretraining"]["epochs"][0]["updates"] == 1
    assert report["pretraining"]["signals"]["counts"]["events"] > 0
    assert predict.main(common + ["--panel", str(view/"inference"), "--batch-size", "8", "--model", str(path),
                                 "--out", str(tmp_path/"pred")]) == 0


def test_aligned_search_keeps_new_axes():
    from rsi import inquiry, schema
    from test_research_learning import ROOT
    doc = schema.read(ROOT/"recipes/research_next_group_size_lr3e-4.json")["study"]
    axes = dict(inquiry.discover(ROOT, doc, set()))
    assert {4, 8, 16, 32} <= set(axes["model.group_size"])
    assert 512 in axes["model.width"] and True in axes["model.event_token"]
    assert {"events", "shift4", "group_mask", "block_mask"} <= set(axes["pretrain.objective"])
    assert "warmup_hold_decay" in axes["pretrain.scheduler"]
