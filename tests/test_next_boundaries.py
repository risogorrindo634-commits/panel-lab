"""04 §4。仅使用合成输入，检验不同研究机制和执行范围，不能作为真实收益。"""
from copy import deepcopy
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import torch

from adapters import transfer_export
from experiments.pwm.bridge_probe import _batch
from launcher import core, training_scope, transfer_jobs
from model.algorithm import Stage
from model.config import parse_recipe
from model.next_dynamics import Dynamics
from model.next_steps import historical_forward, HistoryTotals
from model.pipeline import Pipeline
from panel_io.hashing import keep_fraction
from rsi import inquiry, research, schema, strategies
from test_next_history import PLAN
from test_research_learning import ROOT, current, observation
from test_yambda_transfer import example, candidate


def net(recipe, periods=12):
    flow = Pipeline.resolve(parse_recipe(recipe, path=None, tasks=("drop_50",)))
    plan = replace(PLAN, n_periods=periods)
    torch.manual_seed(17)
    model = flow.build(plan, "test")
    batch = _batch(4, plan)
    model.mix.fit([batch])
    return flow, model, batch


def test_covered_gap_and_future():
    objective = Dynamics()
    states = torch.randn(1, 3, 256, requires_grad=True)
    present = torch.tensor([[True, False, True]])
    covered = torch.ones_like(present)
    loss, n = objective(states, present, covered)
    assert int(n) == 2
    loss.backward()
    assert states.grad[:, 0].abs().sum() > 0 and not states.grad[:, 1:].any()
    assert objective(states, present, present)[1] == 0
    assert objective(states, present, ~covered)[1] == 0
    volume = torch.ones(1, 3)
    assert objective(states, present, covered, volume=volume)[1] == 0
    x = torch.zeros(1, 8, 256, requires_grad=True)
    mask = torch.ones(1, 8, dtype=torch.bool)
    v = torch.tensor([[1., 2., 1., 4., 2., 0., 0., 0.]])
    with torch.no_grad():
        objective.forecast.bias.zero_()
    error, n = objective(x, mask, mask, volume=v)
    assert n == 1
    torch.testing.assert_close(error, torch.tensor(3.).log() - .5)
    error.backward()
    assert not x.grad[:, 4:].any()
    mask[0, 5] = False
    assert not objective(x, mask, mask, volume=v)[1]


@pytest.mark.parametrize("objective", ["occurrence", "volume4", "balanced", "period_mask", "no_reconstruction"])
def test_new_pretrain_steps(objective):
    recipe = current()["recipe"]
    recipe["pretrain"]["objective"] = objective
    flow, model, batch = net(recipe)
    model.train()
    ctx = flow.context(Stage.PRETRAIN)
    step = flow.spec.pretrain_step(model, batch, ctx)
    step.loss.backward()
    assert torch.isfinite(step.loss)
    totals = HistoryTotals()
    totals.add(step.terms)
    report = totals.summary()
    assert report["loss"] == pytest.approx(step.loss.item(), abs=1e-5)
    signals = flow.signals([report])
    if objective in ("occurrence", "volume4"):
        assert signals["counts"][objective] and model.pretext.dynamics.forecast.weight.grad is not None
    if objective == "period_mask":
        model.mix.mask_ratio = 1.
        t, _, u, masked = model.mix.encode(batch, supervise=True, mask=True)
        alt = batch._replace(numeric=batch.numeric + 5.)
        other, _, v, _ = model.mix.encode(alt, supervise=True, mask=True)
        assert masked.any() and (masked[..., :1] == masked).all()
        assert torch.equal(t, other) and not torch.equal(u, v)
    if objective == "no_reconstruction":
        assert report["counts"]["C"] == 0 and "C" not in signals["required"]
    if objective == "balanced":
        groups = torch.tensor(model.mix.plan.numeric_group_ids)
        for g in groups.unique():
            assert model.pretext.weights[groups == g].sum().item() == pytest.approx(5/3)


@pytest.mark.parametrize("backbone", ["factored4", "block8"])
def test_depth_and_auxiliary_four_arms(backbone):
    doc = current()
    doc["recipe"]["model"]["backbone"] = backbone
    doc["recipe"]["finetune"]["history_aux"] = .1
    doc.update(factor="finetune.history_aux", ablation={"finetune": {"history_aux": 0.}},
               search={"finetune.history_aux": [.1, 0.]})
    doc = research.register(doc)
    pair, nodes = research.design(doc)
    assert len(nodes) == 12
    initial = None
    for name in ("candidate-drop_50", "random-drop_50", "ablation-drop_50", "untrained-drop_50"):
        flow, model, batch = net(research.placeholder(pair[name]))
        assert len(model.body.layers) == int(backbone[-1])
        if name.startswith("candidate"):
            initial = model.pretext.value.output.weight.detach().clone()
            with torch.no_grad():
                model.pretext.value.output.weight.add_(1.)
            flow.transition(model)
        if flow.settings.finetune.history_aux:
            torch.testing.assert_close(model.pretext.value.output.weight, initial)
            loss, _, logits = historical_forward(model, batch, pretrain=False)
            (loss + logits.sum()).backward()
            assert model.pretext.value.output.weight.grad is not None
    bad = deepcopy(doc)
    bad["ablation"]["finetune"]["history_aux"] = .2
    with pytest.raises(schema.Blocked):
        research.register(bad)


def test_variant_initialization_is_not_main_control():
    from test_research_cycle import DURATION

    def configure(row):
        value = {"candidate": .4, "variant0": .75}.get(row["arm"].split("-")[0], .6)
        row.update(val_auc=value, val_ap=value)

    record = observation(DURATION, configure=configure)
    journal = inquiry.journal(inquiry.agenda([record]), [])
    assert record["primary"]["action"] == "pivot"
    assert any(c["result"] == "retain" and c["comparison"][0].startswith("variant")
               and c["factor"] == "initialization" for c in journal["cases"])
    assert strategies.follow_up(ROOT, record, [record], journal) == (None, [])


def test_pivot_control_deferred_until_compatible():
    doc = current()
    def configure(row):
        arm = row["arm"].split("-")[0]
        value = dict(candidate=.4, ablation=.65 if row["task"] == "drop_75" else .5,
                     random=.6, untrained=.6)[arm]
        row.update(val_auc=value, val_ap=value)
    first = observation(doc, configure=configure)
    assert first["primary"]["action"] == "pivot"
    def follow(history):
        journal = inquiry.journal(inquiry.agenda(history), [])
        return strategies.follow_up(ROOT, history[-1], history, journal)

    retry, queue = follow([first])
    assert retry is None and queue[0]["status"] == "decision"
    # 当轮必须换轴。后续允许复验时只更换种子，不替研究者指定解冻实验。
    from test_research_learning import observed
    other = observed(schema.read(ROOT/"recipes/transfer/next/backbone/research_next_backbone_lr3e-4_1a0524383e.json")["study"], False)
    retry, queue = follow([first, other])
    assert retry["basis"] == "retest" and retry["base_evidence"] == first["evidence"]
    assert set(retry["proposal"]["seeds"]).isdisjoint(doc["seeds"])
    for field in ("recipe", "ablation", "feedback", "resources"):
        assert retry["proposal"][field] == doc[field]
    second = observation(retry["proposal"], configure=configure)
    both = [first, second]
    assert not follow(both)[0]
    assert any(r["task"] == "drop_75" and r["result"] == "retain"
               for r in inquiry.initialization_review(second, both, control=True))


@pytest.mark.parametrize("end", [11, 13, 15, 19])
def test_sparse_and_forward_windows(tmp_path, end):
    ids, x, d = example()
    i = next(i for i,u in enumerate(ids) if not keep_fraction(u, .25, "val_split"))
    j = next(i for i,u in enumerate(ids) if keep_fraction(u, .25, "val_split"))
    for k in (i, j):
        x[k, 8:12] = 0
        d[k, 8:12] = 0
    pad = ((0,0), (end-11,0), (0,0))
    stream = [(ids, np.pad(x, pad), np.pad(d, pad))]
    raw = dict(candidate(23), dataset="yambda_5b", train_ends=[end], available_at={str(end): end+4})
    for sparse in (False, True):
        out = tmp_path/str(sparse)
        transfer_export.project(stream, dict(raw, include_sparse=sparse),
                                dict(name="item_context", max_period=11, sha256="1"*64), out)
        scope = training_scope.for_catalog(schema.read(out/"coverage.json"), schema.read(out/"catalog.json"))
        transfer_jobs._inspect(out/"views", scope["transfer"], end)
        path = out/"views"/f"W{end}"/"drop_50"
        train = pd.read_parquet(path/"train"/transfer_jobs.FEATURE)
        assert (ids[i] in set(train.user_id)) == sparse and ids[j] not in set(train.user_id)
        assert not set(pd.read_parquet(path/"train"/"labels.parquet").user_id) & {ids[i], ids[j]}
        if sparse:
            with pytest.raises(schema.Blocked):
                transfer_jobs._inspect(out/"views", training_scope.TRANSFER, end)
            with pytest.raises(schema.Blocked):
                transfer_jobs._inspect(out/"views", scope["transfer"], end+1)
        assert training_scope.public(scope)
        plan = transfer_jobs.proposal(ROOT, scope)
        assert plan["classes"]["study"]["data"]["anchors"] == [end]
        assert plan["goal"]["test_queries"] == 0
        assert plan["classes"]["study"]["data"]["available_at"] == [end+4]
    for leaf in ("train/labels.parquet", "inference/"+transfer_jobs.FEATURE):
        a, b = (pd.read_parquet(tmp_path/s/"views"/f"W{end}"/"drop_50"/leaf) for s in ("True", "False"))
        assert a.equals(b)


def test_refuse_unconfirmed_or_mixed_windows():
    for end in (10, 20, 23):
        evidence = dict(candidate(27), dataset="yambda_5b", train_ends=[end],
                        available_at={str(end): end+4}, transfer=training_scope.TRANSFER)
        with pytest.raises(core.LaunchError):
            training_scope.from_evidence(evidence)
    for change in ({"complete_weeks": list(range(14))}, {"negatives_observable": False},
                   {"available_at": {"11": 16}}, {"train_ends": [11, 15]}):
        evidence = dict(candidate(15), dataset="yambda_5b", transfer=training_scope.TRANSFER)
        with pytest.raises(core.LaunchError):
            training_scope.from_evidence(dict(evidence, **change))
    with pytest.raises(transfer_export.first.MetaError):
        transfer_export._selection(dict(include_sparse=True, transfer_percent=10))


def test_discovery_and_single_factor_compilation():
    study = next(f["study"] for f in research.installed_recipes(ROOT).values()
                 if f["study"]["recipe"]["pretrain"]["objective"] == "change"
                 and f["study"]["recipe"]["model"]["backbone"] == "factored")
    axes = dict(inquiry.discover(ROOT, study, set(), diagnostic=True))
    assert {"volume4", "occurrence", "balanced", "period_mask", "no_reconstruction"} <= set(axes["pretrain.objective"])
    assert "factored8" in axes["model.backbone"] and "block8" not in axes["model.backbone"]
    assert axes["finetune.history_aux"] == [0., .1]
    mixed = deepcopy(study)
    mixed.update(factor="model.backbone", search={"model.backbone": ["factored", "block8"]},
                 ablation={"model": {"backbone": "block8"}})
    with pytest.raises(schema.Blocked, match="容量"):
        research.register(mixed)


@pytest.mark.parametrize("factor,section,field,value", [
    ("finetune.history_aux", "finetune", "history_aux", .1),
    ("model.backbone", "model", "backbone", "block8"),
])
def test_working_control_must_be_inheritable(factor, section, field, value):
    """04 §4。历史上表现出色的专项配方不能导致转向后所有方案被拒。"""
    from test_research_learning import observed
    parent = current()
    parent["recipe"]["model"]["backbone"] = "factored"
    parent.update(factor="model.backbone", ablation={"model": {"backbone": "block"}},
                  search={"model.backbone": ["factored", "block"]})
    parent = research.register(parent)
    old = current()
    initial = old["recipe"][section][field]
    old["recipe"][section][field] = value
    old.update(factor=factor, ablation={section: {field: initial}}, search={factor: [value, initial]})
    win = observed(research.register(old), True)
    lost = observed(parent, False)
    assert inquiry.working(parent, [win])
    chosen = strategies.origin(parent, [win, lost])
    assert chosen["basis"] == "ablation" and chosen["source"] == lost["evidence"]
    assert chosen["recipe"]["model"]["backbone"] == "block"
    assert chosen["recipe"]["finetune"]["history_aux"] == 0
