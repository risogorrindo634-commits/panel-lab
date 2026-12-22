"""01 §8、04 §4。末窗任务查询的反例、配方与回传。只使用人工面板和人工反馈。"""
from dataclasses import replace
from pathlib import Path

import pytest

torch = pytest.importorskip("torch", reason="03 §2：查询需要张量运算")

from experiments.pwm import pilot
from experiments.pwm.bridge_probe import _cadence_batch, _check, probe
from experiments.pwm.bridge_review import _paired, _query_decision, review
from launcher import device_pool, pwm_training
from model.config import ConfigError, ModelConfig, parse_recipe
from model.errors import ModelError
from model.group_query import GroupQuery
from model.net import PanelNet, load_weights, save_model
from panel_io.meta import meta_fingerprint
from rsi import pwm_pilot as plans, schema
from tools import research_memory


ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT/"recipes"
MAIN, BASE, MEAN = "pwm_query_groups", "pwm_volume_total", "pwm_query_mean"


def _layer(mode):
    torch.manual_seed(17)
    layer = GroupQuery(8, 2, mode)
    torch.nn.init.eye_(layer.output.weight)
    return layer


def test_shared_keys_pool_scores_not_probabilities():
    direct, pooled = _layer("groups"), _layer("mean")
    x = torch.randn(2, 4, 3, 8)
    present = torch.tensor([[[1.], [1.], [0.], [1.]], [[0.], [0.], [0.], [0.]]])
    w, v = direct.attention(x, present)
    same, content = pooled.attention(x, present)
    assert torch.equal(v, content) and torch.equal(same[:, :, 0], same[:, :, 1])
    assert not torch.allclose(w[0].mean(1), same[0, :, 0])
    assert not w[0, 2].any() and not w[1].any() and not same[1].any()
    for layer, weights in ((direct, w), (pooled, same)):
        # 只在实际出席的三周内手工逐头核对点积、同周压缩顺序和归一化分母。
        visible = x[0, [0, 1, 3]]
        keys = layer.key(layer.norm(visible))
        for i in range(2):
            keys_h = keys[:, :, 4*i:4*(i+1)]
            scores = keys_h @ layer.query[i] / 2
            if layer.mode == "mean":
                scores = scores.mean(1, keepdim=True).repeat(1, 3)
            expected = scores.exp() / scores.exp().sum()
            torch.testing.assert_close(weights[0, [0, 1, 3], :, i], expected)
        reference = layer(x, present)
        assert not reference[1].any()
        changed = x.clone()
        changed[0, 2] = float("nan")
        changed[1] = float("inf")
        torch.testing.assert_close(layer(changed, present), reference)
        torch.testing.assert_close(layer(x[:, :, [1, 2, 0]], present), reference)
        torch.testing.assert_close(layer(x[:1], present[:1]), reference[:1])


@pytest.mark.parametrize("mode", ["mean", "groups"])
def test_absence_zero_and_removing_an_invalid_period(mode):
    layer = _layer(mode)
    x = torch.randn(1, 3, 2, 8, requires_grad=True)
    mask = torch.zeros(1, 3, 1)
    result = layer(x, mask)
    result.sum().backward()
    assert not result.any() and not x.grad.any()
    assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in layer.parameters())
    mask[:, -1] = 1
    torch.testing.assert_close(layer(x, mask), layer(x[:, -1:], mask[:, -1:]))
    w, _ = layer.attention(torch.zeros_like(x), mask)
    assert torch.equal(w[:, -1], torch.full_like(w[:, -1], .5))
    assert not w[:, :2].any()


@pytest.mark.parametrize("mode", ["mean", "groups"])
def test_paired_initialization_one_pass_reload_and_causality(tmp_path, mode):
    metas, layout = pilot._geometry()
    fp = meta_fingerprint(metas[0])
    cfg = parse_recipe(plans.query_proposal(DIR)["pair"]["pwm_query_"+mode],
                       path=None, tasks=("drop_50",)).model
    assert not cfg.needs_daily_counts
    torch.manual_seed(17)
    sample = _cadence_batch(16, layout)
    nets, rng = [], []
    for setting in (cfg, replace(cfg, pwm_query="off")):
        torch.manual_seed(17)
        model = PanelNet(setting, fp, plan=layout).eval()
        rng.append(torch.random.get_rng_state())
        model.norm.fit_from_batches([sample])
        model.norm.fit_bins_from_batches([sample])
        nets.append(model)
    net, parent = nets
    assert net.mix.audit()["version"] == 18 and net.mix.audit()["query"] == mode
    assert "pwm_query" not in parent.cfg.to_json() and torch.equal(*rng)
    assert torch.equal(net(sample), parent(sample))
    net(sample).sum().backward()
    assert net.group_query.output.weight.grad.abs().sum() > 0
    torch.nn.init.normal_(net.group_query.output.weight, std=.02)
    calls = []
    hook = net.body.register_forward_hook(lambda m, args, out: calls.append(out))
    assert not torch.equal(net(sample), parent(sample))
    hook.remove()
    assert len(calls) == 1
    _, tokens = calls[0]
    future = sample.numeric.clone()
    future[:, 6:] += 2
    _, changed = net.body(net.input_stage(sample._replace(numeric=future)), with_tokens=True)
    assert torch.equal(tokens[:, :6], changed[:, :6]) and not torch.equal(tokens[:, 6:], changed[:, 6:])
    chunks = PanelNet(replace(cfg, column_chunks=8, recompute_chunks=True), fp, plan=layout)
    chunks.load_state_dict(net.state_dict())
    checks = _check(net, chunks, sample)
    assert checks["query_groups"] > 1 and checks["future_gradient"] == 0 and checks["prefix_unchanged"]
    net.eval()
    save_model(net, tmp_path)
    order = [0, 1, 2, *range(layout.n_numeric-1, 2, -1)]
    moved = replace(layout, numeric=tuple(layout.numeric[i] for i in order),
                    numeric_group_ids=tuple(layout.numeric_group_ids[i] for i in order))
    copy = PanelNet(ModelConfig.from_json(cfg.to_json()), fp, plan=moved).eval()
    load_weights(copy, tmp_path)
    assert torch.equal(net(sample), copy(sample._replace(numeric=sample.numeric[:, :, order])))
    other = replace(cfg, pwm_query="groups" if mode == "mean" else "mean")
    with pytest.raises(ModelError, match="结构"):
        load_weights(PanelNet(other, fp, plan=layout), tmp_path)


def test_conflicting_paths_geometry_and_replay_rejected():
    cfg = parse_recipe(plans.query_proposal(DIR)["pair"][MAIN], path=None, tasks=("drop_50",)).model
    for change in (dict(pwm_query=True), dict(pwm_query="other"), dict(pwm_return="days"),
                   dict(pwm_analog="follow"), dict(pwm_field_projection="shared"), dict(pwm_volume="full"),
                   dict(pwm_align="all"), dict(pwm_state=True), dict(pwm_causal=False), dict(n_layers=2)):
        with pytest.raises(ConfigError):
            replace(cfg, **change)
    for args in [(7, 2, "mean"), (8, 0, "mean"), (8, 2, "unknown")]:
        with pytest.raises(ModelError):
            GroupQuery(*args)
    layer = _layer("groups")
    with pytest.raises(ModelError):
        layer(torch.randn(2, 4, 1, 8), torch.ones(2, 4, 1))
    with pytest.raises(ModelError):
        layer(torch.randn(2, 4, 2, 8), torch.ones(2, 3, 1))
    with pytest.raises(schema.Blocked):
        probe(DIR, MAIN, query=True, boundary=True)
    with pytest.raises(schema.Blocked):
        review(ROOT, [], analog=True, query=True)
    with pytest.raises(schema.Blocked):
        pilot.proposal(DIR, query=True, analog=True)


def test_fifteen_trials_assigned_to_a_single_registered_question(monkeypatch):
    # 04 §4。历史版本仍按自己的提案回看，不使用后续已改版的默认候选。
    monkeypatch.setattr(plans, "proposal", lambda code: plans.query_proposal(code/"recipes"))
    plan, prior = pwm_training.proposal(ROOT), plans.analog_proposal(DIR)
    spec = pilot.proposal(DIR, query=True)
    assert spec["pilot"]["trials"] == 15 and spec["protocol"]["classes"] == plan["classes"]
    assert plan == plans.query_proposal(DIR) and plan["goal"]["primary"] == MAIN
    assert plan["classes"]["order"] == ["joint_E", "joint_J", MAIN, BASE, MEAN]
    assert device_pool.plan_family(plan) == device_pool.plan_family(prior)
    assert device_pool.workload(plan) != device_pool.workload(prior)
    for arm in ("joint_E", "joint_J", BASE):
        assert plan["pair"][arm] == prior["pair"][arm]
    base = plan["pair"][BASE]
    for arm, mode in ((MAIN, "groups"), (MEAN, "mean")):
        cfg = plan["pair"][arm]
        assert cfg["train"] == base["train"] and cfg["model"] == dict(base["model"], pwm_query=mode)
        assert spec["shapes"][arm]["parameters"] == spec["shapes"][BASE]["parameters"] + 12352
        assert spec["shapes"][arm]["recipe_sha256"] == schema.digest(cfg)
        assert spec["shapes"][arm]["query_cost"] == {"macs_per_user": 1002496, "score_bytes": 983040}
    scope = dict(route="pwm-public-v1", dataset="yambda_5b", task="drop_50", train_ends=list(range(11, 20)),
                 evidence_sha256="2"*64, inputs_sha256="3"*64)
    job = pwm_training.proposal(ROOT, scope=scope)
    brief = research_memory.proposed(ROOT, scope)
    assert brief["proposal"] == schema.digest(job) and job["goal"]["primary"] == MAIN
    note = research_memory.window_note(ROOT, scope, brief["proposal"], [])
    record = dict(design="query", primary=MAIN, proposal=brief["proposal"], memory=note)
    links = research_memory.window_links(ROOT/"doc"/"research", record)
    assert links["matches"] > 0 and all(h["status"] == "transfer" for h in links["hits"])


@pytest.mark.parametrize("metric", ["val_auc", "val_ap"])
def test_selection_and_original_must_both_pass(metric):
    plan = plans.query_proposal(DIR)
    rows = {(arm, seed): {"val_auc": .8 if arm == MAIN else .6-i*.01+j*.02,
                          "val_ap": .7 if arm == MAIN else .5-i*.01-j*.01}
            for i, arm in enumerate(plan["classes"]["order"]) for j, seed in enumerate(plan["goal"]["seeds"])}
    pairs = _paired(rows, plan["classes"]["contrasts"], plan["goal"]["seeds"])
    assert _query_decision(pairs)["action"] == "replicate"
    for name in ("original", "selection", "incumbent", "capacity"):
        values = pairs[name][metric]["per_seed"]
        old, values[-1] = values[-1], 0.
        expected = "keep_control" if name in ("incumbent", "capacity") else "stop_variant"
        assert _query_decision(pairs)["action"] == expected
        values[-1] = old
    pairs["selection"][metric]["per_seed"].pop()
    with pytest.raises(schema.Blocked):
        _query_decision(pairs)
