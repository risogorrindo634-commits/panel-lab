"""01 §8、04 §4。用可手算片段区分配对、顺序、缺期和额外容量，不接触真实回传。"""
from dataclasses import replace
from pathlib import Path

import pytest

torch = pytest.importorskip("torch", reason="03 §2：片段检索需要张量运算")

from experiments.pwm import pilot
from experiments.pwm.bridge_probe import _cadence_batch, _check, probe
from experiments.pwm.bridge_review import _analog_decision, _paired, review
from launcher import device_pool, pwm_training
from model.analog import AnalogReadout
from model.columns import return_indices
from model.config import ANALOG_MODES, ConfigError, ModelConfig, parse_recipe
from model.errors import ModelError
from model.net import PanelNet, load_weights, save_model
from panel_io.meta import meta_fingerprint
from rsi import pwm_pilot as plans, schema
from tools import research_memory


ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT/"recipes"
MAIN, BASE = "pwm_analog_follow", "pwm_volume_total"


def _input(layout, days):
    x = torch.zeros(len(days), 12, layout.n_numeric)
    x[:, :, list(return_indices(layout))] = days.float().log1p().view(-1, 12, 7)
    return x, torch.ones(len(days), 12, 1)


def test_no_overlap_between_key_its_following_and_the_query():
    _, layout = pilot._geometry()
    days = (torch.arange(84) % 19).float().view(1, 84)
    x, seen = _input(layout, days)
    layer = AnalogReadout(layout, 64, "follow")
    q, k, v, valid = layer.features(x, seen)
    assert q.shape == (1, 28) and k.shape == (1, 15, 28) and v.shape == (1, 15, 8) and valid.all()
    torch.testing.assert_close(q[:, :14], days[:, 70:].log1p()/4)
    for i in range(15):
        torch.testing.assert_close(k[:, i, :14], days[:, i:i+14].log1p()/4)
        target = days[:, i+14:i+42].reshape(1, 4, 7)
        torch.testing.assert_close(v[:, i, :4], target.sum(-1).log1p()/4)
        torch.testing.assert_close(v[:, i, 4:], (target > 0).float().mean(-1))
    # 留出最近四周，不允许其任一天作为历史值。最近两周只改变查询。
    days[:, 56:] = 200.
    new, keys, values, _ = layer.features(*_input(layout, days))
    assert not torch.equal(q, new) and torch.equal(k, keys) and torch.equal(v, values)
    # 改最后一项值的最后一天。不能改变任何一个历史键及其余十四个后续。
    days[:, 55] = 90.
    _, same, after, _ = layer.features(*_input(layout, days))
    assert torch.equal(k, same) and torch.equal(v[:, :-1], after[:, :-1])
    assert not torch.equal(v[:, -1], after[:, -1])


def test_retrieving_a_different_successor_changes_the_context():
    _, layout = pilot._geometry()
    days = (torch.arange(84) + 1).float()[None, :]
    days[:, 70:] = days[:, :14]
    x, seen = _input(layout, days)
    net = AnalogReadout(layout, 64, "follow")
    shifted = AnalogReadout(layout, 64, "rotated")
    with torch.no_grad():
        net.metric.weight.zero_()
        net.metric.weight[:, 0] = 80
        shifted.load_state_dict(net.state_dict())
    q, k, values, valid = net.features(x, seen)
    q2, k2, wrong, keep = shifted.features(x, seen)
    assert torch.equal(q, q2) and torch.equal(k, k2) and torch.equal(valid, keep)
    assert torch.equal(wrong, values.roll(-7, dims=1))
    _, ctx, w = net.attend(q, k, values, valid)
    _, bad, alt = shifted.attend(q2, k2, wrong, keep)
    assert torch.equal(w, alt) and (w[:, :, 0] > .999).all()
    torch.testing.assert_close(ctx.view(4, 8), values[:, 0].expand(4, 8))
    torch.testing.assert_close(bad.view(4, 8), values[:, 7].expand(4, 8))
    assert not torch.equal(ctx, bad)
    uniform = AnalogReadout(layout, 64, "uniform")
    _, averaged, equal = uniform.attend(q, k, values, valid)
    torch.testing.assert_close(equal, torch.ones_like(w)/15)
    torch.testing.assert_close(averaged.view(4, 8), values.mean(1).expand(4, 8))


@pytest.mark.parametrize("size", [0, 1, 2, 3, 8, 14, 15])
def test_rotation_preserves_valid_values_even_with_holes(size):
    ix = torch.tensor([1, 10, 12, 5, 9, 3, 2, 11, 4, 6, 8, 13, 14, 7, 0])[:size].sort().values
    valid = torch.zeros(1, 15, dtype=torch.bool)
    valid[0, ix] = True
    values = torch.arange(15*8).float().reshape(1, 15, 8) + 1
    out = AnalogReadout.rotate(values, valid)
    assert torch.equal(out[valid], values[valid].roll(-(size//2), dims=0))
    assert not out[~valid].any()


@pytest.mark.parametrize("mode", ANALOG_MODES)
def test_missing_values_are_excluded_and_users_do_not_interact(mode):
    _, layout = pilot._geometry()
    layer = AnalogReadout(layout, 64, mode)
    torch.nn.init.normal_(layer.output.weight, std=.02)
    days = torch.arange(84).expand(5, 84).clone()
    days[1] = 0
    x, present = _input(layout, days)
    present[0] = 0
    present[2, 0] = 0
    present[3, 10] = 0
    x[0] = float("nan")
    x[2, 0] = float("inf")
    q, keys, after, valid = layer.features(x, present)
    assert valid.sum(-1).tolist() == [0, 15, 8, 0, 15]
    assert valid[2, 7:].all()
    if mode.startswith("binary"):
        assert not q[:, :14].any() and not keys[:, :, :14].any()
        assert after[4].abs().sum() > 0
    _, _, w = layer.attend(q, keys, after, valid)
    assert not w[~valid[:, None].expand_as(w)].any()
    torch.testing.assert_close(w[1], torch.full_like(w[1], 1/15))
    x.requires_grad_()
    y = layer(x, present)
    assert not y[[0, 3]].any() and y[1].abs().sum() > 0 and torch.isfinite(y).all()
    y[2].sum().backward()
    assert torch.isfinite(x.grad).all() and not x.grad[2, 0].any()
    assert not x.grad[[0, 1, 3, 4]].any() and x.grad[2].abs().sum() > 0
    # 查询与值之间的两周空隙不能通过本读出泄漏。
    assert not x.grad[:, 8:10].any()
    changed = x.detach().clone()
    changed[4] = 3.
    assert torch.equal(y[:4], layer(changed, present)[:4])


@pytest.mark.parametrize("mode", ANALOG_MODES)
def test_analog_branch_reaches_prediction_and_reloads(tmp_path, mode):
    metas, layout = pilot._geometry()
    fp = meta_fingerprint(metas[0])
    plan = plans.analog_proposal(DIR)
    cfg = parse_recipe(plan["pair"]["pwm_analog_"+mode], path=None, tasks=("drop_50",)).model
    torch.manual_seed(17)
    sample = _cadence_batch(16, layout)
    nets = []
    for setting in (cfg, replace(cfg, pwm_analog="off")):
        torch.manual_seed(17)
        model = PanelNet(setting, fp, plan=layout).eval()
        model.norm.fit_from_batches([sample])
        model.norm.fit_bins_from_batches([sample])
        nets.append(model)
    net, parent = nets
    assert net.mix.audit()["version"] == 17 and net.mix.audit()["analog"] == mode
    assert "pwm_analog" not in parent.cfg.to_json()
    assert torch.equal(net(sample), parent(sample))
    net(sample).sum().backward()
    assert net.analog.output.weight.grad.abs().sum() > 0
    torch.nn.init.normal_(net.analog.output.weight, std=.02)
    assert not torch.equal(net(sample), parent(sample))
    chunks = PanelNet(replace(cfg, column_chunks=8, recompute_chunks=True), fp, plan=layout)
    chunks.load_state_dict(net.state_dict())
    checks = _check(net, chunks, sample)
    assert checks["analog_spans"] == 15 and checks["future_gradient"] == 0 and checks["prefix_unchanged"]
    net.eval()
    save_model(net, tmp_path)
    order = [0, 1, 2, *range(layout.n_numeric-1, 2, -1)]
    moved = replace(layout, numeric=tuple(layout.numeric[i] for i in order),
                    numeric_group_ids=tuple(layout.numeric_group_ids[i] for i in order))
    copy = PanelNet(ModelConfig.from_json(cfg.to_json()), fp, plan=moved).eval()
    load_weights(copy, tmp_path)
    assert torch.equal(net(sample), copy(sample._replace(numeric=sample.numeric[:, :, order])))
    wrong = replace(cfg, pwm_analog="rotated" if mode == "follow" else "follow")
    with pytest.raises(ModelError, match="结构"):
        load_weights(PanelNet(wrong, fp, plan=layout), tmp_path)


def test_reject_ambiguous_designs():
    _, layout = pilot._geometry()
    layer = AnalogReadout(layout, 64, "follow")
    x, seen = _input(layout, torch.ones(1, 84))
    with pytest.raises(ModelError):
        layer(x[:, :-1], seen[:, :-1])
    with pytest.raises(ModelError):
        AnalogReadout(replace(layout, numeric_group_ids=(0,)*layout.n_numeric), 64, "follow")
    with pytest.raises(ModelError):
        AnalogReadout(layout, 64, "other")
    cfg = parse_recipe(plans.analog_proposal(DIR)["pair"][MAIN], path=None, tasks=("drop_50",)).model
    for change in (dict(pwm_analog=True), dict(pwm_analog="other"), dict(pwm_return="days"),
                   dict(pwm_field_projection="shared"), dict(pwm_volume="full"), dict(use_shortcut=True),
                   dict(pwm_align="all"), dict(pwm_state=True), dict(pwm_causal=False), dict(n_layers=2)):
        with pytest.raises(ConfigError):
            replace(cfg, **change)
    with pytest.raises(schema.Blocked):
        probe(DIR, MAIN, analog=True, boundary=True)
    with pytest.raises(schema.Blocked):
        review(ROOT, [], analog=True, projection=True)
    with pytest.raises(schema.Blocked):
        pilot.proposal(DIR, analog=True, weekalign=True)


def test_analog_uses_matched_control_and_registered_scope(monkeypatch):
    monkeypatch.setattr(plans, "proposal", lambda code: plans.analog_proposal(code/"recipes"))
    plan = pwm_training.proposal(ROOT)
    prior = plans.boundary_proposal(DIR)
    spec = pilot.proposal(DIR, analog=True)
    assert spec["protocol"]["trials"] == 24 and spec["protocol"]["goal"]["primary"] == MAIN
    assert plan == plans.analog_proposal(DIR) and plan["goal"]["primary"] == MAIN
    assert plan["classes"]["order"] == ["joint_E", "joint_J", MAIN, BASE,
                                        *("pwm_analog_" + m for m in ANALOG_MODES[1:])]
    assert device_pool.plan_family(plan) == device_pool.plan_family(prior)
    assert device_pool.workload(plan) != device_pool.workload(prior)
    for arm in ("joint_E", "joint_J", BASE):
        assert plan["pair"][arm] == prior["pair"][arm]
    base = plan["pair"][BASE]
    for mode in ANALOG_MODES:
        arm = "pwm_analog_" + mode
        cfg = plan["pair"][arm]
        assert cfg["train"] == base["train"] and cfg["model"] == dict(base["model"], pwm_analog=mode)
        assert spec["shapes"][arm]["parameters"] == spec["shapes"][BASE]["parameters"] + 9216
        assert spec["shapes"][arm]["recipe_sha256"] == schema.digest(cfg)
    scope = dict(route="pwm-public-v1", dataset="yambda_5b", task="drop_50", train_ends=list(range(11, 20)),
                 evidence_sha256="2"*64, inputs_sha256="3"*64)
    job = pwm_training.proposal(ROOT, scope=scope)
    brief = research_memory.proposed(ROOT, scope)
    assert brief["proposal"] == schema.digest(job) and job["goal"]["primary"] == MAIN
    note = research_memory.window_note(ROOT, scope, brief["proposal"], [])
    record = dict(design="analog", primary=MAIN, proposal=brief["proposal"], memory=note)
    links = research_memory.window_links(ROOT/"doc"/"research", record)
    assert links["matches"] > 0 and all(h["status"] == "transfer" for h in links["hits"])


@pytest.mark.parametrize("metric", ["val_auc", "val_ap"])
def test_decision_requires_consistency_across_three_seeds(metric):
    plan = plans.analog_proposal(DIR)
    rows = {(arm, seed): {"val_auc": .8 if arm == MAIN else .6-i*.01+j*.02,
                          "val_ap": .7 if arm == MAIN else .5-i*.01-j*.01}
            for i, arm in enumerate(plan["classes"]["order"]) for j, seed in enumerate(plan["goal"]["seeds"])}
    pairs = _paired(rows, plan["classes"]["contrasts"], plan["goal"]["seeds"])
    assert _analog_decision(pairs)["action"] == "replicate"
    diff = [a-b for a, b in zip(pairs["follow"][metric]["per_seed"],
                                pairs["follow_binary"][metric]["per_seed"], strict=True)]
    assert pairs["analog_interaction"][metric]["per_seed"] == pytest.approx(diff)
    for name in ("original", "amplitude", "retrieval", "follow", "incumbent", "capacity"):
        values = pairs[name][metric]["per_seed"]
        old, values[-1] = values[-1], 0.
        expected = "keep_control" if name in ("incumbent", "capacity") else "stop_variant"
        assert _analog_decision(pairs)["action"] == expected
        values[-1] = old
    pairs["follow"][metric]["per_seed"].pop()
    with pytest.raises(schema.Blocked):
        _analog_decision(pairs)
