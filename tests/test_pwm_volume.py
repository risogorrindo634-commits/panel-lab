"""01 §3、§9，04 §2、§4。锚点的任务读出与通用字段组隔离，五种配方必须可区分。"""
from dataclasses import replace
from itertools import product
from pathlib import Path

import pytest

torch = pytest.importorskip("torch", reason="03 §2：活动分支需要张量运算")

from experiments.pwm import pilot
from experiments.pwm.bridge_probe import _batch, _check, probe
from experiments.pwm.bridge_review import review
from launcher import device_pool
from model.activity import Activity, _within_window, check_activity
from model.config import ConfigError, ModelConfig, parse_recipe
from model.errors import ModelError
from model.net import PanelNet, load_weights, save_model
from panel_io.meta import meta_fingerprint
from rsi import pwm_pilot, schema


ROOT = Path(__file__).resolve().parents[1]
MODES = ("full", "total", "profile", "zero", "sorted")


def _recipe(mode):
    pair = pwm_pilot.volume_proposal(ROOT / "recipes")["pair"]
    raw = pair["pwm_volume_" + mode if mode != "off" else pwm_pilot.VOLUME_PARENT]
    return parse_recipe(raw, path=None, tasks=("drop_50",)).model


def test_disjoint_input_masks_and_original_activity():
    """两段遮蔽的是坐标，后段仍可含规模信息，不能据此认定统计独立。"""
    torch.manual_seed(17)
    x = torch.rand(5, 12, 3)
    seen = torch.ones(5, 12, 1)
    seen[0] = 0
    seen[1:, ::3] = 0
    raw = Activity("qualified", 64, 0.)
    out = {mode: Activity("qualified", 64, 0., view=mode).features(x, seen) for mode in MODES}
    full = out["full"]
    assert full.shape == (5, 36) and torch.equal(full, raw.features(x, seen))
    assert torch.equal(full, out["total"] + out["profile"])
    assert not out["total"][:, 6:].count_nonzero() and out["total"][:, :6].count_nonzero()
    assert not out["profile"][:, :6].count_nonzero() and out["profile"][:, 6:].count_nonzero()
    assert not out["zero"].count_nonzero() and out["full"][0].count_nonzero()
    assert all(torch.isfinite(v).all() for v in out.values())
    torch.testing.assert_close(raw.features(x + 10 * (1 - seen), seen), full, atol=0, rtol=0)
    # 主网的原口径将缺席视为该周零次。出席位仍由状态模型独立读取。
    assert torch.equal(raw.features(x * seen, torch.ones_like(seen)), full)


def test_sort_only_removes_week_positions_within_each_readout_block():
    cells = torch.tensor(list(product((-2., 0., 2., 3.), repeat=4)))[:, None, :, None]
    assert torch.equal(_within_window(cells), cells.sort(dim=2).values)
    raw = Activity("qualified", 64, 0.)
    alternative = Activity("qualified", 64, 0., view="sorted")
    x = torch.arange(12.).log1p()[None, :, None].expand(1, 12, 3)
    within = x.view(1, 3, 4, 3).flip(2).flatten(1, 2)
    seen = torch.ones(1, 12, 1)
    a, b = raw.features(x, seen), raw.features(within, seen)
    assert not torch.allclose(a, b)
    torch.testing.assert_close(alternative.features(within, seen), a)
    assert not torch.allclose(alternative.features(x.flip(1), seen), a)


@pytest.mark.parametrize("mode", MODES)
def test_readout_preserves_causal_states_and_recovers_after_reload(tmp_path, mode):
    metas, plan = pilot._geometry()
    fingerprint = meta_fingerprint(metas[0])
    cfg = _recipe(mode)
    check_activity(metas[0], "drop_50", cfg.activity)
    torch.manual_seed(29)
    m = PanelNet(cfg, fingerprint, plan=plan).eval()
    torch.manual_seed(29)
    old = PanelNet(_recipe("off"), fingerprint, plan=plan).eval()
    b = _batch(6, plan)
    fit = b._replace(numeric=m.numeric_columns(b.numeric))
    for v in (old, m):
        v.norm.fit_from_batches([fit])
        v.norm.fit_bins_from_batches([fit])
    assert m.mix.audit() == dict(old.mix.audit(), version=10, volume=mode)
    assert torch.equal(old.body(old.input_stage(b)), m.body(m.input_stage(b)))
    # 既有对照网络在任务头处接收的同一组人、同一批末期历史。即使计数坐标置零，投影仍有偏置。
    z = m(b)
    assert torch.isfinite(z).all() and not torch.equal(old(b), z)
    z.sum().backward()
    assert m.activity.project[-1].weight.grad.count_nonzero()
    assert bool(m.activity.project[0].weight.grad.count_nonzero()) == (mode != "zero")
    loaded = PanelNet(ModelConfig.from_json(cfg.to_json()), fingerprint, plan=plan).eval()
    save_model(m, tmp_path)
    load_weights(loaded, tmp_path)
    assert torch.equal(z, loaded(b))
    other = replace(cfg, pwm_volume="profile" if mode == "full" else "full")
    with pytest.raises(ModelError, match="结构"):
        load_weights(PanelNet(other, fingerprint, plan=plan), tmp_path)
    alt = PanelNet(replace(cfg, column_chunks=8, recompute_chunks=True), fingerprint, plan=plan)
    alt.load_state_dict(m.state_dict())
    assert _check(m, alt, b)["future_gradient"] == 0


@pytest.mark.parametrize("change", [
    dict(pwm_volume="unknown"), dict(pwm_volume="off"), dict(activity="multi"), dict(activity="off"),
    dict(pwm="block"), dict(pwm="off", pwm_state=True), dict(pwm_causal=False), dict(pwm_state=True),
    dict(use_shortcut=True), dict(tasks=("other",)), dict(tasks=("drop_50", "other")),
])
def test_readout_is_never_enabled_implicitly(change):
    with pytest.raises(ConfigError):
        replace(_recipe("full"), **change)


def test_conflicting_columns_task_or_mode_are_rejected():
    metas, plan = pilot._geometry()
    with pytest.raises(ModelError):
        check_activity(metas[0], "other", "qualified")
    with pytest.raises(ModelError):
        PanelNet(_recipe("full"), "synthetic", plan=replace(plan, numeric=plan.numeric[::-1]))
    for view in ("full", "unknown"):
        with pytest.raises(ModelError):
            Activity("multi", 8, 0., view=view)
    assert "pwm_volume" not in _recipe("off").to_json()


def test_volume_binding_and_counterexamples():
    v = pwm_pilot.volume_proposal(ROOT / "recipes")
    q = pilot.proposal(ROOT / "recipes", volume=True)
    old = pwm_pilot.axis_proposal(ROOT / "recipes")
    assert q["protocol"]["classes"] == v["classes"] and q["protocol"]["goal"] == v["goal"]
    assert q["pilot"]["trials"] == 24 and q["pilot"]["test_queries"] == 0
    assert not q["training_authorized"] and not q["registrable"]
    assert device_pool.plan_family(v) == device_pool.plan_family(old)
    assert device_pool.workload(v) != device_pool.workload(old)
    assert device_pool.job_hours(v, 7199) == 48
    pair, base = v["pair"], pwm_pilot.VOLUME_PARENT
    names = ["pwm_volume_" + k for k in MODES]
    assert list(pair) == v["classes"]["order"] == ["joint_E", "joint_J", names[0], base, *names[1:]]
    for k in ("joint_E", "joint_J", base):
        assert pair[k] == old["pair"][k]
    assert all(m["train"] == pair[base]["train"] for m in pair.values())
    assert len({schema.digest(m["model"]) for m in pair.values()}) == 8
    for mode, name in zip(MODES, names, strict=True):
        assert pair[name]["model"] == dict(pair[base]["model"], pwm_volume=mode, activity="qualified")
        assert q["shapes"][name]["parameters"] == q["shapes"][base]["parameters"] + 6528
        assert q["shapes"][name]["recipe_sha256"] == schema.digest(pair[name])
    with pytest.raises(schema.Blocked):
        pilot.proposal(ROOT / "recipes", axis=True, pool=True)
    with pytest.raises(schema.Blocked):
        probe(ROOT / "recipes", "pwm_volume_full", axis=True)
    with pytest.raises(schema.Blocked):
        review(ROOT, [], volume=True, axis=True)
