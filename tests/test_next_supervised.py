"""01 §6、§8，03 §1，04 §4。NEXT 监督接入的反例，合成数字不作业务结论。"""
from dataclasses import replace
from pathlib import Path

import pytest

torch = pytest.importorskip("torch", reason="03 §2：NEXT 验证需要张量运算")

from experiments.pwm import pilot
from experiments.pwm.bridge_probe import _batch, _check, _reference_inputs
from experiments.pwm.bridge_review import review
from experiments.pwm.next_config import Options, Panel, Task
from experiments.pwm.next_full import Core, NextFull
from launcher import device_pool, pwm_training
from model.columns import ColumnPlan
from model.config import ConfigError, ModelConfig, parse_recipe
from model.errors import ModelError
from model.net import PanelNet, load_init, load_weights, save_model
from model.next_supervised import present, sample_rows
from rsi import pwm_pilot as plans, schema
from tools import research_memory

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / "recipes"
LAYOUT = ColumnPlan(numeric=("a", "b", "c", "d", "e"), groups=("one", "two", "three"),
                    numeric_group_ids=(0, 1, 0, 2, 1), n_periods=4)
ARMS = [plans.NEXT_MAIN, plans.NEXT_FACTORED]


@pytest.fixture(scope="module", autouse=True)
def _threads():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def _config(arm=ARMS[0]):
    return parse_recipe(plans.next_supervised_proposal(DIR)["pair"][arm], path=None, tasks=("drop_50",)).model


@pytest.mark.parametrize("arm", ARMS)
def test_exact_core_and_query_without_pretraining_or_labels(arm):
    torch.manual_seed(17)
    cfg = _config(arm)
    model = PanelNet(cfg, "example", plan=LAYOUT).eval()
    opts = Options(init="random", auxiliary=0., attention=model.mix.attention)
    panel = Panel(("a__x", "b__x", "a__y", "c", "b__y"), (), (Task("drop_50"),))
    ref = Core(panel, opts)
    batch = _batch(8, LAYOUT)
    batch.numeric[5, -1].zero_()
    with pytest.raises(ModelError, match="校准"):
        model(batch)
    model.mix.fit([batch])
    assert model.mix.groups == ref.tokenizer.groups == [[0, 2], [1, 4], [3]]
    assert not any(x.startswith(("event_head.", "cell_head.", "value_head.")) for x in model.state_dict())
    ref.fit_stats(batch.numeric, present(batch))
    torch.testing.assert_close(ref.tokenizer.edges, model.mix.edges, atol=0, rtol=0)
    ref.tokenizer.load_state_dict({k: model.mix.state_dict()[k] for k in ref.tokenizer.state_dict()})
    ref.backbone.load_state_dict(model.body.state_dict())
    full = NextFull(ref).eval()
    full.readout.load_state_dict(model.readout.state_dict())
    full.heads[0].load_state_dict(model.head.state_dict())
    with torch.no_grad():
        _, representations, logits = full._shared(batch.numeric, None, present(batch))
        torch.testing.assert_close(model.representation(batch), representations[:, 0], atol=1e-6, rtol=0)
        torch.testing.assert_close(model(batch), logits[:, 0], atol=1e-6, rtol=0)
        assert torch.equal(model(batch._replace(label=torch.ones(8))), model(batch))
        assert not representations[0].any()
        assert model.input_stage(batch)[5, -1].any()
        assert not model.input_stage(batch)[0].any()
    assert model.param_counts()["body"] == 4823680 + 262912
    assert model.param_counts()["head"] == 66049


@pytest.mark.parametrize("arm", ARMS)
def test_shape_causality_and_full_width_device_probe(arm, tmp_path):
    _, layout = pilot._geometry()
    cfg = _config(arm)
    torch.manual_seed(17)
    net = PanelNet(cfg, "example", plan=layout)
    _reference_inputs(net, layout, _batch)
    baseline = PanelNet(replace(cfg, column_chunks=1), "example", plan=layout)
    save_model(net, tmp_path)
    load_weights(baseline, tmp_path)
    assert net.n_params == baseline.n_params == 6789233
    stats = _check(net, baseline, _batch(8, layout))
    assert stats["slots"] == 18 and stats["body_history_visible"] and stats["prefix_unchanged"]
    assert stats["future_gradient"] == 0 and stats["active_gradients"] > 0
    assert stats["output_error"] <= 1e-6 and stats["gradient_error"] <= 1e-5
    assert max(s.stop-s.start for s in net.column_chunks) == 16
    with pytest.raises(ModelError, match="继承"):
        load_init(net, tmp_path)


def test_registry_values_and_training_only():
    sample = _batch(8, LAYOUT)
    x = torch.zeros_like(sample.numeric)
    x[0] = -1000
    x[1, 0] = -1200
    x[6, 3, 0] = -101  # 01 §6 的普通有限值，没有合成样例专用哨兵。
    x[7] = 999
    sample = sample._replace(numeric=x)
    sample.pad_mask[-1] = 0
    model = PanelNet(_config(), "example", plan=LAYOUT)
    with pytest.raises(ModelError, match="无标签"):
        model.mix.fit([sample._replace(label=torch.zeros(8))])
    model.mix.fit([sample])
    assert model.mix.edges.min() == -101 and model.mix.edges.max() <= 1
    with pytest.raises(ModelError, match="重拟合"):
        model.mix.fit([sample])
    def part(index):
        return type(sample)(*(v[index] if v is not None else None for v in sample))
    sample.numeric.copy_(torch.arange(x.numel()).reshape_as(x))
    a, n = sample_rows([sample], 5, limit=4)
    b, m = sample_rows([part(slice(0, 4)), part(slice(4, 8))], 5, limit=4)
    assert (n, m) == (1, 2) and a.shape == (4, 5) and torch.equal(a, b)
    assert a.max() < sample.numeric[7].min()


def test_canonical_layout_reload_and_bad_stats(tmp_path):
    cfg = _config()
    model = PanelNet(cfg, "example", plan=LAYOUT).eval()
    batch = _batch(8, LAYOUT)
    model.mix.fit([batch])
    save_model(model, tmp_path)
    reverse = replace(LAYOUT, numeric=LAYOUT.numeric[::-1], numeric_group_ids=LAYOUT.numeric_group_ids[::-1])
    changed = replace(LAYOUT, numeric_group_ids=(0, 1, 1, 2, 0))
    for scheme in (reverse, changed):
        with pytest.raises(ModelError, match="分组"):
            load_weights(PanelNet(cfg, "example", plan=scheme), tmp_path)
    with pytest.raises(ModelError, match="骨干"):
        load_weights(PanelNet(_config(ARMS[1]), "example", plan=LAYOUT), tmp_path)
    other = PanelNet(cfg, "example", plan=LAYOUT).eval()
    load_weights(other, tmp_path)
    assert torch.equal(model(batch), other(batch))
    for name in ("calibrated", "edges", "bin_count"):
        state = dict(model.state_dict())
        del state["mix." + name]
        with pytest.raises(ModelError):
            other.load_state_dict(state, strict=False)
        with pytest.raises(ModelError, match="校准"):
            other(batch)
    for name in ("calibrated", "edges", "bin_count", "signature", "inverse", "perm"):
        state = dict(model.state_dict())
        state["mix."+name] = torch.zeros_like(state["mix."+name])
        with pytest.raises(ModelError):
            other.load_state_dict(state)
        with pytest.raises(ModelError, match="校准"):
            other(batch)


@pytest.mark.parametrize("change", [dict(n_layers=5), dict(use_shortcut=True), dict(pwm="local"),
                                    dict(pwm_state=False), dict(enc_layers=1), dict(pwm_causal=False),
                                    dict(activity="qualified"), dict(pwm_backbone="next_unknown"),
                                    dict(pwm_grouping="single"), dict(pwm_backbone=True)])
def test_no_silent_fallback(change):
    with pytest.raises(ConfigError):
        replace(_config(), **change)
    assert "pwm_backbone" not in ModelConfig().to_json()


def test_reject_extra_inputs_and_auxiliary_losses():
    for raw in (replace(LAYOUT, n_static_numeric=1), replace(LAYOUT, n_periods=65),
                replace(LAYOUT, hist=("lag",), hist_group_ids=(0,), hist_reveal_lags=(4,))):
        with pytest.raises(ModelError, match="纯数值面板"):
            PanelNet(_config(), "example", plan=raw)
    plan = plans.next_supervised_proposal(DIR)
    for train in (dict(pretrain_epochs=1), dict(aux_weight=.1), dict(forecast_weight=.1), dict(init_groups=["body"])):
        row = plan["pair"][plans.NEXT_MAIN]
        with pytest.raises(ConfigError):
            parse_recipe(dict(row, train={**row["train"], **train}), path=None, tasks=("drop_50",))


def test_plan_layout_and_single_scope_memory():
    proposal = plans.next_supervised_proposal(DIR)
    assert proposal == pwm_training.proposal(ROOT)
    assert device_pool.plan_family(proposal) == device_pool.plan_family(plans.survival_proposal(DIR))
    assert proposal["classes"]["order"] == ["joint_E", "joint_J", ARMS[0], plans.NEXT_PARENT, ARMS[1]]
    cfg = pilot.proposal(DIR, next_supervised=True)
    assert cfg == pilot.proposal(DIR)
    assert cfg["pilot"]["trials"] == 15 and cfg["pilot"]["test_queries"] == 0
    assert cfg["shapes"][ARMS[0]]["cost"]["score_bytes_per_layer"] > cfg["shapes"][ARMS[1]]["cost"]["score_bytes_per_layer"]
    with pytest.raises(schema.Blocked):
        review(ROOT, [], survival=True, next_supervised=True)
    scope = dict(route="pwm-public-v1", dataset="yambda_5b", task="drop_50", train_ends=[19],
                 evidence_sha256="2"*64, inputs_sha256="3"*64)
    actual = pwm_training.proposal(ROOT, scope=scope)
    assert all(not row["train"]["joint"] for row in actual["pair"].values())
    note = research_memory.window_note(ROOT, scope, schema.digest(actual), [])
    assert note["use"] == []
    with pytest.raises(ValueError):
        research_memory.window_note(ROOT, scope, schema.digest(actual), [], same_window_as="vc")


def test_supervised_public_design_matches_the_frozen_arm_order():
    from tools import research_pages, system_monitor

    design = dict(
        key="next_supervised", primary="pwm_next_joint",
        design=[["joint_E", "E", "主力单网"], ["joint_J", "J", "工作对照"],
                ["pwm_next_joint", "NJ", "六层块因果联合注意力，随机初始化"],
                ["pwm_volume_total", "AV", "仅四周总量"],
                ["pwm_next_factored", "NF", "六层同期字段与历史状态分解注意力"]],
        contrasts=[["NJ", "AV"], ["NJ", "NF"], ["NJ", "J"], ["NJ", "E"]],
    )
    proposal = plans.next_supervised_proposal(DIR)
    assert [row[0] for row in design["design"]] == proposal["classes"]["order"]
    assert design["primary"] == plans.NEXT_MAIN
    assert research_pages.digest(research_pages.encode(design).rstrip(b"\n")) == system_monitor.WINDOW_DESIGNS[design["key"]]


def test_supervised_uses_the_standard_ledger_report_and_inference(tmp_path):
    """01 §8、03 §1。用最小纯数值合成面板检查完整入口，不读测试标签或查询判定。"""
    import json
    import predict
    import train
    from test_shuffle import _split
    from panel_io.views import export_view

    panel = tmp_path / "panel"
    _split(panel)
    training, inference = tmp_path/"train", tmp_path/"inference"
    export_view(panel, training, training=True)
    export_view(panel, inference, training=False)
    recipe = plans.next_supervised_proposal(DIR)["pair"][plans.NEXT_MAIN]
    recipe["train"].update(batch_size=32, joint=False, epochs=1)
    spec, model, out = tmp_path/"recipe.json", tmp_path/"trained", tmp_path/"pred"
    spec.write_text(json.dumps(recipe))
    common = ["--task", "primary", "--quiet"]
    assert train.main(common + ["--panel", str(training), "--seed", "17", "--recipe", str(spec), "--out", str(model)]) == 0
    report = json.loads((model/train.TRAIN_REPORT_FILE).read_text())
    layout = json.loads((model/train.CONFIG_FILE).read_text())["pwm_layout"]
    assert not report["pretrain_panels"] and report["data_usage"]
    assert not layout["pretraining"] and layout["backbone"] == "next_supervised"
    assert predict.main(common + ["--panel", str(inference), "--model", str(model), "--out", str(out)]) == 0
    assert any(out.iterdir())
