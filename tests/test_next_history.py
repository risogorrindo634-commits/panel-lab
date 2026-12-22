"""01 §8–9、03 §1–3、04 §2。NEXT 同窗两阶段反例，仅用合成输入。"""
import json
import os
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
from experiments.pwm.bridge_probe import _batch
from experiments.pwm.next_config import Panel, Task
from experiments.pwm.next_full import Core
from experiments.pwm.next_losses import auxiliary
from launcher import core
from model.columns import ColumnPlan
from model.config import ConfigError, parse_recipe
from model.errors import ModelError, TrainError
from model.net import PanelNet, save_model, load_weights
from model.next_steps import freeze, historical_forward, optimizer
from model.next_supervised import present
from rsi import pwm_pilot as pilot, schema

ROOT = Path(__file__).resolve().parents[1]
PLAN = ColumnPlan(numeric=("a", "b", "c", "d", "e"), groups=("one", "two", "three"),
                  numeric_group_ids=(0, 1, 0, 2, 1), n_periods=4)


@pytest.fixture(scope="module", autouse=True)
def _cpu():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def _recipe(arm=pilot.FULL):
    return pilot.next_full_proposal(ROOT/"recipes")["pair"][arm]


def _model(arm=pilot.FULL):
    torch.manual_seed(17)
    cfg = parse_recipe(_recipe(arm), path=None, tasks=("primary",))
    model = PanelNet(cfg.model, "test", plan=PLAN)
    batch = _batch(8, PLAN)
    model.mix.fit([batch])
    return model, batch


@pytest.mark.parametrize("change", [
    dict(pretrain_epochs=0), dict(pretrain_epochs=True), dict(pretrain_epochs=-1), dict(pretrain_lr=0),
    dict(pretrain_lr=float("inf")), dict(freeze_epochs=True), dict(freeze_epochs=10),
    dict(history_aux=-1), dict(history_aux=1.2), dict(ema_samples=3), dict(joint=True), dict(init_groups=["body"]),
])
def test_reject_silent_fallbacks(change):
    rec = _recipe()
    rec["train"].update(change)
    with pytest.raises(ConfigError):
        parse_recipe(rec, path=None)


def test_registered_design_preserves_comparisons():
    plan = pilot.next_full_proposal(ROOT/"recipes")
    assert plan["goal"]["primary"] == pilot.FULL and not plan["goal"]["test_queries"]
    assert len(plan["pair"]) == 6 and plan["goal"]["seeds"] == [17, 29, 43]
    for name, cfg in plan["pair"].items():
        schema.recipe(cfg)
        assert schema.digest(cfg) == plan["classes"]["recipes"][name]
        assert parse_recipe(cfg, path=None, tasks=("primary",)).train.joint is False
    initialized = _recipe(pilot.INITIALIZED)
    assert _recipe()["train"] == dict(initialized["train"], history_aux=.1)
    assert _recipe()["model"] == initialized["model"]
    assert plan["classes"]["contrasts"]["initialization"] == [pilot.INITIALIZED, pilot.RANDOM]
    rec = _recipe(pilot.RANDOM)
    rec["train"]["pretrain_epochs"] = 1
    with pytest.raises(ConfigError):
        parse_recipe(rec, path=None)


def test_targets_match_original_and_have_no_label_or_future_path(tmp_path):
    model, batch = _model()
    valid = present(batch)
    ref = Core(Panel(("a__x", "b__x", "a__y", "c", "b__y"), (), (Task("primary"),)))
    ref.tokenizer.load_state_dict({k: model.mix.state_dict()[k] for k in ref.tokenizer.state_dict()})
    ref.backbone.load_state_dict(model.body.state_dict())
    ref.value_head.load_state_dict(model.pretext.value.state_dict())
    ref.cell_head.load_state_dict(model.pretext.cell.state_dict())
    torch.manual_seed(29)
    _, _, _, mask = model.mix.encode(batch, supervise=True, mask=True)
    encoded = ref.encode(batch.numeric, None, valid, pretraining=True, masked=mask)
    reference = auxiliary(ref, encoded, None, mcm=True)
    torch.manual_seed(29)
    total, terms, _ = historical_forward(model, batch, pretrain=True)
    for name, (loss, n) in terms.items():
        assert n.item() == reference.counts[name] > 0
        torch.testing.assert_close(loss, reference.terms[name], atol=1e-6, rtol=0)
    torch.testing.assert_close(total, reference.loss, atol=1e-6, rtol=0)
    # 与网络真正收到的输入对照，任意替换被遮住的原值都不能影响骨干。
    torch.manual_seed(29)
    changed = batch._replace(numeric=batch.numeric.masked_fill(mask, 7.))
    tok, _, u, second = model.mix.encode(changed, supervise=True, mask=True)
    torch.manual_seed(29)
    original, _, original_u, _ = model.mix.encode(batch, supervise=True, mask=True)
    assert torch.equal(second, mask) and torch.equal(tok, original) and not torch.equal(u, original_u)
    with pytest.raises(ModelError, match="标签"):
        historical_forward(model, batch._replace(label=torch.ones(8)), pretrain=True)
    total.backward()
    for param in (model.mix.mask_embed, model.pretext.value.output.weight, model.pretext.cell.outputs[0].weight):
        assert param.grad is not None and param.grad.abs().sum() > 0
    assert all(p.grad is None for p in [*model.head.parameters(), *model.readout.parameters()])
    model.eval()
    with pytest.raises(TrainError):
        historical_forward(model, batch, pretrain=True)
    with torch.no_grad():
        other = batch._replace(numeric=batch.numeric.clone())
        other.numeric[:, 2:] += 10
        a, b = (model.body(model.mix(x), valid) for x in (batch, other))
        torch.testing.assert_close(a[:, :2], b[:, :2], atol=1e-6, rtol=0)
        save_model(model, tmp_path)
        restored, _ = _model()
        load_weights(restored, tmp_path)
        torch.testing.assert_close(restored.eval()(batch), model(batch), atol=1e-6, rtol=0)
        bad = dict(model.state_dict())
        bad["pretext.cell.inverse"] = bad["pretext.cell.inverse"].flip(0)
        with pytest.raises(ValueError, match="逆置换"):
            restored.load_state_dict(bad)


def test_transfer_updates_freeze_and_shared_forward():
    model, batch = _model()
    plain, _ = _model(pilot.RANDOM)
    for a, b in zip(model.readout.parameters(), plain.readout.parameters(), strict=True):
        assert torch.equal(a, b)
    key = next(model.body.parameters())
    before = key.detach().clone()
    optim = optimizer(model, 3e-4, 1e-4)
    historical_forward(model, batch, pretrain=True)[0].backward()
    optim.step()
    assert not torch.equal(key, before)
    after = key.detach().clone()
    optim = optimizer(model, 1e-4, 1e-4)
    freeze(model, True)
    model(batch).sum().backward()
    assert key.grad is None and model.readout.queries.grad is not None
    assert not model.body.training and model.head.training
    optim.step()
    assert torch.equal(key, after)
    optim.zero_grad(set_to_none=True)
    freeze(model, False)
    calls = []
    handle = model.body.register_forward_hook(lambda *args: calls.append(1))
    loss, terms, logits = historical_forward(model, batch, pretrain=False)
    handle.remove()
    assert calls == [1] and terms["V2"][1] > 0 and terms["C"][1] == 0
    torch.testing.assert_close(loss, terms["V1"][0]+.5*terms["V2"][0])
    (logits.sum() + .1*loss).backward()
    assert key.grad is not None and model.pretext.cell.outputs[0].weight.grad is None
    optim.step()
    assert not torch.equal(key, after)


def test_two_stages_and_inference_through_signed_launcher(tmp_path):
    pytest.importorskip("pyarrow")
    from panel_io.views import export_view
    from panel_io.synth import make_panel, SynthConfig
    make_panel(SynthConfig(n_users=107, n_numeric=7, n_enum=0, n_hist=0, n_static_numeric=0,
                           n_static_enum=0, dataset="yambda_5b", tasks=("primary",), seed=13,
                           test_share=.25)).write(tmp_path/"src")
    training, inference = tmp_path/"training", tmp_path/"inference"
    export_view(tmp_path/"src", training, training=True)
    export_view(tmp_path/"src", inference, training=False)
    recipe = _recipe()
    recipe["train"].update(batch_size=16, epochs=2)
    spec, key, registry = tmp_path/"recipe.json", tmp_path/"key", tmp_path/"registry"
    spec.write_text(json.dumps(recipe))
    key.write_bytes(os.urandom(32))
    key.chmod(0o600)
    common = dict(task="primary", registry=registry, key=key, extra_args=["--quiet"])
    model = tmp_path/"model"
    run = core.launch(core.LaunchRequest(role="train", seed=17, panels=[training], out=model, recipe=spec, **common))
    assert run["exit_code"] == 0 and run["self_report"] == dict(checked=True, undeclared=[], not_mounted=[])
    assert not run["parents"] and core.verify_access_log(model, key.read_bytes(), registry) == run
    report = json.loads((model/"train_report.json").read_text())
    pre = report["pretraining"]
    assert report["pretrain_panels"] == report["panels"] == [pre["panel"]]
    assert pre["n_train"] == report["anchors"][0]["n_train"] == report["val_split"]["n_train"]
    assert pre["sha256"] == report["anchors"][0]["sha256"] != report["val_split"]["sha256"]
    streams = [r for r in report["ledger"]["reads"] if r["use"] == "pretrain"]
    assert len(streams) == 1 and streams[0]["split"] is None
    assert streams[0]["order_fingerprint"] == pre["order"] != report["order_fingerprint"]["train"]
    assert [(r["use"], r["reads"], r["cutoff"]) for r in report["data_usage"]] == [
        ("finetune", "labels:primary", 15), ("norm_stats", "features", 11), ("pretrain", "features", 11)]
    assert pre["cutoff"] == 11 and [e["epoch"] for e in pre["epochs"]] == [1, 2]
    assert all(e["steps"] == e["updates"] == (pre["n_train"]+15)//16 for e in pre["epochs"])
    assert report["epochs"][0]["next_stage"] == dict(frozen=True, auxiliary=None)
    aux = report["epochs"][1]["next_stage"]["auxiliary"]
    assert aux["counts"]["C"] == 0 and aux["counts"]["V2"] == pre["epochs"][1]["counts"]["V2"] > 0
    pred = tmp_path/"out"
    out = core.launch(core.LaunchRequest(role="predict", panels=[inference], model=model, out=pred, **common))
    assert core.verify_access_log(pred, key.read_bytes(), registry) == out
    assert out["exit_code"] == 0 and out["parents"][0]["run_id"] == run["run_id"]
    assert {m["reads"] for m in out["mounts"]} == {"features", "eval_users:primary"}
    assert (pred/"result_0.csv").is_file()
    assert len((registry/core.TRIALS_FILE).read_text().splitlines()) == 1


def test_no_unregistered_auxiliary_label_mount(tmp_path):
    from panel_io.views import export_view
    from test_shuffle import _split
    import train

    _split(tmp_path/"src")
    export_view(tmp_path/"src", tmp_path/"training", training=True)
    spec = tmp_path/"recipe.json"
    spec.write_text(json.dumps(_recipe()))
    with pytest.raises(TrainError, match="只挂载主任务"):
        train.main(["--panel", str(tmp_path/"training"), "--recipe", str(spec), "--seed", "17",
                    "--task", "primary", "--out", str(tmp_path/"model")])
    assert not (tmp_path/"model"/"model.safetensors").exists()


def test_wide_history_and_auxiliary_probe_without_updates():
    from experiments.pwm.next_transfer_probe import history_step
    from experiments.pwm.pilot import _geometry

    _, layout = _geometry()
    cfg = parse_recipe(_recipe(), path=None, tasks=("drop_50",))
    model = PanelNet(cfg.model, "test", plan=layout)
    batch = _batch(8, layout)
    model.mix.fit([batch])
    assert model.n_params == 12481009 and model.mix.slots == 18
    assert "(未分组)" not in model.param_counts() and sum(model.param_counts().values()) == model.n_params
    for pretrain in (True, False):
        if not pretrain:
            freeze(model, False)
        loss, counts = history_step(model, batch, pretrain=pretrain)
        assert torch.isfinite(loss) and counts["V1"] > 0 and counts["V2"] > 0
        assert bool(counts["C"]) == pretrain
        assert (model.readout.queries.grad is None) == pretrain
        assert (model.pretext.cell.outputs[0].weight.grad is not None) == pretrain
        assert all(p.grad is None or p.grad.isfinite().all() for p in model.parameters())
