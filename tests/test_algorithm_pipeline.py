"""03 §5.1、05 §2。新配方在真实入口、签名链和隔离张量边界上的正反例。"""
import ast
from dataclasses import replace
from itertools import product
import json
import os
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("pyarrow")
pytest.importorskip("safetensors")

import predict
import train
from launcher import core
from model.algorithm import AlgorithmRegistry, Batch, Stage
from model.catalog import registry
from model.config import ConfigError, load_recipe, parse_recipe, recipe_payload
from model.errors import ModelError, TrainError
from model.pipeline import Pipeline
from panel_io.synth import SynthConfig, make_panel
from panel_io.views import export_view
from rsi.overlay import merge
from rsi.schema import Blocked
from tools.algorithms import capabilities, preview

ROOT = Path(__file__).resolve().parents[1]
RECIPES = ROOT / "doc/algorithms/recipes"


def spec(name):
    return recipe_payload(RECIPES / (name + ".json"))


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def test_registry():
    base, nxt, *_ = list(registry())
    with pytest.raises(ConfigError, match="重名"):
        AlgorithmRegistry([base, base])
    with pytest.raises(ConfigError, match="必需"):
        AlgorithmRegistry([replace(nxt, pretrain_step=None)])
    with pytest.raises(ConfigError, match="必需"):
        AlgorithmRegistry([replace(base, required=("factory",))])
    for name, message in [("baseline", "不支持"), ("next", "关闭")]:
        cfg = parse_recipe(dict(algorithm=dict(name=name, version=1)), path=None)
        with pytest.raises(TrainError, match=message):
            Pipeline.resolve(cfg).context(Stage.PRETRAIN)
    from rsi.native import ROUTES
    entries = {s.name: capabilities(s) for s in registry()}
    assert all(not e["service"]["native"] for e in entries.values())
    assert {k: v for e in entries.values() for k, v in e["service"]["spaces"].items()} == ROUTES
    assert entries["next"]["constraints"]["checkpoint"]["cross_task"] == "verified_checkpoint_only"
    assert entries["next_huber"]["parameters"]["finetune"]["initialization"]["choices"] == ["pretrained"]
    assert "cross_task_init" in entries["baseline"]["constraints"]["forbidden"]


@pytest.mark.parametrize("patch", [
    {"algorithm": {"name": "path.module"}}, {"algorithm": {"version": True}},
    {"algorithm": {"version": 2}}, {"unknown": 1}, {"model": {"width": 8}},
    {"model": {"backbone": "unknown"}}, {"model": {"mode": "supervised"}},
    {"pretrain": {"mask_ratio": float("nan")}}, {"pretrain": {"batch_size": True}},
    {"pretrain": {"lr": 0}}, {"pretrain": {"enabled": False, "epochs": 3}},
    {"finetune": {"objective": "unknown"}}, {"finetune": {"initialization": "random"}},
    {"finetune": {"freeze_epochs": 10}}, {"inference": {"predictor": "os.system"}},
    {"train": {}}, {"pretrain": None},
])
def test_bad_config(patch):
    data = spec("next")
    for k, v in patch.items():
        if isinstance(v, dict):
            data.setdefault(k, {}).update(v)
        else:
            data[k] = v
    with pytest.raises(ConfigError):
        preview(data, "primary")


def test_search_space():
    results = set()
    for tokenizer, body, pre, ft in product(("piecewise", "threshold", "sqrt"), ("block", "factored"),
                                           ("distribution", "huber"), ("bce", "focal")):
        payload = merge(spec("next"), dict(model=dict(tokenizer=tokenizer, backbone=body),
                                           pretrain=dict(objective=pre), finetune=dict(objective=ft)))
        result = preview(payload, "primary")
        assert not result["execution_authorized"]
        results.add(result["effective_sha256"])
    assert len(results) == 24


def test_overlays():
    data = spec("next")
    files = list((RECIPES/"overlays").glob("*.json"))
    assert len(files) == 3
    for path in files:
        doc = recipe_payload(path)
        out = preview(data, "primary", doc)
        assert list(out["changes"]) == doc["factors"]
        assert preview(out["recipe"], "primary")["effective"] == out["effective"]
        with pytest.raises(Blocked):
            preview(data, "primary", dict(doc, base_sha256="old"))
        doc["patch"].setdefault("finetune", {})["epochs"] = 12
        with pytest.raises(Blocked, match="因素"):
            preview(data, "primary", doc)
    off = merge(data, dict(pretrain=dict(enabled=False), finetune=dict(initialization="random")))
    assert preview(off, "primary")["effective"]["pretrain"] == {"enabled": False}
    assert merge({"a": [1, 2]}, {"a": [3]}) == {"a": [3]}
    with pytest.raises(ConfigError):
        preview(dict(off, algorithm={"name": "next_huber", "version": 1}), "primary")


@pytest.fixture(scope="module")
def views(tmp_path_factory):
    root = tmp_path_factory.mktemp("plugin")
    make_panel(SynthConfig(n_users=107, n_numeric=7, n_enum=0, n_hist=0, n_static_numeric=0,
                           n_static_enum=0, dataset="yambda_5b", tasks=("primary",), seed=13,
                           test_share=.25)).write(root/"source")
    for name in ("training", "inference"):
        export_view(root/"source", root/name, training=name == "training")
    return root


@pytest.mark.parametrize("name", ["baseline", "last_pool", "focal_loss", "combined", "next_huber", "next"])
def test_real_recipes(name, views, tmp_path):
    recipe = RECIPES / (name+".json")
    out = tmp_path / "model"
    args = ["--task", "primary", "--quiet"]
    assert train.main(args + ["--seed", "17", "--panel", str(views/"training"),
                              "--out", str(out), "--recipe", str(recipe)]) == 0
    report = json.loads((out/"train_report.json").read_text())
    pipeline = report["pipeline"]
    assert pipeline["effective"] == preview(spec(name), "primary")["effective"]
    if name.startswith("next"):
        pre = report["pretraining"]
        assert pre["epochs"][0]["steps"] == 2
        assert pre["sha256"] == report["anchors"][0]["sha256"]
        assert [e["next_stage"]["frozen"] for e in report["epochs"]] == [True, False]
        assert pipeline["transfer"]["inherited"] == ["mix", "body"]
    command = args + ["--panel", str(views/"inference"), "--model", str(out), "--out", str(tmp_path/"scores")]
    assert predict.main(command) == 0
    cfg = out/"config.json"
    original = cfg.read_text()
    tampered = json.loads(original)
    tampered["pipeline"]["effective"]["algorithm"]["version"] = 2
    cfg.write_text(json.dumps(tampered))
    with pytest.raises(ModelError, match="不一致"):
        predict.main(command)
    cfg.write_text(original)
    (out/"model.safetensors").write_bytes(b"")
    with pytest.raises(ModelError, match="不一致"):
        predict.main(command)


def test_signed_parent_and_independent_prediction(views, tmp_path):
    key = tmp_path/"key"
    key.write_bytes(os.urandom(32))
    key.chmod(0o600)
    common = dict(task="primary", key=key, registry=tmp_path/"registry", extra_args=["--quiet"])
    training = dict(role="train", seed=17, panels=[views/"training"], **common)
    parent, child = tmp_path/"parent", tmp_path/"child"
    recipe = tmp_path/"ft.json"
    data = spec("baseline")
    data["finetune"]["initialization"] = "upstream"
    recipe.write_text(json.dumps(data))
    assert core.launch(core.LaunchRequest(**training, recipe=RECIPES/"baseline.json", out=parent))["exit_code"] == 0
    log = core.launch(core.LaunchRequest(**training, init=parent, recipe=recipe, out=child))
    assert log["exit_code"] == 0 and len(log["parents"]) == 1
    pred = core.launch(core.LaunchRequest(role="predict", panels=[views/"inference"],
                                          model=child, out=tmp_path/"scores", **common))
    assert pred["exit_code"] == 0 and len(pred["inherited"]) == 2
    data["finetune"]["val_fraction"] = .4
    recipe.write_text(json.dumps(data))
    invalid = core.launch(core.LaunchRequest(**training, init=parent, recipe=recipe, out=tmp_path/"bad"))
    assert invalid["exit_code"] != 0
    (parent/"access_log.json").unlink()
    with pytest.raises(core.LaunchError):
        core.launch(core.LaunchRequest(**training, init=parent, recipe=recipe, out=tmp_path/"broken"))


def test_anonymous_batches_and_no_plugin_io():
    assert "user_id" not in Batch._fields
    modules = json.loads((ROOT/"doc/algorithms/next.json").read_text())["portable_modules"]
    def forbidden(code):
        tree = ast.parse(code)
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                names = [alias.name for alias in node.names] if isinstance(node, ast.Import) else [node.module or ""]
                if {name.split(".")[0] for name in names} & {
                        "panel_io", "ledger", "launcher", "rsi", "evaluator", "pathlib", "os"}:
                    return True
            if isinstance(node, ast.Call) and (getattr(node.func, "id", "") in {"open", "PanelReader", "__import__"}
                                             or getattr(node.func, "attr", "") in {"read_parquet", "open_labels"}):
                return True
        return False
    assert forbidden("import pandas as pd\npd.read_parquet(source)")
    assert forbidden("import panel_io.reader as reader")
    assert forbidden("from ledger.usage import UsageLedger")
    for name in modules + ["catalog", "supervised"]:
        assert not forbidden((ROOT/"model"/(name+".py")).read_text())


def test_frozen_overlay_rechecked_and_duplicate_keys(tmp_path):
    data = spec("next")
    arm = preview(data, "primary", spec("overlays/tokenizer"))["recipe"]
    arm["finetune"]["batch_size"] *= 2
    with pytest.raises(ConfigError, match="登记因素"):
        preview(arm, "primary")
    path = tmp_path/"bad.json"
    path.write_text('{"algorithm": {}, "algorithm": {}}')
    with pytest.raises(ConfigError, match="重复"):
        load_recipe(path)


def test_custom_stages_share_the_same_platform(views, tmp_path, monkeypatch):
    """替换整网与目标，故意使用没有 mix、body、head 的模块。"""
    from model.algorithm import Step
    from model.columns import ColumnPlan
    from model.objectives import masked_bce

    def factory(ctx, layout, cfg):
        return torch.nn.Linear(layout.columns.n_numeric, 1)

    def transform(x, ctx):
        assert x.label is None and not hasattr(x, "user_id")
        return x._replace(numeric=x.numeric * 2)

    def pre(model, x, ctx):
        assert x.label is None
        loss = model(x.numeric).square().mean()
        return Step(loss, x.batch_size, loss.detach())

    def predict_step(model, x, ctx):
        assert x.label is None
        return model(x.numeric[:, -1]).squeeze(-1)

    def fine(model, x, ctx):
        loss, count = masked_bce(predict_step(model, x._replace(label=None), ctx), x)
        return Step(loss, count, loss.detach())

    def fit(model, batches, ctx):
        # 简单线性层无需统计，仍要消费已登记的无标签特征并如实记录批数。
        count = 0
        for batch in batches:
            assert batch.label is None and not hasattr(batch, "user_id")
            count += 1
        return dict(norm_stats=count, bins=0)

    base = registry().get(spec("baseline")["algorithm"])
    custom = replace(base, name="tiny", stages=tuple(Stage), factory=factory, fit=fit,
                     pretrain_step=pre, finetune_step=fine, transform=transform,
                     prediction_step=predict_step, inference_factory=factory)
    monkeypatch.setattr("model.catalog.registry", lambda: AlgorithmRegistry([custom]))
    data = spec("baseline")
    data["algorithm"]["name"] = "tiny"
    data["pretrain"] = spec("next")["pretrain"]
    data["finetune"]["initialization"] = "pretrained"
    flow = Pipeline.resolve(parse_recipe(data, path=None))
    plan = ColumnPlan(numeric=("a", "b"), numeric_group_ids=(0, 0), n_periods=3)
    model = flow.build(plan, "合成")
    x = Batch(torch.ones(2, 3, 2), None, None, None, torch.ones(2, 3, 1), None, None, torch.ones(2))

    class Stream:
        task = split = None
        n_users = 2

        def __iter__(self):
            from model.batch import TensorBatch
            import numpy as np
            yield TensorBatch(np.array(["a", "b"]), x.numeric.numpy(), np.empty((2,3,0)),
                              np.empty((2,3,0)), np.empty((2,3,0)), x.present.numpy(),
                              np.empty((2,0)), np.empty((2,0)), None, x.pad_mask.numpy())

    assert flow.pretrain(model, Stream(), torch.device("cpu"))[0]["updates"] == 1
    model, _ = flow.transition(model)
    opt = flow.start(model, Stage.FINETUNE)
    ctx = flow.epoch(model, opt, Stage.FINETUNE, 1)
    flow.update(opt, flow.step(model, x._replace(label=torch.tensor([1., 0.])), 1), ctx)
    other = flow.build(plan, "合成", inference=True)
    other.load_state_dict(model.state_dict())
    torch.testing.assert_close(flow.predict(other, x), model(2*x.numeric[:, -1]).flatten())

    # 通过相同业务入口完成配方解析、拟合、两阶段更新、落盘和无标签视图重载。
    recipe = tmp_path / "tiny.json"
    recipe.write_text(json.dumps(data))
    out = tmp_path / "model"
    common = ["--task", "primary", "--quiet"]
    assert train.main(common + ["--seed", "17", "--panel", str(views / "training"),
                                "--out", str(out), "--recipe", str(recipe)]) == 0
    report = json.loads((out / "train_report.json").read_text())
    assert report["pipeline"]["effective"]["algorithm"] == data["algorithm"]
    assert report["pretraining"]["epochs"][0]["updates"] == 2
    assert report["model"]["n_params"] == 8
    assert predict.main(common + ["--panel", str(views / "inference"), "--model", str(out),
                                  "--out", str(tmp_path / "scores")]) == 0


def test_differential_rates_and_pretrain_boundary():
    from model.columns import ColumnPlan
    from types import SimpleNamespace
    data = spec("next")
    data["finetune"].update(body_lr_scale=.25, scheduler="cosine", optimizer="adam")
    flow = Pipeline.resolve(parse_recipe(data, path=None))
    plan = ColumnPlan(numeric=("a", "b"), numeric_group_ids=(0, 0), n_periods=3)
    model = flow.build(plan, "合成")
    opt = flow.start(model, Stage.FINETUNE)
    flow.epoch(model, opt, Stage.FINETUNE, 2)
    assert sorted(set(g["lr"] for g in opt.param_groups)) == pytest.approx([2.5e-6, 1e-5])
    with pytest.raises(TrainError, match="无标签"):
        flow.pretrain(model, SimpleNamespace(task="primary", split="train"), torch.device("cpu"))


def test_panel_parts_are_local_and_reconstructible():
    """只换主干和任务头，保留默认分词、拟合、读出与推理重载。"""
    from model.columns import ColumnPlan
    from model.panel_parts import PanelParts
    raw = parse_recipe(spec("baseline"), path=None)
    base = raw.settings.spec
    with pytest.raises(ConfigError, match="独立整网"):
        AlgorithmRegistry([replace(base, factory=lambda: None, panel_parts=lambda: None)])
    with pytest.raises(ConfigError, match="可调用"):
        AlgorithmRegistry([replace(base, loss="foreign.module")])

    with pytest.raises(ModelError, match="面板部件"):
        PanelParts(backbone=None)

    def parts(ctx):
        return replace(PanelParts(), backbone=lambda cfg, plan, mixer: torch.nn.Identity(),
                       head=lambda width, out: torch.nn.Sequential(torch.nn.Tanh(), torch.nn.Linear(width, out)))

    item = replace(base, name="custom_parts", panel_parts=parts)
    flow = Pipeline.resolve(replace(raw, settings=replace(raw.settings, spec=item)))
    layout = ColumnPlan(numeric=("a", "b"), numeric_group_ids=(0, 0), n_periods=3)
    model = flow.build(layout, "合成")
    restored = flow.build(layout, "合成", inference=True)
    restored.load_state_dict(model.state_dict(), strict=True)
    default = Pipeline.resolve(raw).build(layout, "合成")
    assert type(default.enc) is type(model.enc) and type(default.readout) is type(model.readout)
    assert isinstance(model.body, torch.nn.Identity) and isinstance(restored.head, torch.nn.Sequential)
    assert not isinstance(default.body, torch.nn.Identity) and isinstance(default.head, torch.nn.Linear)


@pytest.mark.parametrize("scheduler", ["layerwise", "progressive"])
@pytest.mark.parametrize("pretrained", [True, False])
def test_next_transfer_schedule(scheduler, pretrained):
    from model.columns import ColumnPlan
    data = spec("next")
    data["finetune"].update(epochs=5, scheduler=scheduler, weight_decay=.01)
    if not pretrained:
        data["pretrain"] = {"enabled": False}
        data["finetune"]["initialization"] = "random"
    flow = Pipeline.resolve(parse_recipe(data, path=None))
    model = flow.build(ColumnPlan(numeric=("a", "b"), numeric_group_ids=(0, 0), n_periods=3), "合成")
    opt = flow.start(model, Stage.FINETUNE)
    for epoch in range(1, 6):
        flow.epoch(model, opt, Stage.FINETUNE, epoch)
        active = 6 if scheduler == "layerwise" and epoch > 1 else min((epoch-1)*2, 6)
        assert [layer.training for layer in model.body.layers] == [False]*(6-active) + [True]*active
        assert model.mix.training == (active == 6)
        assert not model.mix.mask_embed.requires_grad
        rates = {id(p): g["lr"] for g in opt.param_groups for p in g["params"]}
        for i, layer in enumerate(model.body.layers):
            p = next(layer.parameters())
            assert p.requires_grad == layer.training
            assert rates[id(p)] == pytest.approx(.0001 * .8**(6-i))
        assert rates[id(next(model.mix.parameters()))] == pytest.approx(.0001 * .8**7)
        assert max(rates.values()) == pytest.approx(.0001)
    early = next(model.body.layers[0].parameters())
    before = early.detach().clone()
    early.sum().backward()
    opt.step()
    assert not torch.equal(early, before)


@pytest.mark.parametrize("patch", [dict(epochs=3), dict(body_lr_scale=.5), dict(optimizer="adam")])
def test_next_progressive_rejects_unmatched(patch):
    data = spec("next")
    data["finetune"].update(dict(epochs=5, scheduler="progressive") | patch)
    with pytest.raises(ConfigError, match="解冻|逐层"):
        parse_recipe(data, path=None)
