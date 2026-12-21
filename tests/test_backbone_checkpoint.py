"""00 §5.3、01 §8–9。真实启动器封存一次预训练，再由同任务对照和跨任务接收方独立核验和微调。"""
import hashlib
import json
import os
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("pyarrow")
pytest.importorskip("safetensors")
from safetensors.torch import load_file

from launcher import core
from model.config import ConfigError, parse_recipe
from panel_io.synth import SynthConfig, make_panel
from panel_io.views import export_view
from rsi import transfer_flow
from rsi.transfer import downstream

ROOT = Path(__file__).resolve().parents[1]
BASE = json.loads((ROOT / "doc/algorithms/recipes/next.json").read_text())


def child(source, task):
    return dict(algorithm=BASE["algorithm"], model=BASE["model"],
                finetune=dict(BASE["finetune"], initialization="checkpoint"),
                checkpoint=dict(source_sha256=source, source_task="primary", recipient=task))


@pytest.mark.parametrize("bad", [
    dict(BASE, checkpoint={}), dict(BASE, checkpoint={"export": 1}),
    dict(BASE, checkpoint={"export": True, "source_task": "bad"}),
    child("wrong", "primary"), child("0"*64, "other"),
    dict(child("0"*64, "primary"), pretrain=BASE["pretrain"]),
    dict(child("0"*64, "primary"), checkpoint=None),
    dict(child("0"*64, "primary"), model={}, algorithm={"name": "baseline", "version": 1}),
])
def test_fail_closed(bad):
    with pytest.raises(ConfigError):
        parse_recipe(bad, path=None, tasks=("primary",))


def test_signed_fanout(tmp_path):
    key = tmp_path / "key"
    key.write_bytes(os.urandom(32))
    key.chmod(0o600)
    for task in ("primary", "other"):
        root = tmp_path / task
        panel = make_panel(SynthConfig(n_users=107, n_numeric=7, n_enum=0, n_hist=0, n_static_numeric=0,
                                       n_static_enum=0, tasks=(task,), seed=13, test_share=.25))
        panel.write(root / "source")
        for role in ("train", "predict"):
            export_view(root / "source", root / role, training=role == "train")

    # 保留相同用户和列名，另由准备端生成合法回执，核验内容及截止期不能只看形状。
    for variant in ("feature", "earlier"):
        changed = panel.copy()
        if variant == "feature":
            changed.features.loc[changed.features["c_000"].first_valid_index(), "c_000"] += 1
        else:
            changed.meta_json["tasks"][0].update(label_end=14, available_at=14)
        root = tmp_path / variant
        changed.write(root / "source")
        export_view(root / "source", root / "train", training=True)

    def launch(name, task, recipe=None, parent=None, view=None):
        role = "predict" if recipe is None else "train"
        opts = dict(model=parent)
        if recipe is not None:
            path = tmp_path / (name + ".json")
            path.write_text(json.dumps(recipe))
            opts = dict(seed=17, init=parent, recipe=path)
        return core.launch(core.LaunchRequest(role=role, panels=[tmp_path / (view or task) / role],
                                               task=task, key=key, registry=tmp_path / "registry",
                                               out=tmp_path / name, extra_args=["--quiet"], **opts))

    parent = tmp_path / "parent"
    examples = ROOT / "doc/algorithms/recipes/search"
    spec = dict(task="primary", seed=17, predict_primary=True, export=json.loads((examples / "export.json").read_text()),
                targets=json.loads((examples / "recipients.json").read_text()))
    launched = []

    def exchange(request, config, fresh, upstream):
        name, role, task = (request[k] for k in ("name", "role", "task"))
        folder = tmp_path / ("parent" if name == "export" else
                             name.replace("sft-", "ft-").replace("predict-", "pred-"))
        if fresh:
            opts = dict(seed=request["seed"], init=upstream, recipe=config) if config else dict(model=upstream)
            core.launch(core.LaunchRequest(role=role, panels=[tmp_path / task / role],
                                           task=task, key=key, registry=tmp_path / "registry",
                                           out=folder, extra_args=["--quiet"], **opts))
            launched.append(name)
        return folder, core.verify_access_log(folder, key.read_bytes(), tmp_path / "registry")

    result = transfer_flow.advance(ROOT, spec, tmp_path / "flow", exchange)
    assert result["state"] == "complete" and len(result["completed"]) == 8 and not result["registrable"]
    assert transfer_flow.advance(ROOT, spec, tmp_path / "flow", exchange) == result
    assert launched[:2] == ["export", "primary-predict"] and len(launched) == 8
    log = core.verify_access_log(parent, key.read_bytes(), tmp_path / "registry")
    assert log["exit_code"] == 0
    primary = core.verify_access_log(tmp_path / "primary-predict", key.read_bytes(), tmp_path / "registry")
    assert primary["parents"][0]["run_id"] == log["run_id"] and len(primary["inherited"]) == 1
    assert [m["reads"] for m in primary["mounts"]] == ["features", "eval_users:primary"]
    same = core.verify_access_log(tmp_path / "pred-same", key.read_bytes(), tmp_path / "registry")
    assert primary["artifacts"]["result_0.csv"] == same["artifacts"]["result_0.csv"]
    assert "backbone.safetensors" in log["artifacts"]
    head = hashlib.sha256((parent / "access_log.json").read_bytes()).hexdigest()
    shared = load_file(parent / "backbone.safetensors")
    assert {k.split(".")[0] for k in shared} == {"mix", "body"}
    plans = downstream(parent, json.loads((examples / "recipients.json").read_text()))
    assert not plans["execution_authorized"] and plans["parent"] == log["run_id"]
    targets = plans["recipients"]
    assert set(targets) == {"same", "another", "frozen"}
    assert targets["frozen"]["recipe"] == dict(targets["same"]["recipe"],
        finetune=dict(targets["same"]["recipe"]["finetune"], freeze_epochs=2))
    for name, target in targets.items():
        task, recipe = target["task"], target["recipe"]
        dest = tmp_path / ("ft-" + name)
        trial = core.verify_access_log(dest, key.read_bytes(), tmp_path / "registry")
        assert json.loads((tmp_path / "flow" / ("sft-" + name) / "recipe.json").read_text()) == recipe
        assert trial["exit_code"] == 0 and trial["parents"][0]["run_id"] == log["run_id"]
        report = json.loads((dest / "train_report.json").read_text())
        assert "pretraining" not in report and report["pretrain_panels"] == []
        assert any(u["use"] == "inherited" for u in report["data_usage"])
        assert report["pipeline"]["transfer"]["upstream"]["source_sha256"] == head
        assert report["pipeline"]["transfer"]["initialized"] == ["readout", "head"]
        weights = load_file(dest / "model.safetensors")
        if name in ("another", "frozen"):
            assert all(torch.equal(weights[k], v) for k, v in shared.items())
        else:
            # 同任务同设置的后半段，逐参数复现原先一体式训练。
            full = load_file(parent / "model.safetensors")
            assert all(torch.equal(weights[k], full[k]) for k in weights if k != "mix.signature")
        prediction = json.loads((tmp_path / ("pred-" + name) / "access_log.json").read_text())
        assert prediction["exit_code"] == 0 and len(prediction["inherited"]) == 2
        assert core.verify_access_log(tmp_path / ("pred-" + name), key.read_bytes(),
                                      tmp_path / "registry") == prediction

    for view in ("feature", "earlier"):
        assert launch("changed_" + view, "other", child(head, "other"), parent, view)["exit_code"] != 0

    for bad in ("changed_split", "changed_source", "changed_layout"):
        data = child(head, "other")
        if bad == "changed_split":
            data["finetune"]["val_fraction"] = .4
        elif bad == "changed_source":
            data["checkpoint"]["source_sha256"] = "0" * 64
        else:
            data["model"] = dict(BASE["model"], tokenizer="sqrt")
        assert launch(bad, "other", data, parent)["exit_code"] != 0
    snapshot = parent / "backbone.safetensors"
    snapshot.chmod(0o600)
    snapshot.write_bytes(b"")
    with pytest.raises(core.LaunchError):
        transfer_flow.advance(ROOT, spec, tmp_path / "flow", exchange)
    assert len(launched) == 8
    with pytest.raises(core.LaunchError):
        launch("changed_weights", "other", child(head, "other"), parent)


def test_flow_defers_recipients_and_refuses_duplicate_or_changed_plans(tmp_path):
    from rsi.schema import Blocked, digest, read

    examples = ROOT / "doc/algorithms/recipes/search"
    spec = dict(task="primary", seed=17, export=read(examples / "export.json"),
                targets=read(examples / "recipients.json"))
    events = []

    def waiting(request, config, fresh, upstream):
        assert request["name"] == "export" and not request["execution_authorized"] and upstream is None
        assert digest(read(config)) == request["recipe_sha256"]
        events.append(fresh)

    work = tmp_path / "flow"
    result = transfer_flow.advance(ROOT, spec, work, waiting)
    assert result["waiting"] == ["export"] and not result["completed"]
    assert transfer_flow.advance(ROOT, spec, work, waiting) == result
    assert events == [True, False]
    assert len(list(work.glob("*/request.json"))) == 1
    for bad in (False, 1, None, "true"):
        with pytest.raises(Blocked):
            transfer_flow.advance(ROOT, dict(spec, targets={}, predict_primary=bad), tmp_path / "invalid", waiting)
    with pytest.raises(Blocked):
        transfer_flow.advance(ROOT, dict(spec, seed=18), work, waiting)
    with pytest.raises(Blocked):
        transfer_flow.advance(ROOT, dict(spec, predict_primary=True), work, waiting)
    duplicate = dict(spec, targets=dict(spec["targets"], copy=spec["targets"]["same"]))
    with pytest.raises(Blocked, match="重训"):
        transfer_flow.advance(ROOT, duplicate, tmp_path / "same", waiting)
    assert events == [True, False]


def test_next_primary_inference_without_refit(tmp_path):
    """合成小批量只核实 2+10 的阶段、独立无标签推理和断线恢复，不作模型对比。"""
    from rsi.schema import Blocked, read

    key = tmp_path / "key"
    key.write_bytes(os.urandom(32))
    key.chmod(0o600)
    panel = make_panel(SynthConfig(n_users=64, n_numeric=5, n_enum=0, n_hist=0, n_static_numeric=0,
                                   n_static_enum=0, tasks=("primary",), seed=13, test_share=.25))
    panel.write(tmp_path / "source")
    for role in ("train", "predict"):
        export_view(tmp_path / "source", tmp_path / role, training=role == "train")
    recipe = read(ROOT / "doc/algorithms/recipes/search/export.json")
    recipe["pretrain"].update(epochs=2, weight_decay=.0001)
    recipe["finetune"].update(epochs=10, batch_size=32, scheduler="cosine", weight_decay=.0001, history_aux=.1)
    spec = dict(task="primary", seed=17, export=recipe, targets={}, predict_primary=True)
    launched, work, registry = [], tmp_path / "flow", tmp_path / "registry"

    def exchange(request, config, fresh, parent):
        name, role = request["name"], request["role"]
        folder = tmp_path / name
        if fresh:
            launched.append(name)
            opts = dict(seed=request["seed"], recipe=config) if config else dict(model=parent)
            core.launch(core.LaunchRequest(role=role, panels=[tmp_path / role], task=request["task"],
                                           key=key, registry=registry, out=folder, extra_args=["--quiet"], **opts))
            # 模拟结果已封存，但进程尚未通知研究端。下一次必须原请求只读查询。
            return None
        return folder, core.verify_access_log(folder, key.read_bytes(), registry)

    assert transfer_flow.advance(ROOT, spec, work, exchange)["waiting"] == ["export"]
    assert transfer_flow.advance(ROOT, spec, work, exchange)["waiting"] == ["primary-predict"]
    result = transfer_flow.advance(ROOT, spec, work, exchange)
    assert result["state"] == "complete" and not result["registrable"] and not result["promoted"]
    assert transfer_flow.advance(ROOT, spec, work, exchange) == result
    assert launched == ["export", "primary-predict"] == list(result["completed"])
    train = read(tmp_path / "export" / "train_report.json")
    assert len(train["pretraining"]["epochs"]) == 2
    assert [e["next_stage"]["frozen"] for e in train["epochs"]] == [True] + [False] * 9
    assert all(e["next_stage"]["auxiliary"]["counts"]["V2"] > 0 for e in train["epochs"][1:])
    out = tmp_path / "primary-predict"
    log = core.verify_access_log(out, key.read_bytes(), registry)
    assert log["parents"][0]["run_id"] == result["completed"]["export"]["run_id"]
    assert read(out / "predict_report.json")["model"] == str(tmp_path / "export")
    labels = dict(log["mounts"][0], reads="labels:primary", split="train")
    for bad in ([log["mounts"][0], labels], [*log["mounts"], labels],
                [log["mounts"][0], dict(log["mounts"][1], reads="eval_users:other")]):
        with pytest.raises(Blocked, match="推理"):
            transfer_flow._forecast(out, dict(log, mounts=bad))
    with pytest.raises(Blocked, match="推理报告"):
        transfer_flow._forecast(out, dict(log, artifacts={}))


def test_no_concurrent_transfer_claim_or_retry_after_lost_exchange(tmp_path):
    from rsi.schema import read

    examples = ROOT / "doc/algorithms/recipes/search"
    spec = dict(task="primary", seed=17, export=read(examples / "export.json"),
                targets=read(examples / "recipients.json"))
    folder = tmp_path / "flow"

    def lost(request, config, fresh, upstream):
        assert fresh
        with pytest.raises(BlockingIOError):
            transfer_flow.advance(ROOT, spec, folder, lost)
        raise TimeoutError("测试接收服务无响应")

    with pytest.raises(TimeoutError):
        transfer_flow.advance(ROOT, spec, folder, lost)

    def query(request, config, fresh, upstream):
        assert not fresh and request["name"] == "export"

    assert transfer_flow.advance(ROOT, spec, folder, query)["waiting"] == ["export"]
