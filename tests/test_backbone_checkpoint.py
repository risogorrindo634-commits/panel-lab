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
    log = launch("parent", "primary", json.loads((examples / "export.json").read_text()))
    assert log["exit_code"] == 0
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
        trial = launch(dest.name, task, recipe, parent)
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
        prediction = launch("pred-" + name, task, parent=dest)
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
        launch("changed_weights", "other", child(head, "other"), parent)
