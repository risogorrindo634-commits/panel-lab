"""03 §1.1、05 §3。通过签名启动器运行不同接收头、匹配随机初始化及视野消融。"""
import json
import os
from pathlib import Path

from data_tools.synth import SynthConfig, make_panel
from launcher import core
from panel_io.views import export_view
from rsi import research, schema, transfer_flow


def test_multiscale_experiment(tmp_path):
    root = Path(__file__).resolve().parents[1]
    doc = schema.read(root/"doc/algorithms/multiscale-study.json")
    pair, _ = research.design(doc)
    task = "primary"
    panel = make_panel(SynthConfig(n_users=75, n_numeric=7, n_enum=0, n_hist=0, n_static_numeric=0,
                                   n_static_enum=0, tasks=(task,), seed=13, test_share=.25))
    panel.write(tmp_path/"source")
    for role in ("train", "predict"):
        export_view(tmp_path/"source", tmp_path/role, training=role == "train")
    key = tmp_path/"key"
    key.write_bytes(os.urandom(32))
    key.chmod(0o600)
    registry = tmp_path/"registry"

    def exchange(request, config, fresh, upstream):
        name, role = request["name"], request["role"]
        folder = tmp_path/name
        if fresh:
            args = dict(seed=17, init=upstream, recipe=config) if config else dict(model=upstream)
            log = core.launch(core.LaunchRequest(role=role, panels=[tmp_path/role], task=task, key=key,
                              registry=registry, out=folder, extra_args=["--quiet"], **args))
            assert log["exit_code"] == 0
        return folder, core.verify_access_log(folder, key.read_bytes(), registry)

    ft = {k:v for k,v in doc["recipe"]["finetune"].items() if k != "initialization"}
    spec = dict(task=task, seed=17, predict_primary=True, export=dict(doc["recipe"], checkpoint={"export":True}),
                targets=dict(replay=dict(task=task, finetune=ft),
                             probe=dict(task=task, finetune=dict(ft, strategy="linear", freeze_epochs=2,
                                                               label_fraction=.5)),
                             adapter=dict(task=task, finetune=dict(ft, strategy="adapter", freeze_epochs=2))))
    result = transfer_flow.advance(root, spec, tmp_path/"flow", exchange)
    assert result["state"] == "complete" and not result["registrable"]
    assert (tmp_path/"primary-predict/result_0.csv").read_bytes() == (tmp_path/"predict-replay/result_0.csv").read_bytes()
    reports = {}
    for arm in ("random", "ablation"):
        recipe = tmp_path/(arm+".json")
        recipe.write_text(json.dumps(pair[arm+"-drop_50"]))
        exchange(dict(name=arm, role="train"), recipe, True, None)
    for name in ("export", "random", "ablation", "sft-probe", "sft-adapter", "sft-replay"):
        reports[name] = schema.read(tmp_path/name/"train_report.json")
    assert sum("pretraining" in r for r in reports.values()) == 2
    assert reports["export"]["pretraining"]["holdout"]["counts"]["mean"] > 0
    assert reports["ablation"]["pretraining"]["epochs"][0]["counts"]["mean"] == 0
    assert 0 < reports["sft-probe"]["metrics"]["n_train"] < reports["random"]["metrics"]["n_train"]
    assert len({r["val_split"]["sha256"] for r in reports.values()}) == 1
    assert reports["export"]["metrics"] == reports["sft-replay"]["metrics"]
