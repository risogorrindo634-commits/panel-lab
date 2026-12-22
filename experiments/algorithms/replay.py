"""03 §3/5.1。只在临时目录构造合成面板，以独立进程和签名记录复核四条路径。"""
from contextlib import ExitStack
import hashlib
import json
import os
import resource
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors.torch import load_file

import train
from launcher import core
from ledger.usage import UsageLedger
from model.columns import ColumnPlan
from model.config import parse_recipe
from model.loop import fit_normalizer, iter_tensor_batches, seed_everything
from model.net import PanelNet
from data_tools.synth import SynthConfig, make_panel
from panel_io.views import export_view
from rsi import pwm_pilot as pilot


def digest(value):
    return hashlib.sha256(value).hexdigest()


def state(values):
    return digest(b"".join(k.encode() + v.detach().cpu().numpy().tobytes()
                           for k, v in sorted(values.items())))


def trace(view, payload):
    ledger = UsageLedger()
    meta = ledger.register(view, role="--panel")
    recipe = parse_recipe(payload, path=None, tasks=("primary",))
    args = SimpleNamespace(task="primary", seed=17)
    readers, fitting, _, val, *_ = train._supervised(
        args, [(meta, view)], ledger, [{"prepared_view": False}], recipe.train,
        column_chunks=recipe.model.column_chunks)
    seed_everything(args.seed)
    cfg = recipe.model
    plan = ColumnPlan.from_meta(meta, with_lags=cfg.pwm != "off")
    model = PanelNet(cfg, "合成", plan=plan)
    initial = state(dict(model.named_parameters()))
    cpu = torch.device("cpu")
    with ExitStack() as stack:
        train._stage_training(stack, view.parent, readers, fitting, val, npu=False)
        fit_normalizer(model, fitting, cpu)
        model.eval()
        batches, features = [], []
        with torch.no_grad():
            for batch in iter_tensor_batches(readers[0], cpu):
                batches.append(state({k: v for k, v in batch._asdict().items() if torch.is_tensor(v)}))
                features.append(digest(model.input_stage(batch._replace(label=None)).numpy().tobytes()))
    return dict(initial=initial, fitted=state(model.state_dict()), batches=batches, features=features)


def replay(root, payload):
    spec, key = root/"arm.json", root/"key"
    spec.write_text(json.dumps(payload))
    key.write_bytes(os.urandom(32))
    key.chmod(0o600)
    model, pred = root/"model", root/"out"
    common = dict(task="primary", registry=root/"registry", key=key, extra_args=["--quiet"])
    result = trace(root.parent/"training", payload)
    for role, view, out, options in (
        ("train", "training", model, dict(seed=17, recipe=spec)),
        ("predict", "inference", pred, dict(model=model)),
    ):
        log = core.launch(core.LaunchRequest(role=role, panels=[root.parent/view], out=out, **options, **common))
        assert log["exit_code"] == 0 and core.verify_access_log(out, key.read_bytes(), common["registry"]) == log
    report = json.loads((model/"train_report.json").read_text())
    perf = dict(timing=report.pop("timing"), rss=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
    for row in report["epochs"] + report.get("pretraining", {}).get("epochs", []):
        row.pop("seconds", None)
    for key in ("pipeline", "artifact"):
        report.pop(key, None)
    return dict(**result, report=report, resources=perf, weights=state(load_file(model/"model.safetensors")),
                predictions=digest((pred/"result_0.csv").read_bytes()))


def run(root):
    recipes = Path("recipes")
    arms = pilot.next_full_proposal(recipes)["pair"]
    arms["baseline"] = json.loads((recipes/"smoke.json").read_text())
    make_panel(SynthConfig(n_users=107, n_numeric=7, n_enum=0, n_hist=0, n_static_numeric=0,
                           n_static_enum=0, dataset="yambda_5b", tasks=("primary",), seed=13,
                           test_share=.25)).write(root/"src")
    for view in ("training", "inference"):
        export_view(root/"src", root/view, training=view == "training")
    results = {}
    for name in ("baseline", pilot.NEXT_MAIN, pilot.FULL, pilot.RANDOM):
        arms[name]["train"].update(batch_size=16, epochs=2)
        (root/name).mkdir()
        results[name] = replay(root/name, arms[name])
    return results


if __name__ == "__main__":
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as directory:
        print(json.dumps(run(Path(directory)), ensure_ascii=False, indent=2).replace(directory, "<临时目录>"))
