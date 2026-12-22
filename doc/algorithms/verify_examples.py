"""03 §1.1。对六个示例和三个消融臂分别执行合成训练、推理和父链核对。"""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from launcher import core
from model.config import recipe_payload
from data_tools.synth import SynthConfig, make_panel
from panel_io.views import export_view
from rsi.schema import save
from tools.algorithms import preview


def examples(root, recipes):
    arms = {path.stem: path for path in recipes.glob("*.json")}
    for path in (recipes / "overlays").glob("*.json"):
        plan = preview(recipe_payload(recipes / "next.json"), "primary", recipe_payload(path))
        dest = root / (path.stem + ".json")
        save(dest, plan["recipe"])
        arms[path.stem] = dest
    return sorted(arms.items())


def run(root, recipes):
    make_panel(SynthConfig(n_users=107, n_numeric=7, n_enum=0, n_hist=0, n_static_numeric=0,
                           n_static_enum=0, dataset="yambda_5b", tasks=("primary",), seed=13,
                           test_share=.25)).write(root / "source")
    for name in ("training", "inference"):
        export_view(root / "source", root / name, training=name == "training")
    key = root / "key"
    key.write_bytes(os.urandom(32))
    key.chmod(0o600)

    def launch(role, view, out, **kwargs):
        log = core.launch(core.LaunchRequest(role=role, panels=[root / view], out=out, task="primary",
                                             key=key, registry=root / "registry", extra_args=["--quiet"], **kwargs))
        if log["exit_code"] or core.verify_access_log(out, key.read_bytes(), root / "registry") != log:
            raise ValueError("03 §1.1：示例运行或验签失败")
        return log

    for name, recipe in examples(root, recipes):
        model = root / name
        train = launch("train", "training", model, seed=17, recipe=recipe)
        if train["self_report"] != dict(checked=True, undeclared=[], not_mounted=[]):
            raise ValueError("03 §1：训练自报与挂载不符")
        pred = launch("predict", "inference", root / ("prediction-" + name), model=model)
        if pred["parents"][0]["run_id"] != train["run_id"]:
            raise ValueError("03 §1.1：预测父链不符")
        doc = json.loads((model / "train_report.json").read_text(encoding="utf-8"))
        yield dict(arm=name, effective=doc["pipeline"]["effective_sha256"],
                   weights=doc["pipeline"]["model_sha256"], initial=doc["pipeline"]["initial_sha256"],
                   prediction=pred["artifacts"]["result_0.csv"], train=doc["metrics"]["n_train"],
                   val=doc["metrics"]["n_val"], signed_development=True)


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        for row in run(Path(directory).resolve(), Path("doc/algorithms/recipes")):
            print(json.dumps(row), flush=True)
