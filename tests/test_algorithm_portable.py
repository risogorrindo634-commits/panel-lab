"""05 §2。无仓库导入路径的微型外部训练器与本地算法逐项对照。"""
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")

from experiments.algorithms.portable import exercise
from model.columns import ColumnPlan
from model.config import parse_recipe
from model.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "doc/algorithms"
SCRIPTS = ROOT / "experiments/algorithms"


def compare(expected, result, fixture):
    if isinstance(expected, dict):
        assert result.keys() == expected.keys()
        for key, value in expected.items():
            compare(value, result[key], fixture)
    elif isinstance(expected, list):
        for a, b in zip(expected, result, strict=True):
            compare(a, b, fixture)
    elif isinstance(expected, float):
        assert result == pytest.approx(expected, abs=fixture["atol"], rel=fixture["rtol"])
    else:
        assert result == expected


def test_external_trainer(tmp_path):
    manifest = json.loads((DOC / "next.json").read_text())
    fixture = manifest["fixture"]
    golden = json.loads((DOC / fixture["expected"]).read_text())
    core = tmp_path / "model"
    core.mkdir()
    (core / "__init__.py").touch()
    for name in manifest["portable_modules"]:
        shutil.copy(ROOT / "model" / (name+".py"), core)
    shutil.copy(SCRIPTS / fixture["script"], tmp_path)
    code = """import sys, os, runpy
sys.path.insert(0, os.getcwd())
runpy.run_module("portable", run_name="__main__")
assert not {m.split('.')[0] for m in sys.modules} & {"panel_io","ledger","launcher","rsi","evaluator"}
"""
    raw = subprocess.check_output([sys.executable, "-I", "-c", code], cwd=tmp_path)
    outside = json.loads(raw)
    compare(golden, outside, fixture)
    recipe = parse_recipe(dict(algorithm=dict(name="next", version=1),
                               pretrain=dict(enabled=True, **manifest["pretrain_config"]),
                               finetune=dict(initialization="pretrained", **manifest["finetune_config"])),
                          path=None, tasks=("primary",))
    flow = Pipeline.resolve(recipe)
    layout = ColumnPlan(numeric=("c", "a", "b"), groups=("x", "y"), numeric_group_ids=(0, 0, 1), n_periods=4)
    threads = torch.get_num_threads()
    try:
        local = exercise(lambda: flow.build(layout, "合成"), flow)
    finally:
        torch.set_num_threads(threads)
    compare(outside, local, fixture)
    assert [row["changed"] for row in local["epochs"]] == [False, True]
    assert [row["count"] for row in local["epochs"]] == [2, 2]


def test_multiscale_external(tmp_path):
    """05 §2。外部仅复制纯算子和独立训练器。核对两段更新与恢复后的推理。"""
    manifest = json.loads((DOC / "next.json").read_text())
    package = tmp_path/"model"
    package.mkdir()
    (package/"__init__.py").touch()
    for name in manifest["portable_modules"] + ["multiscale_core"]:
        shutil.copy(ROOT/"model"/(name+".py"), package)
    shutil.copy(SCRIPTS/"portable.py", tmp_path)
    program = """import sys,os,runpy
sys.path.insert(0,os.getcwd())
runpy.run_module("portable",run_name="__main__")
assert not {m.split('.')[0] for m in sys.modules} & {"panel_io","ledger","launcher","rsi","evaluator"}
"""
    outside = json.loads(subprocess.check_output([sys.executable, "-I", "-c", program, "--multiscale"], cwd=tmp_path))
    raw = dict(algorithm=dict(name="multiscale", version=1), model=dict(backbone="factored", tokenizer="sqrt"),
               pretrain=dict(enabled=True, horizon=3, **manifest["pretrain_config"]),
               finetune=dict(initialization="pretrained", **manifest["finetune_config"]))
    flow = Pipeline.resolve(parse_recipe(raw, path=None, tasks=("primary",)))
    layout = ColumnPlan(numeric=("c","a","b"), groups=("x","y"), numeric_group_ids=(0,0,1), n_periods=4)
    threads = torch.get_num_threads()
    try:
        local = exercise(lambda: flow.build(layout, "合成"), flow)
    finally:
        torch.set_num_threads(threads)
    compare(outside, local, manifest["fixture"])
