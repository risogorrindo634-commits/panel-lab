"""00§5、M9§4：计划副本是从提交里单独提取的 `rsi/*.py`，须能在不装本项目的解释器里导入。"""

from pathlib import Path
import shutil
import subprocess
import venv

import pytest


ROOT = Path(__file__).resolve().parents[1]

# 逐个导入计划模块。编排端只准从交付侧依赖 tools（见 tests/test_rsi_isolation.py），
# 单独安装时缺它的模块记为「待交付代码」，缺别的任何包都是故障。
PROBE = """
import importlib, pkgutil, sys
sys.path[:0] = sys.argv[1:]
import rsi
for info in pkgutil.iter_modules(rsi.__path__):
    try:
        importlib.import_module('rsi.' + info.name)
        print('ok', info.name)
    except ModuleNotFoundError as error:
        print('missing', info.name, error.name)
"""


@pytest.fixture(scope="module")
def python(tmp_path_factory):
    """不带 pip 和任何第三方包的全新虚拟环境。"""
    home = tmp_path_factory.mktemp("venv")
    venv.create(home, with_pip=False)
    return home / "bin" / "python"


def planner_copy(base):
    target = base / "planner" / "rsi"
    target.mkdir(parents=True)
    for source in (ROOT / "rsi").glob("*.py"):
        shutil.copy(source, target / source.name)
    return target.parent


def imports(python, cwd, *paths):
    out = subprocess.run([python, "-I", "-B", "-c", PROBE, *map(str, paths)], cwd=cwd,
                         capture_output=True, text=True, check=True)
    rows = [line.split() for line in out.stdout.splitlines()]
    return ({r[1] for r in rows if r[0] == "ok"},
            {r[1]: r[2] for r in rows if r[0] == "missing"})


def test_planner_copy_imports_alone(python, tmp_path):
    planner = planner_copy(tmp_path)
    ok, missing = imports(python, planner, planner)
    assert "schema" in ok
    assert {name.split(".")[0] for name in missing.values()} <= {"tools"}, missing


def test_planner_copy_imports_with_delivered_policy(python, tmp_path):
    """服务入口先放交付代码、再放计划副本。补上 tools 后全部模块都应导入成功。"""
    planner = planner_copy(tmp_path)
    delivered = tmp_path / "delivered"
    (delivered / "tools").mkdir(parents=True)
    for name in ("__init__.py", "env_policy.py"):
        shutil.copy(ROOT / "tools" / name, delivered / "tools" / name)
    ok, missing = imports(python, planner, delivered, planner)
    assert not missing
    assert ok == {p.stem for p in (ROOT / "rsi").glob("*.py")} - {"__init__"}


def test_dependency_on_uninstalled_package_is_caught(python, tmp_path):
    """反例：核验函数改从受保护包转引，单独安装即失败。"""
    planner = planner_copy(tmp_path)
    schema = planner / "rsi" / "schema.py"
    schema.write_text(schema.read_text() + "\nfrom panel_io import canonical\n")
    ok, missing = imports(python, planner, planner)
    assert "schema" not in ok and missing["schema"] == "panel_io"
