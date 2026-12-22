"""00§5.2、03§1：包之间只许单向依赖。新增一条反向或成环的导入，这里就失败。"""

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

#: 左边的包不许导入右边的包。下层在前：读写与核验 → 账本 → 评测 → 启动器 → 编排。
FORBIDDEN = {
    "panel_io": {"adapters", "data_tools", "evaluator", "gbdt", "launcher", "ledger", "model", "rsi", "tools"},
    "ledger": {"evaluator", "launcher", "model", "rsi", "tools"},
    "evaluator": {"launcher", "model", "rsi", "tools"},
    "adapters": {"launcher", "model", "rsi", "tools"},
    "data_tools": {"launcher", "model", "rsi", "tools"},
    "model": {"launcher", "rsi", "tools"},
    "launcher": {"model", "tools"},
    "rsi": {"model", "launcher", "evaluator", "adapters", "ledger", "gbdt"},
}

#: 已有的例外，逐条写明为什么还留着。只许减少。
EXCEPTIONS = {
    # 旧开发脚本的兼容入口与 `panel-io synth` 子命令。合成数据工具在受保护包之外（01§10）。
    ("panel_io/synth.py", "data_tools"),
    ("panel_io/cli.py", "data_tools"),
    # 正式投影在函数内部调用发布链的只读核对，属发布链改动，本次不动。
    ("adapters/first_round.py", "tools"),
    # 研究声明核对时要按模型侧的配方解析器展开默认值，避免再写一份解析。
    ("launcher/research_plan.py", "model"),
}


def _imports(source):
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            yield from (alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            yield (node.module or "").split(".")[0]


def _violations(rel, source):
    banned = FORBIDDEN[rel.split("/")[0]]
    return {(rel, name) for name in _imports(source) if name in banned}


def test_packages_only_depend_downward():
    found = set()
    for package in FORBIDDEN:
        for path in sorted((ROOT / package).rglob("*.py")):
            found |= _violations(path.relative_to(ROOT).as_posix(), path.read_text(encoding="utf-8"))
    assert found - EXCEPTIONS == set()
    assert EXCEPTIONS - found == set(), "例外已经消除，请从清单里删掉"


@pytest.mark.parametrize("rel,bad", [
    ("evaluator/x.py", "from launcher.core import verify_access_log"),
    ("evaluator/x.py", "def f():\n    from launcher import core"),
    ("panel_io/x.py", "import launcher.core"),
    ("model/x.py", "from rsi import guard"),
])
def test_reverse_imports_are_detected(rel, bad):
    assert _violations(rel, bad)
