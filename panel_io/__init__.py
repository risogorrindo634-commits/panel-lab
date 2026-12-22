"""面板读写与校验（契约 01）。

模型代码只认这里定义的格式，不知道原始字段的含义（01 §1）。
"""

from importlib import import_module

# 按需加载。`panel_io.canonical` 只用标准库，编排端导入它时不能连带加载 pandas 等依赖（M9§4）。
_EXPORTS = {
    "meta": ("BackfillNote", "ColumnSpec", "EvalUsersSpec", "FittedArtifact", "MetaError", "PanelMeta",
             "StaticSpec", "TaskSpec"),
    "tables": ("FrameSource", "PanelIOError", "ParquetSource", "open_panel"),
    "validate": ("Violation", "validate_panel", "validate_source"),
}
_HOME = {name: module for module, names in _EXPORTS.items() for name in names}

__all__ = sorted(_HOME)


def __getattr__(name):
    if name not in _HOME:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f"{__name__}.{_HOME[name]}"), name)
    globals()[name] = value
    return value
