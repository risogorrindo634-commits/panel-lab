"""M9§4：跨进程只传规范 JSON，限制字段、数值和路径别名。"""

from __future__ import annotations

# 00§5.2：核验函数定义在受保护包里，这里只转引。`recipe` 依赖编排端的解析器，留在本文件。
from panel_io.canonical import (Blocked, canonical, decode, digest, fields, file_hash, identifier,
                                number, plain, read, require, save, words)


# 00§7：编排端独立安装，不从训练包导入版本号，也不跟随来件改版本。验收时与六份契约头和受保护端对账。
TARGET_CONTRACT_SET = "1.9"


def recipe(obj: dict) -> None:
    """03 §5.1。格式核验不授权执行。原生版本、默认值和组件约束由独立解析进程核对。"""
    if isinstance(obj, dict) and "algorithm" in obj:
        from rsi.native import resolve
        from rsi.guard import SOURCE
        record = obj.get("ablation", {})
        require(isinstance(record, dict), "03 §5.1：消融声明格式错误")
        resolve(SOURCE, identifier(record.get("task", "primary")), [obj])
        return
    legacy_recipe(obj)


def legacy_recipe(obj: dict) -> None:
    require(isinstance(obj, dict) and set(obj) <= {"name", "note", "model", "train"} and all(isinstance(obj.get(k), dict)
            for k in ("train", "model")), "03§5：配方只接受模型与训练配置")
    number(obj["train"].get("epochs"), integer=True, minimum=1)

    def walk(item):
        if isinstance(item, dict):
            for key, child in item.items():
                require(key not in {"early_stop", "early_stopping", "patience", "unsafe_read", "init",
                                    "pretrain_panel", "split", "tree", "teacher", "fusion", "gbdt", "out"},
                        f"04§2、06§3#2：配方字段越界 {key}", "POLICY_BLOCKED")
                walk(child)
        elif isinstance(item, list):
            for child in item:
                walk(child)

    walk(obj)
    canonical(obj)
