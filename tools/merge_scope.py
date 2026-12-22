"""00§5.1–5.2：主干按完整差异分级，取最严一级，不执行候选代码。

    python3 -m tools.merge_scope --base <基线> --head <候选>
    python3 -m tools.merge_scope --files <路径> ...

仅凭路径不能证明等价。受保护包和判据层的改动须将 PROTECTED_VERSION 恰好加一。
equivalent 与 recovery 只描述受保护部分。自动合入仍要求只读同输入对照和完整验收通过。
"""

from __future__ import annotations

import argparse
import ast
from itertools import product
import json
import re
import subprocess
import sys
import tomllib
from pathlib import Path

if not __package__:  # 兼容直接运行 tools/merge_scope.py
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.doctor import _load_integrity, repo_root

_integrity = _load_integrity(repo_root())
PROTECTED_DIRS = _integrity.PROTECTED_DIRS
POLICIES = ("scheduler/queue.json", "orchestration/loops.json")

LEVELS = ("ordinary", "protected", "owner")

#: 只由研究负责人合入的路径。目录以 / 结尾，其余按完整路径比较。
OWNER_PATHS: tuple[str, ...] = ("contracts/", ".github/", "tools/merge_scope.py", "AGENTS.md", "tools/check.py")
#: 判据层：配对判据、分级条件、逐期判定绑定、发布状态核验和阈值常量。提议方可以改自己的解题方法，
#: 不能自行改自己的评分标准（00§5.2#10@1.3：削弱评测标准的改动，自动闸门一律不放行）。提案层
#: （space、strategies、continuous、propose、research、memory）仍是普通级。
JUDGEMENT_PATHS: tuple[str, ...] = ("rsi/decisions.py", "rsi/levels.py", "rsi/judge.py",
                                    "rsi/guard.py", "rsi/priors.py")
#: 受保护包之外、同样按受保护改动处理的路径：版本号、发布链、白名单和判据层（00§5.2#2@1.3、03§2）。
PROTECTED_EXTRA: tuple[str, ...] = ("PROTECTED_VERSION", "tools/publish.py", "tools/bundle.py", "tools/offline.py",
                                    "tools/env_policy.py", "tools/doctor.py", "pyproject.toml", "tools/mandate.py",
                                    *JUDGEMENT_PATHS)
VERSION_FILE = "PROTECTED_VERSION"


def _match(path: str, patterns: tuple[str, ...]) -> bool:
    return any(path.startswith(p) if p.endswith("/") else path == p for p in patterns)


def judgement(path: str) -> bool:
    """00§5.2#10@1.3：这条路径是否决定判据层实际执行的代码。

    只锁 .py 不够：导入时同名包目录、编译扩展和随提交带入的字节码都能盖过原文件，
    原文件一个字不改，判据就换掉了。
    """
    path = path.removeprefix("./")
    for name in JUDGEMENT_PATHS:
        folder, stem = name.removesuffix(".py").rsplit("/", 1)
        if (path == name or path.startswith(f"{folder}/{stem}/")
                or path.startswith(f"{folder}/{stem}.") and path.endswith((".so", ".pyd", ".pyc"))
                or path.startswith(f"{folder}/__pycache__/{stem}.")):
            return True
    return False


def level(path: str) -> str:
    path = path.removeprefix("./")
    if _match(path, OWNER_PATHS):
        return "owner"
    if path.split("/", 1)[0] in PROTECTED_DIRS or _match(path, PROTECTED_EXTRA) or judgement(path):
        return "protected"
    return "ordinary"


def parse_version(text: str | None) -> int | None:
    """00§5.2#2@1.3：受保护包版本是正整数，每次受审改动加一。格式不对返回 None，按没加处理。"""
    if text is None:
        return None
    text = text.strip()
    return int(text) if re.fullmatch(r"[1-9][0-9]*", text) else None


def bumped(before: str | None, after: str | None) -> bool:
    """新版本须恰好比基线大 1；基线还没有版本文件时，新版本须是 1。降号、不变、跳号都不算。"""
    old, new = parse_version(before), parse_version(after)
    if new is None or (before is not None and old is None):
        return False
    return new == (old or 0) + 1


def classify(paths: list[str], versions: tuple[str | None, str | None] | None = None) -> dict:
    if not paths:
        # 没有改动的 PR 不放行：空差异多半是取差异出错，不是真的没改。
        raise ValueError("AGENTS.md 第七节：读不到改动文件，不判定合并级别")
    files = {p: level(p) for p in sorted(set(paths))}
    overall = max(files.values(), key=LEVELS.index)
    # 00§5.2#2@1.3：改了受保护包就要在同一提交内加版本号，PROTECTED_SHA256SUMS 才对得上号。
    # 判据层同样要求加号：每次改评分标准都留下一个可追溯的版本。它不在那份清单里。
    protected = {p.removeprefix("./") for p, v in files.items() if v == "protected"}
    touched = bool(protected.difference(PROTECTED_EXTRA)) or any(map(judgement, protected))
    missing = touched and (VERSION_FILE not in protected
                           or versions is not None and not bumped(*versions))
    return dict(level=overall, files=files, version_bump_missing=missing)


def changed(base: str, head: str) -> list[str]:
    return list(_changes(base, head))


def _changes(base: str, head: str) -> dict[str, list[str]]:
    # 不合并改名，保留文件模式和两端对象。NUL 分隔避免带中文、制表符的路径被 Git 转义。
    raw = subprocess.check_output(["git", "diff", "--raw", "-z", "--no-abbrev", "--no-renames",
                                   f"{base}...{head}"]).split(b"\0")[:-1]
    return {path.decode(): meta[1:].decode().split() for meta, path in zip(raw[::2], raw[1::2], strict=True)}


def review(base: str, head: str) -> dict:
    changes = _changes(base, head)
    result = classify(list(changes), versions(base, head))
    # 03§2：只改项目简介或 TOML 排版不会改变依赖、入口、打包或测试设置。
    if "pyproject.toml" in changes and _description_only(*changes["pyproject.toml"]):
        result["files"]["pyproject.toml"] = "ordinary"
    # 00§5.1：仅普通队列策略内容可调，不能用链接、移除等方式替换它。
    for policy in POLICIES:
        if policy in changes and changes[policy][:2] != ["100644", "100644"]:
            result["files"][policy] = "protected"
    result["level"] = max(result["files"].values(), key=LEVELS.index)
    if result["level"] == "protected" and not result["version_bump_missing"]:
        # 普通模型、编排、文档和测试的同批修改不改变受保护文件的等价性。
        # 文件模式和改名两端仍从完整差异检查，不能靠额外普通文件掩盖受保护的删除或替换。
        protected = {p: row for p, row in changes.items() if result["files"][p] == "protected"}
        result["equivalent"] = _equivalent(protected)
        # 核账反例本身不能由候选替换后再作为本次放行依据。
        proofs = {"tests/test_failed_reconciliation.py", "tests/test_governance.py", "tests/test_merge_scope.py"}
        if not result["equivalent"] and not proofs.intersection(changes) and _recovery(protected):
            result["recovery"] = True
    return result


def _blob(oid: str) -> bytes:
    return subprocess.check_output(["git", "cat-file", "blob", oid])


def _description_only(old_mode, new_mode, old, new, status):
    if status != "M" or old_mode != new_mode or old_mode != "100644":
        return False

    def metadata(oid):
        doc = tomllib.loads(_blob(oid).decode())
        project = doc["project"]
        if not isinstance(project, dict) or not isinstance(project.get("description", ""), str):
            raise ValueError("03§2：项目元数据格式错误")
        project.pop("description", None)
        # 避免 Python 字典比较混淆布尔值、整数、浮点数。
        return json.dumps(doc, ensure_ascii=False, allow_nan=False)

    try:
        return metadata(old) == metadata(new)
    except (ValueError, KeyError, TypeError, RecursionError):
        return False


def _recovery(changes):
    """00§5.2#11。只核对调度端的纯布尔条件，不导入、编译或运行候选。"""
    path = "launcher/dispatch.py"
    if set(changes) != {path, VERSION_FILE} or any(
            row[:2] != ["100644", "100644"] or row[4] != "M" for row in changes.values()):
        return False
    names = ("public_training", "failed", "pending", "evaluating")

    def split(oid):
        tree = ast.parse(_blob(oid))
        func, = [f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name == "_needs_reconciliation"]
        if tuple(a.arg for a in func.args.args) != names or not isinstance(func.body[-1], ast.Return):
            raise ValueError
        expr = func.body[-1].value
        func.body[-1].value = ast.Constant(value=None)
        return ast.dump(tree), expr

    def value(expr, flags):
        if isinstance(expr, ast.Name) and expr.id in flags:
            return flags[expr.id]
        if isinstance(expr, ast.Constant) and type(expr.value) is bool:
            return expr.value
        if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, ast.Not):
            return not value(expr.operand, flags)
        if isinstance(expr, ast.BoolOp) and isinstance(expr.op, (ast.And, ast.Or)):
            # 必须遍历死分支，不能让短路逻辑藏入调用、属性或其他副作用。
            args = [value(v, flags) for v in expr.values]
            return all(args) if isinstance(expr.op, ast.And) else any(args)
        raise ValueError

    try:
        (before, _), (after, expr) = (split(oid) for oid in changes[path][2:4])
        if before != after:
            return False
        for flags in product((False, True), repeat=len(names)):
            public, failed, pending, evaluating = flags
            if value(expr, dict(zip(names, flags, strict=True))) != (public and failed and not pending and not evaluating):
                return False
    except (SyntaxError, ValueError, RecursionError, IndexError):
        return False
    return True


def _equivalent(changes):
    """00§5.2：只认受保护包中已有说明文档和语法树不变的 Python 改写。"""
    if VERSION_FILE not in changes or len(changes) < 2:
        return False
    for path, (old_mode, new_mode, old, new, status) in changes.items():
        if status != "M" or old_mode != new_mode or old_mode not in ("100644", "100755"):
            return False
        if path == VERSION_FILE or (path.split("/", 1)[0] in PROTECTED_DIRS and path.endswith(".md")):
            continue
        if path.split("/", 1)[0] not in PROTECTED_DIRS or not path.endswith(".py"):
            return False
        try:
            before, after = (ast.dump(ast.parse(_blob(oid))) for oid in (old, new))
        except (SyntaxError, ValueError, RecursionError):
            return False
        if before != after:
            return False
    return True


def versions(base: str, head: str) -> tuple[str | None, str | None]:
    """取合并基线和候选上的 PROTECTED_VERSION；基线与 changed() 的三点差异一致。"""
    fork = subprocess.run(["git", "merge-base", base, head], check=True, capture_output=True,
                          text=True).stdout.strip()

    def show(ref: str) -> str | None:
        out = subprocess.run(["git", "show", f"{ref}:{VERSION_FILE}"], capture_output=True, text=True)
        return out.stdout if out.returncode == 0 else None
    return show(fork), show(head)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="merge_scope", description=__doc__.splitlines()[0])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--files", nargs="+")
    group.add_argument("--base")
    parser.add_argument("--head")
    args = parser.parse_args(argv)
    if args.base and not args.head:
        parser.error("--base 需要同时给 --head")
    try:
        if args.files:
            result = classify(args.files)
        else:
            result = review(args.base, args.head)
    except (ValueError, subprocess.CalledProcessError) as exc:
        print(f"merge_scope：{exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
