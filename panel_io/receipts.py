"""读取记录与产物摘要的核对（03§1.1）。启动器写记录，评测器核记录，两边用同一份实现。

原先放在 `launcher.core`，评测器为了核对记录要反向依赖启动器，启动器又依赖评测器，成了环。
代码原样移来，`launcher.core` 转引，签名、摘要和报错文字都没有改。
"""
from __future__ import annotations

import hashlib
import hmac
import json
import re
import stat
from pathlib import Path
from typing import Any

from panel_io import integrity

ACCESS_LOG = "access_log.json"
RUNS_DIR = "runs"
_RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")


class LaunchError(RuntimeError):
    """启动前的检查不过或读取记录核对失败。报错引契约章节，不做修补（00§2#7）。"""


def canonical(obj: Any) -> bytes:
    """签名用的规范序列化：键排序、无多余空白、保留非 ASCII。"""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def sign(payload: dict[str, Any], key: bytes) -> str:
    body = {k: v for k, v in payload.items() if k != "signature"}
    return hmac.new(key, canonical(body), hashlib.sha256).hexdigest()


def valid_signature(record: dict[str, Any], key: bytes) -> bool:
    """03§1.1：审批、账本和读取记录按同一规范验签。"""
    sig = record.get("signature")
    return isinstance(sig, str) and bool(re.fullmatch("[0-9a-f]{64}", sig)) and hmac.compare_digest(sig, sign(record, key))


def record_digest(log: Any) -> str:
    """一份读取记录（含签名）的摘要，父记录按它引用。"""
    return hashlib.sha256(canonical(log)).hexdigest()


def read_key(path: Path) -> bytes:
    """读签名密钥。只许属主读写，空文件拒绝（03§1.1 第 3 条）。"""
    try:
        st = path.stat()
    except FileNotFoundError as exc:
        raise LaunchError(f"03§1.1：签名密钥 {path} 不存在") from exc
    if not stat.S_ISREG(st.st_mode) or path.is_symlink():
        raise LaunchError("03§1.1：签名密钥必须是普通文件")
    if st.st_mode & 0o077:
        raise LaunchError("03§1.1：签名密钥对属主以外可读写，拒绝使用（权限应为 0600 或更严）")
    key = path.read_bytes()
    if len(key) < 32:
        raise LaunchError("03§1.1：签名密钥太短，至少 32 字节")
    return key


def tree_digests(base: Path, *, skip: tuple[str, ...] = ()) -> dict[str, str]:
    """目录下全部文件的摘要（相对路径 → sha256）。符号链接直接拒绝。"""
    if base.is_symlink() or not base.is_dir():
        raise LaunchError("03§1.1：产物目录不存在或为符号链接")
    out: dict[str, str] = {}
    for p in sorted(base.rglob("*")):
        rel = p.relative_to(base).as_posix()
        if p.is_symlink():
            raise LaunchError(f"03§1.1：{base} 下有符号链接 {rel}")
        if p.is_dir():
            continue
        if not p.is_file() or p.stat().st_nlink != 1:
            raise LaunchError("03§1.1：产物须为普通文件，不能有硬链接或特殊文件")
        if rel not in skip:
            out[rel] = integrity.sha256_file(p)
    return out


def _safe_run_id(value: Any) -> str:
    if not isinstance(value, str) or not _RUN_ID_RE.fullmatch(value):
        raise LaunchError(f"03§1.1：非法的 run_id {value!r}")
    return value


def load_log(run_dir: Path) -> dict[str, Any]:
    path = run_dir / ACCESS_LOG
    if path.is_symlink() or not path.is_file():
        raise LaunchError(f"03§1.1：{run_dir} 没有 {ACCESS_LOG}，不是经启动器产生的产物")
    return _read_record(path)


def _read_record(path: Path) -> dict[str, Any]:
    """03§1.1：把损坏或字段有歧义的记录转成可审计的前提失败。"""
    def unique(pairs):
        data = {}
        for name, value in pairs:
            if name in data:
                raise LaunchError("03§1.1：读取记录有重复字段")
            data[name] = value
        return data

    try:
        data = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique)
    except (ValueError, OSError, RecursionError) as exc:
        raise LaunchError("03§1.1：读取记录无法解析") from exc
    if not isinstance(data, dict):
        raise LaunchError("03§1.1：读取记录须为对象")
    return data


def verify_record(log: dict[str, Any], key: bytes, registry: Path, *, _depth: int = 0) -> None:
    """只核对记录本身：签名、登记目录副本一致、父记录链（03§1.1 第 5 条）。"""
    if _depth > 64:
        raise LaunchError("03§1.1：继承链过长或成环")
    if not valid_signature(log, key):
        raise LaunchError("03§1.1：读取记录签名不符")
    rid = _safe_run_id(log.get("run_id"))
    copy = registry / RUNS_DIR / f"{rid}.json"
    if copy.is_symlink() or not copy.is_file() or canonical(_read_record(copy)) != canonical(log):
        raise LaunchError("03§1.1：读取记录与登记目录里的副本不一致或副本缺失")
    for parent in log.get("parents", []):
        pid = _safe_run_id(parent.get("run_id"))
        pcopy = registry / RUNS_DIR / f"{pid}.json"
        if pcopy.is_symlink() or not pcopy.is_file():
            raise LaunchError(f"03§1.1：父记录 {pid} 缺失")
        plog = _read_record(pcopy)
        if (record_digest(plog) != parent.get("record_sha256") or plog.get("run_id") != pid
                or plog.get("artifacts") != parent.get("artifacts")):
            raise LaunchError(f"03§1.1：父记录 {pid} 已变动")
        verify_record(plog, key, registry, _depth=_depth + 1)


def verify_access_log(run_dir: Path, key: bytes, registry: Path) -> dict[str, Any]:
    """评测器用：核对一个产物目录的读取记录、产物摘要和整条继承链。返回记录本身。

    换权重、换预测或缺失任一父记录都拒绝（03§1.1 第 5 条）。
    """
    log = load_log(run_dir)
    verify_record(log, key, registry)
    if tree_digests(run_dir, skip=(ACCESS_LOG,)) != log.get("artifacts"):
        raise LaunchError("03§1.1：产物与读取记录登记的摘要不一致（权重或预测被换过）")
    return log
