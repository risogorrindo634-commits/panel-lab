"""M9 · 03 §1.1、§4。执行端只读摘取已结算训练的五段墙钟，不接收任意路径。

调用方是已核验当前任务图和账本的汇总端。采样进程不调用本模块。
本模块不签发、不调度、不接收密钥，不把产物内容、路径或回执带到页面。
"""

import hashlib
import json
import math
import os
import re
import stat
from contextlib import ExitStack
from pathlib import Path


PHASES = ("input_setup_seconds", "staging_seconds", "normalization_seconds",
          "device_setup_seconds", "train_loop_seconds")


def _require(value):
    if not value:
        raise ValueError("03 §1.1、§4：训练分段计时与封存记录或结算不符")


def _seconds(value):
    _require(type(value) in (int, float) and 0 <= value <= 12 * 3600 and math.isfinite(value))
    return value


def _report(state, fingerprint, expected):
    """03 §1.1。仅允许封存目录中的固定报告，核对的字节与解析的字节相同。"""
    with ExitStack() as stack:
        def enter(name, parent=None, *, directory=False):
            flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
            fd = os.open(name, flags | (os.O_DIRECTORY if directory else 0), dir_fd=parent)
            stack.callback(os.close, fd)
            return fd

        root = enter(state, directory=True)
        outputs = enter("outputs", root, directory=True)
        task = enter(fingerprint, outputs, directory=True)
        fd = enter("train_report.json", task)
        info = os.fstat(fd)
        _require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and not info.st_mode & 0o222)
        with os.fdopen(fd, "rb", closefd=False) as stream:
            raw = stream.read()
    _require(hashlib.sha256(raw).hexdigest() == expected)
    return json.loads(raw)


def settled_phase(ctx, job, settlement):
    """只传入同一份已核验任务图的任务和结算。无成功结算或旧版无分段则返回空值。"""
    from launcher import core, dispatch

    if settlement is None:
        return None
    fingerprint = job["fingerprint"]
    _require(type(fingerprint) is str and re.fullmatch("[a-f0-9]{64}", fingerprint)
             and job["role"] == "train" and job["backend"] == "npu")
    # 与 launcher.pwm_training 的结算校对一致。_message 读取当前授权下的签名消息。
    log = dispatch._message(ctx, "settled-" + fingerprint)
    _require(log is not None and core.record_digest(log) == settlement["receipt"]
             and log["question_id"] == fingerprint and log["role"] == "train" and log["devices"] == 1
             and log["seed"] == job["seed"] and log["exit_code"] == settlement["exit_code"]
             and log["card_hours"] == settlement["cost"] and log["integrity"] == "verified")
    if log["exit_code"] != 0:
        return None
    charge = _seconds(settlement["cost"])
    _require(0 < charge <= 12)
    try:
        report = _report(Path(ctx.paths["state"]), fingerprint, log["artifacts"]["train_report.json"])
        _require(report["seed"] == job["seed"] and report["task"] == log["task"]
                 and report["recipe_sha256"] == job["recipe_sha256"]
                 and [a["view_sha256"] for a in report["anchors"]] == job["view_sha256"])
        timing = report.get("timing", {})
        _require(type(timing) is dict)
        if not any(k in timing for k in PHASES):
            return None
        parts = [round(1000 * _seconds(timing[k])) for k in PHASES]
        # 五次毫秒取整、总计秒和账本卡时分别取整，沿用公开校验器的十毫秒容差。
        limit = min(_seconds(timing["total_seconds"]), _seconds(log["wall_seconds"]), charge * 3600)
        _require(0 < sum(parts) <= limit * 1000 + 10)
        return parts
    except (KeyError, TypeError, OSError, ValueError):
        raise ValueError("03 §1.1、§4：封存报告缺失、变动或分段不完整，停止本次计时更新") from None

def phase_vector(ctx, campaign):
    """07 §5.4。在已有只读发布流程内调用，不以晚到的状态填补早期快照。"""
    from launcher import dispatch

    _require(campaign == dispatch._message(ctx, "campaign"))
    jobs = campaign["graph"]["jobs"]
    done = campaign["done"]
    keys = {job["fingerprint"] for job in jobs}
    _require(len(keys) == len(jobs) and set(done) <= keys and not (set(done) & set(campaign["pending"])))
    return [settled_phase(ctx, job, done.get(job["fingerprint"])) for job in jobs]
