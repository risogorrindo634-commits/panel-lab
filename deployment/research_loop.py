"""04§2。在研究主机上接续开放式科研会话，并统计无人干预的连续时长。

    python3 deployment/research_loop.py run --workspace runs/research --prompt PROMPT.md -- <智能体命令>
    python3 deployment/research_loop.py report --workspace runs/research

每次调用最多运行一个会话，由 systemd timer 或 cron 定时唤起。机器重启、会话超时或异常退出后，
下一次调用从 `rsi.workspace` 简报接续，不依赖上一会话的内存。智能体命令由部署方给出，本文件
不认识任何具体智能体，不持有密钥，也不提交训练。实验执行服务另行常驻，与会话是否在跑无关。
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

TARGET_DAYS = 7
GAP_SECONDS = 2 * 3600       # 超过这么久没有心跳，就不能声称研究会话一直在接续
BEAT_SECONDS = 300
MAX_BACKOFF = 3600


def record(log, kind, **fields):
    row = dict(at=int(time.time()), kind=kind, **fields)
    with log.open("ab+") as out:
        # 断电可能留下半行。先截到最后一个完整行，免得新记录接在残行后面。
        out.seek(0)
        whole = out.read().rfind(b"\n") + 1
        out.truncate(whole)
        out.write(json.dumps(row, ensure_ascii=False).encode() + b"\n")
        out.flush()
        os.fsync(out.fileno())
    return row


def rows(log):
    """末尾没有换行的残行不算数。完整行解析失败说明日志被改过，直接报错。"""
    data = log.read_bytes() if log.is_file() else b""
    return [json.loads(line) for line in data[:data.rfind(b"\n") + 1].splitlines()]


def due(history, pause):
    """下一次最早何时开会话。失败按次数退避，正常结束后稍等，免得等训练时空转。"""
    ends = [r for r in history if r["kind"] == "end"]
    failures = 0
    for row in reversed(ends):
        if row["code"] == 0:
            break
        failures += 1
    if not ends or ends[-1]["timeout"]:
        return 0
    return ends[-1]["at"] + (min(MAX_BACKOFF, 60 * 2 ** min(failures, 10)) if failures else pause)


def stop(process):
    """只结束自己启动的会话进程组。训练由执行服务持有，不在这个进程组里。"""
    for sig, wait in ((signal.SIGTERM, 30), (signal.SIGKILL, 10)):
        try:
            os.killpg(process.pid, sig)
            process.wait(wait)
            return
        except ProcessLookupError:
            return
        except subprocess.TimeoutExpired:
            continue


def run(code, workspace, prompt, command, *, timeout, pause=600, beat=BEAT_SECONDS):
    root = workspace / "loop"
    root.mkdir(parents=True, exist_ok=True)
    log = root / "heartbeat.jsonl"
    with (root / "lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return dict(state="busy")        # 已有会话在跑，避免两个会话重复提交
        at = due(rows(log), pause)
        if at > time.time():
            return dict(state="waiting", until=int(at))
        try:
            brief = subprocess.run([sys.executable, "-m", "rsi.workspace", str(workspace)], cwd=code,
                                   capture_output=True, text=True, timeout=600)
            ok, state = brief.returncode == 0, brief.stdout or brief.stderr
            if not ok:
                state = (brief.stderr or brief.stdout)[-4000:]
        except subprocess.TimeoutExpired:
            ok, state = False, "读取简报超过 10 分钟"
        if not ok:
            # 简报读不出也要启动会话，由智能体修复。把错误原样交给它，不猜测研究状态。
            state = "工作区简报失败，先修复再研究：\n" + state
        text = root / "prompt.md"
        text.write_text(prompt.read_text(encoding="utf-8") + "\n## 当前简报\n\n" + state, encoding="utf-8")
        record(log, "start", brief=ok)
        began = time.monotonic()
        with (root / "session.log").open("wb") as out, text.open("rb") as source:
            # 会话同时持有锁。守护进程单独被杀时，会话还在，下一次调用就不会再开一个。
            process = subprocess.Popen(command, cwd=code, stdin=source, stdout=out, stderr=subprocess.STDOUT,
                                       start_new_session=True, pass_fds=(lock.fileno(),))
        status = None
        while status is None:
            left = timeout - (time.monotonic() - began)
            if left <= 0:
                stop(process)
                break
            try:
                status = process.wait(min(beat, left))
            except subprocess.TimeoutExpired:
                record(log, "beat")
        # 到点换新会话是正常轮换，交接已在工作区，不计作失败。
        timed_out = status is None
        record(log, "end", code=status or 0, timeout=timed_out)
        fcntl.flock(lock, fcntl.LOCK_UN)      # 会话留下的后台进程不能继续占着锁
        return dict(state="timeout" if timed_out else "failed" if status else "finished", code=status)


def report(history, now, *, gap=GAP_SECONDS, days=TARGET_DAYS):
    """只按心跳计算最近一段连续区间。人工介入和长间隔都重新起算，不接受自报时长。

    失败的启动不延长区间，否则反复报错也会被算成七天。这里只证明会话在持续接续，
    科研产出、判定和页面更新由各自的证据说明。
    """
    begin = last = None
    finished = failures = timeouts = 0
    for row in history:
        kind = row["kind"]
        if kind == "human":
            begin = last = None
        if kind == "end" and row["code"] != 0:
            failures += 1
        if kind not in ("beat", "end") or kind == "end" and row["code"] != 0:
            continue
        if last is None or not 0 <= row["at"] - last <= gap:
            begin, finished, failures, timeouts = row["at"], 0, 0, 0
        last = row["at"]
        timeouts += kind == "end" and row["timeout"]
        finished += kind == "end" and not row["timeout"]
    alive = last is not None and 0 <= now - last <= gap
    hours = (last - begin) / 3600 if alive else 0.
    passed = alive and hours >= days * 24 and finished > 0
    return dict(state="passed" if passed else "running" if alive else "stopped", since=begin if alive else None,
                hours=round(hours, 2), target_hours=days * 24, finished=finished, failures=failures,
                timeouts=timeouts, passed=passed)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    modes = parser.add_subparsers(dest="mode", required=True)
    for name in ("run", "human", "report"):
        sub = modes.add_parser(name)
        sub.add_argument("--workspace", type=Path, required=True)
        if name == "run":
            sub.add_argument("--code", type=Path, default=Path("."))
            sub.add_argument("--prompt", type=Path, required=True)
            sub.add_argument("--timeout", type=int, default=6 * 3600, help="单个会话最长秒数，到点换新会话")
            sub.add_argument("--pause", type=int, default=600, help="会话正常结束后至少等待的秒数")
            sub.add_argument("command", nargs="+", help="智能体命令，写在 -- 之后，提示从标准输入传入")
        if name == "human":
            sub.add_argument("--note", required=True, help="负责人介入的内容。登记后连续时长重新起算")
    args = parser.parse_args()
    workspace = args.workspace.resolve()
    log = workspace / "loop/heartbeat.jsonl"
    if args.mode == "run":
        result = run(args.code.resolve(), workspace, args.prompt.resolve(), args.command,
                     timeout=args.timeout, pause=args.pause)
    elif args.mode == "human":
        log.parent.mkdir(parents=True, exist_ok=True)
        result = record(log, "human", note=args.note)
    else:
        result = report(rows(log), int(time.time()))
    print(json.dumps(result, ensure_ascii=False))
    return int(result.get("state") == "failed")


if __name__ == "__main__":
    raise SystemExit(main())
