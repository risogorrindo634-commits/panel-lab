"""04§2：科研会话接续与无人值守时长。时长只认心跳，不足七天不能通过。"""
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "deployment/research_loop.py"
HOUR = 3600


@pytest.fixture
def loop(tmp_path):
    api = SimpleNamespace(**runpy.run_path(str(SCRIPT)))
    code = tmp_path / "code"
    (code / "rsi").mkdir(parents=True)
    (code / "rsi/__init__.py").write_text("")
    (code / "rsi/workspace.py").write_text("print('{\"state\": \"developing\"}')")
    prompt = tmp_path / "PROMPT.md"
    prompt.write_text("继续研究")
    work = tmp_path / "work"

    def run(body, **options):
        args = dict(timeout=20, pause=0, beat=.05) | options
        return api.run(code, work, prompt, [sys.executable, "-c", body], **args)

    return SimpleNamespace(api=api, run=run, code=code, work=work, log=work / "loop/heartbeat.jsonl")


def test_session_resumes_from_brief(loop):
    assert loop.run("import sys; print(sys.stdin.read())")["state"] == "finished"
    seen = (loop.work / "loop/session.log").read_text()
    assert "继续研究" in seen and '"state": "developing"' in seen
    # 简报坏了仍要开会话，把错误交给它，不能就此停下。
    (loop.code / "rsi/workspace.py").write_text("raise SystemExit('记忆链断裂')")
    assert loop.run("import sys; print(sys.stdin.read())")["state"] == "finished"
    assert "记忆链断裂" in (loop.work / "loop/session.log").read_text()


def test_only_one_session_even_if_supervisor_dies(loop, tmp_path):
    flag = tmp_path / "pid"
    body = f"import os,time; open({str(flag)!r},'w').write(str(os.getpid())); time.sleep(30)"
    guard = subprocess.Popen([sys.executable, str(SCRIPT), "run", "--workspace", str(loop.work), "--code",
                              str(loop.code), "--prompt", str(tmp_path / "PROMPT.md"), "--", sys.executable, "-c", body])
    try:
        end = time.time() + 15
        while not (flag.is_file() and flag.read_text()) and time.time() < end:
            time.sleep(.05)
        assert loop.run("pass")["state"] == "busy"
        guard.kill()
        guard.wait()
        assert loop.run("pass")["state"] == "busy"          # 会话还活着，不能再开一个
    finally:
        os.kill(int(flag.read_text()), 9)
    end = time.time() + 5
    while (state := loop.run("pass")["state"]) == "busy" and time.time() < end:
        time.sleep(.05)
    assert state == "finished"                               # 会话真正结束后自动接续


def test_hung_session_is_replaced(loop):
    result = loop.run("import time; time.sleep(60)", timeout=.4)
    assert result["state"] == "timeout"
    assert any(r["kind"] == "beat" for r in loop.api.rows(loop.log))
    assert loop.run("pass", pause=600)["state"] == "finished"      # 轮换后立即接续


def test_failures_back_off_and_success_pauses(loop):
    assert loop.run("raise SystemExit(3)") == dict(state="failed", code=3)
    assert loop.run("pass")["state"] == "waiting"
    end = lambda at, code=1: dict(kind="end", at=at, code=code, timeout=False)
    assert loop.api.due([end(0)], 600) == 120 and loop.api.due([end(0)] * 3, 600) == 480
    assert loop.api.due([end(0)] * 50, 600) == HOUR
    assert loop.api.due([end(0), end(50, 0)], 600) == 650
    assert loop.api.due([], 600) == 0


def test_torn_tail_is_repaired(loop):
    loop.log.parent.mkdir(parents=True)
    loop.log.write_bytes(b'{"kind": "beat", "at": 1}\n{"kind": "be')
    assert len(loop.api.rows(loop.log)) == 1
    loop.api.record(loop.log, "beat")
    assert len(loop.api.rows(loop.log)) == 2
    loop.log.write_bytes(b'broken\n{"kind": "beat", "at": 1}\n')
    with pytest.raises(json.JSONDecodeError):
        loop.api.rows(loop.log)


def beats(hours, step=1):
    return [dict(kind="beat", at=int(h * HOUR)) for h in range(0, hours + 1, step)]


def done(hour, code=0, timeout=False):
    return dict(kind="end", at=int(hour * HOUR), code=code, timeout=timeout)


@pytest.mark.parametrize("history, now, state", [
    (beats(168) + [done(168)], 168, "passed"),
    (beats(167) + [done(167)], 167, "running"),                                   # 差一小时也不算
    (beats(168) + [done(168)], 171, "stopped"),                                   # 之后已经停了
    (beats(168), 168, "running"),                                                 # 没有会话正常结束
    (beats(168) + [done(168, timeout=True)], 168, "running"),                     # 一直卡住再轮换
    ([r for r in beats(168) if not 80 * HOUR < r["at"] < 84 * HOUR] + [done(168)], 168, "running"),   # 中途断过
    (beats(100) + [dict(kind="human", at=100 * HOUR)] + beats(170)[101:] + [done(170)], 170, "running"),
    ([done(0)] + [done(h, code=1) for h in range(1, 169)] + [done(168)], 168, "running"),   # 反复报错
    ([], 168, "stopped"),
])
def test_seven_days_only_counts_heartbeats(loop, history, now, state):
    result = loop.api.report(history, now * HOUR)
    assert result["state"] == state and result["passed"] is (state == "passed")


def test_agent_command_stays_in_deployment():
    # AGENTS.md 第九节：仓库代码不调用具体智能体，命令由部署配置给出。
    assert "codex" not in SCRIPT.read_text().lower()
    unit = (ROOT / "deployment/systemd/research-loop.service").read_text()
    assert "research_loop.py run" in unit and "User=" not in unit
