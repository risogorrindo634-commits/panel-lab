"""03§4：任务交接缩短短暂忙碌的等待，不能把探测失败当作空闲。"""

from itertools import accumulate
from pathlib import Path
import runpy

import pytest

from launcher import policy


HandoffDelay = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                                 "deployment/slot_handoff.py"))["HandoffDelay"]


def test_busy_window():
    # 假设检查本身不耗时。所有旧时刻保留，长时间占用不增加稳态轮询频率。
    delays = policy.queue()["busy"]
    old = list(accumulate([1, 2, 4, 8, 16, 30]))
    new = list(accumulate(delays))
    assert set(old) <= set(new)
    assert [t for t in new if t > 15] == old[4:] and delays[-1] == 30
    assert len(new) <= len(old) + 3
    assert max(b - a for a, b in zip([0] + new, new) if b <= 15) <= 4
    for release in range(1, 151):
        wait = lambda times: next(t for t in times if 10 * t >= release)
        assert wait(new) <= wait(old)
    assert next(t for t in new if t >= 8) == 11


@pytest.mark.parametrize("suffix", ["42", "42/cgroup"])
def test_pid_cleanup(tmp_path, suffix):
    a, b = HandoffDelay(tmp_path), HandoffDelay(tmp_path)
    err = FileNotFoundError(2, "进程已退出", str(tmp_path / suffix))
    assert [a.after(err) for _ in range(6)] == [0.2, 0.4, 0.8, 1.6, 3, 3]
    assert b.after(err) == 0.2
    assert a.after() == 3 and a.after(err) == 0.2


@pytest.mark.parametrize("path", ["0", "02", "４", "uda/namespace_node", "2/stat", "2/../4",
                                  "2/other/cgroup", "../42", "cgroup"])
def test_no_fast_poll_for_other_errors(tmp_path, path):
    delay = HandoffDelay(tmp_path)
    assert delay.after(FileNotFoundError(2, "缺项", str(tmp_path / path))) == 3
    assert delay.after(PermissionError(13, "拒绝", str(tmp_path / "42"))) == 3
    assert delay.after(FileNotFoundError()) == 3
    assert delay.after(ValueError()) == 3


def test_rolling_lease_requires_fresh_evidence():
    expiry = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                                "deployment/slot_handoff.py"))["lease_expiry"]
    for hour in (0, 8, 12, 48):
        now = hour * 3600
        assert expiry(now, True, 7200) == now + 7200
        assert expiry(now, False, 7200) == expiry(now, None, 7200) == now
        assert expiry(now, True, 7200, expires=now+10) == now+10
