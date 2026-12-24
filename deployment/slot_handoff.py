"""03§4：站点持锁端的复查间隔与租期计算。只决定时间，不判断可用性，不签发租约。"""

from pathlib import Path


class HandoffDelay:
    """每个槽位独立计数。进程退出与驱动清理不同步时，短暂加快只读映射检查。"""

    _delays = (0.2, 0.4, 0.8, 1.6, 3)

    def __init__(self, proc):
        self.proc = Path(proc)
        self.attempt = 0

    def after(self, error=None):
        """调用方须先按不可用处理异常，等待后重新核验全部条件，不能沿用上次许可。"""
        if isinstance(error, FileNotFoundError) and isinstance(error.filename, str):
            path = Path(error.filename)
            parent = path.parent if path.name == "cgroup" else path
            pid = parent.name
            if parent.parent == self.proc and pid.isascii() and pid.isdecimal() and not pid.startswith("0"):
                delay = self._delays[self.attempt]
                self.attempt = min(self.attempt + 1, len(self._delays) - 1)
                return delay
        self.attempt = 0
        return self._delays[-1]


def lease_expiry(now, verified, interval, *, expires=None):
    """03 §4.2。持锁端每次确认授权、锁和映射后只计算本次到期时间，不签发。

    interval 是可接续的租期，不累计成训练上限。无法确认时不能续租或接新单。
    明确的外部截止时间优先，不能滚动延长。
    """
    if type(now) is not int or type(interval) is not int or interval <= 0:
        raise ValueError("03 §4.2：租约时间无效")
    if expires is not None and type(expires) is not int:
        raise ValueError("03 §4.2：外部截止时间无效")
    end = now + interval if verified is True else now
    return end if expires is None else min(end, expires)
