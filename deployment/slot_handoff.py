"""03§4：站点持锁端的复查间隔。只决定下次采样时间，不判断可用性，不签发租约。"""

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
