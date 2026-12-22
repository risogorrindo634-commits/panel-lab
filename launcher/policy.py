"""00§5.1、03§4.2：负责人发起的拆分。执行账号只读有限策略，不导入普通调度模块。"""

from pathlib import Path

from rsi.schema import decode, plain, require


def _load(name, keys):
    # 只从安装树取固定文件。普通目录本身也不能是指向凭据或账本的链接。
    path = plain(Path(__file__).resolve().parents[1] / name)
    require(path.is_file() and path.stat().st_size <= 1024, "00§5.1：策略文件缺失或过大")
    data = decode(path.read_bytes())
    require(isinstance(data, dict) and set(data) == set(keys.split()), "03§4：策略字段不符")
    return data


def queue():
    data = _load("scheduler/queue.json", "workers jobs busy")
    delays = data["busy"]
    require(data["workers"] in ("listed", "reverse") and data["jobs"] in ("listed", "reverse")
            and isinstance(delays, list) and 1 <= len(delays) <= 30
            and all(type(v) is int and 1 <= v <= 30 for v in delays),
            "03§4：调度顺序或退避越界")
    return data


def loops():
    data = _load("orchestration/loops.json",
                 "coordinator await_campaign await_dependency await_grant renew_after legacy_idle")
    # 就绪通知有效期由内核固定为 60 秒。给轮询和文件交换留出余量。
    require(all(type(v) is int and 1 <= v <= (45 if k == "renew_after" else 10)
                for k, v in data.items()), "03§4：轮询或续期越界")
    return data
