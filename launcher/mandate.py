"""03§4.2：只读消费独立部署端的常设授权。不得从某个工作目录推断剩余额度。"""

import json
import os
import re
import time

from launcher import core, device_pool, training_scope
from launcher.core import record_digest as sha


def binding(record):
    """固定已核实的研究范围。限额原样保留，设备模式另行绑定身份与任务类别。"""
    b = record["budget"]
    if device_pool.active(b):
        return device_pool.binding(record)
    t = record["template"]
    return dict(budget_id=b["budget_id"], expires=t["expires"],
                limits={k: b[k] for k in ("cards", "trials", "card_hours", "rounds")},
                goal=b["goal_sha256"], classes=b["classes_sha256"],
                data=sha([t["truth_sha256"], t["catalog_sha256"]]),
                scheduler=record["workers"][0]["host"])


def initial(record):
    return {k: record["budget"]["prior_"+k] for k in ("rounds", "trials", "card_hours", "queries")}


def valid(ok, why):
    if not ok:
        raise core.LaunchError("03§4.2：" + why)


def dataset(record):
    """00§5.3。只认签发件内已冻结的公开训练范围，不从路径、配方名推断。"""
    t = record["template"]
    valid(device_pool.active(record["budget"]) and training_scope.public(t["training_only"])
          and t["truth_sha256"] == {} and not record["budget"]["prior_queries"],
          "仅无测试查询的公开设备训练可并行")
    return t["training_only"]["dataset"]


def lane_name(record, lane=None):
    """00§5.3、03§4.2。默认以数据集作为通道名；同数据集并行新批须显式指定独立通道名。"""
    ds = dataset(record)
    if lane is None:
        return ds
    valid(type(lane) is str and bool(re.fullmatch("[a-z0-9][a-z0-9_-]{0,47}", lane)), "并行通道名不合法")
    return lane


def suffix(index, name):
    valid(name in index["datasets"], "并行通道或数据集未登记")
    return "" if name == index["primary"] else "." + name


def slot_name(worker):
    return "slot-" + sha([worker["host"], worker["slot"]])


def current(path, expected, record=None):
    read_state(path, expected, record)
    return True


def read_state(path, expected, record=None):
    from launcher.intake import _trusted
    try:
        raw = _trusted(path)
        item = json.loads(raw)
        extra = ""
        registry = path.with_name("datasets.json")
        if os.path.lexists(registry):
            index = json.loads(_trusted(registry))
            anchor = json.loads(_trusted(path.with_name(str(index["anchor"]))))
            valid(sha(anchor) == index["origin"] and anchor["authorization"] == index["datasets"][index["primary"]]
                  and all(p.name[7:] in index["datasets"] for p in path.parent.glob("active.*")),
                  "并行登记与原账不符")
            ds = item.get("dataset", index["primary"])
            channel = item.get("lane", ds)
            extra = suffix(index, channel)
            valid(index["budget_id"] == path.parent.name and (record is None or dataset(record) == ds),
                  "登记与数据集不匹配")
            if extra:
                first = json.loads(_trusted(path.with_name("1"+extra)))
                valid(first["authorization"] == index["datasets"][channel], "并行通道首批不匹配")
                valid(item.get("origin") == index["origin"] and item["scope"]["route"] == training_scope.PUBLIC,
                      "分支未绑定原账")
        else:
            valid("dataset" not in item and not any(path.parent.glob("active.*")), "缺少并行登记索引")
        valid(raw == core.canonical(item)+b"\n" and item["authorization"] == expected
              and path.name == "active"+extra and path.parent.name == item["scope"]["budget_id"]
              and (device_pool.active(item["scope"]) or item["scope"]["expires"] > time.time()),
              "授权范围、编号或有效期不符")
        if record is not None:
            valid(item["scope"] == binding(record) and item["prior"] == initial(record), "审批与结转不符")
            if device_pool.active(item["scope"]):
                training = record["template"]["training_only"]
                attached = training.get("extension", {}).get("workload") if isinstance(training, dict) else None
                valid(item.get("attached") == attached, "附加训练与登记不符")
                valid(item.get("workload_sha256") == record["budget"]["workload_sha256"], "实际训练与登记不符")
        # 下一条事件先落盘，再原子切换快照。中断或回退时不能依据旧的 active 启动。
        n = item["seq"]
        valid(type(n) is int and n > 0 and _trusted(path.with_name(str(n)+extra)) == raw
              and not os.path.lexists(path.with_name(str(n+1)+extra)), "授权有更新或回退")
        valid(item["action"] in ("register", "advance"), "授权已关闭")
        return item
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise core.LaunchError("03§4.2：独立授权记录缺失或损坏") from exc


def card_lock(ctx):
    """03§4.2。同一主机同一卡位跨批互斥，锁从发送就绪到本次执行结束。"""
    import fcntl
    from launcher.intake import _trusted

    if ctx.backend == "cpu" or not getattr(ctx, "device_scope", False):
        return None
    path = ctx.pin.with_name(slot_name(ctx.worker))
    if not os.path.lexists(ctx.pin.with_name("datasets.json")):
        valid(ctx.pin.name == "active", "并行登记索引缺失")
        return None
    valid(_trusted(path) == b"", "卡锁不是受信空文件")
    handle = path.open("rb")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        valid(os.path.samestat(os.fstat(handle.fileno()), path.stat()), "物理卡锁已被替换")
        return handle
    except BaseException:
        handle.close()
        raise
