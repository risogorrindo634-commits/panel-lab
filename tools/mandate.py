"""03§4.2：部署端单写者。由受信调度机制按顺序交付版本登记和独立核账回执。"""

import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import stat
import tempfile
import time

from launcher import core, device_pool
from launcher.mandate import binding, initial, sha, valid, dataset, lane_name, suffix, slot_name


def transition(previous, action, record, instruction):
    scope = binding(record)
    prior = initial(record)
    auth = sha(record)
    valid(instruction["authorization"] == auth and instruction["scope"] == scope
          and instruction["previous"] == sha(previous), "指令未绑定当前授权及历史")
    valid(set(instruction) == {"authorization", "action", "scope", "previous", "receipt"}
          and re.fullmatch("[0-9a-f]{64}", instruction["receipt"]), "缺少独立指令回执")
    if device_pool.active(scope):
        valid(record["budget"]["closing_sha256"] == instruction["receipt"]
              and (previous is not None or (instruction["receipt"] == sha(None) and not any(prior.values()))),
              "首批必须从空账登记，后续批次必须绑定实际清账原件")
    else:
        valid(0 <= prior["rounds"] < scope["limits"]["rounds"]
              and 0 <= prior["trials"] < scope["limits"]["trials"]
              and 0 <= prior["card_hours"] < scope["limits"]["card_hours"] and prior["queries"] >= 0,
              "授权已耗尽或历史消耗异常")
        valid(record["schema_version"] == "m9-campaign-v2" and scope["expires"] > time.time()
              and re.fullmatch("[A-Za-z0-9_-]{1,80}", scope["budget_id"]), "授权格式或时限不符")
    valid(action == ("advance" if previous else "register"), "只允许首次登记或停机后版本结转")
    if previous:
        valid(device_pool.continues(previous["scope"], scope), "禁止改变研究、额度、调度主机或未登记的数据范围")
    event = dict(scope=scope, authorization=auth, prior=prior, action=action,
                 previous=sha(previous), seq=previous["seq"]+1 if previous else 1,
                 receipt=instruction["receipt"])
    if device_pool.active(scope):
        event["workload_sha256"] = record["budget"]["workload_sha256"]
        frozen = record["template"]["training_only"]
        if isinstance(frozen, dict) and "extension" in frozen:
            event["attached"] = frozen["extension"]["workload"]
    return event


def apply(directory, record, instruction=None, closing=None, *, stage=False, alongside=None, lane=None):
    """每台机器只写本地镜像。先在所有机器预写同一指令，全部成功后才切换。"""
    fd = os.open(directory, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        return _apply(directory, record, instruction, closing, stage, alongside, lane)
    finally:
        os.close(fd)


def _unseen(directory, event, extra=""):
    """03§4.2：同一研究账本中逐代查重。只在切批时读取已有编号记录，不另建状态库。"""
    expected, successor = event["previous"], event["scope"]
    for seq in range(event["seq"]-1, 0, -1):
        path = directory / (str(seq)+extra)
        valid(not path.is_symlink() and path.is_file(), "历史登记缺失")
        prior = json.loads(path.read_bytes())
        valid(sha(prior) == expected and prior["seq"] == seq and device_pool.continues(prior["scope"], successor)
              and re.fullmatch("[0-9a-f]{64}", prior.get("workload_sha256", "")), "历史登记链异常")
        # 03§4.2：附加训练和独立批次按同一工作量查重，不因组合方式改变而重开。
        # parallel_tree 是受保护包 24 的旧字段，历史登记不改写，仍须参与查重。
        seen = {prior["workload_sha256"], prior.get("parallel_tree"), prior.get("attached")}
        valid(event["workload_sha256"] not in seen and event.get("attached", "") not in seen,
              "同一训练方案已经登记，禁止换批重复执行")
        expected, successor = prior["previous"], prior["scope"]
    valid(expected == sha(None), "历史登记起点不符")


def _parallel(directory, record, alongside, lane=None):
    """00§5.3、03§4.2。并行首发核对正在使用的主登记原件，支持不同数据集或同数据集独立通道，不另造预算。"""
    registry = directory/"datasets.json"
    if not os.path.lexists(registry) and alongside is None:
        valid(lane is None, "首次并行通道需提供当前主批副本")
        valid(not any(directory.glob("active.*")), "并行索引缺失")
        return None, "", None, None
    ds = dataset(record)
    channel = lane_name(record, lane)
    root = directory/"active"
    valid(root.is_file() and not root.is_symlink(), "缺少原账")
    primary = json.loads(root.read_bytes())
    valid((directory/str(primary["seq"])).read_bytes() == root.read_bytes(), "原登记不完整")
    if os.path.lexists(registry):
        valid(not registry.is_symlink(), "并行索引不可为链接")
        index = json.loads(registry.read_bytes())
        valid(index["budget_id"] == directory.name, "账本编号不符")
    else:
        index = dict(budget_id=directory.name, primary=dataset(alongside), origin=sha(primary),
                     primary_state=alongside["paths"]["state"], anchor=primary["seq"], datasets={})
    anchor = directory/str(index["anchor"])
    valid(not anchor.is_symlink() and index["anchor"] <= primary["seq"]
          and sha(json.loads(anchor.read_bytes())) == index["origin"], "原登记锚点不符")
    if alongside is not None:
        valid(sha(alongside) == primary["authorization"] and binding(alongside) == primary["scope"]
              and dataset(alongside) == index["primary"] and channel != index["primary"]
              and not os.path.lexists(directory/str(primary["seq"]+1)),
              "并行首发需要当前主登记且使用独立通道名")
        index["datasets"].setdefault(index["primary"], sha(alongside))
        if channel in index["datasets"]:
            valid(index["datasets"][channel] == sha(record), "并行通道已被占用，新并行批请使用独立通道名")
        else:
            index["datasets"][channel] = sha(record)
    valid(all(p.name[7:] in index["datasets"] for p in directory.glob("active.*")),
          "索引与已登记通道不符")
    extra = suffix(index, channel)
    if extra:
        # 独立修订号可落后于另一通道，调度主机、设备策略、研究族和环境仍须一致。
        scope = binding(record)
        valid(all(primary["scope"][k] == scope[k] for k in
                  ("budget_id", "policy", "scheduler", "family", "env", "site", "memory", "route")),
              "不能跨研究范围拆账")
    return index, extra, ds, channel


def _siblings(directory, index, extra, record, event):
    """同一目录锁内复核其他并行通道全部登记，包含预写尚未切换的工作量。"""
    jobs = {event["workload_sha256"], event.get("attached", "")}
    for name in index["datasets"]:
        other = suffix(index, name)
        if other == extra:
            continue
        path = directory/("active"+other)
        valid(path.is_file() and not path.is_symlink(), "相邻通道缺少登记")
        current = json.loads(path.read_bytes())
        valid(not os.path.lexists(directory/(str(current["seq"]+1)+other)), "另一路登记切换尚未完成")
        expected = sha(current)
        for n in range(current["seq"], 0, -1):
            numbered = directory/(str(n)+other)
            valid(numbered.is_file() and not numbered.is_symlink(), "并行通道登记链缺失")
            prior = json.loads(numbered.read_bytes())
            valid(sha(prior) == expected and prior["seq"] == n, "并行通道登记链不符")
            valid(jobs.isdisjoint({prior.get(k) for k in ("workload_sha256", "parallel_tree", "attached")}),
                  "禁止跨通道重复训练同一工作量")
            expected = prior["previous"]
        valid(expected == sha(None), "并行通道历史缺失")
        other_dataset = current.get("dataset", index["primary"])
        if other_dataset != event["dataset"]:
            valid(current["scope"]["data"] != event["scope"]["data"], "禁止将同一目录改名登记")
        original = Path(current.get("state", index["primary_state"]))
        new = Path(record["paths"]["state"])
        valid(new.is_absolute() and ".." not in new.parts and new.name == directory.name
              and original != new and original not in new.parents and new not in original.parents,
              "并行批次不能复用状态目录")


def _publish_index(directory, index, workers):
    """同机各批使用同一锁文件。不得替换已打开的锁 inode。"""
    for worker in workers:
        if worker["slot"] != "cpu":
            path = directory/slot_name(worker)
            if not os.path.lexists(path):
                with path.open("xb") as f:
                    os.fchmod(f.fileno(), 0o444)
                    os.fsync(f.fileno())
            valid(path.is_file() and not path.is_symlink() and path.stat().st_nlink == 1, "物理卡锁异常")
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        src = Path(tmp)/"index"
        with src.open("xb") as out:
            out.write(core.canonical(index)+b"\n")
            out.flush()
            os.fchmod(out.fileno(), 0o444)
            os.fsync(out.fileno())
        src.replace(directory/"datasets.json")


def _apply(directory, record, instruction, closing, stage, alongside, lane=None):
    """只有经过独立认证的控制平面能写此目录。以排他创建防止两个进程同时消费一次授权。"""
    valid(directory.name == record["budget"]["budget_id"] and directory.resolve() == directory
          and directory.stat().st_uid == os.geteuid() and not directory.stat().st_mode & 0o022,
          "预算目录身份不符")
    index, extra, ds, channel = _parallel(directory, record, alongside, lane)
    path = directory/("active"+extra)
    valid(not path.is_symlink(), "拒绝登记链接")
    previous = json.loads(path.read_bytes()) if path.exists() else None
    if index:
        valid(previous is not None or (extra and index["datasets"][channel] == sha(record)),
              "分支不能丢失历史或替换首批")
        valid(previous is None or alongside is None, "已有通道须用本通道清账接续")
        if alongside:
            valid(alongside["paths"]["state"] != record["paths"]["state"], "状态目录冲突")
    # 每个目录只允许部署端单写。中断时，后续事件必须先重放已认证的同一条指令。
    if previous:
        valid(path.read_bytes() == (directory / (str(previous["seq"])+extra)).read_bytes(), "授权快照缺失或已变化")
    # 03§4.2：受信端已有核验副本，无需研究负责人再签一次登记指令。
    valid((previous is None) == (closing is None), "首次登记与跨版本清账材料不符")
    if instruction is None:
        instruction = dict(authorization=sha(record), action="advance" if previous else "register",
                           scope=binding(record), previous=sha(previous), receipt=sha(closing))
    action = instruction["action"]
    event = transition(previous, action, record, instruction)
    if action == "advance":
        valid(closing is not None and closing["authorization"] == previous["authorization"]
              and closing["generation"] == sha(previous) and re.fullmatch("[0-9a-f]{64}", closing["snapshot"])
              and type(closing["pending"]) is int and closing["pending"] == 0 and closing["closed"] is True
              and closing["totals"] == event["prior"] and sha(closing) == event["receipt"]
              and all(v >= previous["prior"][k] for k, v in event["prior"].items())
              and event["authorization"] != previous["authorization"], "旧版未清账或跨版本重置用量")
    if device_pool.active(event["scope"]):
        _unseen(directory, event, extra)
    if index:
        event.update(dataset=ds, origin=index["origin"], state=record["paths"]["state"])
        if channel != ds:
            event["lane"] = channel
        _siblings(directory, index, extra, record, event)
    raw = core.canonical(event)+b"\n"
    numbered = directory / (str(event["seq"])+extra)
    if os.path.lexists(numbered):
        valid(numbered.is_file() and not numbered.is_symlink() and numbered.read_bytes() == raw
              and not os.path.lexists(directory / (str(event["seq"]+1)+extra)), "前次写入不匹配，不能重放")
    fd = os.open(directory, os.O_DIRECTORY)
    try:
        with tempfile.TemporaryDirectory(dir=directory) as tmp:
            src = Path(tmp) / "event"
            with src.open("xb") as out:
                out.write(raw)
                out.flush()
                os.fchmod(out.fileno(), 0o444)
                os.fsync(out.fileno())
            if index:
                _publish_index(directory, index, record["workers"] + (alongside["workers"] if alongside else []))
            if not numbered.exists():
                os.link(src, numbered)
            else:
                valid(numbered.read_bytes() == raw, "并发授权冲突")
            src.unlink()
            os.fsync(fd)
            if stage:
                return event
            with src.open("xb") as out:
                out.write(raw)
                out.flush()
                os.fchmod(out.fileno(), 0o444)
                os.fsync(out.fileno())
            src.replace(path)
            os.fsync(fd)
    finally:
        os.close(fd)
    return event


def system_record(path):
    """受信投递进程只读取明确指定的独立系统文件，不从候选工作目录取指令。"""
    st = path.lstat()
    valid(path == path.resolve() and stat.S_ISREG(st.st_mode) and st.st_nlink == 1
          and all(p.stat().st_uid == 0 and not p.stat().st_mode & 0o022 for p in [path, *path.parents]),
          "控制记录或父目录可被替换")
    return json.loads(path.read_bytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for k in ("directory", "approval", "instruction", "closing"):
        parser.add_argument("--"+k, type=Path, required=k in ("directory", "approval"))
    parser.add_argument("--alongside", type=Path, help="并行通道首次登记时，引用原账当前已验签主批副本")
    parser.add_argument("--lane", help="并行通道名；省略时沿用数据集名，同数据集并行须指定独立名称")
    parser.add_argument("--stage", action="store_true", help="只预写下一事件，使旧授权先失效")
    args = parser.parse_args()
    print(json.dumps(apply(args.directory, system_record(args.approval),
                           system_record(args.instruction) if args.instruction else None,
                           system_record(args.closing) if args.closing else None, stage=args.stage,
                           alongside=system_record(args.alongside) if args.alongside else None,
                           lane=args.lane)))


if __name__ == "__main__":
    main()
