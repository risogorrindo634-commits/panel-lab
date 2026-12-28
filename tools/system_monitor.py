"""M9 · 03§4、07§5。只核对公开计数和抽样区间。资源观测不写回执行或评测账本。"""
from datetime import datetime, timezone
import json
import re
import struct
import time

from tools import research_pages as pages

CATALOG = "be8259f940efc2428a75496030fa5fd0c8bf42a1d4ccd335911077452a34c254"
# 01 §9、03 §4.2。只绑定发生问题的任务图，保留原试验与消耗。新图不能继承旧结论。
EXCLUSIONS = {"36673b38b8234dabac6c4954f80bf7d7f584ad9ae8873be545b007de5766ccec": "cutoff_and_device"}
BAD = "系统观测缺少证据或超出登记范围"
# 00 §7。只读登记保留各版原始证据，训练入口仍仅接受当前版本。研究组的摘要逐版绑定。
WINDOW_CONTRACTS = ("1.6", "1.7", "1.8", "1.9", "1.10", "1.11", "1.12")
# 按 UTC 秒取左开右闭区间。只有资源读数过期，03§4 的结算和研究证据继续保留。
WEEK = 7 * 24 * 3600
# 04 §4。分别冻结每个新问题的主候选、臂序和比较。允许先有方法，窗口登记只收实际执行的设计。
# 04 §4。前窗、末窗和容量检查均不参加选窗。前窗只验证时间稳定性。
INDEPENDENT = ("capacity", "single", "prior", "first")
# 04 §4。同一训练视图的准备成本只算一次，各个研究保留独立的任务和效果记录。
SINGLE_CANDIDATES = {"next_supervised": "pwm_next_joint", "next_full": "pwm_next_full",
                     "next_rate": "pwm_next_full_lr"}
WINDOW_DESIGNS = {
    "next_rate": "adbb7f7c256dc6dddfbdae530de4c351e7960bafa3ba05fbb853216f46f0425c",
    "next_full": "09b5c68235d9a8241476d5c6339217db800b510fcffb032a2eeefae7630ef258",
    "next_supervised": "d337dc2663a4244ec83b37b883717dd8e1bdf4ff8d1690c64421d80e42667c17",
    "survival": "07d790d974f18e4bfa8eb8b774f35f2d890eafdc8934b6b1d01517ef417411c9",
    "rhythm": "c5c57a4686ee67043f908341cf2d1ea06a73a077a08a8d48bf91e9f2881b96a8",
    "cadence": "a14d9a6062b5e5fb77a8ce49a0206b602c36c9fb47a4ecd378087343239e525c",
    "projection": "f0d8ccad301aacf5c101445e62683a59d0d8f9f70be52aca3d17f9b5e481de65",
    "weekalign": "a49a82f2950f103795c410eb8cbde12af4d030e52e51c69f328ebfdb84cb4e4c",
    "boundary": "5e9760b3f02cf26fa871baee3e1cea79fed7686e67cb0df97aa25960901cacbf",
    "query": "b6ba224938e87d59d319ec10f189b22cb47ac5b3d85a27e00fd654f9b2202fe3",
    "analog": "85c8074df9a8818f1391d1f6e4ac3658707105b7bea4cc78da4ff7a3b7ad404f",
}


def _check(ok):
    pages.require(ok, BAD)


def _integer(value, high, low=0):
    _check(type(value) is int and low <= value <= high)


def _sha(value):
    _check(type(value) is str and re.fullmatch("[0-9a-f]{64}", value))


def _array(item, length):
    _check(type(item) is list and len(item) == length)


def _capacity(data, index):
    """04 §4。一次准备只计一次成本。末窗复用视图时，另核对主候选、前序批次和整套新回执。"""
    prior = data["studies"][:index]
    spec = data["studies"][index]
    same = [p for p in prior if p["prep"] == spec["prep"]]
    if data["preparations"][spec["prep"]][1] != "capacity":
        _check("same_window_as" not in spec)
        return False
    if "same_window_as" not in spec:
        _check(not same and spec["memory"] is None and spec["design"] == "weekpair")
        return True
    _check(len(same) == 1 and same[0]["key"] == spec["same_window_as"]
           and same[0]["design"] == "weekpair" and same[0]["memory"] is None
           and same[0]["audit"] is not None and same[0]["audit"] != spec["audit"]
           and all(spec[k] == same[0][k] for k in ("version", "task"))
           and all(spec[k] != same[0][k] for k in ("key", "study", "proposal"))
           and spec["design"] == "boundary" and spec["primary"] == "pwm_boundary_half_step"
           and spec["memory"] is not None and spec["memory"]["use"] == [])
    return False


def _single(data, index):
    """仅复用独立末窗的只读训练视图。新的研究问题须有自己的登记，前批已完成核验。"""
    spec = data["studies"][index]
    dataset, mode, _ = data["preparations"][spec["prep"]]
    single = mode in ("single", "prior", "first")
    rate = spec["design"] == "next_rate"
    _check(("paired_with" in spec) == rate and ("time_check_of" in spec) == (
        mode in ("prior", "first") and not rate))
    _check(type(spec["design"]) is str and single == (spec["design"] in SINGLE_CANDIDATES))
    if not single:
        return
    _check(spec["primary"] == SINGLE_CANDIDATES[spec["design"]] and "same_window_as" not in spec
           and spec["memory"] is not None and spec["memory"]["use"] == [])
    prior = [p for p in data["studies"][:index] if p["prep"] == spec["prep"]]
    if rate:
        from rsi.pwm_pilot import RATE_PARENT
        # 04 §4。同一训练视图上的干预不能计入跨期复现。这里只链接原问题，不能借用它的成果。
        _check(mode == "first" and spec["version"] in ("1.9", "1.10", "1.11", "1.12") and len(prior) == 1
               and spec["paired_with"] == prior[0]["key"] and prior[0]["design"] == "next_full"
               and not prior[0].get("exclusion") and prior[0]["proposal"] == RATE_PARENT)
    elif mode in ("prior", "first"):
        # 04 §4。前窗来自同一数据集已核验的 NEXT 末窗问题。只链接历史，不借用成绩或训练回执。
        old = [p for p in data["studies"][:index] if p["key"] == spec["time_check_of"]]
        _check(not prior and len(old) == 1 and spec["version"] in ("1.8", "1.9", "1.10", "1.11", "1.12") and spec["design"] == "next_full"
               and all(old[0][k] == spec[k] for k in ("task", "design", "primary"))
               and old[0]["audit"] is not None and old[0]["audit"] != spec["audit"] and not old[0].get("exclusion")
               and data["preparations"][old[0]["prep"]][:2] == [dataset, "single"])
        if mode == "first":
            # 04 §4。只核对前窗已经独立登记，不用前窗成败或分数来选择首窗。
            earlier = [p for p in data["studies"][:index] if p.get("time_check_of") == spec["time_check_of"]
                       and data["preparations"][p["prep"]][:2] == [dataset, "prior"]]
            _check(spec["version"] in ("1.9", "1.10", "1.11", "1.12") and len(earlier) == 1)
    _check(all(p["design"] in SINGLE_CANDIDATES and p["design"] != spec["design"]
               and p["audit"] is not None and p["audit"] != spec["audit"]
               and all(p[k] == spec[k] for k in ("version", "task"))
               and all(p[k] != spec[k] for k in ("key", "study", "proposal")) for p in prior))


def catalog(source):
    raw = pages.read(source / "window-studies.json")
    pages.require(pages.digest(raw) == CATALOG, "窗口登记摘要不匹配")
    data = json.loads(raw, object_pairs_hook=pages._unique)
    pages.exact(data, "preparations studies" + "".join(
        " " + k for k in ("selections", "designs") if k in data))
    # 04 §4。首次在选窗后登记的机制不能塞进五窗历史。冻结臂名、顺序、预登记比较和说明。
    extra = data.get("designs", [])
    _check(type(extra) is list and len(extra) <= len(WINDOW_DESIGNS))
    primary = {"weekpair": "pwm_volume_delta1"}
    for design in extra:
        _check(type(design) is dict and type(design.get("key")) is str)
        key = design["key"]
        _check(key not in primary and pages.digest(pages.encode(design).rstrip(b"\n")) == WINDOW_DESIGNS.get(key))
        primary[key] = design["primary"]
    specs = data["studies"]
    for item in data["preparations"]:
        _array(item, 3)
        dataset, strategy, weeks = item
        _check(dataset in ("yambda_5b", "vk_lsvd") and strategy in ("dense", "disjoint_targets", "recent", *INDEPENDENT))
        _check(type(weeks) is list and weeks and all(type(w) is int and w > 0 for w in weeks))
        _check(sorted(set(weeks)) == weeks)
    for dataset, strategy, weeks in data["preparations"]:
        if strategy in INDEPENDENT:
            # 03§4.1：单窗只核对全人群的执行规模，不得冒充任意短窗或重复登记普通排布。
            same = [(k, w) for ds, k, w in data["preparations"] if ds == dataset]
            dense = [w for k, w in same if k == "dense"]
            _check(len(dense) == 1 and sum(w == weeks for _, w in same) == 1)
            # 01 §8。当前公开来源的 drop_50 在四周后可见。实际可用时间由准备端另核对。
            if strategy == "first":
                earlier = [w for k, w in same if k == "prior"]
                _check(len(earlier) == 1 and weeks == dense[0][:1] and weeks[0] + 4 <= earlier[0][0])
            elif strategy == "prior":
                candidates = [w for w in dense[0] if w + 4 <= dense[0][-1]]
                _check(candidates and weeks == candidates[-1:])
            else:
                _check(weeks == dense[0][-1:])
    for index, spec in enumerate(specs):
        pages.exact(spec, "key prep version release study proposal pools interval task design primary audit diagnostic_until memory"
                    + (" same_window_as" if "same_window_as" in spec else "")
                    + (" time_check_of" if "time_check_of" in spec else "")
                    + (" paired_with" if "paired_with" in spec else "")
                    + (" exclusion" if "exclusion" in spec else "")
                    + (" after_failure" if "after_failure" in spec else ""))
        if "after_failure" in spec:
            # 03 §4.2。原执行服务完成核账后才在下批登记公开摘要。技术失败没有研究成绩。
            _sha(spec["after_failure"])
            _check(index > 0 and spec["version"] in ("1.9", "1.10", "1.11", "1.12") and specs[index - 1]["audit"] is None)
        note = spec["memory"]
        if note is not None:
            pages.exact(note, "visible retrieval use")
            _integer(note["visible"], 100000, 1)
            _sha(note["retrieval"])
            if note["use"] is not None:
                _check(type(note["use"]) is list and len(note["use"]) <= 4)
                for pair in note["use"]:
                    _array(pair, 3)
                    _check(all(type(k) is str and re.fullmatch("[a-zA-Z0-9_]+", k) for k in pair))
        _integer(spec["prep"], len(data["preparations"]) - 1)
        _capacity(data, index)
        _single(data, index)
        _check(re.fullmatch("[a-z0-9-]+", spec["key"]) and re.fullmatch("[0-9a-f]{40}", spec["release"]))
        for k in ("study", "proposal"):
            _sha(spec[k])
        _check(spec.get("exclusion") == EXCLUSIONS.get(spec["study"]))
        if "exclusion" in spec:
            _check(spec["exclusion"] is not None and not _capacity(data, index))
        _check(spec["task"] == "drop_50" and spec["version"] in WINDOW_CONTRACTS
               and type(spec["design"]) is str and spec["design"] in primary
               and spec["primary"] == primary[spec["design"]])
        _check(type(spec["pools"]) is list and spec["pools"])
        for cap in spec["pools"]:
            _integer(cap, 16, 1)
        _check(sum(spec["pools"]) <= 16)
        _integer(spec["interval"], 3600, 300)
        _integer(spec["diagnostic_until"], 4_102_444_800)
        if spec["audit"] is not None:
            _sha(spec["audit"])
    for field in ("study", "key", "proposal"):
        _check(len({s[field] for s in specs}) == len(specs))
    # 单独给方法开白名单不构成实验登记。没有执行批次的设计也不能出现在目录中。
    _check(set(primary) - {"weekpair"} == {s["design"] for s in specs} - {"weekpair"})
    _approved_sets(data)
    return data


def _approved_sets(data):
    """04 §4。核对执行侧给出的完整选窗摘录，缺少独立回传时不生成决定。"""
    groups = data.get("selections", [])
    _check(type(groups) is list)
    studies = {s["key"]: s for s in data["studies"]}
    used = set()
    for group in groups:
        pages.exact(group, "members decision sha256")
        members, result = group["members"], group["decision"]
        _check(type(members) is list and len(members) >= 2)
        layouts, contexts = {}, set()
        for key in members:
            _check(type(key) is str and key in studies and key not in used)
            used.add(key)
            s = studies[key]
            dataset, mode, weeks = data["preparations"][s["prep"]]
            _check(s["audit"] is not None and mode not in INDEPENDENT and mode not in layouts)
            contexts.add((dataset, weeks[-1], s["task"], s["version"], s["design"], s["primary"], s["release"]))
            layouts[mode] = weeks
        _check(len(contexts) == 1 and next(iter(layouts)) == "dense")
        _check(all(set(w) <= set(layouts["dense"]) for w in layouts.values()))
        # 04 §4。独立单窗和容量核对不参加选窗。追加此类记录不改变原判定的分母。
        expected = {m for ds, m, _ in data["preparations"]
                    if ds == dataset and m not in INDEPENDENT}
        _check(set(layouts) == expected)
        pages.exact(result, "selected next_trial missing better_than_dense feedback_sha256 "
                            "training_authorized registrable")
        _sha(result["feedback_sha256"])
        winners = result["better_than_dense"]
        _check(type(winners) is list and winners == [k for k in layouts if k != "dense" and k in winners])
        _check(result["missing"] == [] and result["next_trial"] is None and
               result["training_authorized"] is False and result["registrable"] is False)
        _check(result["selected"] in (winners or ["dense"]))
        _check(pages.digest(pages.encode(result).rstrip(b"\n")) == group["sha256"])


def _verify_decisions(data, definitions):
    """仅在归档中的各批均已核验时对账。老快照缺一批也不显示后来的决定。"""
    from rsi import window_search

    runs = {s["key"]: (s, b["progress"]) for b, s in zip(data["batches"], definitions["studies"])}
    for group in definitions.get("selections", []):
        if not all(key in runs and runs[key][1]["verified"] for key in group["members"]):
            continue
        choices, tables, excerpts = {}, {}, {}
        for key in group["members"]:
            spec, run = runs[key]
            _, name, ends = definitions["preparations"][spec["prep"]]
            choices[name] = {"train_ends": ends}
            excerpts[name] = run["rows"]
            tables[name] = {(r["arm"], r["seed"]): (r["val_auc"], r["val_ap"]) for r in run["rows"]}
            _check(tables[name].keys() == tables["dense"].keys())
        # 只复用原选择器检查已登记的去留。公开表没有私有末窗绑定，不重建反馈或产生执行权。
        checked = window_search._choose(choices, excerpts, tables)
        result = group["decision"]
        for field in ("selected", "better_than_dense", "missing", "next_trial"):
            _check(checked[field] == result[field])


def _series(rows, capacity, interval, start, end):
    """缺测用空序列或零覆盖表示。整卡采样与有本轮进程的子集分别计数。"""
    _check(type(rows) is list and len(rows) <= 5760)
    last = None
    for row in rows:
        _array(row, 14)
        (t, train, seen, owned, load, own_load, busy, used, total, ms, tracked, cpu, read, written) = row
        for value in row:
            _integer(value, 2**53 - 1)
        _check(start <= t <= end and (last is None or t - last[0] >= interval - 2))
        _check(owned <= train <= capacity and owned <= seen <= capacity and busy <= owned)
        _check(busy <= own_load <= busy * 100 and 0 <= load - own_load <= (seen - owned) * 100)
        _check(used <= total <= owned * 1024**2 and (owned == 0) == (total == 0))
        # 间断后必须重新取基点。不能把断线期间的累计值算到一个采样周期里。
        if ms:
            _check(last is not None and abs(t - last[0] - ms / 1000) < 2 and
                   interval * 1000 - 2000 <= ms <= interval * 1500 and tracked <= min(train, last[1]))
        else:
            _check(tracked == 0)
        _check(cpu <= ms * 4096 and max(read, written) <= 2**30)
        _check(tracked or cpu + read + written == 0)
        last = row


def _prep(item, end):
    if item is None:
        return
    _array(item, 4)
    start, until, status, cpu = item
    _check(status in ("running", "done", "failed"))
    if start is None:
        # 保留准备状态和核对截止时点，仍能证明训练之前已准备完成，不保留耗时。
        _integer(until, end - WEEK, 1)
        _check(cpu is None)
        return
    _integer(start, end, 1)
    _integer(until, end, start)
    if cpu is not None:
        _integer(cpu, (until - start + 1) * 4096)


def _phases(phase, row, version):
    # 只接收已结算单次训练的五段墙钟毫秒。旧版本不从 CPU 或读写量推断分段。
    if phase is not None:
        _check(row["state"] == "settled")
        _array(phase, 5)
        for value in phase:
            _integer(value, 2**53 - 1 if version in ("1.10", "1.11", "1.12") else 7_200_000)
        _check(0 < sum(phase) <= row["card_hours"] * 3_600_000 + 10)


def capacity_projection(progress, study, arms):
    """03 §4.1。旧容量核对入口不能更改已隔离的研究用途。"""
    _check(study not in EXCLUSIONS)
    return _cost_projection(progress, study, arms)


def excluded_projection(progress, study, arms):
    """01 §9、03 §4.2。只为已登记排除的任务图生成不含成绩的公开计费记录。"""
    _check(study in EXCLUSIONS)
    return _cost_projection(progress, study, arms)


def _cost_projection(progress, study, arms):
    """完整核对后只取计费和步数。训练证据及账本保留原样。"""
    pages._validate_training(progress, study, arms)
    _check(progress["verified"] and not progress["stop"])
    fields = "arm seed state card_hours exit_code expected_steps receipt".split()
    result = dict(progress, rows=[{k: row[k] for k in fields} for row in progress["rows"]])
    pages._validate_training(result, study, arms, capacity=True)
    return result


def audit(rows, *, capacity=False, excluded=False):
    # 避免浏览器与 Python 对相同的浮点数采用不同的十进制序列化。
    _check(not (capacity and excluded))
    if capacity or excluded:
        # 同为计费字段，必须区分主动容量核对与因证据问题排除的研究。
        tag = "excluded" if excluded else "capacity"
        payload = [[tag, r["arm"], r["seed"], r["receipt"], r["expected_steps"],
                    struct.pack(">d", r["card_hours"]).hex()] for r in rows]
        return pages.digest(pages.encode(payload).rstrip())
    payload = [[r["arm"], r["seed"], r["receipt"], r["expected_steps"], r["parameters"], r["peak_bytes"],
                struct.pack(">ddd", r["card_hours"], r["val_auc"], r["val_ap"]).hex()] for r in rows]
    return pages.digest(pages.encode(payload).rstrip())


def failed_transition(previous, successor):
    """03 §4.2、07 §5.4。绑定已核账的失败批次和下一批。只核对发布摘录，不替代签名。"""
    _check(previous["stop"] and not previous["verified"] and previous["study"] != successor
           and not previous["predictions"] and not previous["queries"]
           and any(row["state"] == "failed" for row in previous["rows"]))
    rows = []
    for row in previous["rows"]:
        # 未派发项保留空值，不能补记成零成本的完成项。拒绝仍有在途任务的中间快照。
        _check(row["state"] in ("failed", "settled", "queued"))
        cost = None if row["state"] == "queued" else struct.pack(">d", row["card_hours"]).hex()
        rows.append([row["arm"], row["seed"], row["state"], row.get("exit_code"), cost])
    payload = ["closed-failure-v1", previous["study"], successor, previous["date"], rows]
    return pages.digest(pages.encode(payload).rstrip())


def _telemetry(data):
    return [data["at"], data["preparations"],
            [[b["progress"]["study"], b["pools"], b["phases"]] for b in data["batches"]]]


def checksum(data):
    """遥测使用仅含整数、受控字符串、空值的固定顺序载荷，供浏览器逐字节核对。"""
    return pages.digest(pages.encode(_telemetry(data)).rstrip())


def _seconds(run):
    return int(datetime.strptime(run["date"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp())


def _recent(rows, cutoff):
    """去掉过期前缀。首个保留点跨越边界的 CPU 和读写差量也要一同移除。"""
    keep = [r for r in rows if r[0] > cutoff]
    if keep and len(keep) < len(rows):
        keep[0] = keep[0][:9] + [0] * 5
    return keep


def roll(data, at):
    """仅投影已核对的快照，供发布或单独清理。不能回拨时间或改变研究证据。"""
    _integer(at, 4_102_444_800, data["at"])
    cutoff = at - WEEK
    prep = [[None, p[1], p[2], None] if p and p[1] <= cutoff else p for p in data["preparations"]]
    batches = []
    for b in data["batches"]:
        # 五段时长是该批执行摘要的观测，不随网站重建或页面打开时间续期。
        phases = b["phases"] if _seconds(b["progress"]) > cutoff else [None] * len(b["phases"])
        batches.append(dict(b, pools=[_recent(s, cutoff) for s in b["pools"]], phases=phases))
    output = dict(data, at=at, preparations=prep, batches=batches)
    output["digest"] = checksum(output)
    return output


def validate(data, definitions, plans, history, *, incoming=False):
    pages.exact(data, "schema at preparations batches digest")
    _integer(data["schema"], 1, 1)
    _integer(data["at"], 4_102_444_800, 1)
    _array(data["preparations"], len(definitions["preparations"]))
    for item in data["preparations"]:
        _prep(item, data["at"])
    batches = data["batches"]
    _check(type(batches) is list and len(batches) <= len(definitions["studies"]))
    _check(not batches or (len(history) == len(plans) + 3 and
                            all(type(h) is dict and h.get("verified") is True for h in history)))
    previous = list(history)
    for index, (batch, spec) in enumerate(zip(batches, definitions["studies"])):
        pages.exact(batch, "progress pools phases")
        candidates = [p for p in (*plans, *definitions.get("designs", [])) if p["key"] == spec["design"]]
        _check(len(candidates) == 1)
        base, = candidates
        run = batch["progress"]
        # 配方顺序可复用，参数量、步数和回执不能跨窗口借用。整批成绩另绑定已核验的摘录摘要。
        parent = previous[-1]
        if "after_failure" in spec:
            _check(index > 0 and spec["version"] in ("1.9", "1.10", "1.11", "1.12") and definitions["studies"][index - 1]["audit"] is None
                   and spec["after_failure"] == failed_transition(parent, spec["study"]))
        else:
            _check(parent["verified"])
        capacity = _capacity(definitions, index)
        excluded = spec["study"] in EXCLUSIONS
        _check(spec.get("exclusion") == EXCLUSIONS.get(spec["study"]))
        pages._validate_training(run, spec["study"], tuple(item[0] for item in base["design"]),
                                 capacity=capacity or excluded, version=spec["version"])
        _check(run["date"] >= previous[-1]["date"])
        end = _seconds(run)
        prep = data["preparations"][spec["prep"]]
        _check(prep and prep[2] == "done" and prep[1] <= end <= data["at"])
        if run["verified"]:
            # 中止批次没有完整效果回传。跨过它仍须核对更早的所有回执。
            old = {r["receipt"] for p in previous if p["verified"] for r in p["rows"]}
            _check(not any(row["receipt"] in old for row in run["rows"]))
            _check(spec["audit"] == audit(run["rows"], capacity=capacity, excluded=excluded))
        _array(batch["pools"], len(spec["pools"]))
        for series, cap in zip(batch["pools"], spec["pools"], strict=True):
            cut = spec["diagnostic_until"]
            _check(type(series) is list and all(type(x) is list and len(x) == 14
                                                and type(x[0]) is int for x in series))
            diagnostic = sum(r[0] <= cut for r in series)
            _series(series[:diagnostic], cap, 15, prep[1], min(end, cut))
            _series(series[diagnostic:], cap, spec["interval"], max(prep[1], cut + 1), end)
        _array(batch["phases"], len(run["rows"]))
        for phase, row in zip(batch["phases"], run["rows"], strict=True):
            _phases(phase, row, spec["version"])
        previous.append(run)
    _check(data["digest"] == checksum(data))
    _verify_decisions(data, definitions)
    # 输入可能含待清理的旧点。先检查整份白名单，再裁剪，防止过期数据掩盖非法字段。
    if not incoming:
        _check(roll(data, data["at"]) == data)
    return data


def previous_snapshot(past, specs, plans, runs):
    """07 §5.4。准备清单只在尾部扩展，已发布的快照可以只覆盖旧前缀。"""
    _check(type(past) is dict and type(past.get("preparations")) is list)
    count = len(past["preparations"])
    _check(count <= len(specs["preparations"]) and type(past.get("batches")) is list)
    _check(all(spec["prep"] < count for spec in specs["studies"][:len(past["batches"])]))
    return validate(past, dict(specs, preparations=specs["preparations"][:count]), plans, runs)


def main():
    """将白名单摘要封装给研究页。不得给工具传训练目录、日志或回执。"""
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for field in ("source", "latest", "out"):
        parser.add_argument("--"+field, type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--summary", type=Path, help="已核对的观测摘要，按摘要时点滚动保留七天")
    mode.add_argument("--expire", action="store_true", help="无新采样时按当前 UTC 清理，不变更执行时间")
    args = parser.parse_args()
    plans = pages._plans(pages.read(args.source / "rounds.json"))
    previous = json.loads(pages.read(args.latest), object_pairs_hook=pages._unique)
    runs = [previous.get(k) for k in ("pilot", "bridge", "grouping")] + previous.get("followups", [])
    pages.require(previous.get("study") == pages.REVIEWED and previous.get("schema") == 1, "研究历史不符")
    specs = catalog(args.source)
    old = None
    if "system" in previous:
        old = previous_snapshot(previous["system"], specs, plans, runs)
    if args.expire:
        _check(old is not None)
        public = roll(old, int(time.time()))
        public["preparations"].extend([None] * (len(specs["preparations"]) - len(old["preparations"])))
        public["digest"] = checksum(public)
    else:
        raw = json.loads(pages.read(args.summary), object_pairs_hook=pages._unique)
        pages.exact(raw, "schema at preparations batches")
        try:
            raw["digest"] = checksum(raw)
        except (KeyError, TypeError) as exc:
            raise ValueError("07§5.4：观测摘要字段不完整") from exc
        validate(raw, specs, plans, runs, incoming=True)
        # 只在接收新摘录时对现场时钟。未来时间不能用来删去仍在窗口内的观测。
        _check(raw["at"] <= int(time.time()) + 60)
        public = roll(raw, raw["at"])
    validate(public, specs, plans, runs)
    if old is not None:
        check_progress(old, public)
    with args.out.open("xb") as out:
        out.write(pages.encode(public))


def check_progress(old, new):
    """07 §5.4。仅允许七天前缀自然过期，窗口内追加读数，计费和研究历史不回退。"""
    _check(old["at"] <= new["at"] and len(old["batches"]) <= len(new["batches"])
           and len(old["preparations"]) <= len(new["preparations"]))
    old = roll(old, new["at"])
    _check(roll(new, new["at"]) == new)
    for first, last in zip(old["preparations"], new["preparations"]):
        if first is not None:
            _check(last and first[1] <= last[1] and (first[2] == "running" or first == last))
            _check(first[0] == last[0] or (first[0] is None and last[0] is not None and last[0] <= first[1]))
    for before, after in zip(old["batches"], new["batches"]):
        a, b = before["progress"], after["progress"]
        _check(a["study"] == b["study"] and a["date"] <= b["date"] and
               (not a["verified"] or b["verified"]) and (not a["stop"] or b["stop"]))
        for x, y in zip(a["rows"], b["rows"], strict=True):
            if x["state"] in ("settled", "failed"):
                _check(all(y.get(k) == v for k, v in x.items()))
            else:
                states = {"queued": 0, "reserved": 1, "started": 2, "settled": 3, "failed": 3}
                _check(states[x["state"]] <= states[y["state"]])
        for x, y in zip(before["pools"], after["pools"], strict=True):
            _check(x == y[:len(x)])
        for x, y in zip(before["phases"], after["phases"], strict=True):
            _check(x is None or x == y)


if __name__ == "__main__":
    main()
