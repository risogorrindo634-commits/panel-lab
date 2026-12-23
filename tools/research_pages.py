"""M9 · 07§3.5、§5。将已复核的开发摘录、跨期验证和各轮五窗训练进度装成静态网页。

此工具不访问账本、私有目录、运行服务或网络。敏感信息在生成摘录时剔除，
构建时只接收已经逐字段复核的那一版摘录。跨期验证和五窗训练各有独立的公开字段。
摘要用来发现变化，不能替代评测签名。静态展示不重新计算指标或作晋级判定。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import Counter
from datetime import datetime
from pathlib import Path

from tools import research_records


# 只认已按允许字段逐列检查过的内容。修改讲解或换一份训练集摘要需独立核对后更新。
EDITION = "yambda-5b-20261219"
REVIEWED = "e2275b200368decea51ba40d76c6aeeb46e2690465c85d9b6519bcefa6700dcf"
# 纯合成验证另有一份可公开的聚合摘录，固定两期、三种子和两张卡。禁止把日志嵌入网页。
PWM_REVIEWED = "fab063661d237f20c0e4b1b5c4526ce39831a884e5dc18e582f699759267a34c"
SEEDS = (17, 29, 43)
TOPIC_COUNT = 19
# 00§5.3：只展示本次实机重建的任务图，不能把合成卡或另一批训练的状态套上来。
PILOT_STUDY = "b98f05b3980ae27a0fe297c3cc8c1bc831c657e234b838ee649f120dc44fa2df"
PILOT_ARMS = ("joint_E", "joint_J", "pwm_base", "pwm_single", "pwm_mean", "pwm_block", "pwm_no_conv")
# 00§5.3 只认第二轮正式环境重建的任务图。复用配方名也不代表两轮可以共享一份回执。
BRIDGE_STUDY = "d670c7195b7f6d65cfb826049a8703c0cef787815de1a89c6b832680f4d87044"
BRIDGE_ARMS = ("joint_E", "joint_J", "pwm_bridge_mean", "pwm_base", "pwm_both_mean",
               "pwm_readout_mean", "pwm_local_mean", "pwm_local_state", "pwm_mean")
# 00§5.3：分组计划是独立的整批训练。只有本次登记的任务图能出现在公开页。
GROUPING_STUDY = "4a3985c2ef0d0547403bc6ca3662b793ec7f0efc2a09e9152ca3e6396de5f52e"
GROUPING_ARMS = ("joint_E", "joint_J", "pwm_balanced_mean", "pwm_mean", "pwm_single_mean")
TREES = {f"{name}_{size}" for name in ("history", "statistics", "qualified", "qualified_statistics")
         for size in (31, 63)}
NETWORKS = {"joint_E", "joint_J"}
FACTORS = {"moe", "same_input", "frozen"}
ASSETS = ("index.html", "study.css", "viewer.js", "mark.svg")
LIMITS = {"cpu_train": 24, "npu_train": 6, "cpu_predict": 6, "npu_predict": 12}


def require(ok, reason):
    if not ok:
        raise ValueError(f"07§3.5、§5.4：{reason}")


def exact(row, allowed):
    require(type(row) is dict and set(row) == set(allowed.split()), "字段不在公开清单内或缺少必要字段")


def numeric(value, low, high, *, integer=False):
    require(type(value) in ((int,) if integer else (int, float)) and low <= value <= high,
            "数值类型或范围错误")


def digest(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def encode(value) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n").encode()


def _unique(pairs):
    require(len(dict(pairs)) == len(pairs), "记录中存在重复的字段")
    return dict(pairs)


def read(path: Path) -> bytes:
    require(not path.is_symlink() and path.is_file() and path.stat().st_size <= 2_000_000,
            "输入必须是独立的普通小文件")
    return path.read_bytes()


def checked_study(raw: bytes):
    require(digest(raw) == REVIEWED, "摘录未复核或发生变化，拒绝发布")
    study = json.loads(raw, object_pairs_hook=_unique)
    require(study["edition"] == EDITION, "研究版本不匹配")
    return study


def _step(row, settled):
    exact(row, "arm backend role seed" + (" exit_code wall_seconds card_hours" if settled else ""))
    backend, role, arm = row["backend"], row["role"], row["arm"]
    require(type(arm) is str, "配置编号类型无效")
    require(backend in ("cpu", "npu") and role in ("train", "predict"), "执行类型无效")
    require(arm in (NETWORKS if backend == "npu" else TREES), "配置与执行类型不匹配")
    require(type(row["seed"]) is int and row["seed"] in SEEDS, "未登记的种子")
    if settled:
        numeric(row["exit_code"], -255, 255, integer=True)
        numeric(row["wall_seconds"], 0, 96 * 3600)
        numeric(row["card_hours"], 0, 8 if backend == "npu" else 0)
    return f"{backend}_{role}"


def _questions(rows, selected):
    require(len(rows) == 6 and len(selected) == 1, "正式首轮须保留两期全部问题")
    seen = set()
    for row in rows:
        exact(row, "week factor candidate reference mean_d_auc mean_d_ap verdict direction n_pairs")
        factor = row["factor"]
        require(type(factor) is str and type(row["reference"]) is str, "问题或对照编号类型无效")
        require(factor in FACTORS and type(row["week"]) is int and row["week"] in (23, 27), "问题或时期未登记")
        require(row["candidate"] == "joint_E" and
                row["reference"] in ({"joint_J"} if factor == "moe" else selected), "对照与首轮计划不符")
        require(row["verdict"] in ("通过", "未通过", "证据不足")
                and row["direction"] in ("更高", "更低", "持平", "证据不足"), "判定不在评测器枚举内")
        numeric(row["n_pairs"], 3, 3, integer=True)
        for key in ("mean_d_auc", "mean_d_ap"):
            numeric(row[key], -1, 1)
        seen.add((row["week"], factor))
    require(len(seen) == 6, "问题重复或缺失")


def validate(progress):
    """只核对公开视图的结构。已核验标志和判定必须由回传核对端提供。"""
    exact(progress, "date comparisons queries finish verified stop done cost steps pending evidence")
    require(type(progress["date"]) is str and
            re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\+00:00", progress["date"]),
            "时间必须精确到秒且带 UTC 时区")
    datetime.fromisoformat(progress["date"])
    require(all(type(progress[k]) is bool for k in ("finish", "verified", "stop")), "状态标志无效")
    for key in ("steps", "evidence"):
        require(type(progress[key]) is list, "缺少执行或判定列表")
    rows = progress["steps"]
    numeric(progress["cost"], 0, 8)
    numeric(progress["done"], 0, 48, integer=True)
    numeric(progress["queries"], 0, 6, integer=True)
    numeric(progress["comparisons"], 0, progress["queries"], integer=True)
    require(len(rows) <= 48, "超出首轮任务数")
    seen, totals, selected, trained = Counter(), Counter(), set(), set()
    attempts = rows + ([progress["pending"]] if progress["pending"] is not None else [])
    for i, row in enumerate(attempts):
        kind = _step(row, i < len(rows))
        key = (row["arm"], row["seed"])
        # 当前公开摘录来自串行首轮。不同编排版本须另定口径，不能猜测阶段。
        require(kind == "cpu_train" if i < 24 else kind == "npu_train" if i < 30 else row["role"] == "predict",
                "阶段顺序与首轮不匹配")
        if row["role"] == "predict":
            require(key in trained, "预测没有对应的成功训练")
            if row["backend"] == "cpu":
                selected.add(row["arm"])
        elif row.get("exit_code") == 0:
            trained.add(key)
        seen[kind, key] += 1
        totals[kind] += 1
        require(totals[kind] <= LIMITS[kind] and seen[kind, key] <= (1 if row["role"] == "train" else 2),
                "重复执行或超出各阶段上限")
    require(len(selected) <= 1, "首轮不得按判定期重新选树")
    require(progress["done"] == sum(r["exit_code"] == 0 for r in rows), "成功数与记录不一致")
    require(abs(math.fsum(r["card_hours"] for r in rows) - progress["cost"]) < 1.1e-6, "结算卡时不符")
    require(progress["done"] == len(rows) or progress["stop"], "有失败但未标记停止")
    require(not progress["queries"] or progress["done"] == 48, "执行未完成却已有比较请求")
    if progress["finish"]:
        require(not progress["stop"] and progress["pending"] is None and progress["done"] == 48
                and totals == LIMITS and progress["comparisons"] == 6, "缺少完整执行或反馈")
    if progress["verified"]:
        require(progress["finish"], "未完成整轮回传")
        _questions(progress["evidence"], selected)
    else:
        require(not progress["evidence"], "不得输出未核验的结果")


def validate_pilot(pilot):
    """00§5.3、04§2：只显示五窗单网的结算进度与整轮回传，不接收测试比较或自定义文字。"""
    _validate_training(pilot, PILOT_STUDY, PILOT_ARMS)


def validate_bridge(bridge, pilot):
    """04§4：新假设从已核验的首轮分支出发。同名对照也必须来自本轮独立训练。"""
    require(pilot is not None, "缺少首轮五窗快照")
    validate_pilot(pilot)
    _validate_training(bridge, BRIDGE_STUDY, BRIDGE_ARMS)
    require(pilot["verified"] and bridge["date"] >= pilot["date"], "首轮未核验或两轮时间倒置")
    if bridge["verified"]:
        old = {r["receipt"] for r in pilot["rows"]}
        require(all(r["receipt"] not in old for r in bridge["rows"]), "第二轮借用了首轮回执")
        matched = set(BRIDGE_ARMS) - {"joint_E", "joint_J", "pwm_mean"}
        require(len({r["parameters"] for r in bridge["rows"] if r["arm"] in matched}) == 1,
                "同容量的六组状态模型参数量不符")


def validate_grouping(grouping, bridge, pilot):
    """04 §4：前两轮结清后才显示分组实验。第三轮同名对照也只能使用第三轮回传。"""
    require(bridge is not None, "缺少第二轮执行快照")
    validate_bridge(bridge, pilot)
    require(re.fullmatch(r"[a-f0-9]{64}", GROUPING_STUDY), "第三轮缺少已登记的任务图")
    _validate_training(grouping, GROUPING_STUDY, GROUPING_ARMS)
    require(bridge["verified"] and grouping["date"] >= bridge["date"], "第二轮未核验或执行时间倒置")
    if grouping["verified"]:
        old = {row["receipt"] for item in (pilot, bridge) for row in item["rows"]}
        previous = {row["arm"]: row["parameters"] for row in bridge["rows"]}
        for row in grouping["rows"]:
            require(row["receipt"] not in old, "第三轮借用了之前的回执")
            require(row["parameters"] == previous.get(row["arm"], previous["pwm_mean"]),
                    "分组实验改变了对照或状态模型的参数量")
            require(row["expected_steps"] == bridge["rows"][0]["expected_steps"], "分组实验改变了训练步数")


def _validate_training(pilot, study, arms, *, capacity=False):
    exact(pilot, "date study queries predictions stop verified rows")
    require(pilot["study"] == study, "用户状态演化的任务图不符")
    require(type(pilot["date"]) is str and
            re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", pilot["date"]), "训练时间格式无效")
    try:
        datetime.strptime(pilot["date"], "%Y-%m-%dT%H:%M:%SZ")
    except ValueError as exc:
        raise ValueError("07§5.4：训练日期无效") from exc
    for key in ("queries", "predictions"):
        numeric(pilot[key], 0, 0, integer=True)
    require(all(type(pilot[k]) is bool for k in ("stop", "verified"))
            and not (pilot["stop"] and pilot["verified"]), "停止的训练不得展示结论")
    rows = pilot["rows"]
    pairs = [(a, s) for a in arms for s in SEEDS]
    require(type(rows) is list and len(rows) == len(pairs), "训练矩阵不完整")
    active, receipts, sizes = 0, set(), {}
    for row, (arm, seed) in zip(rows, pairs, strict=True):
        require(type(row) is dict and row.get("arm") == arm and type(row.get("seed")) is int
                and row["seed"] == seed, "训练臂或种子偏离预登记次序")
        state = row.get("state")
        require(state in ("queued", "reserved", "started", "settled", "failed"), "未知的训练状态")
        closed = state in ("settled", "failed")
        active += state in ("reserved", "started")
        # 03 §4.1、04 §4。仅由冻结的容量用途选择精简字段，不能由快照自行声明。
        evidence = " expected_steps receipt" if capacity else " val_auc val_ap expected_steps parameters peak_bytes receipt"
        exact(row, "arm seed state" + (" card_hours exit_code" if closed else "")
              + (evidence if pilot["verified"] else ""))
        if closed:
            numeric(row["exit_code"], -255, 255, integer=True)
            numeric(row["card_hours"], 0, 2)
            require((state == "failed") == (row["exit_code"] != 0)
                    and (pilot["stop"] if state == "failed" else row["card_hours"] > 0), "退出码或结算状态不符")
        if pilot["verified"]:
            require(state == "settled", "配对未全部结算，拒绝展示末轮指标")
            numeric(row["expected_steps"], 1, 2**53 - 1, integer=True)
            require(row["expected_steps"] == rows[0]["expected_steps"], "配对训练步数不一致")
            if not capacity:
                for k in ("val_auc", "val_ap"):
                    numeric(row[k], 0, 1)
                for k in ("parameters", "peak_bytes"):
                    numeric(row[k], 1, 2**53 - 1, integer=True)
                require(sizes.setdefault(arm, row["parameters"]) == row["parameters"], "同臂参数量不一致")
            receipt = row["receipt"]
            require(type(receipt) is str and re.fullmatch("[0-9a-f]{64}", receipt)
                    and receipt not in receipts, "训练回执摘要缺失或重复")
            receipts.add(receipt)
    require(active <= 16, "同时在途的训练超过卡位数")


# 07 §5.4：发布脚本只认已复核的研究问题、配方顺序和任务图，不接受执行端的自由文本。
PLAN_DIGEST = "833ab6575fc2e764fc62485609e248bdf85eb3ba03bafa1eaaf0a1bd5542ea70"


def _plans(raw):
    require(digest(raw) == PLAN_DIGEST, "研究问题清单摘要不匹配")
    plans = json.loads(raw, object_pairs_hook=_unique)
    require(type(plans) is list, "研究问题清单格式错误")
    seen = {PILOT_STUDY, BRIDGE_STUDY, GROUPING_STUDY, "pilot", "bridge", "grouping", "agenda", "transformer"}
    for plan in plans:
        exact(plan, "key topic study release contract steps title question summary prior design contrasts criteria")
        for field, pattern in (("key", r"[a-z][a-z0-9_]*"), ("study", r"[0-9a-f]{64}"), ("release", r"[0-9a-f]{40}")):
            v = plan[field]
            require(type(v) is str and re.fullmatch(pattern, v) and v not in seen, "路线、任务图或发布版本重复或无效")
            seen.add(v)
        # 00§7：展示执行版本。不能从当前页面版本或上传日期反推，旧轮次也不得追认。
        require(plan["contract"] in ("1.5", "1.6"), "训练回传的契约版本未登记")
        numeric(plan["topic"], 1, TOPIC_COUNT, integer=True)
        numeric(plan["steps"], 1, 2**53 - 1, integer=True)
        names, labels = set(), set()
        for arm, label, explanation, size in plan["design"]:
            require(re.fullmatch(r"(?:joint_[EJ]|pwm_[a-z0-9_]+)", arm) and arm not in names,
                    "计划的模型名称重复或无效")
            require(re.fullmatch(r"[A-Z][a-zA-Z0-9]*", label) and label not in labels and explanation,
                    "模型代号重复或无效")
            numeric(size, 1, 2**53 - 1, integer=True)
            names.add(arm)
            labels.add(label)
        require([x[0] for x in plan["design"][:2]] == ["joint_E", "joint_J"] and len(names) >= 3,
                "缺少主网、容量参照或研究候选")
        require(plan["contrasts"] and all(len(keys) in (2, 4) and set(keys) <= labels
                                         for keys in plan["contrasts"]), "配对关系与方案不符")
    return plans


# 04 §3–4、07 §5.4。只记录已核过训练窗、评估人群、选参回传和指标实现的公开摘要。
# 每轮绑定整批公开的配方名、种子、回执、AUC 与 AP。补录不改变预登记选优条件。
# 只绑定当时复核的两轮，不跟随其他来源的进度数据切换。
TREE_INITIAL = (BRIDGE_STUDY, GROUPING_STUDY)
TREE_DIGEST = "8b1832e0e9dcb59d0483c48a1f663272631a2db040a59b1cd6a392ee20f66758"


def _tree_reference(raw, plans):
    require(digest(raw) == TREE_DIGEST, "强树留出摘要不匹配")
    item = json.loads(raw, object_pairs_hook=_unique)
    exact(item, "anchor name seeds scores recipe reports graph release coverage")
    require(item["name"] == "qualified_statistics_63" and type(item["anchor"]) is int
            and item["anchor"] == 19, "只允许已核对的第 19 周强树")
    require(item["seeds"] == list(SEEDS) and all(type(s) is int for s in item["seeds"])
            and type(item["scores"]) is list and len(item["scores"]) == len(SEEDS), "强树种子未配齐")
    for score in item["scores"]:
        numeric(score, 0, 1)
    for key in ("recipe", "reports", "graph", "release"):
        size = 40 if key == "release" else 64
        require(type(item[key]) is str and re.fullmatch("[a-f0-9]{%d}" % size, item[key]),
                "强树选参证据不完整")
    studies = [*TREE_INITIAL, *(p["study"] for p in plans)]
    aligned = item["coverage"]
    require(type(aligned) is list and 0 < len(aligned) <= len(studies), "没有已对齐的训练轮次或超出登记范围")
    seen = set(studies)
    for i, row in enumerate(aligned):
        require(type(row) is list and len(row) == 2 and row[0] == studies[i], "强树对照轮次不连续")
        checksum = row[1]
        require(type(checksum) is str and re.fullmatch("[a-f0-9]{64}", checksum) and checksum not in seen,
                "强树对照缺少整批摘要或复用了其他轮次")
        seen.add(checksum)
    return item


def validate_followup(run, plan, history):
    """04 §4：只展示上一轮已核验的连续实验。每轮逐项排除借用旧回执、改参数量或训练步数。"""
    require(history and history[-1] and history[-1]["verified"], "前一轮没有完整回传")
    sizes = {arm: size for arm, _, _, size in plan["design"]}
    _validate_training(run, plan["study"], tuple(sizes))
    require(run["date"] >= history[-1]["date"], "新旧实验时间倒置")
    if run["verified"]:
        old = {row["receipt"] for item in history for row in item["rows"]}
        for row in run["rows"]:
            require(row["receipt"] not in old, "复用了另一轮的训练回执")
            require(row["parameters"] == sizes[row["arm"]], "参数量不符合已核对的配方")
            require(row["expected_steps"] == plan["steps"], "步数与预登记不符")


def health_catalog(plans):
    """只从对应的公开实验清单引用任务图，不使用服务器路径或执行日志。"""
    return research_records.catalog(plans, ((PILOT_STUDY, PILOT_ARMS), (BRIDGE_STUDY, BRIDGE_ARMS),
                                            (GROUPING_STUDY, GROUPING_ARMS)))


def _health_assets(source, files, plans):
    """07 §5.4。只合入固定的展示代码和核对后的研究索引，发布目录仍然只有七个文件。"""
    data = research_records.checked(read(source / "health-records.json"), health_catalog(plans), TOPIC_COUNT)
    marker = b"/*__RESEARCH_HEALTH__*/"
    require(files["viewer.js"].count(marker) == 1, "缺少研究评测入口")
    from tools.research_memory import public_map
    links = encode(public_map(source)).rstrip()
    require(b"<" not in links and b"&" not in links, "研究记忆含非公开字段")
    parts = (b"const healthCatalog=" + encode(data).rstrip() + b";", read(source / "health.js"),
             b"const memoryLinks=" + links + b";", read(source / "memory-view.js"),
             read(source / "health-view.js"))
    files["viewer.js"] = files["viewer.js"].replace(marker, b"\n".join(parts))
    files["study.css"] += b"\n" + read(source / "health.css")


def build(source: Path, study: Path, progress: Path, out: Path, check: bool = False, *,
          pilot: Path | None = None, bridge: Path | None = None, grouping: Path | None = None,
          followup: list[Path] | None = None, system: Path | None = None):
    """只写新目录，不递归复制任何输入。脚本和数据中都不能夹带额外文件。"""
    raw = read(study)
    checked_study(raw)
    state = json.loads(read(progress), object_pairs_hook=_unique)
    validate(state)
    files = {name: read(source / name) for name in ASSETS}
    pwm = encode(json.loads(read(source / "pwm-summary.json"), object_pairs_hook=_unique))
    require(digest(pwm) == PWM_REVIEWED and b"<" not in pwm and b"&" not in pwm,
            "PWM 聚合摘录不在已审范围内")
    require(files["index.html"].count(b"__PWM__") == 1, "缺少独立的 PWM 摘录占位")
    files["index.html"] = files["index.html"].replace(b"__PWM__", pwm)
    plans = _plans(read(source / "rounds.json"))
    marker = b"/*__ROUNDS__*/[]"
    require(files["viewer.js"].count(marker) == 1, "研究清单占位符无效")
    files["viewer.js"] = files["viewer.js"].replace(marker, encode(plans).rstrip())
    reference = _tree_reference(read(source / "tree-reference.json"), plans)
    tree_marker = b"/*__TREE__*/null"
    require(files["viewer.js"].count(tree_marker) == 1, "强树留出占位符无效")
    files["viewer.js"] = files["viewer.js"].replace(tree_marker, encode(reference).rstrip())
    _health_assets(source, files, plans)
    from tools import system_monitor
    definitions = system_monitor.catalog(source)
    token = b"/*__SYSTEM_MONITOR__*/"
    require(files["viewer.js"].count(token) == 1, "系统监控入口不唯一")
    # 现场摘要只核对离线登记。浏览器只需要允许公开的配对键，不能把检索原件发上网。
    from tools.research_memory import window_links
    # 旧版没有窗口摘录，不能强求它包含后来的五窗研究记忆。
    links = encode([window_links(source, s) for s in definitions["studies"]] if system else []).rstrip()
    require(b"<" not in links and b"&" not in links, "多窗研究记忆含非公开字段")
    from tools import window_health
    # 04 §4。不输出现场范围。分组标识与配方指纹均从已复核的提案取得。
    groups = encode(window_health.checked(source, definitions) if system else {}).rstrip()
    require(b"<" not in groups and b"&" not in groups, "窗口评测含非公开字段")
    from orchestration import research_queue
    work = encode(research_queue.catalog(source, definitions)).rstrip()
    require(b"<" not in work and b"&" not in work, "研究计划含非公开字段")
    resources = (b"const systemCatalog=" + encode(definitions).rstrip() + b";",
                 b"const workPlan=" + work + b";", read(source / "process.js"),
                 b"const windowHealth=" + groups + b";", read(source / "window-health.js"),
                 b"const windowMemory=" + links + b";", read(source / "system.js"), read(source / "system-view.js"))
    files["viewer.js"] = files["viewer.js"].replace(token, b"\n".join(resources))
    files["study.css"] += b"\n" + read(source / "system.css") + b"\n" + read(source / "process.css")
    # 07 §5.4。只展示已有公开证据，不引入另一条获取数据的通道。
    marker = b"/*__BENCHMARK__*/"
    require(files["viewer.js"].count(marker) == 1, "07 §5.4 基准评测入口必须唯一")
    from tools import research_benchmark
    catalog = research_benchmark.catalog(source)
    ideas = research_benchmark.user_tasks(source, catalog["datasets"])
    benchmark = (b"const benchmarkCatalog=" + encode(catalog).rstrip() + b";",
                 b"const benchmarkIdeas=" + encode(ideas).rstrip() + b";",
                 read(source / "benchmark.js"), read(source / "benchmark-view.js"))
    files["viewer.js"] = files["viewer.js"].replace(marker, b"\n".join(benchmark))
    files["study.css"] += b"\n" + read(source / "benchmark.css")
    # 07 §5。算法地图只嵌入结构与证据绑定规则，节点颜色由浏览器按本页已核验快照推导。
    marker = b"/*__ALGORITHM_MAP__*/"
    require(files["viewer.js"].count(marker) == 1, "07 §5 算法地图入口必须唯一")
    from tools import algorithm_map
    roadmap = algorithm_map.embed(source, study=json.loads(raw, object_pairs_hook=_unique), read=read)
    files["viewer.js"] = files["viewer.js"].replace(marker, b"\n".join(
        (b"const algorithmCatalog=" + roadmap + b";", read(source / "algorithm-map-core.js"),
         read(source / "algorithm-map.js"))))
    files["study.css"] += b"\n" + read(source / "algorithm-map.css")
    # 代码与记录各自版本化。页面更新时若脚本版本不再兼容，提示完整刷新。
    build_id = digest(encode({k: digest(v) for k, v in files.items()}))[:16]
    require(files["index.html"].count(b"__REV__") == 3, "资源版本占位符无效")
    require(files["index.html"].count(b"__STUDY__") == 1, "缺少摘录版本")
    files["index.html"] = files["index.html"].replace(b"__REV__", build_id.encode()).replace(
        b"__STUDY__", REVIEWED.encode())
    files[f"study-{REVIEWED}.json"] = raw
    latest = dict(schema=1, shell=build_id, study=REVIEWED, formal=state)
    if pilot is not None:
        item = json.loads(read(pilot), object_pairs_hook=_unique)
        validate_pilot(item)
        latest["pilot"] = item
    if bridge is not None:
        second = json.loads(read(bridge), object_pairs_hook=_unique)
        validate_bridge(second, latest.get("pilot"))
        latest["bridge"] = second
    if grouping is not None:
        batch = json.loads(read(grouping), object_pairs_hook=_unique)
        validate_grouping(batch, latest.get("bridge"), latest.get("pilot"))
        latest["grouping"] = batch
    if followup:
        require("grouping" in latest and len(followup) <= len(plans), "缺少分组结果或存在未登记的后续轮次")
        history = [latest[k] for k in ("pilot", "bridge", "grouping")]
        latest["followups"] = []
        for path, plan in zip(followup, plans[:len(followup)], strict=True):
            run = json.loads(read(path), object_pairs_hook=_unique)
            validate_followup(run, plan, history)
            history.append(run)
            latest["followups"].append(run)
    if system is not None:
        runs = [latest.get(k) for k in ("pilot", "bridge", "grouping")] + latest.get("followups", [])
        latest["system"] = system_monitor.validate(
            json.loads(read(system), object_pairs_hook=_unique), definitions, plans, runs)
    files["latest.json"] = encode(latest)
    require(len(files["latest.json"]) <= 2_000_000, "快照超限，请按完整批次归档")
    files[".nojekyll"] = b""
    if check:
        require(not out.is_symlink() and out.is_dir() and {p.name for p in out.iterdir()} == set(files),
                "输出文件有缺失或多余项")
        require(all(read(out / name) == data for name, data in files.items()), "静态快照已过期")
        return build_id
    require(not out.exists() and not out.is_symlink(), "请使用新的输出目录")
    out.mkdir()
    for name, contents in files.items():
        (out / name).write_bytes(contents)
    return build_id


def main():
    parser = argparse.ArgumentParser(description="07§5 · 生成外网公开数据的只读研究页")
    for key in ("source", "study", "progress", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--pilot", type=Path, help="公开核对端的 Yambda 五窗训练进度，不接收原始回执")
    parser.add_argument("--bridge", type=Path, help="第二轮组均值与跨周传递，单独核验 27 项执行摘要")
    parser.add_argument("--grouping", type=Path, help="第三轮字段分组，单独核验 15 项执行摘要")
    parser.add_argument("--followup", action="append", type=Path, help="第四轮起按登记顺序重复指定训练摘录")
    parser.add_argument("--system", type=Path, help="仅接收去标识化的设备抽样、数据准备和窗口进度聚合")
    parser.add_argument("--check", action="store_true", help="只读核对现有快照")
    print("静态页面版本", build(**vars(parser.parse_args())))


if __name__ == "__main__":
    main()
