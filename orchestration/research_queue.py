"""M9 · 04 §4、07 §5.4。交接研究计划，读取核验过的公开队列。没有派发或确认能力。"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from tools import research_pages as pages
from tools import system_monitor as monitor

PLAN = "9d2d77772bdad2e4552a316651b73fe78c671713f3d74edb42947f1cc385a839"
# 同一机制在两种人群、时间范围上的进度不能相互核销。末窗按实际周号核对。
SCOPES = {"y9": ("yambda_5b", list(range(11, 20))), "v1": ("vk_lsvd", [20]),
          "y3": ("yambda_5b", [11, 15, 19]), "y4": ("yambda_5b", [16, 17, 18, 19]),
          "y1": ("yambda_5b", [19]), "yprior": ("yambda_5b", [15]), "yfirst": ("yambda_5b", [11])}
WORK = {
    "next_supervised": {"panel_mapping", "device_probe", "release"},
    "next_pretrain": {"two_stage_usage", "service_verification", "stage_feedback", "release", "prior_transfer"},
    "next_schedule": {"paired_rate"},
    "native_rounds": {"signed_feedback"},
    "downstream": {"linked_tasks"},
    "vk_capacity": {"time_limit"},
    "input_preparation": {"equivalence"},
    "tree_reference": {"matched_evaluation"},
}


def catalog(source, definitions):
    """只接收枚举，使命、优先级和依赖在 Git 中留痕。计划无权填执行状态。"""
    raw = pages.read(source / "work-plan.json")
    pages.require(pages.digest(raw) == PLAN, "研究计划摘要变化")
    doc = json.loads(raw, object_pairs_hook=pages._unique)
    pages.exact(doc, "schema version task reviewed experiments engineering")
    pages.require(type(doc["schema"]) is int and doc["schema"] == 1
                  and doc["version"] in monitor.WINDOW_CONTRACTS and doc["task"] == "drop_50", "计划任务不符")
    date = doc["reviewed"]
    pages.require(type(date) is str and datetime.strptime(date, "%Y-%m-%dT%H:%M:%SZ").strftime(
        "%Y-%m-%dT%H:%M:%SZ") == date, "计划时间须为 UTC 秒")
    for key in ("experiments", "engineering"):
        pages.require(type(doc[key]) is list and len(doc[key]) <= 64, "研究计划范围无效")
    seen = set()
    for row in doc["experiments"]:
        # 保留旧计划的缺省版本。新计划可与仍在执行的上一版并存，各自用同版回传核销。
        pages.exact(row, "scope design condition" + (" version" if "version" in row else ""))
        version = row.get("version", doc["version"])
        pages.require(version in monitor.WINDOW_CONTRACTS, "计划契约版本不可识别")
        pages.require(all(type(v) is str for v in row.values()), "实验计划字段应为登记标识")
        design, scope = row["design"], row["scope"]
        pages.require(scope in SCOPES and (design, scope) not in seen and
                      design in monitor.WINDOW_DESIGNS
                      and row["condition"] in ("paired", "parallel_question", "adapter", "backup", "transfer",
                                               "after_query")
                      and (scope != "y3" or (design, row["condition"]) == ("query", "paired"))
                      and (scope == "y4") == (row["condition"] == "after_query")
                      and (scope != "y4" or design == "survival")
                      and (row["condition"] == "adapter") == (design == "next_supervised")
                      and (row["condition"] == "transfer") == (design == "next_full")
                      and (scope != "yprior" or (design == "next_full" and version in ("1.8", "1.9", "1.10", "1.11", "1.12")))
                      and (scope != "yfirst" or (design in ("next_full", "next_rate") and version in ("1.9", "1.10", "1.11", "1.12")))
                      and (design != "next_rate" or (scope, row["condition"]) == ("yfirst", "paired"))
                      and (design not in monitor.SINGLE_CANDIDATES or scope in ("y1", "yprior", "yfirst")),
                      "实验项重复或不合法")
        seen.add((design, scope))
        dataset, ends = SCOPES[scope]
        matches = []
        for i, spec in enumerate(definitions["studies"]):
            # 只给相同机制和范围建立链接。是否启动、排队、结算取决于现场摘录。
            if (spec["version"], spec["task"], spec["design"]) != (version, doc["task"], design):
                continue
            ds, mode, weeks = definitions["preparations"][spec["prep"]]
            # 04 §4。不能用相同周号的容量或其他单窗试验核销预训练前窗。
            expected = {"yprior": "prior", "yfirst": "first"}.get(scope, "single")
            if design in monitor.SINGLE_CANDIDATES and mode != expected:
                continue
            if (ds, weeks) == (dataset, ends):
                matches.append(i)
        pages.require(len(matches) <= 1, "同一机制存在多批，请先细分任务")
        row.update(dataset=dataset, weeks=ends, index=matches[0] if matches else None)
    works = set()
    for row in doc["engineering"]:
        pages.exact(row, "work state needs since")
        since = row["since"]
        pages.require(type(since) is str and since <= date and datetime.strptime(
            since, "%Y-%m-%dT%H:%M:%SZ").strftime("%Y-%m-%dT%H:%M:%SZ") == since, "工程首次登记时间错误")
        pages.require(all(type(v) is str for v in row.values()) and row["work"] not in works
                      and row["needs"] in WORK.get(row["work"], ())
                      and row["state"] in ("implementing", "blocked", "investigating", "checking"),
                      "工程计划重复或不合法")
        works.add(row["work"])
    pages.require(not any(d == "next_supervised" for d, _ in seen) or "next_supervised" in works,
                  "监督接入必须登记工程依赖")
    pages.require(not any(d == "next_full" for d, _ in seen) or "next_pretrain" in works,
                  "同窗历史学习缺少工程依赖")
    if {("next_full", "yprior"), ("next_full", "yfirst")} & seen:
        pages.require(any(e["work"] == "next_pretrain" and e["needs"] == "prior_transfer"
                          for e in doc["engineering"]), "前窗稳定性研究缺少独立交接")
    # 04 §4。同窗干预沿用原视图，只能由新的问题、配方和执行回传核销。
    if ("next_rate", "yfirst") in seen:
        pages.require("next_schedule" in works, "学习率配对缺少独立交接")
    return doc


def remaining(plan, closed):
    """只移出已核验的相同任务，保留原登记时间和未结依赖。不修改历史、原件或执行端。"""
    return {**plan, "experiments": [
        {k: row[k] for k in ("design", "scope", "condition", "version") if k in row}
        for row in plan["experiments"] if row["index"] is None or row["index"] not in closed
    ]}


def compact(source):
    """发布阶段的待办文件。只有写入窗口登记的完整审计摘要才可核销。"""
    definitions = monitor.catalog(source)
    plan = catalog(source, definitions)
    return remaining(plan, {i for i, s in enumerate(definitions["studies"]) if s["audit"] is not None})


def checklist(source, latest, now):
    """在已有交接、查进度和断线恢复时读取。快照过旧只提示刷新，不推断有空卡。"""
    definitions = monitor.catalog(source)
    plan = catalog(source, definitions)
    pages.require(latest.get("study") == pages.REVIEWED and latest.get("schema") == 1, "历史不符")
    batches = []
    if "system" in latest:
        history = [latest.get(k) for k in ("pilot", "bridge", "grouping")] + latest.get("followups", [])
        plans = pages._plans(pages.read(source / "rounds.json"))
        batches = monitor.previous_snapshot(latest["system"], definitions, plans, history)["batches"]
    items = plan["experiments"]
    todo = [item for item in items if item["index"] is None or item["index"] >= len(batches)]
    # 仅提示复盘超过一天未解的依赖，不能据此关闭未完成项。
    attention = [e["work"] for e in plan["engineering"] if now - datetime.strptime(
        e["since"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp() >= 86400]
    result = dict(reviewed=plan["reviewed"], pending=todo, engineering=plan["engineering"], review_due=attention,
                  snapshot=None, action="refresh")
    if not batches:
        return result
    spec, run = definitions["studies"][len(batches)-1], batches[-1]["progress"]
    stamp = datetime.strptime(run["date"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp()
    age = now - stamp
    counts = {s: sum(r["state"] == s for r in run["rows"])
              for s in ("queued", "reserved", "started", "settled", "failed")}
    # 两个采样周期仅作提醒。快照不表示当前调度权、设备是否可用或硬停止条件。
    stale = not -60 <= age <= 2 * spec["interval"]
    result.update(snapshot=dict(key=spec["key"], date=run["date"], verified=run["verified"],
                                counts=counts, stale=stale))
    if run["stop"] or counts["failed"]:
        result["action"] = "inspect_failure"
    elif run["verified"]:
        result["action"] = "verify_successor" if todo else "review_plan"
    elif not stale:
        result["action"] = "watch_and_prepare" if counts["started"] + counts["reserved"] + counts["queued"] else "verify_feedback"
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--source", required=True, type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--latest", type=Path, help="仅接收公开看板快照")
    mode.add_argument("--compact", action="store_true", help="输出移除已核验项的待办清单")
    args = parser.parse_args()
    if args.compact:
        print(json.dumps(compact(args.source), indent=2))
        return
    snapshot = json.loads(pages.read(args.latest), object_pairs_hook=pages._unique)
    print(pages.encode(checklist(args.source, snapshot, datetime.now(timezone.utc).timestamp())).decode().strip())


if __name__ == "__main__":
    main()
