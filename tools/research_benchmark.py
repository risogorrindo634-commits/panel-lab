"""07 §5.4、02 §3–4。只接收已审过的公开汇总，不读预测、标签或执行回执。"""

import json
import re
from datetime import date

from tools.research_pages import _unique, digest, exact, numeric, read, require

REVIEWED = "adfdb8c6cb4af64610315cb0d9f322b4341f89b0788dff21d65add245ff79ed2"


def _key(value):
    require(type(value) is str and re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_-]{0,47}", value)
            and value not in {"constructor", "prototype", "toString"}, "基准登记名无效")


TASKS_REVIEWED = "cc28363fd3a226821842d0b93abfee86094ef7c18483aad8d5b13425e9d51d8a"


def user_tasks(source, datasets):
    """04 §2、07 §5.4。公开研究问题和实测报告独立，提案没有成绩、执行权限或晋级状态。"""
    raw = read(source / "user-tasks.json")
    require(digest(raw) == TASKS_REVIEWED, "任务提案清单未经核对")
    data = json.loads(raw, object_pairs_hook=_unique)
    exact(data, "schema tasks")
    numeric(data["schema"], 1, 1, integer=True)
    require(type(data["tasks"]) is list, "用户任务提案必须为列表")
    seen = set()
    for row in data["tasks"]:
        exact(row, "dataset task version title role weeks population positive caution")
        for key in ("dataset", "task"):
            _key(row[key])
        require(row["dataset"] in datasets and row["task"] != "drop_50",
                "提案数据集未登记或替换了主任务")
        numeric(row["version"], 1, 9999, integer=True)
        numeric(row["weeks"], 1, 64, integer=True)
        if horizon := re.search(r"_(\d+)w$", row["task"]):
            require(int(horizon[1]) == row["weeks"], "提案观察期与编号不符")
        key = row["dataset"], row["task"]
        require(key not in seen, "同一用户任务有多个待验证定义")
        seen.add(key)
        require(row["role"] in ("首选", "候选", "诊断", "跨域对照", "待核时点"), "提案类别无效")
        for field in ("title", "population", "positive", "caution"):
            value = row[field]
            require(type(value) is str and value == value.strip() and
                    re.fullmatch(r"[\u4e00-\u9fff0-9 ，。、“”]{1,100}", value),
                    "用户任务提案只允许简短的公开中文说明")
    return data["tasks"]


def _metrics(row):
    """02 §3、§7。没有头部指标可以整组缺失，不能用 AP 倒推精确率或 lift。"""
    exact(row, "auc ap positive_rate top5")
    for name in ("auc", "ap"):
        numeric(row[name], 0, 1)
    rate = row["positive_rate"]
    if rate is not None:
        numeric(rate, 0, 1)
        require(0 < rate < 1, "有 AUC 的评测期必须同时有正负例")
    head = row["top5"]
    if head is not None:
        require(rate is not None, "Top-5% 缺少同一人群的正例率")
        exact(head, "precision recall lift")
        numeric(head["precision"], 0, 1)
        numeric(head["recall"], 0, 1)
        numeric(head["lift"], 0, 20)
        # 只做一致性检查。大于 5% 的取整覆盖率也不会让倍数超过 20。
        require(abs(head["lift"] * rate - head["precision"]) <= 1e-6,
                "Top-5% 倍数、精确率和正例率不相符")
        require(head["recall"] + 1e-6 >= 0.05 * head["lift"], "Top-5% 召回率低于取整前的下界")


def _report(report, datasets):
    exact(report, "dataset task contract phase scope candidate seed_count date evidence periods")
    for key in ("dataset", "task", "candidate"):
        _key(report[key])
    require(report["dataset"] in datasets, "基准数据集未登记")
    require(report["phase"] in ("out_of_time", "locked"), "仅接受独立的跨期或锁定汇总")
    version = report["contract"]
    require(type(version) is str and re.fullmatch(r"[1-9][0-9]?\.[0-9]{1,2}", version), "基准契约版本无效")
    for key in ("scope", "evidence"):
        value = report[key]
        require(type(value) is str and re.fullmatch(r"[0-9a-f]{64}", value), "基准摘要无效")
    numeric(report["seed_count"], 1, 10000, integer=True)
    try:
        require(date.fromisoformat(report["date"]).isoformat() == report["date"], "基准日期无效")
    except (TypeError, ValueError) as exc:
        raise ValueError("07 §5.4 基准日期无效") from exc
    periods = report["periods"]
    require(type(periods) is list and 0 < len(periods) <= 256 and
            (report["phase"] != "locked" or len(periods) == 1), "评测期数量异常")
    previous = 0
    for item in periods:
        exact(item, "anchor metrics contrasts")
        numeric(item["anchor"], 1, 1000000, integer=True)
        require(item["anchor"] > previous, "评测期须严格递增")
        previous = item["anchor"]
        _metrics(item["metrics"])
        refs = item["contrasts"]
        require(type(refs) is dict, "基准对照无效")
        exact(refs, "frozen same_input")
        for part in refs.values():
            exact(part, "reference mean_d_auc mean_d_ap verdict direction")
            _key(part["reference"])
            for name, score in (("mean_d_auc", "auc"), ("mean_d_ap", "ap")):
                numeric(part[name], -1, 1)
                require(-1e-6 <= item["metrics"][score] - part[name] <= 1 + 1e-6, "对照差值超界")
            require(part["verdict"] in ("通过", "未通过", "证据不足") and
                    part["direction"] in ("更高", "更低", "持平", "证据不足"), "缺少评测器结论")
        if refs["frozen"]["reference"] == refs["same_input"]["reference"]:
            require(refs["frozen"] == refs["same_input"], "同一对照不得有不同结果")


def catalog(source):
    """列举数据集和额外公开报告。历史摘录仍沿用各自的核验入口。"""
    raw = read(source / "benchmark.json")
    require(digest(raw) == REVIEWED, "基准公开清单未经核对")
    data = json.loads(raw, object_pairs_hook=_unique)
    exact(data, "schema datasets reports")
    numeric(data["schema"], 1, 1, integer=True)
    names = data["datasets"]
    require(type(names) is dict and "yambda_5b" in names, "缺少历史基准数据集")
    for key, title in names.items():
        _key(key)
        require(type(title) is str and title == title.strip() and
                re.fullmatch(r"[a-zA-Z0-9\u4e00-\u9fff _-]{1,40}", title), "公开数据集名无效")
    require(len(set(names.values())) == len(names), "基准数据集展示名重复")
    require(type(data["reports"]) is list, "基准报告必须为列表")
    evidence, seen = set(), set()
    for report in data["reports"]:
        _report(report, names)
        identity = tuple(report[k] for k in ("dataset", "task", "contract", "phase", "scope", "candidate"))
        require(report["evidence"] not in evidence and identity not in seen, "同一次比较重复登记")
        seen.add(identity)
        evidence.add(report["evidence"])
    return data
