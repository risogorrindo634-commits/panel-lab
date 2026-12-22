"""04 §4、06 §0。把回传事实、待检验解释和复核处置分开。无训练和定案权限。"""

from collections import defaultdict
from statistics import fmean

from rsi import decisions, guard, native, overlay, research
from rsi.schema import Blocked, decode, digest, fields, require


def cohort(record):
    return digest(sorted((r["task"], r["seed"], r["training"], r["population"], r["validation"])
                         for r in record["scale"] if r["arm"] == "candidate-"+r["task"]))


def working(study, history):
    """只在同一批种子、同一人群和同范围内按最弱任务均值选择开发对照。"""
    candidates = defaultdict(list)
    for record in history:
        if (not record["tier"]["consider_next"] or record["study"]["seeds"] != study["seeds"]
                or not record["primary"]["supported"]
                or record["primary"]["metric"] != study["feedback"]["metric"]):
            continue
        if any(
            f["val_auc"]["direction"] != "positive" or f["val_ap"]["direction"] != "positive"
            for f in record["findings"]
            if f["factor"] == "initialization" and f["comparison"][0].startswith("candidate-")
        ):
            continue
        rows = [r for r in record["scale"] if r["arm"] == "candidate-" + r["task"]]
        score = min(
            fmean(r[study["feedback"]["metric"]] for r in rows if r["task"] == task)
            for task in study["data"]["tasks"]
        )
        candidates[cohort(record)].append(
            dict(
                name="candidate",
                score=score,
                scope=study["data"],
                source=record["evidence"],
                recipe=record["study"]["recipe"],
                hours=record["hours"],
                registrable=False,
            )
        )
    return [max(group, key=lambda c: (c["score"], -c["hours"], c["source"])) for group in candidates.values()]


def agenda(history):
    """每条线索均保留证据及反例。整体失败也可提出只保留局部组件的对照。"""
    cases = []
    for record in history:
        for f in record["findings"]:
            signs = (f["val_auc"]["direction"], f["val_ap"]["direction"])
            if not f["attributable"]:
                reason, test = "insufficient", "补齐目标有效数、版本与接收链后重新核验"
            elif signs == ("positive", "positive"):
                reason, test = "retain", "固定其余组件与预算，换种子复核局部收益"
            elif signs == ("negative", "negative"):
                reason, test = "counterexample", "保留负例，复核训练量和输入差异"
            else:
                reason, test = "disputed", "按任务与窗口分层，区分种子波动和机制变化"
            case = dict(
                evidence=record["evidence"],
                task=f["task"],
                factor=f["factor"],
                comparison=f["comparison"],
                result=reason,
            )
            study = record["study"]
            basis = digest(
                [record["provenance"], study["data"], study["recipe"], study["ablation"], study.get("variants"),
                 study["feedback"]["metric"], decisions.rule(study)]
            )
            halted = {"halted": True} if record.get("halted") else {}
            cases.append(
                dict(case, **halted, key=digest(case), next_test=test, state="open", basis=basis,
                     seeds=study["seeds"])
            )
    return cases


def journal(cases, events):
    """逐条回放研究者的解释。旧记录不可被覆盖，复验必须引用另一份同机制回执。"""
    index = {c["key"]: dict(c) for c in cases}
    # 缺陷属于原始回执。待复验和复核完成只改变线索状态，不能恢复旧回执。
    # 中止批次的回执从头排除。线索仍在，此前引用它的处置记录照样能回放。
    halted = {c["evidence"] for c in cases if c.get("halted")}
    excluded = set(halted)
    trace = []
    for event in events:
        fields(event, "case previous action evidence explanation")
        require(
            event["case"] in index
            and event["previous"] == (trace[-1]["sha256"] if trace else None)
            and isinstance(event["explanation"], str)
            and event["explanation"].strip(),
            "04 §4：未知线索、缺解释或研究记录断链",
        )
        item = index[event["case"]]
        action = event["action"]
        transitions = {
            "open": ("defect", "retest", "defer"),
            "defect": ("retest",),
            "defer": ("retest",),
            "retest": ("reviewed", "defect"),
        }
        require(action in transitions.get(item["state"], ()), "04 §4：研究处置状态不符或越权定案")
        if action == "defect":
            excluded.add(item["evidence"])
        if action == "reviewed":
            require(
                any(
                    r["evidence"] != item["evidence"]
                    and r["evidence"] not in excluded - halted
                    and r["evidence"] == event["evidence"]
                    and r["task"] == item["task"]
                    and r["factor"] == item["factor"]
                    and r["comparison"] == item["comparison"]
                    and r["result"] != "insufficient"
                    and r["basis"] == item["basis"]
                    and set(r["seeds"]) - set(item["seeds"])
                    for r in cases
                ),
                "04 §4：没有同机制的独立复验",
            )
        else:
            require(event["evidence"] == item["evidence"], "04 §4：处置与来源不符")
        # 拿中止批次做的复验不算数，线索退回待复验。记录链不改写。
        void = action == "reviewed" and event["evidence"] in halted
        item.update(state="retest" if void else action, explanation=event["explanation"])
        trace.append(dict(event=event, sha256=digest(event)))
    return dict(cases=list(index.values()), trace=trace, excluded=sorted(excluded), registrable=False)


def discover(code, study, tried):
    """只从受检版本取未登记轴。按字段声明邻域提议，由真实解析器验证组件兼容性。"""
    source = guard.code_digest(code)
    catalog = decode(guard._capture(guard.argv("tools.algorithms"), code))
    base = study["recipe"]
    (entry,) = [
        e
        for e in catalog["algorithms"]
        if (e["name"], e["version"]) == (base["algorithm"]["name"], base["algorithm"]["version"])
    ]
    for axis in entry["constraints"]["search_axes"]:
        if axis in study["search"] or axis in tried:
            continue
        section, field = axis.split(".")
        info = entry["parameters"][section][field]
        old = base[section][field]
        options = list(info["choices"])
        if not options and info["type"] in ("int", "float"):
            options = [old / 2, old * 2, old + 1]
            if info["type"] == "int":
                options = list(map(int, options))
        for value in options:
            if old == value:
                continue
            candidate = overlay.merge(base, {section: {field: value}})
            try:
                native.resolve(
                    code, study["data"]["tasks"][0], [candidate], source=source, periods=study["data"]["history"]
                )
            except Blocked as error:
                if error.code != "SCHEMA_INVALID":
                    raise
                continue
            yield axis, [old, value]
            break
    require(source == guard.code_digest(code), "00 §5：能力探索期间代码漂移")


def extend(code, study, tried, limit=2, history=()):
    """扩充当前搜索邻域。保持既有对照，保留笛卡尔积预算。"""
    from math import prod

    axes = {k: list(v) for k, v in study["search"].items()}
    # 单独保留整体落选问题中有双指标支持的组件。历史数值须在当前基点重新解码。
    for record in history:
        old = record["study"]
        axis = old["factor"]
        if not any(
            f["factor"] == axis and f["comparison"] in record["retain_for_retest"] for f in record["findings"]
        ):
            continue
        section, field = axis.split(".")
        new = old["recipe"][section][field]
        options = axes.get(axis, [study["recipe"][section][field]])
        if new in options or len(options) >= 32:
            continue
        candidate = overlay.merge(study["recipe"], {section: {field: new}})
        try:
            native.resolve(code, study["data"]["tasks"][0], [candidate], periods=study["data"]["history"])
        except Blocked as exc:
            if exc.code != "SCHEMA_INVALID":
                raise
            continue
        enlarged = dict(axes, **{axis: options + [new]})
        if prod(map(len, enlarged.values())) <= 4096:
            axes = enlarged
    for key, values in discover(code, study, tried):
        if len(axes) - len(study["search"]) >= limit or prod(map(len, axes.values())) * len(values) > 4096:
            break
        axes[key] = values
    draft = dict(study, search=axes)
    if study["schema"] == research.V2:
        draft = research.register(draft, study["variants"])
    research.compile_plan(code, draft)
    return draft
