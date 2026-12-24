"""04 §4、06 §0。每轮研究决策用了哪些历史经验、后来被怎样验证，写成与记忆页一一对应的旁路记录。

三件事分开记，不互相顶替：

- `retrieved` 只是检索到或同范围可见，没有改变本轮选择；
- `adopted` 确实进入了本轮决策（作基点、保留组件、换种子复验、排序或排除依据），并写明影响了什么；
- 是否被后续实验验证不写进记录，由 `follow` 从之后各轮的独立回传推出，旧记录因此不必改写。

`cycle.restore` 和 `research.receive` 对记忆页逐字段核对，旧版本也要能读同一份记忆，所以不往记忆页里加
字段，另存在 `memory/trace/` 下并绑定该页摘要。没有执行权，不重算指标，也不参与选题。
"""
from collections import Counter

from rsi import memory as recipes, snapshot
from rsi.schema import Blocked, digest, fields, plain, read, require, save

SCHEMA = "research-trace-v1"
#: 决策状态到研究方向的归类。只有预登记判据给出的动作才算转向或放弃。
CHOICES = dict(advance="continue", explore="continue", pivot="switch", stop="abandon", hold="pause")


def verdict(record):
    """一份独立回传对它自己的预登记假设说明了什么。方向混合归证据不足，不算证伪。"""
    if record.get("halted"):
        return "technical_failure"
    primary = record["primary"]
    if primary["action"] == "hold":
        return "insufficient"
    if primary["supported"]:
        return "supported"
    shown = {primary["directions"][task] for task in primary["rule"]["tasks"]}
    return "insufficient" if shown & {"mixed", "insufficient"} else "falsified"


def tested(record):
    study = record["study"]
    return dict(study=digest(study), evidence=record["evidence"], factor=study["factor"],
                hypothesis=study["question"]["hypothesis"], outcome=verdict(record),
                action=record["primary"]["action"], trials=study["resources"]["trials"],
                card_hours=record["hours"])


def repetition(study, feedback, source):
    """下一题与做过的实验是什么关系。必要复验和无新信息的重复分开，供以后统计。"""
    def arms(doc):
        return [recipes.fingerprint(doc["recipe"]), digest(doc["ablation"]), digest(doc["data"])]

    same = [r for r in feedback if arms(r["study"]) == arms(study)]
    done = [r for r in same if not r.get("halted")]
    overlap = [r for r in done if set(r["study"]["seeds"]) & set(study["seeds"])]
    if not same:
        kind, rows = "new", []
    elif not done:
        kind, rows = "retry", same              # 此前只有被中止的执行
    elif not overlap:
        kind, rows = "replication", done        # 换独立种子
    elif all((r.get("provenance") or {}).get("source") != source for r in overlap):
        kind, rows = "cross_version", overlap   # 实现变了，旧结论须复验
    else:
        kind, rows = "repeat", overlap
    return dict(kind=kind, of=sorted(r["evidence"] for r in rows))


def adoption(selected, basis):
    """只收实际进入选择的依据。同范围参与计票但没有影响所选候选的回执留在 retrieved。"""
    rows = []

    def use(evidence, role, influence):
        row = dict(source=evidence, role=role, influence=influence)
        if evidence and row not in rows:
            rows.append(row)

    if basis:
        use(basis["evidence"], "verdict", "按预登记判据处置为 "+basis["primary"]["action"])
    if not selected:
        return rows
    if selected.get("basis") == "retest":
        use(selected["base_evidence"], "retest", "换独立种子复验原题")
    elif selected.get("base_evidence"):
        use(selected["base_evidence"], "base", "作为下一题的工作对照")
    if selected.get("inherited"):
        use(selected["inherited"], "inherited", "沿用旧版处置限制方向，不计入本版收益")
    for item in selected.get("retained", []):
        use(item["evidence"], "component", f"保留 {item['factor']}={item['value']}")
    for item in selected.get("diagnostic_retests", []):
        # 换种子复验时这里是线索编号，来源已由上面的 retest 记下。
        if isinstance(item, dict):
            use(item["evidence"], "diagnostic", f"按诊断复核 {item['factor']}={item['value']}")
    for item in selected.get("recovery", []):
        use(item["evidence"], "recovery", f"回退 {item['factor']} 到 {item['control']}")
    for evidence in (selected.get("axis_history") or {}).get("evidence", []):
        use(evidence, "ranking", f"按 {selected['factor']} 的历史收益和离散度排序")
    for evidence in selected.get("related", []):
        use(evidence, "ranking", "同条件已探索，降低优先级")
    for evidence in selected.get("conflicts", []):
        use(evidence, "ranking", "与已有反例冲突，降低优先级")
    return rows


def retrieved(result, adopted):
    used = {row["source"] for row in adopted}
    rows = [dict(source=h["key"], evidence=h["evidence"], kind="library", status=h["status"], outcome=h["outcome"])
            for h in result["recall"]["reminders"]]
    rows += [dict(source=h["evidence"], evidence=h["evidence"], kind="receipt", status=h["reason"],
                  outcome=h["outcome"]) for h in result["transfer_hints"]]
    rows += [dict(source=r["evidence"], evidence=r["evidence"], kind="receipt", status="comparable",
                  outcome=verdict(r)) for r in result["feedback"] if r["evidence"] in result["usable"]]
    return [r for r in rows if r["evidence"] not in used]


def describe(result, record):
    """从本轮已定的分析和交接里摘出决策依据。只抄事实，不替研究者补写理由。"""
    basis = next((r for r in result["feedback"] if r["evidence"] == record["evidence"]), None)
    selected = next((c for c in result["candidates"] if c["study_sha256"] == record["recipient"]), None)
    adopted = adoption(selected, basis)
    action = basis["primary"]["action"] if basis else None
    test = result.get("selected_test") or {}
    study = selected and selected["proposal"]
    # 诊断只解释为什么转向，不代表它提出的问题已经检验过。
    reason = [v for v in ((result.get("diagnosis") or {}).get("reason"), test.get("fallback")) if v]
    return dict(study=record["parent"], status=record["status"],
                direction=dict(choice="pause" if record["status"] == "needs_hypothesis" else CHOICES.get(action),
                               action=action, reason=reason),
                tested=basis and tested(basis),
                learned=[dict(task=c["task"], factor=c["factor"], comparison=c["comparison"], result=c["result"])
                         for c in result["journal"]["cases"] if basis and c["evidence"] == basis["evidence"]],
                retrieved=retrieved(result, adopted), adopted=adopted,
                next=study and dict(study=record["recipient"], factor=study["factor"],
                                    hypothesis=study["question"]["hypothesis"], basis=selected.get("basis"),
                                    changes=selected["changes"], trials=study["resources"]["trials"],
                                    card_hours=study["resources"]["card_hours"],
                                    repetition=repetition(study, result["feedback"], record["source"])),
                rejected=dict(Counter(r["reason"] for r in result["rejected"])))


def write(memory, result, record, *, code, archives=()):
    """记忆页落盘之后调用。记录失败不能连累研究轮次，只把原因写进记录，缺的字段留作未知。"""
    memory = plain(memory)
    page = sorted(memory.glob("*.json"))[-1]
    # 交付源码和知识库摘要由本轮分析本身给出，没有 Git 的安装版本也能据此对回提交。
    body = dict(schema=SCHEMA, page=read(page)["sha256"], recorded=snapshot.now(), source=record["source"],
                knowledge=result.get("knowledge_sha256"), version=None, problems=[])
    try:
        commit = snapshot.installed(code)
        body["version"] = dict(head=commit) if commit else snapshot.keep(code, memory, archives=archives)
    except (Blocked, OSError, ValueError) as error:
        body["problems"].append(f"版本未记：{error}")
    try:
        body.update(describe(result, record))
    except (KeyError, TypeError, ValueError) as error:
        body["problems"].append(f"依据未记：{type(error).__name__} {error}")
    save(memory/"trace"/page.name, dict(body=body, sha256=digest(body)))
    return body


def entries(memory):
    """每个记忆页配它的追溯记录。旧页没有记录时只补原页里确有的字段，其余标未知。"""
    memory = plain(memory)
    for number, path in enumerate(sorted(memory.glob("*.json")) if memory.exists() else [], 1):
        page = read(path)
        side = memory/"trace"/path.name
        if side.exists():
            entry = read(side)
            fields(entry, "body sha256")
            require(entry["sha256"] == digest(entry["body"]) and entry["body"]["page"] == page["sha256"],
                    "04 §4：决策追溯记录损坏或不属于这一页")
            body = entry["body"]
            if "study" in body:
                yield dict(body, round=number, unknown=[])
                continue
        hand = page["body"]["decision"]
        adopted = [dict(source=hand["evidence"], role="verdict", influence="按预登记判据处置为 "
                        + hand["decision"]["action"])] if hand["decision"] else []
        adopted += [dict(source=r["evidence"], role="component", influence=f"保留 {r['factor']}={r['value']}")
                    for r in hand.get("retained", [])]
        action = hand["decision"] and hand["decision"]["action"]
        yield dict(round=number, page=page["sha256"], recorded=None, version=None, study=hand["parent"],
                   status=hand["status"], direction=dict(choice=CHOICES.get(action), action=action, reason=[]),
                   tested=None, learned=None, retrieved=None, adopted=adopted,
                   next=hand["recipient"] and dict(study=hand["recipient"]), rejected=None,
                   unknown=["recorded", "version", "tested", "learned", "retrieved", "rejected"])


def timing(at, marks, rounds):
    """自报的采纳说明写于何时：`prior` 提交前已冻结，`posthoc` 结果可见后补写，`unknown` 说不清。

    先后只看追加链的次序和写入当时看得到的批次，不比较时钟。没有可靠依据就是未知，不当作事前采纳。
    """
    mark = marks[at]
    key, visible = mark["study_sha256"], mark.get("visible")
    if (any(r["returned"] for r in visible or ())
            or any(r["round"] <= mark["round"] and r["study"] == key and r["direction"]["action"] for r in rounds)):
        return "posthoc"
    filed = [n for n, m in enumerate(marks) if m["stage"] == "submitted" and m["study_sha256"] == key]
    # 必须先有这页说明，后有本题的首次提交记录。提交记录自己也可能是结果出来以后才补的。
    if visible is None or not filed or filed[0] <= at:
        return "unknown"
    first = marks[filed[0]]
    if first.get("visible") is None or any(r["returned"] for r in first["visible"]):
        return "unknown"
    # 写说明时服务端已经有本题批次，或已有后来登记为本次提交的目录，说明实验早已交出去。
    started = any(r["state"] != "unsettled" or r["batch"] == first["batch"] for r in visible)
    return "unknown" if started else "prior"


def follow(memory, history, marks=(), excluded=()):
    """把采纳的经验接到它所影响的那道题的独立回传上。

    `direct` 表示那道题本身就是对这条经验的换种子复验；`downstream` 只说明用了它的题目结果如何，
    不能反过来证明经验成立。没有回传就是 `pending`，单纯检索到的条目根本不在这里。
    """
    results = {}
    for record in history:
        entry = dict(evidence=record["evidence"], outcome=verdict(record))
        if record["evidence"] in excluded and entry["outcome"] != "technical_failure":
            entry["outcome"] = "defect"
        results.setdefault(digest(record["study"]), []).append(entry)

    def check(study, direct):
        found = results.get(study, [])
        return dict(state=("direct" if direct else "downstream") if found else "pending", results=found)

    rounds = list(entries(memory))
    for row in rounds:
        # 影响落在下一题上。没有提出下一题的轮次，依据只影响了去留，无从验证。
        target = (row["next"] or {}).get("study")
        row["adopted"] = [dict(a, validation=check(target, a["role"] == "retest") if target else None)
                          for a in row["adopted"]]
    declared = []
    for at, mark in enumerate(marks):
        if not any(mark.get(k) for k in ("why", "uses", "learned", "adjust")):
            continue
        declared.append(dict(study=mark["study_sha256"], round=mark["round"], stage=mark["stage"],
                             written=mark["written"],
                             intent=mark["intent"], why=mark["why"], learned=mark["learned"],
                             adjust=mark["adjust"], next_action=mark["next_action"],
                             # 照录全部说明。只有 prior 能算事前采纳。
                             timing=timing(at, marks, rounds),
                             adopted=[dict(u, validation=check(mark["study_sha256"], False))
                                      for u in mark["uses"]]))
    return dict(schema="research-reuse-v1", rounds=rounds, declared=declared)
