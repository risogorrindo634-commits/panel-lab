"""04 §4、00 §5.3。追加研究记录，重读服务原件。宿主只产生待采纳交接，不持有执行凭据。"""
from pathlib import Path

from rsi import experience, guard, handoff, research, strategies
from rsi.schema import digest, fields, plain, read, require, save


def restore(memory, archive, folders, journal):
    """索引只保存位置和摘要。重启不能用研究者写入的副本冒充独立回传。"""
    state = dict(receipts={}, events=[], notes=[], archives=[], previous=None, sequence=0)
    if memory and plain(memory).exists():
        for n, path in enumerate(sorted(memory.glob("*.json")), 1):
            entry = read(plain(path))
            fields(entry, "body sha256")
            body = entry["body"]
            fields(body, "receipts events notes archives previous sequence decision pending")
            expected = body["decision"]["recipient"] or body["decision"]["parent"]
            require(path.name == f"{n:08}.json" and entry["sha256"] == digest(body)
                    and digest(body["pending"]) == expected and body["previous"] == state["previous"] and body["sequence"] == n,
                    "04 §4：研究处置链损坏或缺页")
            state = dict(body, previous=entry["sha256"])
    if archive and str(plain(archive)) not in state["archives"]:
        state["archives"].append(str(plain(archive)))
    roots = {plain(p) for p in folders} | {plain(Path(p)) for p in state["receipts"]}
    for path in state["archives"]:
        root = plain(Path(path))
        handoff._immutable(root)
        for child in root.iterdir():
            # 正在执行的批次没有结算回执，不把目录出现当成成功。
            if child.is_dir() and (child/"round-1.json").exists():
                roots.add(plain(child))
            elif child.is_dir() and (child/"feedback.json").exists():
                require(False, "03 §1.1：仅有反馈投影，需要服务只读投递完整 round-1.json")
    history = {}
    for path in sorted(roots):
        record = experience.load(path)
        key = record["evidence"]
        require(state["receipts"].setdefault(str(path), key) == key,
                "03 §1.1：独立回传与研究索引不一致")
        require(key not in history, "04 §4：同一回执不得多次计票")
        history[key] = record
    if journal:
        events = read(journal)["events"]
        old = state["events"]
        require(isinstance(events, list) and events[:len(old)] == old, "04 §4：研究处置记录不得回退或改写")
        state["events"] = events
    return state, list(history.values())


def separate(state, memory, out):
    """03 §1。研究索引、提案和独立服务来件不能互相覆盖。"""
    outputs = [plain(out)] + ([plain(memory)] if memory else [])
    guard.disjoint(*outputs)
    for source in [*state["archives"], *state["receipts"]]:
        guard.disjoint(*outputs, plain(Path(source)))


def recall(study, history, usable, excluded, source):
    """不同交付版本只生成待复验线索，绝不计入收益或触发原题自动续接。"""
    rows = []
    for r in history:
        old = r["study"]
        if r["evidence"] in usable or old["recipe"]["algorithm"] != study["recipe"]["algorithm"]:
            continue
        origin = r["provenance"]
        if r["evidence"] in excluded:
            reason = "defect"
        elif not origin:
            reason = "legacy"
        elif origin["source"] != source:
            reason = "version"
        else:
            reason = "scope"
        rows.append(dict(evidence=r["evidence"], reason=reason, factor=old["factor"], scope=old["data"],
                         source=origin and origin["source"], outcome=r["primary"]["action"],
                         retain=r["retain_for_retest"] if reason != "defect" else [],
                         hypothesis=old["question"]["hypothesis"], voting=False))
    return rows


def unmatched(previous, result, parent):
    """本题没有可计票回执时区分原因。返回（状态、下一轮题目、候选依据回执）。"""
    study = result["plan"]["frozen"]["study"]
    excluded = set(result["journal"]["excluded"])
    own = [r["evidence"] for r in result["feedback"] if digest(r["study"]) == parent]
    if any(key not in excluded for key in own):
        # 实验做过，只是版本、输入或对照组不同。不能写成还在等结果。
        return "receipt_not_comparable", study, None
    if own:
        return "basis_defective", study, None
    basis = None
    if previous and previous["status"] == "proposed" and previous["recipient"] == parent:
        basis = previous["evidence"]
    elif previous and previous["status"] == "candidate_pending" and previous["parent"] == parent:
        basis = previous.get("basis")
    if basis in excluded:
        # 06 §0。依据失效的候选不再往下传，回到产生它的原题做无缺陷复验。
        source = [r["study"] for r in result["feedback"] if r["evidence"] == basis]
        return "basis_defective", source[0] if source else study, None
    if basis:
        return "candidate_pending", study, basis
    return "await_feedback", study, None


def finish(result, state, memory, out, choice=None):
    """先固化候选，再提交追加记录。交接只接受本次通过预检的候选。"""
    study = result["plan"]["frozen"]["study"]
    parent = digest(study)
    usable = result["usable"]
    history = [r for r in result["feedback"] if r["evidence"] in usable]
    matches = [r for r in history if digest(r["study"]) == parent]
    action = strategies.disposition(study, history)
    options = result["candidates"]
    pending, basis = study, None
    if not matches:
        status, pending, basis = unmatched(state.get("decision"), result, parent)
    elif action in ("stop", "hold"):
        status = action
    elif not options:
        status = "needs_hypothesis"
    else:
        status = "proposed"
    selected = None
    if status == "proposed":
        selected = next((c for c in options if c["study_sha256"] == choice), None) if choice else options[0]
    require(choice is None or selected, "04 §4：所选候选未通过本轮决策或能力核验")
    receipt = matches[0]["evidence"] if matches else None
    record = dict(schema="research-handoff-v1", status=status, parent=parent, evidence=receipt,
                  decision=matches[0]["primary"] if matches else None, used=sorted(usable),
                  retained=selected["retained"] if selected else [],
                  recipient=selected["study_sha256"] if selected else None,
                  source=result["plan"]["frozen"]["source"], scope=study["data"], seeds=study["seeds"],
                  basis=basis, registrable=False, execution_authorized=False, promoted=False)
    if digest(pending) != parent:
        record["recipient"] = digest(pending)
    if selected:
        # 单独目录保存下一题，绝不替换运行中或已安装的计划。
        plan = research.compile_plan(guard.SOURCE, selected["proposal"])
        require(plan["frozen"]["study_sha256"] == record["recipient"]
                and plan["frozen"]["source"] == record["source"], "00 §5：交接期间实现或候选变化")
        record["frozen_sha256"] = digest(plan["frozen"])
        save(out/"next"/"study.json", selected["proposal"])
        save(out/"next"/"next_transfer.json", plan["frozen"])
        save(out/"next"/"matrix.json", plan)
    result["continuation"] = record
    if "analysis" in result and result["analysis"] not in state["notes"]:
        state["notes"].append(result["analysis"])
    result["notes"] = state["notes"]
    save(out/"context.json", result)
    if memory:
        body = dict(state, sequence=state["sequence"]+1, decision=record,
                    pending=selected["proposal"] if selected else pending)
        save(memory/f'{body["sequence"]:08}.json', dict(body=body, sha256=digest(body)))
    save(out/"handoff.json", record)
