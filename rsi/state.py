"""04 §4：跨会话研究状态重建。只读处置链、独立回传、公开快照和开发账本，缺一页就停。

链校验、回执去重和“反馈投影不能冒充回传”都在 rsi.cycle.restore 里，这里直接调用，不另写摘要链。

与 `rsi/workspace.py` 的分工：**接续**用工作区简报（AGENTS.md 第九节的
`python3 -m rsi.workspace runs/research`），它回答“上个会话做到哪一步”，并带交接页、
工作区配置和建议命令。**对账**用这里，它回答“链、公开快照和开发账本三者对不对得上”：
核对公开快照最新一批在不在链里、读开发账本的在途预留、照抄已发布批次的判定读数，
缺页或不符直接抛错（简报遇到同样的情况只把状态记成 evidence_unverifiable 继续给建议）。
两边都只调 `cycle.restore`，没有第二份链校验。重启成败由这里的 `--record` 记录，
`rsi/productivity.py` 的重启恢复率只读那份记录。

同一份输入重建两次逐字节相同：结果里不放时间戳，列表按固定顺序。不写回处置链，不调用执行端。

成绩口径与公开页一致（doc/research/system.md）：一批只有在公开快照里已核验且未中止时才写结论和配对
方向，否则只写进度。处置动作（推进、停止、暂停）是下一步的依据，照常写。

快照最新的一批必须是处置链认识的批次。快照落后可以，超前或指向别的研究就抛错，不取较新的那个。
现在的公开页只载五窗研究的批次，不含 NEXT 例行研究的回传；拿它配后者的处置链会按“指向不同批次”退出。
不给快照时各批都只写进度。

处置链只丢了最后几页时链本身仍然自洽，这里发现不了。
"""
from __future__ import annotations

from pathlib import Path

from rsi import cycle, dag_ledger, experience, handoff, inquiry, station
from rsi.recorded import valid_hash
from rsi.schema import Blocked, decode, digest, plain, read, require

SCHEMA = "research-state-v1"
# 公开页里单列的前三轮，之后的轮次在 followups 里按序排列（tools/research_pages.py）。
FIRST_BATCHES = ("pilot", "bridge", "grouping")
MARKERS = ("research-accepted.json", "research-stopped.json")


def _pages(memory) -> Path:
    """04 §4：目录写错时 cycle.restore 会当成空链，这里先挡下。"""
    require(memory is not None, "04 §4：须显式给出处置链目录", "PREMISE_FAILED")
    memory = plain(Path(memory))
    require(memory.is_dir() and any(memory.glob("*.json")),
            f"04 §4：处置链目录 {memory} 不存在或一页也没有，不能当成新研究继续", "PREMISE_FAILED")
    return memory


def published(path) -> list[dict]:
    """07 §5.4：公开快照里的批次，按发布顺序。没给快照时为空。"""
    if path is None:
        return []
    doc = read(plain(Path(path)))
    require(doc.get("schema") == 1, "07 §5.4：公开快照格式不认识", "PREMISE_FAILED")
    rows = [doc[k] for k in FIRST_BATCHES if doc.get(k) is not None] + list(doc.get("followups") or [])
    for row in rows:
        require(isinstance(row, dict) and type(row.get("verified")) is bool and type(row.get("stop")) is bool,
                "07 §5.4：公开批次缺少核验或中止状态", "PREMISE_FAILED")
        valid_hash(row.get("study"))
    require(len({r["study"] for r in rows}) == len(rows), "07 §5.4：公开快照里同一批出现两次", "PREMISE_FAILED")
    return rows


def _events(state, history):
    """重读每份回传取任务图和用量。链校验已由 cycle.restore 做过。"""
    records = {r["evidence"]: r for r in history}
    for location, evidence in sorted(state["receipts"].items()):
        event = handoff._input(plain(Path(location)), "round-1.json")
        require(experience.analyze(event)["evidence"] == evidence,
                f"03 §1.1：{location} 的回传在重建中途发生变化", "PREMISE_FAILED")
        yield location, event, records[evidence]


def _results(record) -> dict:
    """只抄评测读数推出的结论和配对方向，不重新计算。"""
    primary = record["primary"]
    keep = ("direction", "mean", "n")
    return dict(
        supported=primary["supported"], directions=primary["directions"], checks=primary["checks"],
        findings=[dict(task=f["task"], factor=f["factor"], comparison=f["comparison"],
                       attributable=f["attributable"],
                       val_auc={k: f["val_auc"][k] for k in keep}, val_ap={k: f["val_ap"][k] for k in keep})
                  for f in record["findings"]])


def _series(folder: Path) -> str | None:
    for name in ("round-1.json", *MARKERS):
        if (folder / name).exists():
            return handoff._input(folder, name)["budget_id"]
    return None


def _station(roots):
    """03 §4.2：只对带签收、中止或清账记录的归档判断在途与待结算；清账连续性沿用 station.scan。"""
    in_flight, unsettled, settled = [], [], {}
    for root in roots:
        root = plain(Path(root))
        folders = sorted(p for p in root.iterdir() if p.is_dir())
        closings = any(any(f.glob("closing-*.json")) for f in folders)
        if not closings and not any((f / name).exists() for f in folders for name in MARKERS):
            continue
        series = {f: _series(f) for f in folders}
        if closings:
            names = {s for s in series.values() if s is not None}
            require(len(names) <= 1, f"03 §4.2：归档 {root} 里混有多个预算编号", "PREMISE_FAILED")
            station.scan(root, names.pop() if names else "")
        for folder in folders:
            row = None if series[folder] is None else station.inspect(folder, series[folder])
            if row is None:
                continue
            status, ack = row["status"], row.get("accepted")
            entry = dict(location=str(folder), status=status)
            if ack:
                entry.update(study_sha256=ack["study"], graph=ack["graph"])
            if status in ("accepted", "stopped"):
                in_flight.append(entry)
            elif status == "await_closing":
                unsettled.append(entry)
                settled[str(folder)] = False
            else:
                settled[str(folder)] = True
    return in_flight, unsettled, settled


def ledger_rows(root) -> list[dict]:
    """03 §5.1：读开发账本的事件流。链校验用 dag_ledger.validate，截尾或链头不符都停。"""
    root = plain(Path(root))
    events, head = root / "events.jsonl", root / "head.json"
    require(events.is_file() and head.is_file(), f"03 §5.1：{root} 不是开发账本目录", "PREMISE_FAILED")
    raw = events.read_bytes()
    require(raw.endswith(b"\n"), "03 §5.1：账本截尾", "PREMISE_FAILED")
    rows = [decode(line) for line in raw.splitlines()]
    dag_ledger.validate(rows)
    require(read(head) == {"seq": len(rows), "sha256": rows[-1]["sha256"]},
            "03 §5.1：账本尾与链头记录不符", "PREMISE_FAILED")
    return rows


def ledger_summary(root) -> dict:
    """03 §5.1：开发账本的在途预留。"""
    rows = ledger_rows(root)
    return dict(outstanding=sorted(dag_ledger.outstanding(rows)), **dag_ledger.totals(rows))


def _question(study) -> dict | None:
    if study is None:
        return None
    question = study["question"]
    return dict(study_sha256=digest(study), factor=study["factor"], hypothesis=question["hypothesis"],
                counterexample=question["counterexample"], tasks=study["data"]["tasks"], seeds=study["seeds"])


def _disposition(state, history):
    """上一轮的处置、对应的研究解释，以及所依据的回执有没有被隔离。"""
    decision = state.get("decision")
    cases = inquiry.agenda(history)
    journal = inquiry.journal(cases, state["events"])
    if decision is None:
        return None, journal["excluded"]
    evidence = decision["evidence"]
    about = {c["key"] for c in cases if c["evidence"] == evidence}
    return dict(
        status=decision["status"], action=(decision["decision"] or {}).get("action"), parent=decision["parent"],
        evidence=evidence, recipient=decision["recipient"], delivery=decision.get("delivery"),
        used=decision["used"], retained=decision["retained"],
        explanations=[dict(action=e["action"], explanation=e["explanation"])
                      for e in state["events"] if e["case"] in about],
        notes=[n["content"] for n in state["notes"] if n["content"]["evidence"] == evidence],
    ), journal["excluded"]


def _next(last, excluded, offer_returned, in_flight, unsettled, ledger) -> list[dict]:
    """下一步只从已有记录推出，不补任何缺项。"""
    steps = []

    def add(action, detail):
        steps.append(dict(action=action, detail=detail))

    if in_flight:
        add("wait_in_flight", "有在途或中止的批次，核账前不派发新题（03 §4.2）")
    if unsettled:
        add("settle", "有回传已到但未清账的批次，等独立服务清账（03 §4.2）")
    if ledger and (ledger["outstanding"] or ledger["reserved_trials"]):
        add("settle_ledger", "开发账本有未入账的预留，先结算或交独立服务核账（03 §5.1）")
    if last is None:
        add("plan", "处置链里还没有处置记录，按现有回传登记研究计划（04 §4）")
    elif set([last["evidence"], *last["used"]]) & set(excluded):
        add("review_defect", "上轮处置依据的回执已被隔离，先复核缺陷，不沿旧结论推进（04 §4）")
    elif offer_returned:
        add("dispose", "上轮提出的下一题已经回传，运行 tools.research_agent 做本轮处置")
    else:
        status, recipient = last["status"], last["recipient"]
        if status == "proposed":
            step = {
                "await_acceptance": ("wait_acceptance", f"等服务签收：研究 {recipient}"),
                "await_adoption": ("adopt", f"预编配方尚未按版本采纳：研究 {recipient}（00 §5.3）"),
            }.get(last["delivery"], ("register", f"复核下一题草案并按版本登记：研究 {recipient}"))
        else:
            step = {
                "await_feedback": ("wait_feedback", f"等独立回传：研究 {last['parent']}"),
                "stop": ("stopped", "本因素按预登记判据停止推进，另立问题"),
                "hold": ("hold", "缺归因证据，暂停推进（04 §4）"),
                "needs_hypothesis": ("hypothesize", "合法空间里没有可提的单因素对照，需要补一条可证伪假设"),
                "withdrawn": ("review_defect", "上轮回执已撤回，先复核缺陷（04 §4）"),
            }.get(status, ("review", f"处置状态 {status}，需人工复核"))
        add(*step)
    return steps


def rebuild(memory, publication=None, archives=(), *, journal=None, ledger=None, strict=True) -> dict:
    """04 §4：从处置链和只读投递重建研究状态。缺页、断链或摘要不符直接抛错。

    `strict=False` 供统计重启成败用：出错时返回 status=blocked 和原因，不给任何状态字段或下一步。
    """
    try:
        return _rebuild(memory, publication, archives, journal, ledger)
    except (OSError, KeyError, IndexError, TypeError, ValueError, Blocked) as exc:
        if strict:
            raise
        return dict(schema=SCHEMA, status="blocked", problem=str(exc), registrable=False)


def _rebuild(memory, publication, archives, journal, ledger) -> dict:
    memory = _pages(memory)
    archives = [plain(Path(a)) for a in archives]
    state, history = cycle.restore(memory, archives, [], None if journal is None else plain(Path(journal)))
    public = published(publication)

    events = list(_events(state, history))
    graphs = {event["packet"]["graph"] for _, event, _ in events}
    if public:
        latest = public[-1]["study"]
        require(latest in graphs,
                f"04 §4：公开快照最新的一批（任务图 {latest[:12]}）不在处置链里，两者指向不同批次",
                "PREMISE_FAILED")
    listed = {r["study"]: r for r in public}

    in_flight, unsettled, settled = _station(state["archives"])
    last, excluded = _disposition(state, history)
    book = None if ledger is None else ledger_summary(ledger)

    batches = []
    for location, event, record in events:
        packet = event["packet"]
        row = listed.get(packet["graph"])
        require(not (row and row["stop"] and row["verified"]),
                f"07 §5.4：公开快照把任务图 {packet['graph'][:12]} 同时记为中止和已核验", "PREMISE_FAILED")
        shown = bool(row and row["verified"] and not row["stop"])
        batch = dict(location=location, evidence=record["evidence"], study_sha256=packet["study_sha256"],
                     graph=packet["graph"], budget_id=event["budget_id"], trials=packet["trials"],
                     card_hours=packet["card_hours"], excluded=record["evidence"] in excluded,
                     settled=settled.get(location), published=shown)
        if shown:
            batch["results"] = _results(record)
        batches.append(batch)

    if last:
        # 研究解释是研究者自己写的，照抄；判据逐项结果只在已发布的批次里给。
        last["published"] = any(b["published"] for b in batches if b["evidence"] == last["evidence"])

    offer = state.get("offer")
    returned = bool(offer) and any(digest(r["study"]) == digest(offer) for r in history)
    return dict(
        schema=SCHEMA, status="ready", sequence=state["sequence"], head=state["previous"],
        question=_question(state.get("pending")), offer=_question(offer), last_disposition=last,
        batches=batches, in_flight=in_flight, pending_settlement=unsettled, ledger=book,
        publication=None if publication is None else dict(
            latest=public[-1]["study"] if public else None, batches=len(public)),
        next=_next(last, excluded, returned, in_flight, unsettled, book), registrable=False)
