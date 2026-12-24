"""00 §5.3、03 §4.2。仅消费独立服务只读投递，按同一预算清账顺序恢复，不把提案算成执行。"""
import re

from rsi import experience, handoff
from rsi.recorded import valid_hash
from rsi.schema import digest, fields, number, plain, require


def request(last, recipient, source, decision=None):
    # 旧回执保留旧摘要；v2 把选择证据随原请求纳入登记、签收与回传。
    extra = {} if decision is None else dict(decision=valid_hash(decision))
    return dict(**extra, schema="research-request-v2" if extra else "research-request-v1", budget_id=last["budget_id"], closing=digest(last["closing"]),
                parent=last["study"], evidence=last["evidence"], recipient=recipient, source=source)


def phase(folder):
    """03 §4.2。批次判定次序，站点账本和研究简报共用。只看固定名称是否投递，内容另行核验。

    中止件优先。没有回传时看签收件。有回传而没有清账时本批仍未结清。
    """
    if (folder/"research-stopped.json").exists():
        return "stopped"
    if not (folder/"round-1.json").exists():
        return "accepted" if (folder/"research-accepted.json").exists() else None
    return "closed" if any(folder.glob("closing-*.json")) else "await_closing"


def inspect(folder, series, *, tree_code=None, incumbent_code=None):
    require(tree_code is None or incumbent_code is None, "04§3：主力单网和强树须独立验收")
    folder = plain(folder)
    handoff._immutable(folder)
    read = lambda name: handoff._input(folder, name)
    state = phase(folder)
    if state == "stopped":
        stop = read("research-stopped.json")
        fields(stop, "schema budget_id authorization graph reason")
        require(stop["budget_id"] == series and stop["schema"] == "research-stopped-v1",
                "03 §4.2：中止通报不属于本账本")
        return dict(status="stopped", incident=stop)
    receipts = list(folder.glob("closing-*.json"))
    require(len(receipts) <= 1, "03 §4.2：同一批次存在多份清账")
    accepted = read("research-accepted.json") if (folder/"research-accepted.json").exists() else None
    if accepted is not None:
        fields(accepted, "schema budget_id prior closing authorization registration graph workload study source "
               "request first_job dispatch commit")
        require(accepted["schema"] == "research-accepted-v1" and accepted["budget_id"] == series
                and re.fullmatch("[0-9a-f]{40}", accepted["commit"]),
                "03 §4.2：签收预算错误")
        for k in "closing authorization registration graph workload study source first_job dispatch".split():
            valid_hash(accepted[k])
        counters(accepted["prior"])
    if state in (None, "accepted"):
        require(not receipts and not any((folder/name).exists() for name in (
            "feedback.json", "verified-feedback-projection.json")), "03 §1.1：清账或反馈投影缺完整独立回传")
        if accepted:
            return dict(status="accepted", accepted=accepted)
        return None
    event = read("round-1.json")
    if incumbent_code is not None:
        from rsi import incumbent
        record = incumbent.verify(incumbent_code, event)
    elif tree_code is None:
        record = experience.analyze(event)
    else:
        from rsi import same_input
        record = same_input.verify(tree_code, event)
    proof = record["provenance"]
    packet, summary = event["packet"], event["summary"]
    require(event["budget_id"] == series and proof and summary["queries"] == 0,
            "03 §4.2：非同账本训练内研究")
    if accepted:
        require(accepted["graph"] == packet["graph"] and accepted["study"] == digest(record["study"])
                and accepted["source"] == proof["source"]
                and accepted["request"] == summary["proposal"]["goal"].get("continuation")
                and accepted["first_job"] in {row["job"] for row in packet["rows"] if row["role"] == "train"},
                "03 §1.1：签收与实际研究不符")
    if state == "await_closing":
        return dict(status="await_closing", accepted=accepted)
    closing = read(receipts[0].name)
    fields(closing, "authorization generation snapshot closed pending totals")
    for key in ("authorization", "generation", "snapshot"):
        valid_hash(closing[key])
    totals = closing["totals"]
    counters(totals)
    require(receipts[0].name == "closing-"+digest(closing)+".json" and closing["closed"] is True
            and type(closing["pending"]) is int and closing["pending"] == 0 and totals["rounds"] > 0
            and totals["trials"] == summary["trials"] >= packet["trials"]
            and totals["card_hours"] == summary["hours"] >= packet["card_hours"],
            "03 §4.2：签名清账与本批回传不一致")
    if accepted:
        prior = accepted["prior"]
        require(accepted["authorization"] == closing["authorization"]
                and prior["rounds"]+1 == totals["rounds"] and prior["trials"]+packet["trials"] == totals["trials"]
                and abs(prior["card_hours"]+packet["card_hours"]-totals["card_hours"]) < 1e-8,
                "03 §4.2：本批签收、训练数或用量不平")
    return dict(status="closed", budget_id=series, study=digest(record["study"]), graph=packet["graph"],
                evidence=record["evidence"], closing=closing, accepted=accepted, provenance=proof)


def counters(values):
    fields(values, "rounds trials card_hours queries")
    for key, value in values.items():
        number(value, integer=key != "card_hours", minimum=0)
    require(values["queries"] == 0, "03 §4.2：训练内研究不得查询测试集")


def scan(root, series, *, audit=False):
    """仅首份允许为已有旧批引导。之后每批须与前批的完整清账、反馈、研究身份一致。"""
    handoff._immutable(plain(root))
    entries = [row for folder in root.iterdir() if folder.is_dir() and (row := inspect(folder, series))]
    closed = sorted((r for r in entries if r["status"] == "closed"), key=lambda r:r["closing"]["totals"]["rounds"])
    active = [r for r in entries if r["status"] != "closed"]
    require(len(active) <= 1, "03 §4.2：存在多份在途的研究签收")
    seen = set()
    last = None
    for row in closed + active:
        if row["status"] == "stopped":
            last = row
            continue
        ack = row["accepted"]
        if last:
            require(ack and ack["prior"] == last["closing"]["totals"]
                    and ack["closing"] == digest(last["closing"])
                    and isinstance(ack["request"], dict)
                    and ack["request"] == request(last, ack["study"], ack["source"], ack["request"].get("decision")),
                    "03 §4.2：跨批请求或清账不连续")
        if last and row["status"] == "closed":
            require(all(last["provenance"][k] == row["provenance"][k] for k in ("inputs","evidence")),
                    "01 §8：跨批训练输入变化")
        if ack:
            for key in "graph workload study authorization registration dispatch first_job".split():
                require((key, ack[key]) not in seen, "03 §4.2：重复训练、签收或派发")
                seen.add((key, ack[key]))
        last = row
    # 连续三次由反馈驱动的签收需要一份引导原件和三个完整的后继图。
    if audit:
        require(len(closed) >= 4 and not active, "03 §4.2：缺少引导批之后连续三次签收、派发与清账")
    return dict(budget_id=series, closed=closed, status=last["status"] if last else "await_feedback",
                active=active, continuations=max(0,len(closed)-1), registrable=False, promoted=False)
