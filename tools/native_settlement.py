"""00 §5.3、03 §4.2。独立执行端把公开训练窗的签名结算投影给原生研究编排。

只在已验收的执行环境使用，复用现有验签接口。不接收任意文件名、命令或研究端提供的结果。
本模块没有调度和写入操作。宿主仍只接收独立身份投递的只读事件，不能访问执行上下文。
"""
import math

from launcher import core, device_pool, dispatch, pwm_training, service
from launcher.mandate import read_state
from rsi import native_rounds
from rsi.schema import digest, number, read, require


def _received(ctx, name):
    """执行端已发布的签名原件还须与投递副本一致，不能只拿其中之一恢复。"""
    message = dispatch._message(ctx, name)
    path = ctx.paths["inbox"] / (name + ".json")
    require(message is not None and path.is_file() and digest(read(path)) == digest(message),
            "03 §4.2：结算原件与投递副本缺失或不符")
    return message


def _totals(book):
    budget, done = book["budget"], book["done"]
    charge = math.fsum(number(item["cost"]) for item in done.values())
    # 03 §4.2。在线依次累加、离线整批核对。沿用结转时的浮点容差，保留原账的数值。
    require(number(book["trials"], integer=True) == number(budget["prior_trials"], integer=True) + len(done)
            and number(book["queries"], integer=True) == number(budget["prior_queries"], integer=True) == 0
            and abs(number(book["round_hours"]) - charge) < 1e-8
            and abs(number(book["hours"]) - number(budget["prior_card_hours"]) - charge) < 1e-8,
            "03 §4.2：逐笔消耗、历史结转或查询次数不符")
    return dict(rounds=number(budget["prior_rounds"], integer=True) + 1, trials=book["trials"],
                card_hours=book["hours"], queries=0)


def _failure(ctx, request, book, control):
    """故障只传递已封存的结转信息。部分成功记录不能生成模型决定。"""
    require(book["history"] == [] and dispatch._message(ctx, "round-1") is None,
            "03 §4.2：中止的研究轮次出现成功回传")
    closing = dict(authorization=ctx.permit["authorization_sha256"], generation=digest(control),
                   snapshot=digest(book), pending=0, closed=True, totals=_totals(book))
    name = "closing-" + digest(closing)
    # 故障排空与签名封存之间有短暂间隔。此时不发事件，更不能自行结账或重训。
    for directory in ("state", "inbox"):
        require(all(path.stem == name for path in ctx.paths[directory].glob("closing-*.json")),
                "03 §4.2：发现不同执行代或不同快照的结转")
    if dispatch._message(ctx, name) is None:
        require(not (ctx.paths["inbox"] / (name + ".json")).exists(), "03 §4.2：结转缺少签名原件")
        return None
    if not (ctx.paths["inbox"] / (name + ".json")).exists():
        # _publish 先写签名后发布只读副本。重查不会重新结转。
        return None
    require(digest(_received(ctx, name)) == digest(closing), "03 §4.2：故障回执与结算不符")
    return dict(request_sha256=digest(request), phase="feedback", status="failed",
                payload_sha256=digest(closing), payload=closing)


def _success(ctx, record, book, entry, request, parent):
    result = _received(ctx, "round-1")
    summary, packet = result["summary"], result["packet"]
    jobs, done = book["graph"]["jobs"], book["done"]
    totals = _totals(book)
    require(result["budget_id"] == book["budget"]["budget_id"] and digest([summary]) == digest(book["history"])
            and summary["trials"] == totals["trials"] and summary["hours"] == totals["card_hours"]
            and packet["env_id"] == record["template"]["env_id"]
            and packet["protected_sha256"] == record["template"]["protected_sha256"]
            and packet["registration_sha256"] == book["registration"]
            and len(done) == len(jobs) and set(done) == {j["fingerprint"] for j in jobs},
            "03 §4.2：缺少全批结算，或回传与环境、登记、总账不符")
    # 先用宿主同一套规则核对完整配对、用途和父决定。逐笔签名核清前不返回这个事件。
    event = native_rounds.service_event(entry, request, parent, book["proposal"], book["graph"], verified=result)
    require(digest(summary["arms"]) == digest(pwm_training._lineage(book["proposal"], packet["rows"])),
            "03 §4.2：对照及各分支的成本归属不符")
    for job, row in zip(jobs, packet["rows"], strict=True):
        key = job["fingerprint"]
        receipt = dispatch._message(ctx, "settled-" + key)
        expected = dict(receipt=row["receipt"], cost=row["card_hours"], exit_code=0)
        require(receipt is not None and core.record_digest(receipt) == row["receipt"]
                and digest(done[key]) == digest(expected) and receipt["question_id"] == key
                and receipt["env_id"] == record["template"]["env_id"] and receipt["integrity"] == "verified"
                and receipt["role"] == "train" and receipt["task"] == entry["card"]["scope"]["task"]
                and receipt["seed"] == job["seed"] and number(receipt["devices"], integer=True) == 1
                and number(receipt["exit_code"], integer=True) == 0
                and number(receipt["card_hours"]) == row["card_hours"] <= 12,
                "03 §1.1、§4.2：逐项签名结算与研究任务或消耗不符")
    return event


def feedback(ctx, entry, request, parent, *, approval):
    """只读推进一步。approval 必须是 service.verify 核验的整批原件。

    campaign 会展开单卡 ctx.record，环境信息在原件的 template 下。不能拿展开件核对整批授权。
    返回 None 表示尚无终态。调用方负责沿用已有的隔离投递通道。
    """
    record = approval
    authorization = ctx.permit["authorization_sha256"]
    template = record.get("template", {})
    require(authorization == digest(record) and service.training_only(record) and device_pool.active(record["budget"])
            and template["truth_sha256"] == {} and digest(template["training_only"]) == digest(entry["card"]["scope"])
            and all(str(ctx.paths[k]) == record["paths"][k] for k in ("state", "inbox")),
            "00 §5.3：只接受本次已核验的公开训练范围和执行目录")
    control = read_state(ctx.pin, authorization, record)
    book = dispatch._message(ctx, "campaign")
    if book is None or book["stop"] is None or book["pending"] or "evaluating" in book:
        return None
    require(book["stop"] in ("space_exhausted", "failed") and book["phase"] == "pwm_train"
            and digest(book["budget"]) == digest(record["budget"])
            and book["graph"]["study_sha256"] == template["study_sha256"],
            "03 §4.2：执行范围、研究图或停止原因不符")
    if book["stop"] == "failed":
        # 中止同样核对计划、申请和父决定，防止把另一个问题的故障贴到当前轮。
        native_rounds.service_event(entry, request, parent, book["proposal"], book["graph"])
        event = _failure(ctx, request, book, control)
    else:
        event = _success(ctx, record, book, entry, request, parent)
    require(digest(read_state(ctx.pin, authorization, record)) == digest(control)
            and digest(dispatch._message(ctx, "campaign")) == digest(book),
            "03 §4.2：投影期间执行代或账本变化")
    return event
