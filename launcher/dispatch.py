"""03§4.2：常设预算由一台调度主机记账。工作进程只交换签名的就绪、派发和结算记录。"""

from copy import copy
import os
from contextlib import suppress, ExitStack
import sys
import time

from launcher import campaign, checkpoint, core, device_pool, graph_check, policy, round_jobs, round_service as service
from launcher.mandate import current, read_state
from rsi.schema import digest, number, read, require, save


def _message(ctx, name):
    path = ctx.paths["state"] / (name + ".json")
    if not path.exists():
        return None
    doc = read(path)
    require(doc["approval"] == ctx.permit["authorization_sha256"]
            and core.valid_signature(doc, core.read_key(ctx.key)),
            "03§4：调度消息签名或授权不符")
    return doc["body"]


def _ready(ctx):
    # 每次领单使用新随机数。旧到达通知、重复启动的同卡进程都不能执行别人的派单。
    ticket = os.urandom(32).hex()
    _renew(ctx, ticket)
    return ticket


def _renew(ctx, ticket):
    body = dict(worker=ctx.worker, ticket=ticket, until=time.time()+60)
    if getattr(ctx, "device_scope", False) and ctx.backend == "npu":
        # 03 §4.2。调度端读不到异机租约，只用工作端已核实的到期时间预留，执行前再次核实。
        body["lease_end"] = ctx.lease_end
        if getattr(ctx, "shared_slot", False):
            body["shared"] = True
    doc = dict(body=body, approval=ctx.permit["authorization_sha256"])
    doc["signature"] = core.sign(doc, core.read_key(ctx.key))
    save(ctx.paths["state"] / ("ready-" + digest(ctx.worker) + ".json"), doc, replace=True)


def _decide(ctx, r, decision):
    """03§4：超时撤销与启动竞争同一个原子创建点。未知状态绝不重发。"""
    state = ctx.paths["state"]
    name = "decision-" + r["ticket"]
    proposal = name + "-" + decision
    service._signed(ctx, proposal, dict(reservation=digest(r), decision=decision))
    try:
        os.link(state / (proposal + ".json"), state / (name + ".json"))
    except FileExistsError:
        return False
    checkpoint.sync_dir(state)
    return True


def extension(ctx, reservation):
    """03 §4.2。只读同一张派单的累计续租秒数，不改原签名预留。"""
    if reservation["job"]["role"] != "train" or reservation["job"]["backend"] != "npu":
        return 0
    notice = _message(ctx, "extension-" + reservation["ticket"])
    if notice is None:
        return 0
    require(notice["reservation"] == digest(reservation), "03 §4.2：续租与原派单不匹配")
    return number(notice["seconds"], integer=True, minimum=1)


def _extend(ctx, reservation, expiry):
    """独立端核实租约连续后再通知调度主机，只保留最新一份累计记录。"""
    current(ctx.pin, ctx.permit["authorization_sha256"])
    if not campaign.leased(ctx) or ctx.lease_end <= expiry or time.time() >= expiry:
        return expiry
    additional = int(ctx.lease_end - (reservation["deadline"] - 300))
    if additional <= 0:
        return expiry
    body = dict(reservation=digest(reservation), seconds=additional)
    doc = dict(body=body, approval=ctx.permit["authorization_sha256"])
    doc["signature"] = core.sign(doc, core.read_key(ctx.key))
    save(ctx.paths["state"] / ("extension-" + reservation["ticket"] + ".json"), doc, replace=True)
    return ctx.lease_end


def _collect(ctx, book):
    for key, r in list(book["pending"].items()):
        reply = _message(ctx, "reply-" + r["ticket"])
        if (reply is None and time.time() > r["dispatch_until"]
                and not (ctx.paths["state"] / ("decision-"+r["ticket"]+".json")).exists()):
            _decide(ctx, r, "cancel")
        decision = _message(ctx, "decision-" + r["ticket"])
        if decision is None:
            require(reply is None, "03§4：任务缺少启动记录")
            continue
        require(decision["reservation"] == digest(r), "03§4：启动记录与预留不一致")
        if decision["decision"] == "cancel":
            require(reply is None, "03§4：已撤销任务出现执行结果")
            book["trials"] -= int(r["job"]["role"] == "train")
            del book["pending"][key]
            book.setdefault("declined", []).append(r["ticket"])
        else:
            require(decision["decision"] == "start", "03§4：未知任务状态")
            if reply is None:
                # 03 §4.1。签名派单满 12 小时仍未回传，只提示排查，不能由此判定训练卡死。
                if (r["job"]["role"] == "train" and time.time() >= r["dispatch_until"] - 60 + device_pool.REMINDER_SECONDS
                        and key not in getattr(ctx, "reminded", set())):
                    ctx.reminded = getattr(ctx, "reminded", set())
                    ctx.reminded.add(key)
                    with suppress(OSError):
                        print(f"03 §4.1：训练 {key[:12]} 派发已满 12 小时，待回传，请关注进度与租约", file=sys.stderr)
                if (r["deadline"] is not None and time.time() > r["deadline"]
                        and time.time() > r["deadline"] + extension(ctx, r)):
                    book["stop"] = "unsettled"
                continue
            require(reply["reservation"] == digest(r), "03§4：返回的任务与预留不一致")
            node = copy(ctx)
            node.worker = r["worker"]
            campaign.settle(node, book, r, reply["log"])


def _closing(ctx, book, control):
    """03§4.2：停机并排空在途记录后自动封存余额。未完成的本轮按已消耗一轮计。"""
    finished = device_pool.active(book["budget"]) and book["stop"] == "space_exhausted"
    if finished:
        trials = len(book["done"])
        if "transfer" in book.get("proposal", {}).get("goal", {}):
            from launcher import pwm_training
            trials = pwm_training.trial_count(book, set(book["done"]))
            plan = book["proposal"]
            # 03§4：次数只从批准的整图推导。图本身在构建时已由 graph_check 按配方和视图独立复算。
            fits, predictions = graph_check.counts(book["graph"]["jobs"])
            require(trials == fits and len(book["done"]) == fits + predictions, "03§4：迁移图结算不全")
            if {"nodes", "attached"}.intersection(plan["classes"]):
                require(book["graph"]["study_sha256"] == ctx.permit["study_sha256"]
                        and digest(book["graph"]) == digest(ctx.tune), "03§4：迁移清账须绑定批准的整图")
            if all(j["backend"] == "cpu" for j in book["graph"]["jobs"]):
                require(book["round_hours"] == 0, "03§4：纯 CPU 批次不得产生卡时")
        require(book["phase"] == "pwm_train" and len(book["history"]) == 1
                and book["history"][0]["graph"] == book["graph"]["graph_sha256"]
                and set(book["done"]) == {j["fingerprint"] for j in book["graph"]["jobs"]}
                and trials == book["history"][0]["own_trials"]
                and all(row["exit_code"] == 0 for row in book["done"].values())
                and book["trials"] == book["budget"]["prior_trials"] + trials
                and book["queries"] == book["budget"]["prior_queries"]
                and book["hours"] == book["history"][0]["hours"],
                "03§4.2：设备批次未完整结算")
    require((not book["stop"] or finished) and not book["pending"] and "evaluating" not in book
            and control["authorization"] == ctx.permit["authorization_sha256"], "03§4.2：尚未完成核账")
    rounds = book["budget"].get("prior_rounds", 0) + len(book["history"])
    if not finished and ("registration" in book or (book["phase"] == "study" and not book["history"])):
        rounds += 1
    totals = dict(rounds=rounds, trials=book["trials"], card_hours=book["hours"], queries=book["queries"])
    return dict(authorization=ctx.permit["authorization_sha256"], generation=digest(control),
                snapshot=digest(book), pending=0, closed=True, totals=totals)


def _needs_reconciliation(public_training, failed, pending, evaluating):
    """00§5.2#11。只决定是否请求复核，不能据此确认成本或签发清账件。"""
    return public_training and failed and not pending and not evaluating


def _incident(ctx, book):
    from launcher import reconcile, training_scope
    public = bool(getattr(ctx, "training_only", False) and device_pool.active(book["budget"])
                  and training_scope.public(getattr(ctx, "training_scope", training_scope.LEGACY)))
    if _needs_reconciliation(public, book["stop"] == "failed", bool(book["pending"]), "evaluating" in book):
        return reconcile.close_locked(ctx, book, publish=True)
    return None


def _close(ctx):
    """03§4.2：复用唯一写锁，不允许新建空账或在活动调度器旁核销。"""
    require((ctx.paths["state"]/"campaign.json").is_file(), "03§4.2：缺少待结转账本")
    with campaign.ledger(ctx, single=True) as (book, commit):
        control = read_state(ctx.pin, ctx.permit["authorization_sha256"])
        _collect(ctx, book)
        commit()
        incident = _incident(ctx, book)
        if incident is not None:
            return incident
        closing = _closing(ctx, book, control)
        name = "closing-"+digest(closing)
        service._publish(ctx, name, closing)
        return dict(state="closed", receipt=name, training_authorized=False)


def _tick(ctx, book, commit):
    # 03 §4.2。派单后进程中断时，在收账覆盖首个预留之前恢复签收。
    if book["pending"] and not book["done"] and "source" in book["proposal"].get("classes", {}):
        from launcher import research_link
        research_link.acknowledge(ctx, book)
    _collect(ctx, book)
    if not book["stop"]:
        current(ctx.pin, ctx.permit["authorization_sha256"])
        service._alive(ctx)
        if not book["pending"] and all(j["fingerprint"] in book["done"] for j in book["graph"]["jobs"]):
            # 先登记查询再判定。评测中断时不可重新查询。
            book["queries"] += len(book["graph"]["comparisons"])
            book["evaluating"] = True
            commit()
            campaign._publish_round(ctx, book)
            del book["evaluating"]
            commit()
            return
        queue = policy.queue()
        workers = ctx.workers if queue["workers"] == "listed" else reversed(ctx.workers)
        for worker in workers:
            offer = _message(ctx, "ready-" + digest(worker))
            if not offer or offer["ticket"] in book.get("used", {}) or offer["until"] <= time.time():
                continue
            if book.get("unassigned", {}).get(digest(worker)) == offer["ticket"]:
                continue
            require(offer["worker"] == worker, "03§4：工作节点与批准清单不符")
            node = copy(ctx)
            node.worker, node.ticket = worker, offer["ticket"]
            node.backend = "cpu" if worker["slot"] == "cpu" else "npu"
            if getattr(node, "device_scope", False) and node.backend == "npu":
                node.lease_end = offer["lease_end"]
            claimed = campaign.claim(node, book, reverse=queue["jobs"] == "reverse")
            if claimed is None and offer.get("shared"):
                # 最后几个任务可能已被其他卡领走。签名账本退回空票，旧票不得再次派发。
                book.setdefault("unassigned", {})[digest(worker)] = node.ticket
            if book["stop"]:
                break
    commit()
    if not book["stop"]:
        for r in book["pending"].values():
            name = "grant-" + r["ticket"]
            if not (ctx.paths["state"] / (name+".json")).exists():
                service._signed(ctx, name, dict(reservation=r, pair=book["proposal"]["pair"]))
        if book["pending"] and not book["done"] and "source" in book["proposal"].get("classes", {}):
            from launcher import research_link
            research_link.acknowledge(ctx, book)


def _schedule(ctx):
    from launcher import research_link
    delay = policy.loops()["coordinator"]
    policy.queue()
    with campaign.ledger(ctx, single=True) as (book, commit):
        require("evaluating" not in book, "03§4：评测中断，须独立核账")
        commit()
        while True:
            try:
                _tick(ctx, book, commit)
            except (Exception, SystemExit) as exc:
                book["stop"] = getattr(exc, "code", "INFRA_ERROR")
                commit()
                research_link.stopped(ctx, book)
                raise
            # 已启动的其他任务仍须收齐结算。未知状态不得自动恢复额度。
            if book["stop"] and (not book["pending"] or book["stop"] == "unsettled"):
                # 失败保留原状态。已完成的核账只给部署端结转，不触发模型分支。
                research_link.stopped(ctx, book)
                status = campaign._status(book)
                incident = _incident(ctx, book)
                if incident is not None:
                    status["closing"] = incident
                return status
            time.sleep(delay)


def _available(ctx):
    if ctx.backend == "cpu":
        return True
    if not campaign.idle(ctx):
        return False
    # 设备范围按实际租约执行，只需覆盖本次领单有效期，不要求租约覆盖估算时长。
    lead = 60 if getattr(ctx, "device_scope", False) else min(service._alive(ctx), ctx.record["site"]["seconds"])
    return ctx.lease_end > time.time() + lead


def _execute(ctx, ticket, grant):
    r = grant["reservation"]
    require(r["ticket"] == ticket and r["worker"] == ctx.worker and r["job"]["backend"] == ctx.backend,
            "03§4：派发身份或队列不匹配")
    available = _available(ctx)
    book = _message(ctx, "campaign")
    if r["ticket"] in book.get("declined", []):
        return
    require(book["pending"].get(r["job"]["fingerprint"]) == r
            and book["proposal"]["pair"] == grant["pair"], "03§4：未登记派发")
    if not available or book["stop"] or time.time() >= r["dispatch_until"]:
        _decide(ctx, r, "cancel")
        return
    current(ctx.pin, ctx.permit["authorization_sha256"])
    if _decide(ctx, r, "start"):
        service._alive(ctx)
        ctx.pair = grant["pair"]
        if ctx.backend == "npu":
            # 沙箱准备耗时也占租约窗口。到期后绝不继续使用设备。
            ctx = copy(ctx)
            expires = ctx.lease_end if getattr(ctx, "device_scope", False) else min(ctx.lease_end, ctx.record["expires"])
            ctx.record = dict(ctx.record, expires=expires)
            if getattr(ctx, "device_scope", False) and r["job"]["role"] == "train":
                ctx.renew_lease = lambda expiry: _extend(ctx, r, expiry)
        elif getattr(ctx, "device_scope", False) and ctx.record["expires"] is None and r["seconds"] is not None:
            # 03§4.2：只有明确限时的 CPU 任务需要构造截止时间。
            ctx = copy(ctx)
            ctx.record = dict(ctx.record, expires=int(time.time()) + r["seconds"] + 1)
        log = round_jobs.execute(ctx, r["job"], r["seconds"])
        if ("nodes" in book["proposal"].get("classes", {}) and r["job"]["role"] == "train"
                and r["job"]["backend"] == "npu" and log["exit_code"] == 0):
            service._signed(ctx, "hardware-"+r["job"]["fingerprint"],
                            dict(receipt=digest(log), device=getattr(ctx, "npu", None),
                                 env=ctx.record.get("env_id")), exclusive=True)
        reply = dict(state="finished", reservation=digest(r), log=log)
        service._signed(ctx, "reply-" + ticket, reply, exclusive=True)


def run(ctx, args):
    """工作端只等待自身资源，调度端不访问其他主机的设备、租约或探针。"""
    if args.schedule:
        require(ctx.worker == ctx.workers[0], "03§4：只能在指定的调度主机写账")
    if getattr(args, "close", False):
        require(args.schedule, "03§4.2：结转仅供调度端")
        return _close(ctx)
    if args.preflight:
        policy.queue()
        policy.loops()
        if not _available(ctx):
            return dict(state="blocked", code="RESOURCE_LIMIT_EXCEEDED", training_authorized=False)
        service._check_site(ctx)
        return dict(state="preflight_passed", training_authorized=False)
    if args.schedule:
        service._check_site(ctx)
        return _schedule(ctx)
    with ExitStack() as locks:
        return _work(ctx, locks, yield_idle=getattr(args, "yield_idle", False))


def _ready_jobs(book, backend):
    return (j for j in book["graph"]["jobs"] if j["backend"] == backend
            and j["fingerprint"] not in book["done"] and j["fingerprint"] not in book["pending"]
            and (not j["model"] or j["model"] in book["done"]))


def npu_demand(book):
    """03§4.2。供站点按验签快照接卡，只数依赖已满足且并发上限内的空位。"""
    if book["stop"] or "evaluating" in book:
        return 0
    pending = book["pending"]
    capacity = book["budget"]["cards"]
    resources = book["proposal"].get("goal", {}).get("resources")
    if resources is not None:
        capacity = min(capacity, resources["cards"])
    free = capacity - sum(r["job"]["backend"] == "npu" for r in pending.values())
    ready = sum(1 for _ in _ready_jobs(book, "npu"))
    return max(0, min(free, ready))


def _cpu_finished(ctx, book):
    """03§4.2：迁移训练的任务图固定，调度端与 CPU 工作者独立运行。"""
    if not (ctx.backend == "cpu" and getattr(ctx, "device_scope", False)
            and getattr(ctx, "training_only", False)
            and "transfer" in book["proposal"].get("goal", {}) and book["graph"]["jobs"]):
        return False
    # 暂时没有就绪任务不足以退席。最后一份回执也必须已由调度端核对并写入签名账本。
    return (not any(r["job"]["backend"] == "cpu" for r in book["pending"].values())
            and all(book["done"].get(j["fingerprint"], {}).get("exit_code") == 0
                    for j in book["graph"]["jobs"] if j["backend"] == "cpu"))


def _work(ctx, locks, *, yield_idle=False):
    from launcher.mandate import card_lock

    cooperative = (yield_idle and ctx.backend == "npu" and ctx.device_scope and ctx.training_only
                   and ctx.pin.with_name("datasets.json").is_file())
    idle_since = None
    loops = policy.loops()
    backoff = policy.queue()["busy"]
    ticket = None
    checked = False
    retry = 0
    last = None
    while True:
        service._alive(ctx)
        path = ctx.paths["state"] / "campaign.json"
        if not path.exists():
            time.sleep(loops["await_campaign"])
            continue
        stamp = path.stat()
        revision = (stamp.st_ino, stamp.st_mtime_ns)
        if revision != last:
            book = _message(ctx, "campaign")
            last = revision
        if book["stop"]:
            return campaign._status(book)
        if not ticket:
            current(ctx.pin, ctx.permit["authorization_sha256"])
            if _cpu_finished(ctx, book):
                return dict(state="cpu_finished", slot="cpu", training_authorized=False)
            # 03§4.2。只在无票、执行子进程已返回、调度端已结算的边界退席。
            # 短任务交接保留两个调度周期，避免频繁重建外层隔离环境。
            if cooperative and any(r["worker"] == ctx.worker for r in book["pending"].values()):
                idle_since = None
                time.sleep(loops["await_dependency"])
                continue
            if cooperative and not npu_demand(book):
                now = time.monotonic()
                if idle_since is None:
                    idle_since = now
                elif now - idle_since >= 2 * loops["coordinator"]:
                    return dict(state="idle_released", slot=ctx.worker["slot"], training_authorized=False)
                time.sleep(loops["await_dependency"])
                continue
            idle_since = None
            if not cooperative and not any(_ready_jobs(book, ctx.backend)):
                time.sleep(loops["await_dependency"])
                continue
            if not _available(ctx):
                time.sleep(backoff[retry])
                retry = min(len(backoff) - 1, retry + 1)
                continue
            # 在发布就绪通知之前竞争卡位，未获卡时不预留、不生成失败记录。
            try:
                handle = card_lock(ctx)
            except BlockingIOError:
                time.sleep(backoff[retry])
                retry = min(len(backoff) - 1, retry + 1)
                continue
            if handle is not None:
                ctx.shared_slot = True
                locks.enter_context(handle)
                if not _available(ctx):
                    locks.close()
                    time.sleep(backoff[retry])
                    continue
            if not checked:
                service._check_site(ctx)
                checked = True
            ticket, retry = _ready(ctx), 0
            refresh = time.monotonic() + loops["renew_after"]
        if ticket:
            if book.get("unassigned", {}).get(digest(ctx.worker)) == ticket:
                locks.close()
                ticket = None
                continue
            grant = _message(ctx, "grant-" + ticket)
            if grant:
                _execute(ctx, ticket, grant)
                locks.close()
                ticket = None
                continue
            if time.monotonic() >= refresh:
                # 只能更新同一张就绪通知，避免错过已经在途的派发。
                _renew(ctx, ticket)
                refresh = time.monotonic() + loops["renew_after"]
        time.sleep(loops["await_grant"])


def joint_usage(directory, contexts):
    """03§4.2。调度端按登记全集核对签名账本，只读汇总。不可用作签发或结转回执。"""
    import json
    import math
    from launcher.intake import _trusted
    from launcher.mandate import suffix

    index_path = directory/"datasets.json"
    raw = _trusted(index_path)
    index = json.loads(raw)
    require(set(contexts) == set(index["datasets"]) and index["budget_id"] == directory.name,
            "03§4.2：并行账本覆盖不全")
    snapshots = {}
    rows = {}
    for name, ctx in contexts.items():
        path = directory/("active"+suffix(index, name))
        require(ctx.pin == path, "03§4.2：登记路径不匹配")
        event = read_state(path, ctx.permit["authorization_sha256"])
        book = _message(ctx, "campaign")
        require(book and device_pool.active(book["budget"]) and book["budget"] == ctx.budget
                and book["queries"] == 0, "03§4.2：缺少当前批次的签名训练记录")
        pending = book["pending"]
        reserve = math.fsum(r["reserve"] + extension(ctx, r)/3600 for r in pending.values())
        rows[name] = dict(trials=book["trials"], card_hours=book["hours"], queries=book["queries"],
                          rounds=book["budget"]["prior_rounds"] + len(book["history"]),
                          pending=len(pending), reserved_card_hours=reserve)
        snapshots[name] = (event, book)
    # 二次读取，拒绝把切批前后的不同代拼成同一快照。
    for name, ctx in contexts.items():
        event, book = snapshots[name]
        require(read_state(ctx.pin, ctx.permit["authorization_sha256"]) == event
                and _message(ctx, "campaign") == book, "03§4.2：核算期间账本变化，请重新读取")
    require(_trusted(index_path) == raw, "03§4.2：核算期间登记变化")
    totals = {k: (math.fsum if k.endswith("hours") else sum)(r[k] for r in rows.values())
              for k in (*device_pool.COUNTERS, "pending", "reserved_card_hours")}
    return dict(budget_id=directory.name, datasets=rows, totals=totals)
