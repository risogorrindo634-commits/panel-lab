"""03§4.2：常设预算由一台调度主机记账。工作进程只交换签名的就绪、派发和结算记录。"""

from copy import copy
import os
import time

from launcher import campaign, checkpoint, core, device_pool, policy, round_jobs, round_service as service
from launcher.mandate import current, read_state
from rsi.schema import digest, read, require, save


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
                if time.time() > r["deadline"]:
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
            expected = 3
            if "nodes" in plan["classes"]:
                expected = len(plan["classes"]["nodes"]) * len(plan["goal"]["seeds"])
                require(expected == plan["goal"]["resources"]["trials"]
                        and book["graph"]["study_sha256"] == ctx.permit["study_sha256"]
                        and digest(book["graph"]) == digest(ctx.tune), "03§4：迁移清账须绑定批准的整图")
            if "parallel_tree" in plan["goal"]:
                fits = plan["classes"]["tree_search"]["trials"]
                require(trials == expected + fits and len(book["done"]) == trials + expected
                        and sum(j["backend"] == "cpu" and j["role"] == "train" for j in ctx.tune["jobs"]) == fits,
                        "03§4：并行树拟合、网络训练或独立推理结算不全")
            elif "tree_reference" in plan["goal"]:
                expected = plan["classes"]["tree_search"]["trials"]
                require(len(book["done"]) == trials == expected
                        and book["graph"]["study_sha256"] == ctx.permit["study_sha256"]
                        and digest(book["graph"]) == digest(ctx.tune)
                        and all(j["backend"] == "cpu" and j["role"] == "train" for j in ctx.tune["jobs"])
                        and book["round_hours"] == 0, "03§4：同输入树清账不完整")
            else:
                require(trials == expected and len(book["done"]) == 2*expected, "03§4：迁移图结算不全")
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
            require(offer["worker"] == worker, "03§4：工作节点与批准清单不符")
            node = copy(ctx)
            node.worker, node.ticket = worker, offer["ticket"]
            node.backend = "cpu" if worker["slot"] == "cpu" else "npu"
            campaign.claim(node, book, reverse=queue["jobs"] == "reverse")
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
    return campaign.idle(ctx) and ctx.lease_end > time.time()+min(
        service._alive(ctx), ctx.record["site"]["seconds"])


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
        elif getattr(ctx, "device_scope", False) and ctx.record["expires"] is None:
            # 03§4.2：设备授权没有累计截止日，CPU 沙箱仍受单次执行时限约束。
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
            if not any(j["backend"] == ctx.backend and j["fingerprint"] not in book["done"]
                       and (not j["model"] or j["model"] in book["done"]) for j in book["graph"]["jobs"]):
                time.sleep(loops["await_dependency"])
                continue
            if not _available(ctx):
                time.sleep(backoff[retry])
                retry = min(len(backoff) - 1, retry + 1)
                continue
            if not checked:
                service._check_site(ctx)
                checked = True
            ticket, retry = _ready(ctx), 0
            refresh = time.monotonic() + loops["renew_after"]
        if ticket:
            grant = _message(ctx, "grant-" + ticket)
            if grant:
                _execute(ctx, ticket, grant)
                ticket = None
                continue
            if time.monotonic() >= refresh:
                # 只能更新同一张就绪通知，避免错过已经在途的派发。
                _renew(ctx, ticket)
                refresh = time.monotonic() + loops["renew_after"]
        time.sleep(loops["await_grant"])
