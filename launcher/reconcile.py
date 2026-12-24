"""00§5.2–5.3、03§4.2。负责人发起的开发会话在停机后独立起草。

维护入口由执行服务运行。原安装仍负责验签、复建原图和锁账，维护版本只读核验
技术失败的完整结算。不回传模型指标，不恢复派发。
"""
import json
import math
import os
from pathlib import Path
import re
import sys

from launcher import core, device_pool, service


def _charge(ctx, job, reservation, reply, settled, row):
    """三处签名原件相互约束。成功和失败的实际消耗按同一规则核对。"""
    from rsi.schema import digest, file_hash, number, read, require

    key = job["fingerprint"]
    require(reply and reply["state"] == "finished" and reply["reservation"] == digest(reservation)
            and settled and digest(settled) == digest(reply["log"]) == row["receipt"]
            and core.valid_signature(settled, core.read_key(ctx.key)), "03§4.2：缺少同一派发的签名结算")
    recipe = ctx.paths["state"] / "recipes" / (key + ".json")
    if isinstance(ctx.training_scope, dict) and "transfer" in ctx.training_scope:
        from launcher import transfer_jobs
        transfer_jobs.verify(ctx, job, row, success=False)
        require(settled["exit_code"] == row["exit_code"], "03§4：迁移退出码不一致")
    else:
        _training(ctx, job, settled, recipe, key, row)
    cost = number(row["cost"])
    if job.get("backend") == "cpu":
        # 维护版本由原安装加载，任务是否属于核准整图、设备是否匹配配方已在上面的 verify 核对。
        # 03 §4.2。原限时记录仍按所签秒数核销，不能追溯改为不限时。
        seconds = reservation["seconds"]
        wall = number(settled["wall_seconds"])
        require(isinstance(ctx.training_scope, dict) and "transfer" in ctx.training_scope and job["role"] == "train"
                and settled["devices"] == 0 and cost == settled["card_hours"] == reservation["reserve"] == 0
                and wall > 0 and ((seconds is None and getattr(ctx, "device_scope", False))
                                  or (seconds is not None and wall <= number(seconds, integer=True, minimum=1)+1
                                      <= ctx.record["site"]["seconds"]+1)),
                "03§4.2：CPU 训练的预留、耗时或结算不符")
        return cost
    from launcher import dispatch
    seconds = number(reservation["seconds"], integer=True, minimum=1)
    extra = dispatch.extension(ctx, reservation)
    require(reservation["reserve"] == (seconds + 1) / 3600
            and 0 < cost == number(settled["card_hours"]) <= reservation["reserve"] + extra / 3600
            and (job["role"] == "train" or seconds <= ctx.record["site"]["seconds"])
            and abs(number(settled["wall_seconds"]) - cost * 3600) <= .003,
            "03§4.2：设备数量、预留或耗时与结算不符")
    return cost


def _training(ctx, job, settled, recipe, key, row):
    from rsi.schema import digest, file_hash, read, require
    require(settled["role"] == job["role"] == "train" and job["backend"] == "npu"
            and settled["devices"] == 1 and settled["question_id"] == key
            and settled["seed"] == job["seed"] and settled["task"] == ctx.training_scope["task"]
            and file_hash(recipe) == settled["recipe_sha256"] and digest(read(recipe)) == job["recipe_sha256"]
            and type(settled["exit_code"]) is int and type(row["exit_code"]) is int
            and settled["exit_code"] == row["exit_code"], "03§4.2：训练身份、配方或退出状态不符")


def _balance(ctx, book):
    from launcher import dispatch, pwm_training
    from rsi.schema import digest, number, read, require

    b, state = ctx.budget, ctx.paths["state"]
    require(ctx.training_only and ctx.device_scope and device_pool.active(b) and ctx.worker == ctx.workers[0]
            and ctx.worker["slot"] == "cpu" and ctx.judge is None and book["budget"] == b
            and book["stop"] == "failed" and book["pending"] == {} and "evaluating" not in book
            and book["history"] == [] and book["graph"]["comparisons"] == []
            and number(book["queries"], integer=True) == b["prior_queries"] == 0
            and not any(p for base in (state, ctx.paths["inbox"]) for p in base.glob("round-*.json")),
            "03§4.2：仅允许训练内失败、无在途、无评测且未出结论的设备批次")
    pwm_training.check_book(ctx, book)
    if "transfer" in book["proposal"]["goal"]:
        ctx.pair = book["proposal"]["pair"]
    graph = book["graph"]
    registration = "register-" + graph["graph_sha256"]
    require(dispatch._message(ctx, registration) == dict(graph=graph, proposal=book["proposal"], budget=b)
            and digest(read(state / (registration + ".json"))) == book["registration"],
            "03§4.2：登记原件与账本不一致")
    jobs = {j["fingerprint"]: j for j in graph["jobs"]}
    used, done, declined = book["used"], book["done"], book.get("declined", [])
    require(len(set(declined)) == len(declined) and set(declined) <= set(used)
            and number(book["trials"], integer=True) == b["prior_trials"] + pwm_training.trial_count(book, set(done))
            and any(item["exit_code"] != 0 for item in done.values()), "03§4.2：撤销、失败或累计尝试不符")
    charges = {}
    # 正常竞争可能留下未胜出的启动意图。只清点原子链接成功的最终决定。
    decided = {p.stem[9:] for p in state.glob("decision-*.json") if re.fullmatch("decision-[a-f0-9]{64}", p.stem)}
    require(decided == set(used), "03§4.2：有未入账的启动决定")
    for ticket, key in used.items():
        require(re.fullmatch("[a-f0-9]{64}", ticket) and key in jobs, "03§4.2：未知派发")
        grant = dispatch._message(ctx, "grant-" + ticket)
        decision = dispatch._message(ctx, "decision-" + ticket)
        reply = dispatch._message(ctx, "reply-" + ticket)
        require(grant and decision, "03§4.2：缺派单或启动决定")
        r = grant["reservation"]
        allowed = ctx.workers[:1] if jobs[key]["backend"] == "cpu" else ctx.workers[1:]
        require(r["ticket"] == ticket and r["job"] == jobs[key] and r["worker"] in allowed
                and r["registration"] == book["registration"] and grant["pair"] == book["proposal"]["pair"]
                and decision["reservation"] == digest(r), "03§4.2：派单、设备或启动决定不匹配")
        if ticket in declined:
            require(decision["decision"] == "cancel" and reply is None, "03§4.2：已撤单却有执行")
            continue
        require(decision["decision"] == "start" and key in done and key not in charges,
                "03§4.2：重复执行或缺结算")
        charges[key] = _charge(ctx, jobs[key], r, reply, dispatch._message(ctx, "settled-" + key), done[key])
    for prefix, identifiers in (("grant-", used), ("reply-", set(used) - set(declined)), ("settled-", done)):
        require({p.name for p in state.glob(prefix + "*.json")} == {prefix + k + ".json" for k in identifiers},
                "03§4.2：有未入账的派发、返回或结算")
    # 在线按完成顺序逐笔相加。离线整批重加只容许二进制浮点尾差，保留签名原值。
    total = math.fsum(charges.values())
    require(charges.keys() == done.keys() and abs(number(book["round_hours"]) - total) < 1e-8
            and abs(number(book["hours"]) - b["prior_card_hours"] - total) < 1e-8,
            "03§4.2：逐笔卡时与原账不符")
    return dict(rounds=b["prior_rounds"] + 1, trials=book["trials"], card_hours=book["hours"], queries=0)


def close_failed(ctx, *, publish=False):
    """不回放写入意图，不收集新回执，不修改账本。仅投递绑定失败快照的既有格式清账件。"""
    from launcher import campaign
    from rsi.schema import plain, require

    state = ctx.paths["state"]
    require(all(plain(state / n).is_file() for n in ("campaign.json", "campaign.lock"))
            and not os.path.lexists(state / "campaign.next"), "03§4.2：缺原账或仍有前滚记录")
    with campaign.ledger(ctx, single=True) as (book, _):
        return close_locked(ctx, book, publish=publish)


def close_locked(ctx, book, *, publish):
    """03§4.2。调度端和停机维护入口共用已持锁的原始快照。"""
    from launcher import dispatch, round_service
    from launcher.mandate import read_state
    from rsi.schema import digest, read, require

    state, inbox = ctx.paths["state"], ctx.paths["inbox"]
    auth = ctx.permit["authorization_sha256"]
    control = read_state(ctx.pin, auth)
    totals = _balance(ctx, book)
    require(read_state(ctx.pin, auth) == control and digest(dispatch._message(ctx, "campaign")) == digest(book),
            "03§4.2：核账期间登记或快照变化")
    closing = dict(authorization=auth, generation=digest(control), snapshot=digest(book),
                   pending=0, closed=True, totals=totals)
    name = "closing-" + digest(closing)
    for directory in (state, inbox):
        for path in directory.glob("closing-*.json"):
            require(path.name == name + ".json" and (dispatch._message(ctx, name) if directory == state
                    else read(path)) == closing, "03§4.2：有冲突清账原件")
    if publish:
        round_service._publish(ctx, name, closing)
    return dict(state="closed" if publish else "checked", receipt=name if publish else None,
                failed=sum(r["exit_code"] != 0 for r in book["done"].values()),
                billed=len(book["done"]), unissued=len(book["graph"]["jobs"]) - len(book["done"]),
                totals=totals, training_authorized=False, registrable=False, promoted=False)


def _maintenance(path, trust, expected_env):
    """00§5.2。只核对维护工具自身的外网安装。原任务仍由原服务按原契约核对。"""
    from rsi import guard
    from rsi.schema import plain, require

    root = plain(path).parents[1]
    report, _, env = guard.preflight(root, formal=True, trust=trust)
    require(path == root / "launcher" / "reconcile.py" and report["status"] == "verified"
            and report["contract"]["version"] == "1.10" and report["env"]["profile"] == "external"
            and report["protected"]["version"].isdigit()
            and report["env"]["env_id"] == env == expected_env
            and not any(line.strip() == "# scope: acceptance-only"
                        for line in (root / guard._attachments()[1]).read_text().splitlines()),
            "00§5.2：需要同环境的正式维护发行版")


def main():
    """00§5.2。原调度机沿用原安装和身份，另从只读维护发行版加载本文件。"""
    parser = service.approval_parser(__doc__)
    parser.add_argument("--key", type=Path, required=True)
    parser.add_argument("--trust-root", type=Path, required=True)
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    try:
        service.start_isolated(args.wait_seconds)
        record = service.verify(args.approval, args.authority, args.key, args.issuer_uid)
        if args.wait_seconds or not service.training_only(record) or not device_pool.active(record["budget"]):
            raise core.LaunchError("03§4.2：只核对已停止的训练设备批次")
        service.load_planner(record)
        from launcher import campaign, training_scope
        from rsi.schema import require

        _maintenance(Path(__file__), args.trust_root, record["template"]["env_id"])
        require(training_scope.public(record["template"]["training_only"]), "00§5.3：需要公开训练范围")
        args.schedule = args.close = True
        args.slot, args.eval_uid, args.eval_socket = "cpu", None, None
        ctx = campaign.prepare(record, args)
        result = close_failed(ctx, publish=args.publish)
    except Exception as exc:
        print(f"03§4.2：拒绝故障核账，{exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
