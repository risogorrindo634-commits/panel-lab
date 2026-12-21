"""04 §4、00 §5.3。公开训练窗上的有限研究图。宿主与独立执行服务通过只读回传协作。

同一任务图只产生一份内容寻址请求。重新打开时先重放整条父链。失败、缺件或验收未
完成均不产生新任务。接收端不持有签名密钥，不能将提议变成执行授权。
"""
import argparse
import subprocess
import time
from pathlib import Path

from rsi import guard, handoff, native_windows as windows, pwm_pilot
from rsi.schema import Blocked, canonical, digest, fields, identifier, number, plain, read, require, save


def prepare(code, scope):
    """从当前受检版本自动发现并展开本轮实际可派发的候选，不复用别的版本的默认值。"""
    discovery = windows.discover(code)
    card = windows.plan(code, scope)
    stages = windows.dependencies(card, discovery)
    return dict(discovery=discovery, card=card, dependencies=stages)


QUESTIONS = {
    pwm_pilot.RATE_FULL: "仅把微调学习率提高到原监督版的值，完整预训练方案和随机初始化对照能否同时改善？",
    pwm_pilot.FULL: "同窗历史预训练与解冻后的辅助损失，能否共同超过随机初始化和监督对照？",
    pwm_pilot.ANALOG_MAIN: "相似历史片段的后续能否超过总量、错配后续、均值和只看活跃标记的检索？",
    pwm_pilot.QUERY_MAIN: "逐组查询相对组均值和不加查询的读出是否都有稳定增益？",
    pwm_pilot.SURVIVAL_MAIN: "相同回访间隔和均值下，个人等待尾部能否超过常数风险与总量对照？",
}


def _route(card, previous, branches):
    """按可用范围的登记优先级选问题。换范围复验只能接在充分正证据后。"""
    main = card["primary"]
    require(main in QUESTIONS and main in windows.TESTS, "04 §4：缺少主假设或预定比较")
    name = main + "-" + digest(card["scope"])[:12]
    if main in branches:
        parent, condition = branches[main], "replicate"
    else:
        parent, condition = previous, "alternative" if previous else "start"
    branches[main] = name
    if main == pwm_pilot.RATE_FULL:
        return dict(id=name, after=parent, when=condition, hypothesis=QUESTIONS[main],
                    falsification="完整方案或随机初始化方案提高微调学习率后，任一个配对种子的留出 AUC 或 AP "
                                  "未严格提高，就停止按共同学习率瓶颈解释。仅继承权重的对照不代替这两项检验。")
    return dict(id=name, after=parent, when=condition, hypothesis=QUESTIONS[main],
                falsification="任一配对种子的 AUC 或 AP 未严格超过以下对照即停止加深。" +
                              "、".join(windows.TESTS[main]))


def campaign(steps, *, automatic=False):
    """按先后依赖登记独立假设。多个备用方向可并列，执行端仍按完整批次结算。"""
    require(isinstance(steps, list) and steps, "04 §4：缺少研究问题")
    names, seen, rounds, branches = set(), set(), [], {}
    previous = None
    for item in steps:
        fields(item, "code scope" if automatic else "id after when hypothesis falsification code scope")
        batch = prepare(plain(Path(item["code"])), item["scope"])
        card = batch["card"]
        if automatic:
            item = _route(card, previous, branches)
            if item["when"] != "replicate":
                previous = item["id"]
        name = identifier(item["id"])
        parent, when = item["after"], item["when"]
        require(name not in names and all(type(item[k]) is str and item[k].strip()
                                          for k in ("hypothesis", "falsification")),
                "04 §4：问题重复或缺少假设和反例")
        require((parent is None and when == "start") or
                (identifier(parent) in names and when in ("stop_variant", "keep_control", "replicate",
                                                         "complete", "alternative")),
                "04 §4：前序问题不存在或触发条件不符")
        if when in ("alternative", "replicate"):
            origin = next(r["card"] for r in rounds if r["id"] == parent)
            require((card["primary"] == origin["primary"]) == (when == "replicate"),
                    "04 §4：不能把原假设作为替代路线或换模型冒充复验")
            if when == "replicate":
                require(card["scope"]["inputs_sha256"] != origin["scope"]["inputs_sha256"]
                        and digest(card["arms"]) == digest(origin["arms"]),
                        "04 §4：复验需要新的输入范围和完全相同的候选与对照")
        # 03 §4.2。换问题编号或重新发布同一搜索空间都不能重复领取原任务。
        identity = digest([card["scope"]["inputs_sha256"], card["scope"]["task"],
                           sorted(v["effective_sha256"] for v in card["arms"].values()),
                           sorted({t["seed"] for t in card["tasks"]})])
        require(identity not in seen, "03 §4.2：重复的人群、候选和种子")
        seen.add(identity)
        names.add(name)
        rounds.append(dict(id=name, after=parent, when=when, hypothesis=item["hypothesis"],
                           falsification=item["falsification"], identity=identity, **batch))
    return dict(schema="native-rounds-v1", rounds=rounds, execution_authorized=False)


def _request(entry, previous):
    card = entry["card"]
    return dict(schema="native-window-request-v1", id=entry["id"], parent=digest(previous) if previous else None,
                research_sha256=digest(entry), card_sha256=digest(card), source=card["source"],
                proposal_sha256=card["proposal_sha256"], scope=card["scope"], tasks=card["tasks"],
                execution_authorized=False, test_queries=0)


def _status(state, completed, skipped, current=None, key=None):
    return dict(state=state, current=current, request_sha256=key, completed=completed, skipped=skipped,
                execution_authorized=False, registrable=False, promoted=False)


def _eligible(entry, parent):
    if entry["after"] is None:
        return parent is None and entry["when"] == "start"
    if parent is None:
        return False
    action = parent["decision"]["action"]
    return entry["when"] in ("complete", action) or (
        entry["when"] == "alternative" and action in ("stop_variant", "keep_control"))


def service_event(entry, request, parent, proposal, frozen, *, verified=None):
    """03 §5.1。部署端从已核实的重建图或验签整批反馈生成传输事件。

    只做 JSON 投影与一致性检查。调用方使用自己的冻结计划、已核实父决定和服务原件。
    本函数不读取密钥、不接受命令或写入投递目录，不能把宿主输出变成执行授权。
    """
    require(_eligible(entry, parent) and digest(request) == digest(_request(entry, parent)),
            "04 §4：计划、父轮决定、接续条件或当前请求不符")
    card = entry["card"]
    projection = windows.project(card, proposal, frozen)
    if verified is None:
        phase, payload = "graph", projection
    else:
        windows.feedback(card, windows.bind(card, projection), verified)
        phase, payload = "feedback", verified
    return dict(request_sha256=digest(request), phase=phase, status="done",
                payload_sha256=digest(payload), payload=payload)


def _receive(inbox, request, phase):
    path = plain(inbox / digest(request))
    if not path.exists():
        return None
    handoff._immutable(path)
    name = phase + ".json"
    if not plain(path / name).exists():
        return None
    event = handoff._input(path, name)
    fields(event, "request_sha256 phase status payload_sha256 payload")
    require(event["request_sha256"] == digest(request) and event["phase"] == phase
            and event["payload_sha256"] == digest(event["payload"])
            and event["status"] in ("done", "failed"), "03 §4.2：响应阶段、请求或摘要不符")
    return event


def advance(program, inbox, work):
    """读取所有已经完成的独立服务响应。只在第一个尚未完成的边界写一个请求。"""
    inbox, work = plain(inbox), plain(work)
    handoff._immutable(inbox)
    require(inbox.is_dir() and not work.is_relative_to(inbox) and not inbox.is_relative_to(work),
            "00 §5.3：服务收件和宿主工作目录必须分开")
    require(not work.exists() or plain(work / "program.json").exists() or not any(work.iterdir()),
            "03 §4.2：恢复时缺少原研究计划")
    # 落盘恢复与首次派发用同一判据。不能把不一致的阶段图写成下次恢复的起点。
    for entry in program["rounds"]:
        rebuilt = windows.dependencies(entry["card"], entry["discovery"])
        require(digest(rebuilt) == digest(entry["dependencies"]), "03 §4.2：恢复的阶段依赖与登记不一致")
    handoff._publish(work / "program.json", program)
    completed, skipped, receipts = {}, [], set()
    for entry in program["rounds"]:
        current = entry["id"]
        parent = completed.get(entry["after"])
        if not _eligible(entry, parent):
            skipped.append(current)
            continue
        request = _request(entry, parent)
        job = work / digest(request)
        require(not job.exists() or plain(job / "request.json").is_file(),
                "03 §4.2：恢复时缺少原始请求")
        handoff._publish(job / "request.json", request)
        binding = None
        for phase in ("graph", "feedback"):
            event = _receive(inbox, request, phase)
            evidence = job / (phase + ".json")
            if event is None:
                require(not evidence.exists() and not (job / "decision.json").exists()
                        and (phase != "graph" or (not (job / "bound.json").exists()
                            and not plain(inbox / digest(request) / "feedback.json").exists())),
                        "03 §5.1：已接收的服务证据消失或先收到下游反馈")
                return _status("await_" + phase, completed, skipped, current, digest(request))
            handoff._publish(evidence, event)
            if event["status"] == "failed":
                return _status("failed", completed, skipped, current)
            if phase == "graph":
                binding = windows.bind(entry["card"], event["payload"])
                handoff._publish(job / "bound.json", binding)
                # 先让独立端冻结图，再提交图绑定结果。独立端仍须验收设备、登记、占卡并记账。
                handoff._publish(job / "dispatch.json", dict(
                    schema="native-dispatch-v1", request_sha256=digest(request), graph_event_sha256=digest(event),
                    binding_sha256=digest(binding), study=binding["graph"]["study"],
                    graph=binding["graph"]["graph"], execution_authorized=False, test_queries=0))
            else:
                result = windows.feedback(entry["card"], binding, event["payload"])
                # 03 §4.2。复验、共享基线也要各自有真实的启动和结算。
                # 每次恢复只重建本计划的去重集合，不改写执行服务的总账。
                batch = {row["receipt"] for row in event["payload"]["packet"]["rows"]}
                require(receipts.isdisjoint(batch), "03 §4.2：重复引用前轮训练回执")
                receipts.update(batch)
                handoff._publish(job / "decision.json", result)
                completed[current] = result
    return _status("complete", completed, skipped)


def follow(program, inbox, work, *, wait_seconds=0, validate=None):
    """所有轮次共用一次等待期限，只侦听下一份回传。阶段前进时重新验证版本和全部父链。"""
    deadline = time.monotonic() + number(wait_seconds, integer=True)
    seen = set()
    while True:
        if validate:
            validate()
        outcome = advance(program, inbox, work)
        if not wait_seconds or outcome["state"] not in ("await_graph", "await_feedback"):
            return outcome
        stage = outcome["state"].removeprefix("await_")
        point = (outcome["request_sha256"], stage)
        require(point not in seen, "03 §4.2：已投递的响应消失，拒绝重复请求")
        seen.add(point)
        incoming = plain(inbox / point[0])
        job = plain(work / point[0])
        while not plain(incoming / (stage + ".json")).exists():
            require(stage != "graph" or not plain(incoming / "feedback.json").exists(),
                    "03 §4.2：未完成任务图登记已收到反馈")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return dict(outcome, timed_out=True)
            time.sleep(min(remaining, 5.))
        needed = ["request"] + (["graph", "bound", "dispatch"] if stage == "feedback" else [])
        require(plain(work / "program.json").is_file()
                and all(plain(job / (name + ".json")).is_file() for name in needed),
                "03 §4.2：等待期间请求或任务绑定丢失")


def supervise(schedule, inbox, work, *, wait_seconds=0, trust=None):
    """按独立检出或受信部署分别预检各版本。宿主身份永远不能要求执行端跳过自身预检。"""
    automatic = isinstance(schedule, dict) and "available" in schedule
    key = "available" if automatic else "steps"
    fields(schedule, key)
    steps = schedule[key]
    require(type(steps) is list and steps, "04 §4：缺少可执行研究问题")
    roots = {plain(Path(s["code"])) for s in steps}
    inbox, work = plain(inbox), plain(work)
    guard.disjoint(guard.SOURCE, work, inbox)
    if trust is not None:
        guard.disjoint(plain(trust), work, inbox)

    def pins():
        result = {}
        for root in roots:
            guard.disjoint(root, work, inbox)
            report, version, env = guard.preflight(root, formal=trust is not None, trust=trust)
            result[root] = (report["status"], version, env, guard.code_digest(root))
        return result

    original = pins()
    program = campaign(steps, automatic=automatic)

    def verify():
        require(pins() == original and all(row["card"]["source"] == original[plain(Path(s["code"]))][-1]
                for row, s in zip(program["rounds"], steps, strict=True)),
                "00 §5.1：轮次间执行版本发生变化")

    return follow(program, inbox, work, wait_seconds=wait_seconds, validate=verify)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="op", required=True)
    for name in ("discover", "plan", "advance"):
        cmd = commands.add_parser(name)
        cmd.add_argument("--trust-root", type=Path, help="指定时逐步核对独立外网发布")
        if name != "advance":
            cmd.add_argument("--code", required=True, type=Path)
        if name == "plan":
            cmd.add_argument("--scope", required=True, type=Path)
            cmd.add_argument("--out", required=True, type=Path)
        if name == "advance":
            cmd.add_argument("--wait-seconds", type=int, default=0, help="全部轮次共同的等待秒数")
            for field in ("schedule", "inbox", "work"):
                cmd.add_argument("--" + field, required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        if args.op != "advance":
            guard.preflight(plain(args.code), formal=args.trust_root is not None, trust=args.trust_root)
        if args.op == "discover":
            result = windows.discover(args.code)
        elif args.op == "plan":
            guard.disjoint(plain(args.code), plain(args.out))
            guard.disjoint(guard.SOURCE, plain(args.out))
            frozen = prepare(args.code, read(args.scope))
            for key, value in frozen.items():
                save(args.out / (key + ".json"), value)
            result = frozen["dependencies"]
        else:
            result = supervise(read(args.schedule), args.inbox, args.work, wait_seconds=args.wait_seconds,
                               trust=args.trust_root)
        print(canonical(result).decode())
        return 1 if result.get("state") == "failed" else 0
    except (KeyError, TypeError, ValueError, OSError, subprocess.SubprocessError) as error:
        code = error.code if isinstance(error, Blocked) else "INFRA_ERROR"
        print(canonical(dict(state="blocked", code=code, execution_authorized=False)).decode())
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
