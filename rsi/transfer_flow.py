"""00 §5.3、03 §1.1。按签名父链推进一次导出、多路微调和各路无标签推理。

只提出请求和核对返回结果。执行端负责去重、额度、验签及继承链检查。没有独立的真实
执行端时不能把此接口接到业务数据，合成验收只使用一次性的开发启动器。
"""
import fcntl
import os

from rsi import artifact_check, guard, handoff, native, transfer
from rsi.recorded import valid_hash
from rsi.schema import digest, fields, file_hash, identifier, number, plain, read, require


def _plan(code, spec):
    fields(spec, "task seed export targets" + (" predict_primary" if "predict_primary" in spec else ""))
    primary = spec.get("predict_primary", False)
    require(type(primary) is bool, "03 §5：主任务推理开关只接受布尔值")
    task, seed = identifier(spec["task"]), number(spec["seed"], integer=True)
    source = guard.code_digest(code)
    recipe = spec["export"]
    require(isinstance(recipe.get("algorithm"), dict)
            and recipe.get("checkpoint") == dict(export=True) and recipe["checkpoint"]["export"] is True,
            "00 §5.3：上游必须导出同窗 NEXT 主干")
    parent, = native.resolve(code, task, [recipe], source=source)
    require(parent["pretrain"]["enabled"] is True and parent["finetune"]["initialization"] == "pretrained",
            "03 §5：导出端必须真的预训练")
    require(isinstance(spec["targets"], dict) and (spec["targets"] or primary), "04 §4：缺少接收任务或主任务推理")
    trials = set()
    for name, target in spec["targets"].items():
        identifier(name)
        fields(target, "task finetune")
        recipient = identifier(target["task"])
        ft = target["finetune"]
        require(isinstance(ft, dict) and "initialization" not in ft, "03 §5：接收任务不得覆盖初始化")
        # 先核对生效参数和重复接收方。这是结构预检，未绑定回执的临时输入绝不写入请求。
        check = dict(algorithm=recipe["algorithm"], model=parent["model"],
                     finetune=dict(ft, initialization="checkpoint"),
                     checkpoint=dict(source_sha256=digest(parent), source_task=task, recipient=recipient))
        effective, = native.resolve(code, recipient, [check], source=source)
        identity = digest([recipient, effective])
        require(identity not in trials, "03 §4.2：同任务同生效配置不能换名重训")
        trials.add(identity)
    plan = dict(schema="native-checkpoint-flow-v1", source=source, task=task, seed=seed,
                recipe_sha256=digest(recipe), targets=spec["targets"], execution_authorized=False)
    if primary:
        # 不改变原计划的摘要，不给旧请求追加推理。仅限执行端另行具备推理权限时使用。
        plan.update(schema="native-checkpoint-flow-v2", predict_primary=True)
    return plan


def _forecast(folder, log):
    """01 §8。仅核对无标签挂载及已验签产物的元数据，不读取预测向量。"""
    attachments = log["artifacts"]
    require(set(attachments) == {"predict_report.json", "result_0.csv"}
            and valid_hash(attachments["result_0.csv"])
            and file_hash(folder / "predict_report.json") == attachments["predict_report.json"],
            "03 §1.1：推理报告与已核验的产物清单不符")
    report = read(folder / "predict_report.json")
    mounts = log["mounts"]
    require(len(mounts) == 2, "01 §8：推理只挂特征和当前任务应评清单")
    view = dict(panel=report["panel"], view_sha256=valid_hash(report["view_sha256"]),
                feature_end=number(mounts[0]["cutoff"], integer=True))
    require(mounts == artifact_check._mounts([view], log["task"], "inference")
            and report["task"] == log["task"] and report["result_file"] == "result_0.csv"
            and number(report["n_users"], integer=True) > 0 and number(report["users_per_second"]) > 0,
            "01 §8、03 §1.1：推理视图、主任务或应评清单不符")


def _verify(folder, log, request, recipe_file, parent):
    """执行服务已验签后，宿主复核角色、文件、继承和用量。没有密钥，不作签名判定。"""
    require(log.get("signature") and digest(read(folder / "access_log.json")) == digest(log)
            and log["task"] == request["task"] and log["role"] == request["role"]
            and log["seed"] == request["seed"] and log["recipe_sha256"] == (
                file_hash(recipe_file) if recipe_file else None),
            "03 §1.1：执行结果与请求或封存文件不一致")
    expected, chain = [], []
    if parent:
        expected = [dict(run_id=parent["run_id"], record_sha256=digest(parent), artifacts=parent["artifacts"])]
        chain = [dict(run_id=parent["run_id"], mounts=parent["mounts"]), *parent["inherited"]]
        require(log["code_sha256"] == parent["code_sha256"] and log["env_id"] == parent["env_id"],
                "03 §1.1：跨版本或跨环境继承")
    require(log["parents"] == expected and digest(chain) == digest(log["inherited"]),
            "03 §1.1：上游快照、微调或推理父链不符")
    require(type(log["exit_code"]) is int, "03 §4.2：执行尚未结算")
    if log["exit_code"] == 0 and request["role"] == "predict":
        _forecast(folder, log)
    if log["exit_code"] == 0 and request["role"] == "train":
        report = read(folder / "train_report.json")
        artifact_check.check_usage(report)
        if request.get("tree_control"):
            require(parent is None and not request.get("random_init") and log["devices"] == 0
                    and report.get("estimator") == "lightgbm" and read(recipe_file)["estimator"] == "lightgbm",
                    "04§3：树对照不得用于网络、继承权重或使用加速卡")
        require(report["task"] == request["task"] and report["seed"] == request["seed"]
                and bool(report.get("pretraining")) is (parent is None and not request.get("random_init", False)
                                                         and not request.get("tree_control", False)),
                "01 §8、03 §5：训练阶段或任务不符")
        if parent:
            checkpoint = report["pipeline"]["transfer"]
            require(checkpoint["upstream"]["source_sha256"] == request["source_sha256"]
                    and checkpoint["initialized"] == ["readout", "head"]
                    and any(u["use"] == "inherited" for u in report["data_usage"]),
                    "01 §9：微调未绑定上游使用记录或未重置任务读出")


def advance(code, spec, work, exchange):
    """单次处理所有就绪节点。exchange 仅由执行集成提供，返回已核验目录和记录或 None。

    第三个参数区分首次提交和查询。恢复只允许查询同一请求，不能重试已失败或去向不明的任务。
    上游进入终态前不下发微调。微调之间互不等待，推理必须引用本路的微调产物。
    任一路失败就停止新派发。还有在途请求时继续返回 waiting，全部核清后再返回 failed。
    """
    work, code = plain(work), plain(code)
    guard.disjoint(code, work)
    guard.disjoint(guard.SOURCE, work)
    work.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd = os.open(work, os.O_RDONLY | os.O_DIRECTORY)
    try:
        # 03 §4.2。一次推进只有一个写入者，避免两个进程都观察到尚未登记。
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _advance(code, spec, work, exchange)
    finally:
        os.close(fd)


def _issued(work, plan):
    """先确认已发请求和父结果还在，不能把丢失请求当成一次新的训练机会。"""
    parents = {"export": None}
    if plan.get("predict_primary"):
        parents["primary-predict"] = "export"
    for key in plan["targets"]:
        parents["sft-" + key] = "export"
        parents["predict-" + key] = "sft-" + key
    issued = set()
    for name, parent in parents.items():
        path = plain(work / name)
        if path.exists():
            require(plain(path / "request.json").is_file(), "03 §4.2：恢复时缺少原始执行请求")
            if parent:
                require(parent in issued and plain(work / parent / "result.json").is_file(),
                        "03 §4.2：下游执行请求缺少父结果")
            issued.add(name)
    return issued


def _advance(code, spec, work, exchange):
    require(not any(work.iterdir()) or plain(work / "plan.json").is_file(),
            "03 §4.2：恢复时缺少原始下游计划")
    plan = _plan(code, spec)
    handoff._publish(work / "plan.json", plan)
    issued = _issued(work, plan)
    completed, waiting, failed = {}, [], []

    def visit(name, task, recipe, prior=None):
        role = "train" if recipe is not None else "predict"
        parent_dir, parent = prior if prior else (None, None)
        path = plain(work / name)
        request = dict(plan_sha256=digest(plan), name=name, role=role, task=task,
                       seed=plan["seed"] if recipe else None, parent=digest(parent) if parent else None,
                       source_sha256=file_hash(parent_dir / "access_log.json") if parent_dir else None,
                       recipe_sha256=digest(recipe) if recipe else None, execution_authorized=False)
        config = path / "recipe.json" if recipe else None
        output = plain(path / "result.json")
        pending = plain(path / "request.json")
        fresh = name not in issued
        require(pending.exists() == (name in issued) and not (fresh and output.exists()),
                "03 §4.2：推进过程中请求记录发生变化")
        handoff._publish(pending, request)
        if config:
            handoff._publish(config, recipe)
        require(guard.code_digest(code) == plan["source"], "00 §5.1：目标版本在交接前变化")
        result = exchange(request, config, fresh, parent_dir)
        if result is None:
            require(not output.exists(), "03 §4.2：已核验执行记录丢失")
            waiting.append(name)
            return None
        folder, log = result
        folder = plain(folder)
        require(not config or digest(read(config)) == request["recipe_sha256"],
                "03 §5.1：实际提交的配方与登记不符")
        _verify(folder, log, request, config, parent)
        summary = dict(request_sha256=digest(request), receipt=digest(log), exit_code=log["exit_code"],
                       run_id=log["run_id"], card_hours=number(log["card_hours"]))
        handoff._publish(output, summary)
        if log["exit_code"]:
            failed.append(name)
            return None
        completed[name] = summary
        return folder, log

    upstream = visit("export", spec["task"], spec["export"])
    if upstream:
        if spec["targets"]:
            bound = transfer.downstream(upstream[0], spec["targets"], code=code)
        else:
            record, _, source = transfer.exported(upstream[0])
            bound = dict(parent=record["run_id"], source_sha256=source, seed=record["seed"], recipients={},
                         execution_authorized=False)
        handoff._publish(work / "dependencies.json", bound)
        # 03 §4.2。先查完所有已发请求再下发。按名称边查边发会漏掉排在失败分支
        # 后面的在途结算，也可能在读到失败前给前面的成功分支多发一次推理。
        ready = {}
        for replay in (True, False):
            # 导出训练本身已完成主任务微调。主任务推理读取它的最终模型，不能再跑一遍微调，
            # 也不能拿尚未接触主任务监督的 backbone.safetensors 做预测。
            if plan.get("predict_primary") and (replay or not failed) and ("primary-predict" in issued) == replay:
                visit("primary-predict", plan["task"], None, upstream)
            for name, target in sorted(bound["recipients"].items()):
                if failed and not replay:
                    break
                fine, predict = "sft-" + name, "predict-" + name
                if (fine in issued) == replay:
                    ready[name] = visit(fine, target["task"], target["recipe"], upstream)
                if ready.get(name) and (predict in issued) == replay:
                    visit(predict, target["task"], None, ready[name])
    require(guard.code_digest(code) == plan["source"], "00 §5.1：处理期间目标版本变化")
    return dict(state="waiting" if waiting else "failed" if failed else "complete",
                completed=completed, failed=failed, waiting=waiting,
                registrable=False, promoted=False, execution_authorized=False)
