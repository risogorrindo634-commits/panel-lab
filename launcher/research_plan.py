"""负责人发起的开发分支。00 §5.3、03 §4.2：只对既有训练投影开放配对研究。"""
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace



def bind(code, scope, frozen, family, tasks):
    """执行端从安装包复算。研究声明不能指定数据路径、设备、签名或定案权限。"""
    from rsi import guard, research
    from rsi.schema import canonical, digest, fields, require
    fields(frozen, "schema study source study_sha256")
    doc = frozen["study"]
    require(frozen["schema"] == doc["schema"] and frozen["schema"] in (research.VERSION, research.V2) and frozen["source"] == guard.code_digest(code)
            and frozen["study_sha256"] == digest(doc), "00 §5.3：研究计划或交付版本漂移")
    pair, nodes = research.design(doc)
    if scope.get("continuation", {}).get("schema") == "research-request-v2":
        research.check_budget_axis(doc)
    # 训练权限仍取自实物核验过的投影。新能力须另经采纳，不能靠改计划开启。
    selected = doc["data"]["tasks"]
    require(set(selected) <= set(tasks) and (doc["schema"] == research.V2 or selected == list(tasks)),
            "01 §8：任务不在已验投影内")
    expected = dict(dataset=scope["dataset"], tasks=selected, split="train", unit="week",
                    granularity="period", history=12, anchors=scope["train_ends"], span=4, available_at=[scope["train_ends"][0] + 4])
    require(canonical(doc["data"]) == canonical(expected) and doc["level"] in ("L2", "L3")
            and len(nodes)*len(doc["seeds"]) == doc["resources"]["trials"], "01 §8–9：投影范围、配对任务或证据级别不符")
    goal = dict(scope, seeds=doc["seeds"], labels="train", test_queries=0, promoted=False,
                study_sha256=digest(doc), resources=doc["resources"], **doc["question"])
    classes = dict(recipes={k: digest(v) for k, v in pair.items()}, tasks=list(tasks),
                   parent_family=family, mode=scope["transfer"], nodes=nodes, study=doc)
    if doc["schema"] == research.V2:
        classes.update(source=frozen["source"], registration=doc["registration"])
    return dict(goal=goal, pair=pair, classes=classes)


def check_capabilities(rows, axes=()):
    """仅在无密钥、无数据、无卡沙箱内执行已安装的算法注册表。"""
    from model.config import parse_recipe
    from launcher.core import canonical as encode

    for task, recipe in rows:
        parsed = parse_recipe(recipe, path=None, tasks=(task,))
        settings = parsed.settings
        spec = settings.spec
        spec.check_history(settings, 12)
        if (not set(axes) <= set(spec.search_axes) or not settings.staged or not spec.checkpoint_family or spec.inputs != "numeric"
                or encode(settings.effective()) != encode(recipe)):
            raise ValueError("03 §5：算法未声明同窗快照能力或生效配置漂移")


def preflight(ctx, box):
    from launcher import transfer_jobs
    from rsi import research
    from rsi.schema import canonical, require
    plan = transfer_jobs.proposal(ctx.paths["code"], ctx.training_scope, ctx.budget)
    if "incumbent_reference" in plan["goal"]:
        entry = ("import json,sys; sys.path.insert(0,sys.argv[1]); "
                 "from model.config import parse_recipe; "
                 "parse_recipe(json.loads(sys.argv[2]), path=None, tasks=('drop_50',))")
        _probe(ctx, box, entry, canonical(plan["pair"]["joint_E"]))
        return
    if "tree_search" in plan["classes"]:
        # 04§3：不在验签进程导入 LightGBM，也不把树当成可迁移网络。
        rows = [[plan["goal"]["task"], recipe] for recipe in plan["pair"].values()]
        entry = ("import json,sys; sys.path.insert(0,sys.argv[1]); "
                 "from launcher.tree_reference import capabilities; capabilities(json.loads(sys.argv[2]))")
        _probe(ctx, box, entry, canonical(rows))
        return
    if "nodes" not in plan["classes"]:
        return
    rows = [[v["task"], research.placeholder(plan["pair"][k])] for k, v in plan["classes"]["nodes"].items()]
    study = plan["classes"]["study"]
    rows.extend([task, recipe] for task in study["data"]["tasks"] for recipe in research.search_recipes(study))
    # 仅传不可执行的规范 JSON。避免把模型、研究者的 Python 或其依赖导入签名进程。
    entry = ("import json,sys; sys.path.insert(0,sys.argv[1]); "
             "from launcher.research_plan import check_capabilities; check_capabilities(*json.loads(sys.argv[2]))")
    for start in range(0, len(rows), 24):
        _probe(ctx, box, entry, canonical([rows[start:start+24], list(study["search"])]))


def _probe(ctx, box, entry, payload):
    from rsi.schema import require
    root = ctx.paths["code"]
    require(not box.devices, "03 §4：配方预检超出隔离边界")
    with tempfile.TemporaryDirectory(dir=ctx.paths["state"]) as tmp:
        req = SimpleNamespace(out=Path(tmp), panels=(), recipe=None, model=None)
        require(len(payload) <= 65536, "03 §4：单批配方过长")
        cmd = [sys.executable, "-IB", "-c", entry, str(root), payload.decode()]
        require(box.run(cmd, req, root).returncode == 0, "03 §5：算法隔离预检失败")


def jobs(plan, context, hashes, tasks):
    from rsi.schema import require
    result = paired_jobs(plan, context, hashes, tasks, plan["classes"]["nodes"])
    require(len(result) == 2*plan["goal"]["resources"]["trials"], "03 §4：训练次数与任务图不符")
    return result


def paired_jobs(plan, context, hashes, tasks, nodes):
    """03§1.1：每个种子独立训练，推理只引用本次训练。"""
    from rsi.schema import digest
    result = []
    for seed in plan["goal"]["seeds"]:
        parents = {}
        for name, node in nodes.items():
            task = node["task"]
            i = tasks.index(task)
            for j, role in enumerate(("train", "predict")):
                parent = parents[name] if j else parents[node["parent"]] if node["parent"] else None
                job = dict(phase="pwm_train", role=role, arm=name, seed=None if j else seed, backend="npu",
                           recipe_sha256=None if j else digest(plan["pair"][name]), task_order=[task],
                           model=parent, view_sha256=hashes[2*i+j])
                result.append(dict(job, fingerprint=digest([context, job])))
                if not j:
                    parents[name] = result[-1]["fingerprint"]
    return result


def measurements(ctx, job, log, plan):
    """03 §1.1、04 §4。仅投影已验签的末轮报告，不向研究端交付预测、用户或权重。"""
    from rsi.schema import digest, file_hash, read, require
    from rsi.recorded import bounded

    root = ctx.paths["state"]/"outputs"/job["fingerprint"]
    path = root/"train_report.json"
    require(file_hash(path) == log["artifacts"][path.name], "03 §1.1：训练报告漂移")
    report = read(path)
    expected = plan["pair"][job["arm"]]
    if job["model"]:
        parent = ctx.paths["state"]/"outputs"/job["model"]/"access_log.json"
        expected = dict(expected, checkpoint=dict(expected["checkpoint"], source_sha256=file_hash(parent)))
    pre = report.get("pretraining")
    ft = expected["finetune"]
    metrics = report["metrics"]
    last = report["epochs"][-1]
    require(digest(report["pipeline"]["effective"]) == digest(expected)
            and digest(report["pipeline"]["recipe"]) == digest(expected)
            and report["seed"] == job["seed"] and report["task"] == job["task_order"][0]
            and report["val_split"]["fraction"] == ft["val_fraction"]
            and len(report["epochs"]) == last["epoch"] == ft["epochs"]
            and all(metrics[k] == last[k] for k in ("val_auc", "val_ap", "n_train", "n_val"))
            and bool(pre) == expected["pretrain"]["enabled"]
            and (not pre or (len(pre["epochs"]) == expected["pretrain"]["epochs"]
                             and pre["cutoff"] == plan["goal"]["train_ends"][0])),
            "04 §4：执行阶段、时点、末轮或生效配方偏离预登记")
    n = metrics["n_train"]
    # 设备身份只从实际执行节点签名的回执取得。调度 CPU 的设备信息不能证明同卡。
    device = None
    if report["device"].split(":")[0] == "npu":
        from launcher import dispatch
        worker = dispatch._message(ctx, "hardware-"+job["fingerprint"])
        require(worker and worker["receipt"] == digest(log) and isinstance(worker["device"],str) and worker["device"].strip()
                and worker["env"] == log["env_id"], "03 §4：缺工作节点设备或回执不匹配")
        device = worker["device"]
    return dict(device=device, parent=job["model"], seed=job["seed"], arm=job["arm"], anchor=plan["goal"]["train_ends"][0],
                validation=report["val_split"]["sha256"],
                population=report.get("supervised_subset", report["anchors"][0])["sha256"],
                val_auc=bounded(metrics["val_auc"]), val_ap=bounded(metrics["val_ap"]),
                behavior=pre.get("holdout") if pre else None,
                parameters=report["model"]["n_params"], peak_bytes=report["memory"]["peak_bytes"],
                users=n, steps=sum(e["updates"] for e in pre["epochs"]) if pre else 0,
                supervised_steps=sum(e["observed_steps"] for e in report["epochs"]),
                epochs=len(report["epochs"]), training=report["anchors"][0]["sha256"],
                signals=pre.get("signals") if pre else None,
                pretrain_seconds=sum(e["seconds"] for e in pre["epochs"]) if pre else 0,
                finetune_seconds=sum(e["seconds"] for e in report["epochs"]),
                seconds=report["timing"]["train_loop_seconds"],
                slots=report["memory"]["pwm"]["tokens_per_period"])
