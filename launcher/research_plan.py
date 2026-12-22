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
    require(frozen["schema"] == research.VERSION and frozen["source"] == guard.code_digest(code)
            and frozen["study_sha256"] == digest(doc), "00 §5.3：研究计划或交付版本漂移")
    pair, nodes = research.design(doc)
    # 训练权限仍取自实物核验过的投影。新能力须另经采纳，不能靠改计划开启。
    expected = dict(dataset=scope["dataset"], tasks=list(tasks), split="train", unit="week",
                    granularity="period", history=12, anchors=scope["train_ends"], span=4, available_at=[15])
    require(canonical(doc["data"]) == canonical(expected) and doc["level"] in ("L2", "L3")
            and len(nodes) == 3*len(tasks), "01 §8–9：投影范围、配对任务或证据级别不符")
    goal = dict(scope, seeds=doc["seeds"], labels="train", test_queries=0, promoted=False,
                study_sha256=digest(doc), resources=doc["resources"], **doc["question"])
    classes = dict(recipes={k: digest(v) for k, v in pair.items()}, tasks=list(tasks),
                   parent_family=family, mode=scope["transfer"], nodes=nodes, study=doc)
    return dict(goal=goal, pair=pair, classes=classes)


def check_capabilities(rows):
    """仅在无密钥、无数据、无卡沙箱内执行已安装的算法注册表。"""
    from model.config import parse_recipe
    from launcher.core import canonical as encode

    for task, recipe in rows:
        parsed = parse_recipe(recipe, path=None, tasks=(task,))
        settings = parsed.settings
        spec = settings.spec
        low, high = spec.periods
        if (not settings.staged or not spec.checkpoint_family or spec.inputs != "numeric"
                or not (low <= 12 and (high is None or high >= 12))
                or encode(settings.effective()) != encode(recipe)):
            raise ValueError("03 §5：算法未声明同窗快照能力或生效配置漂移")


def preflight(ctx, box):
    from launcher import transfer_jobs
    from rsi import research
    from rsi.schema import canonical, require
    plan = transfer_jobs.proposal(ctx.paths["code"], ctx.training_scope, ctx.budget)
    if "nodes" not in plan["classes"]:
        return
    rows = [[v["task"], research.placeholder(plan["pair"][k])] for k, v in plan["classes"]["nodes"].items()]
    # 仅传不可执行的规范 JSON。避免把模型、研究者的 Python 或其依赖导入签名进程。
    entry = ("import json,sys; sys.path.insert(0,sys.argv[1]); "
             "from launcher.research_plan import check_capabilities; check_capabilities(json.loads(sys.argv[2]))")
    root = ctx.paths["code"]
    payload = canonical(rows)
    require(len(payload) <= 65536 and not box.devices, "03 §4：配方预检超出隔离边界")
    with tempfile.TemporaryDirectory(dir=ctx.paths["state"]) as tmp:
        req = SimpleNamespace(out=Path(tmp), panels=(), recipe=None, model=None)
        cmd = [sys.executable, "-IB", "-c", entry, str(root), payload.decode()]
        require(box.run(cmd, req, root).returncode == 0, "03 §5：算法隔离预检失败")


def jobs(plan, context, hashes, tasks):
    from rsi.schema import digest, require
    nodes = plan["classes"]["nodes"]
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
    require(len(result) == 2*plan["goal"]["resources"]["trials"], "03 §4：训练次数与任务图不符")
    return result
