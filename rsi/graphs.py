"""00§5.1、03§4.2：普通编排代码。决定训练臂、依赖和顺序，不持有启动、计量或签发权限。

新的训练组合在 KINDS 里登记一个函数即可，无需修改启动器。函数收到原研究的副本，只返回新增
臂和说明。启动器随后由 `launcher.graph_check` 独立复算视图、父链、设备、种子和次数，
并按附加部分自身的工作量查重，不符即拒绝。返回值不能改写原研究。

    def example(code, scope, plan):
        return dict(arms={"名称": dict(task=..., parent=None 或已有臂, recipe=...)}, notes={})
"""

from rsi.schema import digest, require


def tree_grid(code, scope, plan):
    """04§3：同窗、同输入、同种子的 CPU 强树。网格沿用首轮登记，不看网络成绩调整。"""
    from rsi import window_controls

    doc = plan["classes"]["study"]
    task, seeds, ft = scope["task"], doc["seeds"], doc["recipe"]["finetune"]
    require(task == "drop_50" and task in doc["data"]["tasks"] and len(set(seeds)) == len(seeds) >= 3
            and ft["val_fraction"] == .25 and "source" in plan["classes"],
            "04§3：需要已安装 v2 研究的同窗主任务、配对种子及相同训练内留出")
    search = window_controls._search(code, scope["train_ends"])
    search["trials"] = len(search["grid"]) * len(seeds)
    return dict(arms={r["arm"]: dict(task=task, parent=None, recipe=r["recipe"]) for r in search["grid"]},
                notes=dict(tree_search=search))


def paired_tree(code, scope, plan):
    require(plan["classes"]["study"]["recipe"]["finetune"].get("label_fraction", 1) == 1,
            "04§3：并行树要求完整匹配监督行")
    return tree_grid(code, scope, plan)


#: 编排名称 → 函数。名称会写进签名范围，已登记过的名称不改含义。
KINDS = {"paired_tree": paired_tree}


def extend(code, scope, plan, kind):
    require(kind in KINDS, "03§4.2：当前安装没有该编排")
    return KINDS[kind](code, scope, plan)


def attached_tree(goal):
    """回传件的统一读法。受保护包 24 的签名结果用旧字段，仍须能解析和查重。"""
    if "parallel_tree" in goal:
        return goal["parallel_tree"]
    extension = goal.get("extension", {})
    return extension.get("workload") if extension.get("kind") == "paired_tree" else None


def jobs(plan, context, hashes, tasks):
    """03§4.2：原研究在前，附加臂在后。CPU 和 NPU 各自按此顺序领取，互不等待。"""
    result = []

    def add(name, node, seed, parents):
        recipe = plan["pair"][name]
        cpu = recipe.get("estimator") == "lightgbm"
        i = tasks.index(node["task"])
        for j, role in enumerate(("train",) if cpu else ("train", "predict")):
            parent = parents[name, seed] if j else parents[node["parent"], seed] if node["parent"] else None
            job = dict(phase="pwm_train", role=role, arm=name, seed=None if j else seed,
                       backend="cpu" if cpu else "npu", recipe_sha256=None if j else digest(recipe),
                       task_order=[node["task"]], model=parent, view_sha256=hashes[2*i+j])
            result.append(dict(job, fingerprint=digest([context, job])))
            if not j:
                parents[name, seed] = result[-1]["fingerprint"]

    parents = {}
    for group in ("nodes", "attached"):
        nodes = plan["classes"].get(group, {})
        for seed in plan["goal"]["seeds"]:
            for name, node in nodes.items():
                add(name, node, seed, parents)
    return result
