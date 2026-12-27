"""00§5.1、03§4.2：编排由普通代码给出，受保护核验器独立拒绝违规任务图。"""
import ast
from copy import deepcopy
from pathlib import Path

import pytest

from launcher import core, device_pool, graph_check, pwm_training, training_scope, transfer_jobs
from rsi import graphs
from rsi.schema import Blocked, digest, read
from test_yambda_transfer import prepare, ROOT


def _seal(job, context="c", **patch):
    """攻击者总能把指纹算对，因此反例都重新封指纹，确保是内容检查在拒绝。"""
    job = {k: v for k, v in dict(job, **patch).items() if k != "fingerprint"}
    return dict(job, fingerprint=digest([context, job]))


@pytest.fixture(scope="module")
def paired(tmp_path_factory):
    """真实冻结配方生成的网络加强树计划。只用合成投影，模块内共用只读结果。"""
    ctx, _ = prepare(tmp_path_factory.mktemp("graph"))
    scope = transfer_jobs.extended(ROOT, ctx.training_scope, "paired_tree")
    plan = pwm_training.proposal(ROOT, scope=scope)
    hashes = [digest(i) for i in range(2*len(transfer_jobs.TASKS))]
    return ctx, scope, plan, hashes


def _check(plan, jobs, hashes):
    return graph_check.check(plan, jobs, "c", hashes, transfer_jobs.TASKS)


def test_valid_graph_is_accepted(paired):
    _, _, plan, hashes = paired
    jobs = graphs.jobs(plan, "c", hashes, transfer_jobs.TASKS)
    assert _check(plan, jobs, hashes) is jobs
    trials, predictions = graph_check.counts(jobs)
    assert trials == predictions + 24 and predictions == plan["goal"]["resources"]["trials"]
    # 只要父项仍在前面，普通代码可以自由调整顺序。
    tree = [j for j in jobs if j["backend"] == "cpu"]
    _check(plan, tree + [j for j in jobs if j["backend"] == "npu"], hashes)


def _attacks(plan, jobs, hashes):
    train = next(j for j in jobs if j["role"] == "train" and j["backend"] == "npu" and not j["model"])
    predict = next(j for j in jobs if j["role"] == "predict")
    child = next(j for j in jobs if j["role"] == "train" and j["model"])
    tree = next(j for j in jobs if j["backend"] == "cpu")
    other = next(j for j in jobs if j["role"] == "train" and j["arm"] == train["arm"] and j["seed"] != train["seed"])
    label_view = hashes[2*transfer_jobs.TASKS.index(predict["task_order"][0])]

    def swap(old, **patch):
        return [_seal(j, **patch) if j is old else j for j in jobs]

    return {
        "推理挂标签": swap(predict, view_sha256=label_view),
        "未登记的投影": swap(train, view_sha256="0"*64),
        "跨任务投影": swap(train, task_order=[next(t for t in transfer_jobs.TASKS if t not in train["task_order"])]),
        "推理冒充另一臂": swap(predict, arm=child["arm"]),
        "树占用加速卡": swap(tree, backend="npu"),
        "网络改到处理器": swap(train, backend="cpu"),
        "树接收网络权重": swap(tree, model=train["fingerprint"]),
        "子任务丢弃父项": swap(child, model=None),
        "跨种子父项": swap(child, model=other["fingerprint"]),
        "未知父项": swap(child, model="0"*64),
        "配方漂移": swap(train, recipe_sha256="0"*64),
        "额外种子": swap(tree, seed=999),
        "布尔种子": swap(tree, seed=True),
        "未知角色": swap(tree, role="evaluate"),
        "未登记臂": swap(tree, arm="extra"),
        "夹带字段": swap(tree, command="x"),
        "指纹未重算": [dict(j, seed=998) if j is tree else j for j in jobs],
        "重复训练": [*jobs, tree],
        "漏掉一次训练": [j for j in jobs if j is not tree],
        "漏掉一次推理": [j for j in jobs if j is not predict],
        "重复推理": [*jobs, _seal(predict)],
        "子任务先于父项": sorted(jobs, key=lambda j: j["model"] is None),
        "空图": [],
    }


@pytest.mark.parametrize("name", [
    "推理挂标签", "未登记的投影", "跨任务投影", "推理冒充另一臂", "树占用加速卡", "网络改到处理器", "树接收网络权重",
    "子任务丢弃父项", "跨种子父项", "未知父项", "配方漂移", "额外种子", "布尔种子", "未知角色", "未登记臂", "夹带字段",
    "指纹未重算", "重复训练", "漏掉一次训练", "漏掉一次推理", "重复推理", "子任务先于父项", "空图"])
def test_rejects_illegal_graph(paired, name):
    _, _, plan, hashes = paired
    attacks = _attacks(plan, graphs.jobs(plan, "c", hashes, transfer_jobs.TASKS), hashes)
    with pytest.raises(Blocked):
        _check(plan, attacks[name], hashes)


def test_attack_list_is_complete(paired):
    _, _, plan, hashes = paired
    marks = test_rejects_illegal_graph.pytestmark[0].args[1]
    assert set(marks) == set(_attacks(plan, graphs.jobs(plan, "c", hashes, transfer_jobs.TASKS), hashes))


@pytest.mark.parametrize("patch", [
    dict(goal=dict(labels="test")), dict(goal=dict(test_queries=1)), dict(goal=dict(promoted=True)),
    dict(goal=dict(seeds=[1, 1, 2])),
])
def test_rejects_goal_outside_training(paired, patch):
    _, _, plan, hashes = paired
    bad = dict(plan, goal=dict(plan["goal"], **patch["goal"]))
    with pytest.raises(Blocked):
        _check(bad, graphs.jobs(bad, "c", hashes, transfer_jobs.TASKS), hashes)


@pytest.fixture(scope="module")
def base(paired):
    ctx, *_ = paired
    return pwm_training.proposal(ROOT, scope=ctx.training_scope)


def _tree(base):
    return dict(estimator="lightgbm", val_fraction=base["classes"]["study"]["recipe"]["finetune"]["val_fraction"])


@pytest.mark.parametrize("case", ["empty", "overwrite", "notes_nodes", "notes_study", "task", "tree_parent",
                                  "tree_fraction", "tree_as_parent", "unknown_parent", "network_fraction",
                                  "undeclared_source", "extra_field"])
def test_attachment_cannot_rewrite_registration(base, case):
    """普通代码只能新增训练臂，不能覆盖原配方、节点或研究声明，也不能改变留出口径。"""
    task = base["goal"]["task"]
    parent = next(k for k, v in base["classes"]["nodes"].items() if v["parent"] is None)
    net = next(deepcopy(r) for k, r in base["pair"].items() if "source_task" not in r.get("checkpoint", {}))
    arm = dict(task=task, parent=None, recipe=_tree(base))
    child = dict(task=task, parent="extra", recipe=dict(net, checkpoint=dict(source_task=task, recipient=task)))
    network = dict(task=task, parent=None, recipe=net)
    addition = dict(arms=dict(extra=arm), notes={})
    graph_check.merge(base, addition)
    bad = dict(
        empty=dict(arms={}, notes={}), overwrite=dict(arms={parent: arm}, notes={}),
        notes_nodes=dict(arms=dict(extra=arm), notes=dict(nodes={})),
        notes_study=dict(arms=dict(extra=arm), notes=dict(study={})),
        task=dict(arms=dict(extra=dict(arm, task="unknown")), notes={}),
        tree_parent=dict(arms=dict(extra=dict(arm, parent=parent)), notes={}),
        tree_fraction=dict(arms=dict(extra=dict(arm, recipe=dict(_tree(base), val_fraction=.5))), notes={}),
        tree_as_parent=dict(arms=dict(extra=arm, child=child), notes={}),
        unknown_parent=dict(arms=dict(child=dict(child, parent="missing")), notes={}),
        network_fraction=dict(arms=dict(extra=dict(network, recipe=dict(net, finetune=dict(net["finetune"], val_fraction=.1)))),
                              notes={}),
        undeclared_source=dict(arms=dict(extra=dict(network, recipe=child["recipe"])), notes={}),
        extra_field=dict(addition, seeds=[1]),
    )[case]
    before = digest(base)
    with pytest.raises(Blocked):
        graph_check.merge(base, bad)
    assert digest(base) == before


def _nets(base):
    """原研究里的一个来源臂，和由它提供快照的一个下游臂。"""
    nodes, pair = base["classes"]["nodes"], base["pair"]
    source = next(k for k, v in nodes.items() if v["parent"] is None and pair[k]["checkpoint"].get("export"))
    return source, next(k for k, v in nodes.items() if v["parent"] == source)


def _copy(base, name, **patch):
    node = base["classes"]["nodes"][name]
    return dict(dict(task=node["task"], parent=node["parent"], recipe=deepcopy(base["pair"][name])), **patch)


@pytest.mark.parametrize("case", ["child", "source", "source_not_exported", "recipe_name", "attached_twice", "chain", "tree"])
def test_same_training_under_another_name_is_rejected(base, case):
    """03§4.2：主臂与附加臂合并查重。任务、配方、父训练都相同，只换名称就是重复训练。"""
    source, child = _nets(base)
    silent = _copy(base, source)
    silent["recipe"]["checkpoint"]["export"] = False
    slow = _copy(base, child)
    slow["recipe"]["finetune"]["lr"] /= 2
    # 先改名复制来源臂，再让下游接到复制品上，不能借此得到新的父训练。
    chain = dict(renamed=_copy(base, source), again=_copy(base, child, parent="renamed"))
    tree = dict(task=base["goal"]["task"], parent=None, recipe=_tree(base))
    arms = dict(child=dict(x=_copy(base, child)), source=dict(x=_copy(base, source)),
                source_not_exported=dict(x=silent),
                recipe_name=dict(x=dict(slow, recipe=dict(slow["recipe"], name="甲")),
                                 y=dict(slow, recipe=dict(slow["recipe"], name="乙"))),
                attached_twice=dict(x=slow, y=deepcopy(slow)), chain=chain, tree=dict(x=tree, y=deepcopy(tree)))[case]
    with pytest.raises(Blocked, match="仅名称不同的重复训练"):
        graph_check.merge(base, dict(arms=arms, notes={}))


def test_distinct_controls_are_kept(base):
    """配方不同、父训练不同、任务不同或训练后端不同，都是合法的独立对照。"""
    source, child = _nets(base)
    other = _copy(base, source)
    other["recipe"]["pretrain"]["lr"] /= 2                       # 换一种预训练得到的新来源
    slow = _copy(base, child)
    slow["recipe"]["finetune"]["lr"] /= 2
    arms = dict(new_source=other, same_recipe_new_parent=_copy(base, child, parent="new_source"), slow=slow,
                tree=dict(task=base["goal"]["task"], parent=None, recipe=_tree(base)))
    plan = graph_check.merge(base, dict(arms=arms, notes=dict(purpose="异构对照")))
    known = graph_check.identities(plan)
    assert len(known) == len(base["pair"]) + 4 and plan["classes"]["purpose"] == "异构对照"
    assert plan["pair"]["same_recipe_new_parent"] == base["pair"][child]
    # 同一配对的每个种子各训练一次，整图照常通过。
    hashes = [digest(i) for i in range(2*len(transfer_jobs.TASKS))]
    jobs = _check(plan, graphs.jobs(plan, "c", hashes, transfer_jobs.TASKS), hashes)
    seeds = plan["goal"]["seeds"]
    for name in arms:
        assert sorted(j["seed"] for j in jobs if j["arm"] == name and j["role"] == "train") == sorted(seeds)


def test_duplicate_is_caught_even_without_merge(paired):
    """绕过 merge 手工拼出的计划，在整图核验和工作量计算时同样被拒。"""
    _, _, plan, hashes = paired
    bad = deepcopy(plan)
    _, child = _nets(bad)
    bad["pair"]["alias"] = deepcopy(bad["pair"][child])
    bad["classes"]["attached"]["alias"] = {k: bad["classes"]["nodes"][child][k] for k in ("task", "parent")}
    with pytest.raises(Blocked, match="重复训练"):
        _check(bad, graphs.jobs(bad, "c", hashes, transfer_jobs.TASKS), hashes)
    for attached in (False, True):
        with pytest.raises(Blocked, match="重复训练"):
            device_pool.workload(bad, attached=attached)
    bad["classes"]["nodes"][child]["parent"] = child
    with pytest.raises(Blocked, match="循环依赖"):
        graph_check.identities(bad)


def test_notes_never_override_registration(base):
    """04§4：已登记字段和内核保留字段都不能由说明改写。mode 曾因集合求交写错而漏过。"""
    arms = dict(extra=dict(task=base["goal"]["task"], parent=None, recipe=_tree(base)))
    assert "mode" in base["classes"]
    for key in sorted(graph_check.RESERVED | set(base["classes"])):
        with pytest.raises(Blocked, match="改写原登记"):
            graph_check.merge(base, dict(arms=arms, notes={key: base["classes"].get(key)}))
    # 研究额外登记的字段同样受保护，不依赖保留名单。
    more = dict(base, classes=dict(base["classes"], custom=1))
    with pytest.raises(Blocked, match="改写原登记"):
        graph_check.merge(more, dict(arms=arms, notes=dict(custom=2)))
    merged = graph_check.merge(base, dict(arms=arms, notes=dict(custom=2)))["classes"]
    assert merged["custom"] == 2 and all(merged[k] == v for k, v in base["classes"].items() if k != "recipes")
    assert merged["recipes"].items() >= base["classes"]["recipes"].items()


def test_workload_identity_matches_protected_24(paired, base):
    """03§4.2：查重只增加拒绝条件，不改历史工作量摘要。这里按受保护包 24 的算法另算一遍。

    摘要一变，旧账本就认不出已完成的批次，会把同样的训练再跑一次。
    """
    import hashlib

    def legacy(configs, package, goal):
        code = {}
        for path in [ROOT/"train.py", *sorted((ROOT/package).rglob("*.py"))]:
            tree = ast.parse(path.read_bytes())
            for node in ast.walk(tree):
                if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) \
                        and ast.get_docstring(node, clean=False) is not None:
                    node.body.pop(0)
            code[path.relative_to(ROOT).as_posix()] = hashlib.sha256(ast.dump(tree).encode()).hexdigest()
        return core.record_digest([code, sorted(configs), sorted(goal["seeds"]), goal["inputs_sha256"]])

    _, scope, plan, _ = paired
    pair, nodes = base["pair"], base["classes"]["nodes"]
    network = legacy([core.record_digest([n["task"], pair[k], pair.get(n["parent"])]) for k, n in nodes.items()],
                     "model", base["goal"])
    trees = legacy([core.record_digest({k: v for k, v in plan["pair"][name].items() if k != "name"})
                    for name in plan["classes"]["attached"]], "gbdt", base["goal"])
    assert device_pool.workload(base) == device_pool.workload(plan) == network
    assert device_pool.workload(plan, attached=True) == scope["extension"]["workload"] == trees


def _heterogeneous(code, scope, plan):
    """回放 PR #272 的同类需求：同一张图里追加 CPU 对照，再加一条有依赖的网络训练链。"""
    study = plan["classes"]["study"]
    first, second = study["data"]["tasks"][:2]
    source = next(k for k, v in plan["classes"]["nodes"].items()
                  if v["parent"] is None and v["task"] == first and plan["pair"][k].get("checkpoint", {}).get("export"))
    child = next(plan["pair"][k] for k, v in plan["classes"]["nodes"].items()
                 if v["parent"] == source and v["task"] == second)
    recipe = deepcopy(child)
    recipe["finetune"]["lr"] = recipe["finetune"]["lr"]/2
    tree = graphs.tree_grid(code, scope, plan)["arms"]
    name = sorted(tree)[0]
    return dict(arms={name: tree[name], "slow_child": dict(task=second, parent=source, recipe=recipe)}, notes={})


def test_new_orchestration_needs_only_ordinary_code(paired, monkeypatch, tmp_path):
    """PR #272 回放：只登记一个普通函数，内核即可构图、签收身份、限额并区分设备。"""
    from tools import merge_scope

    monkeypatch.setitem(graphs.KINDS, "mixed_chain", _heterogeneous)
    ctx, _, _, _ = paired
    # 04 §4。跨任务父链用原三任务版本复验，独立于当前只检验主任务的起始研究。
    frozen = read(ROOT/"recipes/transfer/next/finetune/research_next_history_aux_lr3e-5_ba500785e6.json")
    monkeypatch.setattr(transfer_jobs, "_recipe", lambda code: frozen)
    # 冻结研究须预留网络附加训练的卡时。上限来自研究登记，编排代码不能自行提高。
    scope = transfer_jobs.extended(ROOT, ctx.training_scope, "mixed_chain")
    plan = pwm_training.proposal(ROOT, scope=scope)
    with pytest.raises(core.LaunchError, match="超过登记预算"):
        device_pool.job_hours(plan, plan["goal"]["resources"]["seconds"])
    base_hours = device_pool.job_hours(pwm_training.proposal(ROOT, scope=ctx.training_scope), 600)
    assert device_pool.job_hours(plan, 600) == pytest.approx(
        base_hours + 2*len(plan["goal"]["seeds"])*601/3600)
    root = ctx.paths["views"].parent
    graph = pwm_training.build(code=ROOT, views=ctx.paths["views"], extension=scope["extension"],
                               evidence=read(root/"evidence.json"), catalog=read(root/"catalog.json"),
                               round_id="mixed", max_card_hours=device_pool.job_hours(plan, 600))
    seeds = len(plan["goal"]["seeds"])
    extra = [j for j in graph["jobs"] if j["arm"] in plan["classes"]["attached"]]
    assert sorted((j["backend"], j["role"]) for j in extra) == sorted(
        [("cpu", "train"), ("npu", "train"), ("npu", "predict")]*seeds)
    trained = {j["fingerprint"]: j for j in graph["jobs"] if j["role"] == "train"}
    for job in extra:
        if job["arm"] == "slow_child" and job["role"] == "train":
            assert trained[job["model"]]["seed"] == job["seed"]
    assert training_scope.public(scope) and frozen["study_sha256"]
    # 同类改动现在只涉及以下文件，按现行规则自动合入，也不改变任何冻结配方的来源摘要。
    result = merge_scope.classify(["rsi/graphs.py", "rsi/experience.py", "tests/test_parallel_tree.py"])
    assert result["level"] == "ordinary" and not result["version_bump_missing"]


def test_attached_workload_is_not_self_reported(paired, base):
    """03§4.2：附加部分改名仍是同一工作量，改配方才是新工作量。摘要由受保护端计算。"""
    _, scope, plan, _ = paired
    renamed = deepcopy(plan)
    arms = renamed["classes"]["attached"]
    for name in list(arms):
        arms["x_"+name] = arms.pop(name)
        renamed["pair"]["x_"+name] = renamed["pair"].pop(name)
    assert device_pool.workload(renamed, attached=True) == scope["extension"]["workload"]
    first = next(iter(arms))
    renamed["pair"][first] = dict(renamed["pair"][first], leaves=15)
    assert device_pool.workload(renamed, attached=True) != scope["extension"]["workload"]
    assert device_pool.workload(plan) == device_pool.workload(base)


@pytest.mark.parametrize("bad", [
    dict(kind="paired_tree"), dict(kind="../x", workload="1"*64), dict(kind="paired_tree", workload="1"),
    dict(kind="paired_tree", workload="1"*64, trials=1), "paired_tree", None,
])
def test_scope_rejects_malformed_extension(paired, bad):
    ctx, *_ = paired
    with pytest.raises(core.LaunchError):
        training_scope.public(dict(ctx.training_scope, extension=bad))


def test_verifier_does_not_depend_on_orchestration():
    """核验器一旦导入组图代码，普通改动就能影响自己的核验结果。"""
    names = set()
    for node in ast.walk(ast.parse(Path(graph_check.__file__).read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom):
            names.add(node.module)
        elif isinstance(node, ast.Import):
            names.update(a.name for a in node.names)
    assert names <= {"copy", "rsi.schema"}
