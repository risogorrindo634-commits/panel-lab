"""00§4、§5.3、03§4.2：已接入设备自动发现，累计不限，逐批绑定实际工作，逐次核销。

由负责人指派的开发会话在独立分支起草。设备由已接入的主机自行发现，历史消耗由服务结转。
旧版缺字段、空值或超大数字都不是设备授权。签发前的检查不能导入宿主计划。
"""

import hashlib
import json
import math
import re

from launcher import admission, core, graph_check, history_training, training_scope


REMINDER_SECONDS = 12 * 3600  # 03 §4.1，单次训练提醒，不参与终止或晋级。
INTAKE = "m9-intake-devices-v1"
POLICY = "devices-v1"
COUNTERS = ("rounds", "trials", "card_hours", "queries")


def active(budget):
    return isinstance(budget, dict) and budget.get("policy") == POLICY


def _check(ok, message):
    if not ok:
        raise core.LaunchError("03§4.2：" + message)


def _counter(key, value):
    return (type(value) in ((int, float) if key == "card_hours" else (int,))
            and 0 <= value <= 2**53 and math.isfinite(value))


def _hash(value):
    return type(value) is str and re.fullmatch("[a-f0-9]{64}", value)


def devices(workers):
    """按物理机和本地卡号确定范围。调度 CPU 不占一个卡位，不允许候选指定额外主机。"""
    _check(type(workers) is list and len(workers) >= 2 and workers[0]["slot"] == "cpu",
           "需要调度身份和明确的设备清单")
    ids = []
    for i, worker in enumerate(workers):
        host, slot = worker["host"], worker["slot"]
        _check(type(host) is str and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", host), "主机名不合法")
        if slot == "cpu":
            _check(i == 0, "训练清单仅首项为调度端")
            continue
        _check(type(slot) is int and slot >= 0, "卡号不合法")
        ids.append([host, slot])
    _check(ids and len(ids) == len({tuple(i) for i in ids}), "卡位重复或为空")
    return sorted(ids)


def accounting(series_id, closing, workers):
    """由准备端从受信投递的清账原件取数。跨批登记还须与上一代 active 逐项核对。"""
    totals = dict.fromkeys(COUNTERS, 0)
    if closing is not None:
        _check(type(closing) is dict and set(closing) == {
            "authorization", "generation", "snapshot", "pending", "closed", "totals"}
            and all(_hash(closing[k]) for k in ("authorization", "generation", "snapshot"))
            and closing["closed"] is True and type(closing["pending"]) is int and closing["pending"] == 0,
            "缺少完整的前批清账材料")
        totals = closing["totals"]
        _check(type(totals) is dict and set(totals) == set(COUNTERS)
               and all(_counter(k, v) for k, v in totals.items()), "清账累计项不完整")
    return dict(policy=POLICY, budget_id=series_id, cards=len(devices(workers)),
                closing_sha256=core.record_digest(closing),
                **{"prior_" + k: totals[k] for k in COUNTERS})


def binding(record):
    """跨批固定研究和隔离边界。物理卡随本批部署发现结果变动，受本批完整签名约束。"""
    b, t, workers = record["budget"], record["template"], record["workers"]
    public = training_scope.public(t.get("training_only"))
    _check(set(b) == {"policy", "budget_id", "cards", "family_sha256", "goal_sha256",
                      "classes_sha256", "closing_sha256", "commit", "spec_sha256", "workload_sha256",
                      *("prior_"+k for k in COUNTERS)}
           and active(b) and record["schema_version"] == "m9-campaign-v2"
           and t.get("truth_sha256") == {}
           and t["expires"] is None, "仅允许已登记的训练设备范围，不得混用限额或真值")
    scope = t.get("training_only")
    if public and "continuation" in scope:
        link = scope["continuation"]
        _check(link["closing"] == b["closing_sha256"] and link["budget_id"] == b["budget_id"]
               and b["prior_rounds"] > 0, "续接与清账或预算不一致")
    roster = devices(workers)
    _check(type(b["cards"]) is int and b["cards"] == len(roster)
           and type(b["budget_id"]) is str and re.fullmatch("[A-Za-z0-9][A-Za-z0-9_-]{0,79}", b["budget_id"])
           and all(_counter(k, b["prior_"+k]) for k in COUNTERS)
           and all(_hash(b[k + "_sha256"]) for k in ("family", "goal", "classes", "closing", "workload"))
           and _hash(b["spec_sha256"]) and type(b["commit"]) is str and re.fullmatch("[0-9a-f]{40}", b["commit"])
           and _hash(t["catalog_sha256"]) and _hash(t["protected_sha256"])
           and type(t["env_id"]) is str and t["env_id"]
           and type(t["memory_bytes"]) is int and t["memory_bytes"] > 0
           and type(t["site"]["seconds"]) is int and 0 < t["site"]["seconds"] <= 2**53,
           "设备清单、历史用量、批次摘要或单次时限不符")
    _check(all(w["acceptance_sha256"] == station_hash(t, w) for w in workers), "设备和验收身份不符")
    bound = dict(policy=POLICY, budget_id=b["budget_id"], scheduler=workers[0]["host"],
                 family=b["family_sha256"], data=t["catalog_sha256"], env=t["env_id"],
                 protected=t["protected_sha256"], site=core.record_digest(t["site"]), memory=t["memory_bytes"])
    if public:
        _check("inputs_sha256" in t["training_only"], "公开训练必须绑定实际视图")
    version = t.get("protected_version")
    if public or version is not None:
        _check(type(version) is str and re.fullmatch("[1-9][0-9]*", version), "缺外网正式受保护包版本")
        bound.update(revision=int(version), route=training_scope.PUBLIC if public else training_scope.LEGACY)
    return bound


def continues(previous, current):
    """03§4.2：每批完整留存自身绑定，跨批只允许独立交付的新包和新登记的训练视图。

    已有常设限额与无版本的历史账本不接受就地修改。首次衔接必须使用带版本的交付。
    历史记录不补写、不改号。调用方还须验证链、签发范围与清账原件。
    """
    if previous == current:
        return True
    if not (active(previous) and active(current)):
        return False
    base = {"policy", "budget_id", "scheduler", "family", "data", "env", "protected", "site", "memory"}
    versioned = base | {"revision", "route"}
    if set(previous) not in (base, versioned) or set(current) != versioned:
        return False
    if any(previous[k] != current[k] for k in base - {"data", "protected"}):
        return False
    route = current["route"]
    if route not in (training_scope.LEGACY, training_scope.PUBLIC):
        return False
    if route == training_scope.LEGACY and (previous["data"] != current["data"]
                                           or previous.get("route") == training_scope.PUBLIC):
        return False
    old, new = previous.get("revision"), current["revision"]
    if type(new) is not int or new < 1:
        return False
    if old is None:
        # 00 §5.2、03 §4.2。1.5 的无版本账只允许从受保护包 8 起接续。
        # 1.6 引入此格式，1.7 继续使用。契约号、受保护包修订号和面板生成版本独立。
        return set(previous) == base and new >= 8 and previous["protected"] != current["protected"]
    # 不能从同版号的另一份实现接账。跨提交遇到号相同而摘要不同，
    # 须先按新的受保护包版本发布。保留最后结算批次，绝不回写其版本或清单。
    return (type(old) is int and old > 0 and previous["route"] in (training_scope.LEGACY, training_scope.PUBLIC)
            and ((new == old and previous["protected"] == current["protected"])
                 or (new > old and previous["protected"] != current["protected"])))


def plan_family(plan):
    """按原登记核对任务、方法和对照。每批的实际数据与时点仍由目标、清单和任务图分别锁定。"""
    if "transfer" in plan["goal"]:
        from launcher import transfer_jobs
        from panel_io import integrity
        scope = {k: plan["goal"][k] for k in ("dataset", "route", "inputs_sha256", "task", "train_ends",
                                             "evidence_sha256", "transfer")}
        scope.update(training_scope.bound(plan["goal"]))
        expected = transfer_jobs.proposal(integrity.repo_root(), scope)
        _check(core.canonical(expected) == core.canonical(plan), "迁移研究身份或配方不符")
        return expected["classes"]["parent_family"]
    goal, pair = plan["goal"], plan["pair"]
    # 00 §4、§5.3。研究身份仍由同一目标及 E、J 决定，工作量另按完整配方和代码复算。
    staged = history_training.profiles(plan)
    fixed = {k: v for k, v in goal.items() if k != "primary"}
    _check(goal["reference"] == "joint_J" and goal["primary"] not in ("joint_E", "joint_J")
           and {"joint_E", "joint_J", goal["primary"]} <= set(pair), "须保留主网、容量对照和状态候选")
    controls = {name: pair[name] for name in ("joint_E", "joint_J")}
    for name, recipe in pair.items():
        if name in controls:
            continue
        model = recipe["model"]
        _check(model.get("input_layer") == "columns" and model.get("pwm") in ("factored", "block", "local")
               and (name in staged or recipe["train"] == controls["joint_J"]["train"]),
               "自动调度只接受已登记输入与训练方法的状态模型")
    if goal["route"] == training_scope.PUBLIC:
        # 用首版范围复算既有账本的研究身份。实际训练范围始终取本批清单，不能从这里反推。
        for key in ("dataset", "evidence_sha256", "inputs_sha256"):
            fixed.pop(key)
        fixed.update(route=training_scope.LEGACY, train_ends=list(training_scope.LEGACY_ENDS))
        controls = {name: dict(cfg, train=dict(cfg["train"], joint=True)) for name, cfg in controls.items()}
    return core.record_digest(dict(task=fixed, controls=controls, category="supervised-pwm"))


def workload(plan, *, attached=False):
    """03§4.2：同样的训练不会因提交、卡位、次序、名称、解读或版本号改变而获得新身份。"""
    import ast
    from panel_io import integrity

    # 只比较可执行的模型和训练入口。忽略注释、文档与排版，保留同配方下真正的模型实现变化。
    root = integrity.repo_root()
    code = {}
    # 原研究与附加训练分别计算。独立树批次全部是附加臂，与同图附带时得到同一身份。
    classes = plan.get("classes", {})
    nodes = classes.get("attached" if attached or "nodes" not in classes else "nodes", {})
    pair = {name: plan["pair"][name] for name in nodes} or plan["pair"]
    if nodes:
        # 两部分的工作量分开计算，才能与历史登记逐一对上。是否互相重复由统一身份核对。
        graph_check.identities(plan)
    # 03§4.2：身份只绑定实际用到的训练实现。网络换版不重开相同树网格。
    packages = sorted({"gbdt" if graph_check.cpu(r) else "model" for r in pair.values()})
    for path in [root/"train.py", *(p for name in packages for p in sorted((root/name).rglob("*.py")))]:
        tree = ast.parse(path.read_bytes())
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                if ast.get_docstring(node, clean=False) is not None:
                    node.body.pop(0)
        code[path.relative_to(root).as_posix()] = hashlib.sha256(ast.dump(tree).encode()).hexdigest()
    # 同任务的下游配方可以一致，但必须由不同的已冻结上游提供快照。
    configs = [core.record_digest([nodes[name]["task"], r, plan["pair"].get(nodes[name]["parent"])]
                                  if name in nodes and not graph_check.cpu(r)
                                  else {k: v for k, v in r.items() if k != "name"}) for name, r in pair.items()]
    _check(len(set(configs)) == len(configs), "同批存在仅名称不同的重复配方")
    identity = [code, sorted(configs), sorted(plan["goal"]["seeds"])]
    if plan["goal"]["route"] == training_scope.PUBLIC:
        _check(_hash(plan["goal"].get("inputs_sha256")), "缺少本次实际输入")
        identity.append(plan["goal"]["inputs_sha256"])
    return core.record_digest(identity)


def job_hours(plan, seconds):
    """设备范围沿用任务图的估算字段。训练按实际租约预留，超出估算照实结算。"""
    _check(type(seconds) is int and 0 < seconds <= 2**53, "周模型单次用时越界")
    # 03§4.2：CPU 拟合计次数和墙钟，不占网络预留。附加的网络训练同样计入上限。
    seeds = len(plan["goal"]["seeds"])
    main = len(plan.get("classes", {}).get("nodes", plan["pair"])) * seeds
    nodes = sum(not graph_check.cpu(r) for r in plan["pair"].values()) * seeds
    if not nodes:
        # 与单阶段批次一致的保守图上限。CPU 的实际卡时、领单预留均为零。
        return main * (seconds+1) / 3600
    if "resources" in plan["goal"]:
        limits = plan["goal"]["resources"]
        _check(seconds <= limits["seconds"] and main == limits["trials"]
               and 2*nodes*(seconds+1)/3600 <= limits["card_hours"], "任务图超过登记预算")
    # 迁移验收每个任务另有一次独立推理，按同样时限预留，不计为训练。
    return nodes * (2 if "transfer" in plan["goal"] else 1) * (seconds+1) / 3600


def discover():
    """03§4.2：只报告部署服务所在主机的实际卡号。空闲和独占在每次领单前复查。"""
    import os
    import subprocess

    result = subprocess.run(["npu-smi", "info", "-l"], check=True, capture_output=True,
                            timeout=10, text=True)
    total = re.findall(r"(?m)^\s*Total Count\s*:\s*(\d+)\s*$", result.stdout)
    slots = [int(s) for s in re.findall(r"(?m)^\s*NPU ID\s*:\s*(\d+)\s*$", result.stdout)]
    _check(len(total) == 1 and int(total[0]) == len(slots) == len(set(slots)) > 0,
           "未完整识别本机卡位")
    return dict(host=os.uname().nodename, slots=sorted(slots))


def workers(nodes, evidence):
    """调度主机排首位，其余节点按卡号交错。进程不探测网络，也不持有远程登录信息。"""
    _check(nodes and len({node["host"] for node in nodes}) == len(nodes)
           and all(set(node) == {"host", "slots"} and type(node["slots"]) is list and node["slots"]
                   and all(type(i) is int and i >= 0 for i in node["slots"]) for node in nodes)
           and evidence.is_absolute(), "主机发现结果或验收目录不符")
    pairs = [(nodes[0]["host"], "cpu")]
    pairs += [(host, i) for i, host in sorted((i, n["host"]) for n in nodes for i in n["slots"])]
    roster = [dict(host=h, slot=i, acceptance=str(evidence/f"{h}-{i}.station.json"),
                   lease=None if i == "cpu" else str(evidence/f"{h}-{i}.lease.json")) for h, i in pairs]
    devices(roster)
    return roster


def release_pin(commit, release, catalog, plan, seconds):
    """00§5.3：发布服务由合入提交、安装预检、固定窗口和已安装的计划自动计算，无人工确认字段。"""
    _check(release["test_only"] is False, "需要正式安装")
    goal = plan["goal"]
    if goal["route"] == training_scope.PUBLIC:
        scope = {k: goal[k] for k in ("route", "task", "dataset", "evidence_sha256", "train_ends", "inputs_sha256")}
        if "transfer" in goal:
            scope["transfer"] = goal["transfer"]
        training_scope.validate_rows(scope, catalog)
        selected = catalog
    else:
        rows = catalog["views"]
        _check(goal["route"] == training_scope.LEGACY and len(rows) in (5, 7)
               and [r["feature_end"] for r in rows[:5]] == list(training_scope.LEGACY_ENDS)
               and all(r["role"] == "train" and r["eval_users_sha256"] is None for r in rows[:5]),
               "原版须为五个训练窗")
        selected = dict(catalog, views=rows[:5])
    installed(commit, release)
    return dict(commit=commit, env_id=release["env_id"], protected_sha256=release["protected_sha256"],
                catalog_sha256=hashlib.sha256(core.canonical(selected)+b"\n").hexdigest(),
                family_sha256=plan_family(plan), workload_sha256=workload(plan), goal_sha256=core.record_digest(plan["goal"]),
                classes_sha256=core.record_digest(plan["classes"]), max_card_hours=job_hours(plan, seconds))


def installed(commit, template):
    """00§5.3：提交来自部署端的主干交付。准备、签发及每个执行节点各自核对全长版本。"""
    from panel_io import integrity

    root = integrity.repo_root()
    marker = json.loads((root / ".installed.json").read_bytes())
    _check(type(commit) is str and re.fullmatch(r"[0-9a-f]{40}", commit)
           and marker["commit"] == commit and marker["kind"] == "code" and marker["profile"] == "release"
           and marker["release_profile"] == "external" and marker["version"] == template["version"]
           and marker["env_id"] == template["env_id"]
           and not template["protected_version"].startswith("acceptance-"),
           "需要与主干交付相同的正式外网安装")


def station(template, worker):
    """03§3：签发端也须能复算验收身份，不能为此加载计划模块。"""
    return dict(host=worker["host"], exclusive_slot=worker["slot"], env_id=template["env_id"],
                protected_sha256=template["protected_sha256"], isolation=True, canaries=True,
                reproducibility=True, site_sha256=core.record_digest(template["site"]),
                memory_bytes=template["memory_bytes"])


def station_hash(template, worker):
    return hashlib.sha256(core.canonical(station(template, worker)) + b"\n").hexdigest()


def verify_delivery(spec, draft, directory, frozen):
    """00§5.3：两端只认同一份系统配置。签发不加载计划、数据或准备端提供的路径。"""
    from panel_io import integrity

    _check(set(spec) == set("schema_version source anchors paths planner_sha256 key_sha256 workers "
                            "template series_id closing release".split()) and spec["schema_version"] == INTAKE,
           "设备训练需要部署端只读配置")
    binding(draft)
    pin, t = spec["release"], draft["template"]
    scope = spec["template"]["training_only"]
    if training_scope.public(scope):
        _check(spec["anchors"] == training_scope.anchors(scope), "交付锚点与本批范围不符")
        # 04§4：签发端也要求票据。准备端漏核或旧版配置不能绕过登记。
        _check("transfer" not in scope or "ticket" in scope, "迁移研究缺少登记票据，不予签发")
    else:
        _check(len(spec["anchors"]) == len(set(spec["anchors"])) == 5, "旧版须为五个训练窗")
    _check(set(pin) == {"commit", "catalog_sha256", "family_sha256", "env_id", "protected_sha256",
                        "goal_sha256", "classes_sha256", "workload_sha256", "max_card_hours"}
           and set(spec["template"]) == {"round_id", "site", "memory_bytes", "training_only"}
           and spec["paths"]["code"] == str(integrity.repo_root()), "发布或训练配置不完整")
    installed(pin["commit"], t)
    # 真实标签只作权限反例，签发端不打开任何一份业务文件。
    root = directory / "snapshot"
    paths = dict(spec["paths"], views=str(root/"views"), catalog=str(root/"catalog.json"),
                 evidence=str(root/"evidence.json"), **{k: spec["source"][k] for k in ("truth", "vault")})
    template = dict(spec["template"], expires=None, truth_sha256={}, study_sha256=frozen["study_sha256"],
                    protected_version=frozen["protected_version"], version=frozen["version"],
                    **{k: pin[k] for k in ("env_id", "protected_sha256", "catalog_sha256", "max_card_hours")})
    expected_freeze = dict(anchors=spec["anchors"], **{k: template[k] for k in (
        "env_id", "protected_sha256", "protected_version", "version", "truth_sha256", "study_sha256")})
    _check(_hash(template["study_sha256"]) and core.canonical(frozen) == core.canonical(expected_freeze),
           "冻结材料和指定的数据或安装不符")
    workers = [dict(w, acceptance_sha256=station_hash(template, w)) for w in spec["workers"]]
    budget = accounting(spec["series_id"], spec["closing"], spec["workers"])
    budget.update(spec_sha256=core.record_digest(spec), **{k: pin[k] for k in (
        "commit", "family_sha256", "goal_sha256", "classes_sha256", "workload_sha256")})
    expected = dict(schema_version="m9-campaign-v2", paths=paths, workers=workers, template=template,
                    key_sha256=spec["key_sha256"], planner_sha256=spec["planner_sha256"], budget=budget)
    _check(core.canonical(draft) == core.canonical(expected), "部署配置、清账或训练范围与冻结结果不符")


def assemble(site, nodes, *, request=None, tree_reference=None, attach=None, ticket=None):
    """00§5.3：由无密钥的部署进程把现场事实整理为两端共用的只读配置。"""
    from pathlib import Path

    from launcher import service

    site = dict(site)
    if attach is not None:
        _check(tree_reference is None and site["template"]["training_only"] == training_scope.PUBLIC,
               "附加训练要求独立的公开网络研究")
    if tree_reference is not None:
        _check(request is None and site["template"]["training_only"] == training_scope.PUBLIC,
               "独立树不能与网络续接或旧范围混用")
    previous = site.pop("previous_inbox", None)
    _check((previous is None) == (request is None) and (request is None or
           site["template"]["training_only"] == training_scope.PUBLIC), "续接需要部署指定的独立前批来件")
    _check(set(site) == set("commit source paths planner_sha256 key_sha256 template series_id "
                            "closing evidence".split()) and not service.visible_truth(site["source"]),
           "服务配置不完整或可访问评测数据")
    roster = workers(nodes, Path(site["evidence"]))
    service.load_planner(site)
    from launcher import pwm_training
    from rsi import handoff
    from rsi.schema import read

    code = Path(site["paths"]["code"])
    release = handoff._external(code, Path(site["paths"]["trust"]))
    export = Path(site["source"]["export"])
    catalog = read(export/"catalog.json")
    scope = site["template"]["training_only"]
    if scope == training_scope.PUBLIC:
        # 只消费系统指定投影的覆盖摘要。交给签发端的是精确的有序窗口和摘要。
        scope = training_scope.for_catalog(read(export/"coverage.json"), catalog)
        names = training_scope.validate_rows(scope, catalog)
        if tree_reference is not None:
            scope = dict(scope, tree_reference=tree_reference)
            training_scope.public(scope)
        if request is not None:
            from launcher import research_link
            scope = research_link.follow(site, scope, previous, request)
        _check(ticket is None or "transfer" in scope, "登记票据只用于迁移研究")
        if "transfer" in scope:
            scope = dict(scope, **({} if ticket is None else {"ticket": ticket}))
            admission.admit(scope, Path(site["paths"]["inbox"]))
            training_scope.public(scope)
        if attach is not None:
            from launcher import transfer_jobs
            scope = transfer_jobs.extended(code, scope, attach)
        site = dict(site, template=dict(site["template"], training_only=scope))
    else:
        _check(scope == training_scope.LEGACY, "未知部署范围")
        names = [r["anchor"] for r in catalog["views"][:5]]
    plan = pwm_training.proposal(code, scope=scope)
    pin = release_pin(site["commit"], release, catalog, plan, site["template"]["site"]["seconds"])
    return dict(schema_version=INTAKE, workers=roster, release=pin,
                anchors=names,
                **{k: v for k, v in site.items() if k not in ("commit", "evidence")})


def main():
    """服务内部调用。各机报告本机设备，部署端合入站点运行信息，均不读签名密钥。"""
    import argparse
    from pathlib import Path

    from launcher import intake, service

    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--site", type=Path)
    parser.add_argument("--nodes", nargs="+", type=Path)
    parser.add_argument("--follow", action="store_true", help="从标准输入读取小型研究摘要请求")
    parser.add_argument("--tree-reference", help="04§3：按已安装研究摘要另立同窗训练内强树批次")
    parser.add_argument("--attach", help="03§4.2：在同一任务图追加已安装的编排，名称见 rsi/graphs.py")
    parser.add_argument("--with-tree", dest="attach", action="store_const", const="paired_tree",
                        help="04§3：等同 --attach paired_tree")
    parser.add_argument("--ticket", help="04§4：研究登记票据的规范 JSON，由 rsi.register ticket 生成")
    args = parser.parse_args()
    if args.ticket is not None and not args.site:
        parser.error("04§4：登记票据只随新批次提交")
    if args.attach is not None and (not args.site or args.tree_reference is not None):
        parser.error("03§4.2：附加训练须绑定网络站点，不能与独立树混用")
    if args.tree_reference is not None and (args.follow or not args.site):
        parser.error("04§3：同输入树只接受独立的设备批次")
    if bool(args.site) != bool(args.nodes) or (args.follow and not args.site):
        parser.error("03§4.2：部署端需要站点和实际探测结果")
    service.start_isolated(0)
    if args.site:
        request = ticket = None
        if args.ticket is not None:
            _check(len(args.ticket.encode()) <= 4096 and type(ticket := json.loads(args.ticket)) is dict
                   and args.ticket.encode() == core.canonical(ticket), "登记票据须为规范的小型 JSON")
        if args.follow:
            import sys
            raw = sys.stdin.buffer.read(4097)
            _check(len(raw) <= 4096 and type(request := json.loads(raw)) is dict
                   and raw == core.canonical(request)+b"\n", "续接只接受规范的小型摘要请求")
        result = assemble(json.loads(intake._trusted(args.site)), [json.loads(intake._trusted(p)) for p in args.nodes],
                          request=request, tree_reference=args.tree_reference, ticket=ticket, **({"attach": args.attach} if args.attach else {}))
    else:
        result = discover()
    print(core.canonical(result).decode())
    return 0
