"""04 §4、07 §5.4。研究 Agent 和定时任务写入统一登记的唯一入口。登记放在工作区的 registry/。

    python3 -m rsi.register runs/research sync                                    # 读入新回传，自动登记执行和比较
    python3 -m rsi.register runs/research route --title … --aim … --parent R-0001  # 新开一条路线或分支
    python3 -m rsi.register runs/research question --route R-0002 --hypothesis … --counterexample … --stop … --node d7.lowlr.freeze
    python3 -m rsi.register runs/research design --question Q-0008 --study study.json --after D-0013 --why …
    python3 -m rsi.register runs/research path                                    # 每一步从哪来、改了什么
    python3 -m rsi.register runs/research step --design D-0014 --after D-0013 --why …
    python3 -m rsi.register runs/research ticket --design D-0025                  # 交给执行端的票据
    python3 -m rsi.register runs/research decide --question Q-0008 --outcome support --basis C-0310 --text … --scope … --next …
    python3 -m rsi.register runs/research conclude --route R-0002 --dataset yambda_5b --state pause --cause insufficient --basis V-0001 --text … --next …
    python3 -m rsi.register runs/research pending                                 # 待处理事项

补齐历史的命令都可以重复执行：

    python3 -m rsi.register runs/research sync --trees <强树批次归档目录>            # 记住目录，以后自动读入
    python3 -m rsi.register runs/research reuse-trees [--apply]                   # 复核已有强树，指定 --apply 才追加比较
    python3 -m rsi.register runs/research cause --batch 50 --value implementation --text … # 补记重跑或中止原因
    python3 -m rsi.register runs/research place --question Q-0001 --node … --reason … # 补写算法地图节点

每条命令先按同一套规则核对，再独占写入下一页。执行、比较和目标层级都不能手填。执行由 `sync` 登记，
比较只从已核验的回传生成，层级由登记推导。票据不是执行凭据，执行端仍按自己的规则独立核验。
"""
import argparse
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import io
import json
from pathlib import Path
import re
import subprocess
import tarfile
import tempfile

from rsi import guard, handoff, path, public_feed, registry, registry_import, same_input, snapshot, station, workspace
from rsi.schema import Blocked, digest, fields, plain, read, require, save

FOLDER = "registry"
TICKET = "research-ticket-v1"
#: 清账后这么久还没有决定，就列入待处理。
OVERDUE = timedelta(hours=24)
SOURCES = "registry-sources.json"
CHART = "doc/research/algorithm-map.json"
#: 简报里每类待办怎么处理。都只是提醒，不挡研究。
TODO = dict(
    needs_review="结论引用的执行已失效，重新 decide",
    no_decision="清账超过一天还没有结论，用 decide 写，证据不够就写 insufficient",
    no_step="设计没写从哪一步来，用 step 补写",
    route_review="路线引用的问题结论已更新，重新 conclude",
    no_verdict="路线下的问题都有结论，用 conclude 写路线结论",
    no_route="问题没有归入路线，用 assign 归入",
    no_cause="批次中止或失败但没写原因，用 cause 补记，查不到写 unrecorded",
    no_node="问题没有对应算法地图节点，用 place 补写，地图上没有就只写理由",
    missing_control="缺必需对照，安排后续实验时考虑")


def folder(root):
    return plain(root)/FOLDER


def _identity(proof):
    """回执里的实现、输入和环境。环境编号可能不是摘要，统一取摘要后再登记。"""
    if not proof:
        return {}
    env = proof["env"]
    return dict(implementation=proof["source"], inputs=proof["inputs"],
                environment=env if re.fullmatch("[0-9a-f]{64}", env) else digest(env))


def _closing(path):
    """签收过的站点批次须有清账件才算结束。旧批次没有签收件，沿用公开摘录的口径。"""
    signed = (path/"research-accepted.json").exists()
    return not signed or station.phase(path) in ("closed", "stopped")


def _registered(load, run, item, *, excluded=False):
    """事先登记过设计的回传：身份、进度和凭据全部取自执行端来件，缺一项就不登记。"""
    record, path = item["record"], item["folder"]
    goal = handoff._input(path, "round-1.json")["summary"]["proposal"]["goal"]
    ticket = goal.get("ticket") or {}
    parts = _identity(record["provenance"])
    require(set(parts) == set(registry.IDENTITY), "04 §4：回传缺少实现、输入或环境摘要")
    design = load.design(run)
    draft = dict(origin="registered", design=design, batch=run["batch"], evidence=run["evidence"], attempt=1,
                 rerun=ticket.get("rerun"), missing=[], **parts)
    key = load.book.identity(draft)
    draft["attempt"] = 1 + sum(load.book.identity(x) == key for x in load.book.records["execution"].values())
    accepted, returned = path/"research-accepted.json", run["evidence"]
    closing = [digest(handoff._input(path, p.name)) for p in path.glob("closing-*.json")]
    x = load.add("execution", **draft)
    move = lambda value, proof: load.add("status", execution=x, line="progress", value=value, reason="执行端来件", proof=proof)
    move("accepted", digest(handoff._input(path, accepted.name)) if accepted.exists() else returned)
    if station.phase(path) == "stopped":
        move("stopped", digest(handoff._input(path, "research-stopped.json")))
        return x
    move("running", None)
    move("returned", returned)
    move("closed", closing[0] if closing else returned)
    load.add("status", execution=x, line="validity", value="usable", reason="回传已核验", proof=returned)
    load.findings(run, x)
    if excluded:
        load.add("status", execution=x, line="validity", value="defective", reason="回传标为缺陷", proof=returned)
    return x


def _attached_tree(load, run, record, x):
    """同一任务图里训练的强树。选树和配对差值由 `rsi.same_input` 给出，这里只搬运。"""
    pair = record.get("same_input")
    if not pair:
        return
    require(pair["network"] == run["evidence"] and pair["seeds"] == run["seeds"], "04 §3：同图强树与本批不符")
    effect = lambda m: {k: pair[m]["tree_delta"][k] for k in ("mean", "deltas")}
    load.add("comparison", reference="tree", task=pair["task"], attributable=True, auc=effect("val_auc"), ap=effect("val_ap"),
             candidate=dict(execution=x, arm="candidate-"+pair["task"]),
             control=dict(execution=x, arm="tree-"+pair["selected"]), basis=dict(kind="receipt", evidence=run["evidence"]))


def _halted(load, folder):
    """签收过、没有回传就结束的批次。没有结果，但编号和去向要留下，否则看起来像漏了一批。"""
    accepted = handoff._input(folder, "research-accepted.json")
    stop = handoff._input(folder, "research-stopped.json")
    batch = public_feed.batch_number(folder)
    source = accepted.get("source")
    design = load.design(dict(study=accepted["study"], batch=batch))
    origin = load.book.get("design", design)["origin"]
    if origin == "registered":
        # 已登记的在途设计可能在首份回传之前中止。核对两件独立投递的归属，只记中止事实。
        fields(stop, "schema budget_id authorization graph reason")
        require(accepted["schema"] == "research-accepted-v1" and stop["schema"] == "research-stopped-v1"
                and all(accepted[k] == stop[k] for k in ("budget_id", "authorization", "graph"))
                and type(accepted["budget_id"]) is str and accepted["budget_id"]
                and type(stop["reason"]) is str and stop["reason"].strip()
                and all(type(accepted[k]) is str and re.fullmatch(r"[0-9a-f]{64}", accepted[k])
                        for k in ("authorization", "graph")),
                "03 §4.2：中止通报与签收件归属不符")
        origin = registry.STOP_NOTICE
    notice = dict(origin=origin, design=design, batch=batch, implementation=source, inputs=None, environment=None,
                  evidence=None, attempt=1, rerun=None,
                  missing=[k for k in (*registry.IDENTITY, "evidence") if k != "implementation" or not source])
    # 两次追加之间中断，重读两份原件，只有内容仍匹配才补状态。
    x = next((k for k, row in load.book.records["execution"].items()
              if origin == registry.STOP_NOTICE and row == notice), None) or load.add("execution", **notice)
    load.add("status", execution=x, line="progress", value="stopped", reason="执行端中止，没有回传",
             proof=digest([accepted, stop]) if origin == registry.STOP_NOTICE else digest(stop))


def tree_folders(root, add=None):
    """强树批次按规定单独归档。目录登记一次后，定时同步会一直读它。"""
    path = plain(root)/SOURCES
    doc = read(path) if path.exists() else dict(trees=[])
    fields(doc, "trees")
    if add is not None:
        add = plain(add)
        require(add.is_dir(), "03 §1.1：强树归档目录不存在")
        guard.disjoint(add, plain(root))
        if str(add) not in doc["trees"]:
            doc["trees"].append(str(add))
            save(path, doc, replace=True)
    return [plain(Path(p)) for p in doc["trees"]]


@contextmanager
def accepted_code(folder, repo):
    """以签收提交复查当时的交付和搜索方案。只读取文件，不导入历史代码。"""
    commit = handoff._input(folder, "research-accepted.json")["commit"]
    require(re.fullmatch("[0-9a-f]{40}", commit), "03 §4.2：签收件的提交编号不符")
    with tempfile.TemporaryDirectory() as tmp:
        raw = subprocess.run(["git", "-C", str(repo), "--no-replace-objects", "archive", "--format=tar", commit], capture_output=True)
        require(raw.returncode == 0, f"04 §4：本地没有提交 {commit[:12]}，先取回再同步")
        with tarfile.open(fileobj=io.BytesIO(raw.stdout)) as archive:
            archive.extractall(tmp, filter="data")
        yield plain(Path(tmp).resolve())


def _tree(load, folder, repo, items):
    """先核对独立强树的原始配对。复用另从核验通过的比较出发，不改动这里的研究绑定。"""
    book, batch = load.book, public_feed.batch_number(folder)
    event = handoff._input(folder, "round-1.json")
    with accepted_code(folder, repo) as code:
        tree = same_input.verify(code, event)
    known, errors = book.records["execution"], []
    for x in reversed([k for k, r in known.items() if r["evidence"] in items]):
        item = items[known[x]["evidence"]]
        if digest(item["record"]["study"]) != tree["study"]["reference"]:
            continue
        try:
            pair = same_input.compare(handoff._input(item["folder"], "round-1.json"), event, tree)
            break
        except Blocked as exc:
            errors.append(str(exc))
    else:
        raise Blocked("04 §3：找不到同输入、同环境的网络批次" + "".join("；"+e for e in errors[:1]))
    for old in [k for k, r in known.items() if batch is not None and r["batch"] == batch and r["evidence"] is None]:
        load.add("status", execution=old, line="validity", value="incomparable", reason="已找到原始回执，由新登记取代", proof=tree["evidence"])
    study = digest(tree["study"])
    design = next((k for k, d in book.records["design"].items() if d["study"] == study), None) or load.tree_design(
        x, pair["task"], study=study, recipe=digest(tree["study"]["search"]))
    c = load.add("execution", origin="history", design=design, batch=batch, evidence=tree["evidence"], attempt=1, rerun=None,
                 missing=[], **_identity(tree["provenance"]))
    load.settle(c, "usable", "强树原始回执已核验", tree["evidence"])
    effect = lambda m: {k: pair[m]["tree_delta"][k] for k in ("mean", "deltas")}
    load.add("comparison", reference="tree", task=pair["task"], attributable=True, auc=effect("val_auc"), ap=effect("val_ap"),
             candidate=dict(execution=x, arm="candidate-"+pair["task"]),
             control=dict(execution=c, arm="tree-"+pair["selected"]), basis=dict(kind="receipt", evidence=tree["evidence"]))


def _extras(root, repo, book, items, attempt):
    """网络回传之外的两类来件：没有回传就中止的批次，和单独归档的强树批次。"""
    seen = {x["batch"] for k, x in book.records["execution"].items()
            if x["origin"] != registry.STOP_NOTICE or book.progress[k] == "stopped"}
    where = workspace.settings(root)
    for child in sorted(p for p in where["archive"].iterdir() if p.is_dir()) if where["archive"] else []:
        if (station.phase(child) == "stopped" and not (child/"round-1.json").exists()
                and (child/"research-accepted.json").exists() and public_feed.batch_number(child) not in seen):
            attempt(child, lambda load, child=child: _halted(load, child))
    for archive in tree_folders(root):
        for child in sorted(p for p in archive.iterdir() if (p/"round-1.json").exists()):
            evidence = digest(handoff._input(child, "round-1.json")["packet"])
            if evidence not in {x["evidence"] for x in book.records["execution"].values()} and _closing(child):
                attempt(child, lambda load, child=child: _tree(load, child, repo, items))


def sync(root, code, *, repo=None, now=None):
    """读入全部已核验回传，把没登记过的补上。逐批隔离：一批登记不了只列出原因，不挡住其他批次。"""
    root, code = plain(root), plain(code)
    now = now or datetime.now(timezone.utc)
    feed, items, broken = public_feed.gather(root, now=int(now.timestamp()))
    ready = [r for r in feed["runs"] if _closing(items[r["evidence"]]["folder"])]
    problems = [dict(batch=public_feed.batch_number(p), reason="回传没有通过核验") for p in broken]
    book = registry.load(folder(root))
    known = bodies(root, code, items)
    past = registry_import.history(code)
    trees = {t["network"]: t for t in past["trees"]}
    present = {x["evidence"]: k for k, x in book.records["execution"].items()}
    for run in ready:
        evidence, item = run["evidence"], items[run["evidence"]]
        out = evidence in feed["excluded"]
        # 在副本上重放，这一批中途失败时不留下半截记录。
        trial = registry.Registry(book.rows)
        load = registry_import.Importer(trial, known, at=now.isoformat(timespec="seconds"), nodes=past["nodes"])
        try:
            if evidence in present:
                if not out or trial.validity[present[evidence]] == "defective":
                    continue
                load.add("status", execution=present[evidence], line="validity", value="defective", proof=evidence,
                         reason="回传已被中止或标为缺陷")
            else:
                planned = next((d for d in trial.records["design"].values() if d["study"] == run["study"]
                                and d["origin"] == "registered"), None)
                x = (_registered(load, run, item, excluded=out) if planned else
                     load.history(run, excluded=out, identity=_identity(item["record"]["provenance"])))
                if trial.progress[x] == "closed":
                    _attached_tree(load, run, item["record"], x)
                if run["batch"] in trees and not planned:
                    load.quoted(trees[run["batch"]], x)
        except Blocked as exc:
            problems.append(dict(batch=run["batch"], reason=str(exc)))
            continue
        registry.check_quotes(trial, code)
        commit(root, book, trial)
        book = trial

    def attempt(child, write):
        nonlocal book
        trial = registry.Registry(book.rows)
        try:
            write(registry_import.Importer(trial, known, at=now.isoformat(timespec="seconds"), nodes=past["nodes"]))
        except (Blocked, KeyError, OSError) as exc:
            problems.append(dict(batch=public_feed.batch_number(child), reason=str(exc)))
            return
        commit(root, book, trial)
        book = trial

    _extras(root, repo or code, book, items, attempt)
    attempt(folder(root), lambda load: load.routes(past["routes"]))
    waiting = feed["waiting"] + len(feed["runs"]) - len(ready)
    return dict(book=book, problems=problems, waiting=waiting, feed=feed, flying=flying(root, book, known), known=known)


def bodies(root, code, items=None):
    """认得出的研究本体：仓库里的和已回传的。其余只有摘要，来历标为不知道。"""
    if items is None:
        items = public_feed.gather(root, now=int(datetime.now(timezone.utc).timestamp()))[1]
    return {**registry_import.studies(code), **{digest(i["record"]["study"]): i["record"]["study"] for i in items.values()}}


def flying(root, book, known):
    """在途批次各自在回答哪个问题。只读签收件里的研究摘要，认不出的只留批次号。"""
    rows, where = [], workspace.settings(root)
    for child in sorted(p for p in where["archive"].iterdir() if p.is_dir()) if where["archive"] else []:
        # 中止件优先，清账后就不再在途。来件坏了只少一行说明，不挡同步。
        if station.phase(child) not in ("accepted", "await_closing") or _closing(child):
            continue
        try:
            key = handoff._input(child, "research-accepted.json")["study"]
        except (Blocked, KeyError, TypeError, OSError):
            key = None
        design = next((k for k, d in book.records["design"].items() if key and d["study"] == key), None)
        study = known.get(key)
        own = book.records["design"].get(design)
        rows.append(dict(batch=public_feed.batch_number(child), phase=station.phase(child), design=design,
                         question=own and own["question"], change=study and registry_import.change(study),
                         dataset=own["dataset"] if own else study and study["data"]["dataset"],
                         anchor=own["anchor"] if own else study and study["data"]["anchors"][0]))
    return rows


def commit(root, before, after):
    """把新增的页逐张写盘。只追加，页号被别的会话占用时报冲突，重跑一次即可。"""
    where = folder(root)
    rows = list(before.rows)
    for row in after.rows[len(before.rows):]:
        rows.append(snapshot.append(where, rows, {k: v for k, v in row.items() if k != "previous"}))
    after.rows[:] = rows


def question(root, *, hypothesis, counterexample, stop, goal="G0", nodes=(), parent=None, route=None):
    for value in (hypothesis, counterexample, stop):
        registry.public_text(value)
    if route is not None:
        registry.load(folder(root)).get("route", route)
    key = registry.append(folder(root), "question", dict(origin="registered", hypothesis=hypothesis, nodes=list(nodes),
                                                         counterexample=counterexample, stop=stop, goal=goal, parent=parent))
    if route is not None:
        assign(root, question=key, route=route, reason="立项时归入")
    return key


def route(root, *, title, aim, parent=None):
    """新开一条研究路线，或者在已有路线下开一个分支。"""
    registry.public_text(title, 40)
    registry.public_text(aim)
    return registry.append(folder(root), "route", dict(origin="registered", title=title, aim=aim, parent=parent))


def assign(root, *, question, route, reason):
    registry.public_text(reason)
    return registry.append(folder(root), "link", dict(question=question, route=route, reason=reason))


def place(root, *, question, reason, nodes=()):
    """补写或改写问题对应的算法地图节点。地图上没有对应方向时不给节点，只写理由。"""
    registry.public_text(reason)
    chart = json.loads((guard.SOURCE/CHART).read_text(encoding="utf-8"))
    lost = sorted(set(nodes) - {x["id"] for x in chart["nodes"] + chart["hypotheses"]})
    require(not lost, f"04 §4：算法地图上没有节点 {lost}")
    return registry.append(folder(root), "place", dict(question=question, nodes=list(nodes), reason=reason))


def conclude(root, *, route, dataset, state, text, next, cause=None, basis=(), author="agent"):
    """路线在一个数据集上的去向。依据是当前有效的问题结论编号。"""
    for value in (text, next):
        registry.public_text(value)
    book = registry.load(folder(root))
    return registry.append(folder(root), "verdict", dict(route=route, dataset=dataset, state=state, cause=cause, text=text, next=next,
                                                         basis=list(basis), supersedes=book.verdict_head(route, dataset), author=author))


def design(root, *, question, study, after=None, reason=None, title=None):
    """冻结一份设计，同时写明它从哪一步来。必需的对照由规则补全，不由研究者挑选。

    `after` 是前一步的设计编号，新起点给 None。同一做法换窗口、换种子的复验沿用原来的来历，两项都给 None。
    """
    data = study["data"]
    book = registry.load(folder(root))
    again = _same(book, study)
    if again:
        require(after is None and reason is None, f"04 §4：{again} 已经是同一做法，这次是复验，不用再写来历")
    else:
        require(reason is not None, "04 §4：须写明从哪一步来（--after 设计编号，新起点写 none）和理由（--why）")
        registry.public_text(reason)
        if after is not None:
            require(book.get("design", after)["role"] == "network", "04 §4：前一步须是网络设计")
    require(len(data["anchors"]) == 1, "04 §4：一份设计只对应一个训练窗，多个窗口分别登记")
    key = registry.append(folder(root), "design", dict(
        origin="registered", question=question, role="network", study=digest(study), recipe=digest(study["recipe"]),
        dataset=data["dataset"], anchor=data["anchors"][0], span=data["span"], tasks=data["tasks"], seeds=study["seeds"],
        needs=registry.required(data["tasks"])))
    if not again:
        step(root, design=key, after=after, reason=reason, title=title)
    return key


def lineage(book, known):
    """登记里每一步从哪来。看板和命令行共用。"""
    rows = [dict(d, id=k) for k, d in book.records["design"].items() if d["role"] == "network"]
    return path.steps(rows, known, [dict(s, id=k) for k, s in book.records["step"].items()])


def _same(book, study):
    """同一数据集上配方相同的早先设计。"""
    return next((k for k, d in book.records["design"].items() if d["role"] == "network"
                 and (d["dataset"], d["recipe"]) == (study["data"]["dataset"], digest(study["recipe"]))), None)


def step(root, *, design, after, reason, title=None, author="agent"):
    """写明或改写一份设计从哪一步来。看板按配方比对得出的来历，也用它确认。

    `title` 是这一步在看板上的名称，写实际做法，例如“微调两轮，全程冻结骨干”。不写时看板按配方取名。
    """
    registry.public_text(reason)
    if title is not None:
        registry.public_text(title, 40)
    book = registry.load(folder(root))
    return registry.append(folder(root), "step", dict(design=design, after=after, title=title, reason=reason,
                                                      supersedes=book.step_of(design), author=author))


def untold(book):
    """事先登记、却没写从哪一步来的设计。复验沿用同一配方已写的来历。历史设计由配方比对给出，不催。"""
    told = {(d["dataset"], d["recipe"]) for d in (book.records["design"][s["design"]] for s in book.records["step"].values())}
    seen, rows = set(), []
    for k, d in book.records["design"].items():
        key = (d["dataset"], d["recipe"])
        if d["role"] == "network" and d["origin"] == "registered" and key not in told | seen:
            rows.append(k)
        if d["role"] == "network":
            seen.add(key)
    return rows


def ticket(root, *, design, reason=None, of=None, note=None):
    """交给执行端的小型票据。同一设计已有执行时必须写明重跑原因。"""
    book = registry.load(folder(root))
    row = book.get("design", design)
    require(row["role"] == "network" and row["study"], "04 §4：只能为网络设计开票据，强树随网络设计一起核对")
    require(design not in untold(book), f"04 §4：{design} 还没写从哪一步来，先运行 step --design {design} --after … --why …")
    runs = [k for k, x in book.records["execution"].items() if x["design"] == design]
    require(bool(runs) == bool(reason), f"03 §4.2：该设计已有执行 {runs}，须写明重跑原因" if runs
            else "03 §4.2：该设计还没有执行，不需要重跑原因", "DUPLICATE" if runs else "SCHEMA_INVALID")
    rerun = None
    if reason:
        require(reason in registry.RERUNS and of in runs and note and note.strip(),
                f"04 §4：重跑须给出原因 {registry.RERUNS}、对应的执行编号和说明")
        rerun = dict(of=of, reason=reason, note=note)
    return dict(schema=TICKET, question=row["question"], design=design, study=row["study"],
                needs=sorted([n["reference"], n["task"]] for n in row["needs"]), rerun=rerun, registry=digest(book.rows[-1]))


def decide(root, *, question, outcome, text, scope, next, basis=(), author="agent", goal=None):
    for value in (text, scope, next):
        registry.public_text(value)
    book = registry.load(folder(root))
    return registry.append(folder(root), "decision", dict(question=question, basis=list(basis), outcome=outcome, goal=goal,
                                                          text=text, scope=scope, next=next, supersedes=book.head(question),
                                                          author=author))


def cause(root, *, batch, value, text):
    """补记历史批次的重跑原因，或批次中止、失败的原因。重跑原因查不到就不要写。"""
    registry.public_text(text)
    book = registry.load(folder(root))
    found = [k for k, x in book.records["execution"].items() if x["batch"] == batch
             and (x["evidence"] or book.progress[k] in ("failed", "stopped"))]
    require(len(found) == 1, f"04 §4：第 {batch} 批没有带回执或已中止的登记")
    return registry.append(folder(root), "status", dict(execution=found[0], line="cause", value=value, reason=text, proof=None))


def pending(book, now=None):
    """要人或 Agent 处理的事：清账超过一天没有决定的问题、缺少的对照、依据失效的结论，没有归入路线或没有
    对应算法地图的问题、没写来历的设计、没写原因的中止批次和该下结论的路线。"""
    now = now or datetime.now(timezone.utc)
    closed = {}
    for row in book.rows:
        r = row["record"]
        if row["kind"] == "status" and (r["line"], r["value"]) == ("validity", "usable"):
            closed[r["execution"]] = datetime.fromisoformat(row["at"])
    rows, view = [], book.view()
    for q in view["questions"]:
        fresh = {book.records["comparison"][c]["candidate"]["execution"] for c in q["undecided"]}
        late = sorted(x for x in fresh if now - closed[x] > OVERDUE)
        if q["status"] == "needs_review":
            rows.append(dict(question=q["id"], kind="needs_review", items=[q["decision"]]))
        if late:
            rows.append(dict(question=q["id"], kind="no_decision", items=late))
        if q["missing_controls"]:
            rows.append(dict(question=q["id"], kind="missing_control",
                             items=[f"{m['design']} {m['reference']} {m['task']}" for m in q["missing_controls"]]))
        bare = [d for d in untold(book) if book.records["design"][d]["question"] == q["id"]]
        if bare:
            rows.append(dict(question=q["id"], kind="no_step", items=bare))
        if book.route_of(q["id"]) is None:
            rows.append(dict(question=q["id"], kind="no_route", items=[]))
        if not book.placed(q["id"])[1]:
            rows.append(dict(question=q["id"], kind="no_node", items=[]))
        halted = [x["id"] for x in q["executions"] if x["progress"] in ("failed", "stopped") and not x["cause"]]
        if halted:
            rows.append(dict(question=q["id"], kind="no_cause", items=halted))
    state = {q["id"]: q["status"] for q in view["questions"]}
    for r in view["routes"]:
        moved = [d for d, c in r["current"].items() if c["status"] == "needs_review"]
        if moved:
            rows.append(dict(route=r["id"], kind="route_review", items=moved))
        # 直属问题都有结论，路线却没有。只有分支、没有直属问题的上级路线不催。
        bare = [d for d in book.datasets(r["questions"]) if d not in r["current"]]
        if bare and all(state[q] not in ("open", "needs_review") for q in r["questions"]):
            rows.append(dict(route=r["id"], kind="no_verdict", items=bare))
    return rows


def todo(root):
    """简报用的待办摘要：每类一行，写明怎么处理和涉及哪些问题或路线。明细用 pending 查。"""
    book = registry.load(folder(root))
    rows = pending(book)
    # 中止批次按批次号认，其余按问题或路线。
    names = lambda r: ([f"第 {book.records['execution'][x]['batch']} 批" for x in r["items"]] if r["kind"] == "no_cause"
                       else [r.get("question") or r["route"]])
    return [dict(kind=kind, action=action, items=[n for r in rows if r["kind"] == kind for n in names(r)])
            for kind, action in TODO.items() if any(r["kind"] == kind for r in rows)]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path, help="研究工作区")
    sub = parser.add_subparsers(dest="action", required=True)
    one = sub.add_parser("sync")
    one.add_argument("--trees", type=Path, help="强树批次的归档目录。登记一次后定时同步会自动读它")
    one = sub.add_parser("reuse-trees", help="只读复核已清账的强树能否补齐同输入比较")
    one.add_argument("--apply", action="store_true", help="只追加核验通过的比较，不派发训练")
    one = sub.add_parser("cause")
    one.add_argument("--batch", type=int, required=True)
    one.add_argument("--value", choices=(*registry.CAUSES, *registry.HALTS), required=True,
                     help="重跑用 "+"、".join(registry.CAUSES)+"，中止或失败用 "+"、".join(registry.HALTS))
    one.add_argument("--text", required=True)
    sub.add_parser("pending")
    sub.add_parser("view")
    one = sub.add_parser("question")
    for key in ("hypothesis", "counterexample", "stop"):
        one.add_argument("--"+key, required=True)
    one.add_argument("--goal", default="G0")
    one.add_argument("--node", dest="nodes", action="append", default=[], help="算法地图节点，可重复给出")
    one.add_argument("--parent")
    one.add_argument("--route", help="归入哪条研究路线")
    one = sub.add_parser("route")
    one.add_argument("--title", required=True)
    one.add_argument("--aim", required=True)
    one.add_argument("--parent", help="上级路线")
    one = sub.add_parser("assign")
    for key in ("question", "route", "reason"):
        one.add_argument("--"+key, required=True)
    one = sub.add_parser("place")
    for key in ("question", "reason"):
        one.add_argument("--"+key, required=True)
    one.add_argument("--node", dest="nodes", action="append", default=[], help="算法地图节点，可重复给出。确实没有对应的就不写")
    one = sub.add_parser("conclude")
    for key in ("route", "dataset", "text", "next"):
        one.add_argument("--"+key, required=True)
    one.add_argument("--state", choices=registry.STATES, required=True)
    one.add_argument("--cause", choices=registry.STOPS, help="搁置或终止的原因")
    one.add_argument("--basis", action="append", default=[], help="当前有效的问题结论编号，可重复给出")
    one = sub.add_parser("design")
    one.add_argument("--question", required=True)
    one.add_argument("--study", type=Path, required=True)
    one.add_argument("--after", help="前一步的设计编号，新起点写 none。同一配方的复验不用写")
    one.add_argument("--why", dest="reason", help="为什么走这一步")
    one.add_argument("--title", help="这一步的名称，写实际做法，不写编号或字母")
    one = sub.add_parser("step")
    one.add_argument("--design", required=True)
    one.add_argument("--after", required=True, help="前一步的设计编号，新起点写 none")
    one.add_argument("--why", dest="reason", required=True, help="为什么走这一步")
    one.add_argument("--title", help="这一步的名称，写实际做法，不写编号或字母")
    sub.add_parser("path")
    one = sub.add_parser("ticket")
    one.add_argument("--design", required=True)
    one.add_argument("--rerun", dest="reason", choices=registry.RERUNS)
    one.add_argument("--of")
    one.add_argument("--note")
    one = sub.add_parser("decide")
    for key in ("question", "outcome", "text", "scope", "next"):
        one.add_argument("--"+key, required=True)
    one.add_argument("--basis", action="append", default=[])
    one.add_argument("--confirm", metavar="层级:任务:结果",
                     help="只登记负责人已经确认的目标层级，例如 G0:drop_50:reached。Agent 不得代为确认")
    args = vars(parser.parse_args(argv))
    root, action = args.pop("root").absolute(), args.pop("action")
    try:
        if action == "sync":
            if args["trees"]:
                tree_folders(root, args["trees"].absolute())
            result = sync(root, guard.SOURCE)
            result = dict(counts=result["book"].view()["counts"], problems=result["problems"], waiting=result["waiting"],
                          gaps=registry_import.gaps(result["book"]))
        elif action == "reuse-trees":
            from rsi import tree_reuse
            result = tree_reuse.review(root, guard.SOURCE, **args)
        elif action == "cause":
            result = dict(id=cause(root, **args))
        elif action == "path":
            result = lineage(registry.load(folder(root)), bodies(root, guard.SOURCE))
        elif action in ("pending", "view"):
            book = registry.load(folder(root))
            result = pending(book) if action == "pending" else book.view()
        elif action == "decide":
            goal = args.pop("confirm")
            if goal:
                key, task, value = (goal.split(":") + [None]*3)[:3]
                args.update(author="owner", goal=dict(key=key, task=task, result=value))
            result = dict(id=decide(root, **args))
        elif action == "ticket":
            result = ticket(root, **args)
        else:
            if action == "design":
                args["study"] = read(args["study"].absolute())
            if action in ("design", "step") and args["after"] == "none":
                require(args["reason"] is not None, "04 §4：新起点也要写理由（--why）")
                args["after"] = None
            result = dict(id=dict(question=question, design=design, step=step, route=route, assign=assign, place=place, conclude=conclude)[action](root, **args))
    except Blocked as exc:
        parser.exit(1, f"{exc}\n")
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, separators=(",", ":")) if action == "ticket"
          else json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
