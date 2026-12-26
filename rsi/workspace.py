"""04 §4。研究工作区的定位、简报和交接记录。不跑研究、不派发、不签发，证据只读。

研究结论仍只在 `rsi.cycle` 的追加索引里。这里另记的进度日志只回答"Codex 做到哪一步了"，
是交接线索，不是执行凭据：任务完成与否只认服务只读投递的回传件。

放在 rsi/ 而不是 tools/：tools/ 计入交付源码摘要，改一行就会让冻结计划和既有回执全部失配。
"""
import argparse
from datetime import datetime, timezone
import re
import subprocess
from pathlib import Path

from rsi import cycle, experience, guard, handoff, inquiry, priors, research, snapshot, station, trace
from rsi.schema import Blocked, canonical, decode, digest, fields, plain, read, require, save

CONFIG = "workspace.json"
SCHEMA = "research-progress-v1"
# 只收人能自报的节点。"已完成" 不在其中，它只能由独立回传件证明。
STAGES = ("developing", "blocked", "adopted", "submitted", "failed", "abandoned", "analyzing")
# 可随交接记录带给下一会话的研究参数。输出、记忆和回传目录由工作区决定，不在这里覆盖。
ARGUMENTS = ("--reference", "--strategy", "--limit", "--discover", "--scale-by", "--tolerance",
             "--levels", "--replica")
FROZEN = Path("recipes") / "next_transfer.json"
# 批次到了这些状态就不再等结果。后两种结束了但没有可引用的结果。
ENDED = ("completed", "indexed", "analyzed", "stopped", "closed_without_result")
HALTED = ("stopped", "closed_without_result")


def settings(root):
    """工作区位置由调用方显式给出。没有配置时，记忆就放在工作区里。"""
    path = root / CONFIG
    if not path.exists():
        return dict(memory=root / "memory", archive=None)
    doc = read(path)
    fields(doc, "memory archive")
    require(type(doc["memory"]) is str and doc["memory"]
            and (doc["archive"] is None or type(doc["archive"]) is str and doc["archive"]),
            "04 §4：工作区配置不完整")
    return dict(memory=plain(root / doc["memory"]),
                archive=plain(root / doc["archive"]) if doc["archive"] else None)


def configure(root, memory=None, archive=None):
    """首次定位时记下外部记忆或回传根目录。已有配置不静默改指向，避免接到另一条研究线上。"""
    old = settings(root)
    new = dict(memory=plain(memory) if memory else old["memory"],
               archive=plain(archive) if archive else old["archive"])
    if (root / CONFIG).exists():
        require(new["memory"] == old["memory"] and (old["archive"] is None or new["archive"] == old["archive"]),
                "04 §4：工作区已指向其他记忆或回传目录，核对后删除配置再登记")
    if new["archive"]:
        require(new["archive"].is_dir(), "03 §1.1：回传根目录不存在")
        # 服务投递目录与研究宿主的写入区不能互相包含。
        guard.disjoint(new["archive"], root)
        guard.disjoint(new["archive"], new["memory"])
    # 工作区内的记忆记相对位置，整个目录搬走后仍能接续。
    memory = new["memory"].relative_to(root) if new["memory"].is_relative_to(root) else new["memory"]
    save(root / CONFIG, dict(memory=str(memory), archive=new["archive"] and str(new["archive"])),
         replace=True)


def progress(root):
    """按序号读取追加的交接记录。缺页或改写即报错，不挑能读的部分续用。"""
    return snapshot.chain(root / "progress", "研究交接记录")


def pages(memory):
    """研究记忆页的正文，按序号排列。完整链校验在 `cycle.restore`，这里只核对单页摘要。"""
    for path in sorted(memory.glob("*.json")) if plain(memory).exists() else []:
        entry = read(plain(path))
        fields(entry, "body sha256")
        require(entry["sha256"] == digest(entry["body"]), "04 §4：研究记忆页损坏")
        yield entry["body"]


def git(code, *args):
    result = subprocess.run(["git", "-C", str(code), *args], capture_output=True, text=True, timeout=60)
    return result.stdout.rstrip() if result.returncode == 0 else None


def merged(code, pull, head):
    """00§5.2。只看本地已取回的主干，不联网，也不把"PR 已关闭"当成已合入。"""
    ref = next((r for r in ("refs/remotes/origin/main", "refs/heads/main") if git(code, "rev-parse", "-q", "--verify", r)),
               None)
    if ref is None:
        return False
    # merge-base 成功时没有输出，git() 以空字符串表示成功、None 表示失败。
    if head and git(code, "merge-base", "--is-ancestor", head, ref) is not None:
        return True
    # 压缩合并后候选提交不在主干上，此时只认主干提交标题里的编号。
    titles = (git(code, "log", "--format=%s", ref) or "").splitlines()
    mark = re.compile(rf"\(#{pull}\)$|^Merge pull request #{pull} from ")
    return any(mark.search(title) for title in titles)


def blocked(marks, code):
    """尚未了结的受阻事项，按（PR，研究）逐项保存。一个待审 PR 只挡住依赖它的研究，不挡住其他方向。

    `merged` 指这个 PR 已合入。`resumable` 指该研究依赖的全部 PR 都已合入。
    """
    found = {}
    for mark in marks:
        if mark["stage"] == "blocked":
            found[mark["pull"], mark["study_sha256"]] = mark
        elif mark["stage"] in ("submitted", "abandoned"):
            # 依赖满足后真正提交，或明确放弃，才算了结。中间的开发和分析记录不清除阻塞。
            found = {key: m for key, m in found.items() if key[1] != mark["study_sha256"]}
    done = {key: merged(code, key[0], m["commit"]) for key, m in found.items()}
    return [dict(pull=n, study_sha256=study, reason=m["intent"], then=m["next_action"],
                 branch=m["branch"], protected=m["protected"], merged=done[n, study],
                 resumable=all(ok for (_, other), ok in done.items() if other == study))
            for (n, study), m in sorted(found.items())]


def sources(root, code):
    """可以被引用的历史经验：已入库的回执、公开登记的批次和 06 经验条目。编不出来的来源不收。"""
    last = list(pages(settings(root)["memory"]))[-1:]
    known = {p.source for p in priors.PRIORS} | {"pilot", "bridge", "grouping"}
    known.update(*(body["receipts"].values() for body in last))
    for name, key in (("rounds.json", None), ("window-studies.json", "studies")):
        path = code / "doc" / "research" / name
        if path.exists():
            # rounds.json 是数组，不能用只收对象的 schema.read。
            table = decode(path.read_bytes())
            known.update(row["key"] for row in (table[key] if key else table))
    return known


def reuse(root, code, uses):
    """每条写成 来源=它影响了哪项决策。只列来源不写影响，等于没说明是否真的采纳。"""
    rows = []
    known = sources(root, code) if uses else ()
    for item in uses:
        source, _, influence = item.partition("=")
        require(source in known, f"04 §4：找不到历史经验 {source}，只可引用已入库回执、已登记批次或 06 条目")
        require(influence.strip(), "04 §4：须写明这条经验影响了哪项决策，格式为 来源=影响")
        rows.append(dict(source=source, role="declared", influence=influence.strip()))
    return rows


def checkpoint(root, code, *, stage, intent, next_action, study=None, batch=None, arguments=(),
               pull=None, why=None, uses=(), learned=(), adjust=None):
    """在关键节点追加一页。代码位置从仓库读取，不靠研究者抄写。"""
    require(stage in STAGES, f"04 §4：阶段只能是 {'、'.join(STAGES)}；实验完成只认独立回传件")
    require(all(type(v) is str and v.strip() for v in (intent, next_action)), "04 §4：须写明研究意图和下一步")
    # argparse 也认 --x=y。拆开保存，恢复时只按一种写法复核。
    arguments = [part for a in arguments
                 for part in (a.split("=", 1) if type(a) is str and a.startswith("--") else [a])]
    require(all(type(a) is str and a and (not a.startswith("-") or a in ARGUMENTS)
                for a in arguments) and (not arguments or arguments[0].startswith("-")),
            f"04 §4：只可交接研究参数 {' '.join(ARGUMENTS)}")
    require((pull is not None) == (stage == "blocked") and (pull is None or type(pull) is int and pull > 0),
            "00§5.2：记 blocked 须用 --pull 指明等待合入的 PR 编号，其他阶段不带此参数")
    require(all(type(v) is str and v.strip() for v in (*learned, *(v for v in (why, adjust) if v is not None))),
            "04 §4：决策理由、新知识和策略变化不能为空")
    uses = reuse(root, code, uses)
    rows = progress(root)
    if study is None:
        # 只读记忆页。回传目录暂时不可达时，也要能保存进度。
        bodies = list(pages(settings(root)["memory"]))
        # 待采纳提案就是眼前跟踪的题目。
        doc = ((bodies[-1].get("offer") or bodies[-1]["pending"]) if bodies
               else (_frozen(code) or {}).get("study"))
        require(doc is not None, "04 §4：尚无研究题目，须用 --study 指明")
        study = digest(doc)
    require(len(study) == 64 and set(study) <= set("0123456789abcdef"), "04 §4：研究摘要格式错误")
    require(batch is None or stage in ("submitted", "failed", "abandoned"), "04 §4：此阶段没有执行批次")
    require(batch is not None or stage != "submitted", "04 §4：记 submitted 须用 --batch 指明执行端投递回传的目录")
    held = [b["pull"] for b in blocked(rows, code) if b["study_sha256"] == study and not b["merged"]]
    require(stage != "submitted" or not held,
            f"00§5.2、03§4.2：本题依赖的 PR {held} 尚未合入，不得提交执行。先推进其他方向")
    noted = bool(why or uses or learned or adjust)
    visible = visible_batches(root, study) if noted or stage in ("adopted", "submitted") else None
    halted = (sorted(r["batch"] for r in visible if r["state"] in HALTED)
              if stage == "adopted" and visible is not None else None)
    changed = git(code, "status", "--porcelain", "--untracked-files=all")
    body = dict(schema=SCHEMA, previous=digest(rows[-1]) if rows else None, stage=stage, study_sha256=study,
                intent=intent, next_action=next_action, batch=str(plain(batch)) if batch else None, halted=halted,
                arguments=arguments, commit=git(code, "rev-parse", "HEAD"),
                branch=git(code, "rev-parse", "--abbrev-ref", "HEAD"),
                uncommitted=changed.splitlines() if changed else [],
                # 没填就是没有说明，读的人按未知处理，不从别处推断补上。
                why=why, uses=uses, learned=list(learned), adjust=adjust, visible=visible,
                round=len(list(settings(root)["memory"].glob("*.json"))),
                written=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    if pull is not None:
        version = plain(code / "PROTECTED_VERSION")
        body.update(pull=pull, protected=version.read_text().strip() if version.exists() else None)
    # 独占创建。并发会话抢到同一页时报冲突，不互相覆盖。
    save(root / "progress" / f"{len(rows)+1:08}.json", dict(body=body, sha256=digest(body)))
    return body


def visible_batches(root, key):
    """写这页交接时已经看得到的本题批次和归属不明的批次。读不到回传时返回 None，之后按先后不明处理。

    结果可能已经投递、只是还没有研究轮次去读，所以直接看投递目录，不等追溯记录。
    """
    try:
        where = settings(root)
        bodies = list(pages(where["memory"]))
        receipts = bodies[-1]["receipts"] if bodies else {}
        archives = list(bodies[-1]["archives"]) if bodies else []
        if where["archive"] and str(where["archive"]) not in archives:
            archives.append(str(where["archive"]))
        if snapshot.frozen(where["memory"]):
            archives = []
        rows = batches(archives, {})
        # 逐份指定的回执不在回传根目录下，同样已经可见。
        for path in sorted(set(receipts) - {r["path"] for r in rows}):
            rows.append(dict(path=path, state="indexed", returned=True,
                             study_sha256=digest(experience.load(plain(Path(path)))["study"])))
        return [dict(batch=r["path"], state=r["state"], returned=bool(r.get("returned"))) for r in rows
                if r.get("study_sha256", key) == key]
    except (Blocked, OSError):
        return None


def _frozen(code):
    """仓库里当前采纳的冻结研究。它只说明采纳了什么，不说明是否提交过。"""
    path = code / FROZEN
    doc = read(path) if path.exists() else {}
    return doc if isinstance(doc.get("study"), dict) else None


def batches(archives, receipts, decisions=()):
    """逐批按服务投递的文件归类。目录存在本身不代表在跑，更不代表成功。

    判定次序用 `station.phase`，与站点账本一致。这里只读研究归属，签收、清账与回传之间的内容对账
    仍由 `research_agent --series` 执行。
    """
    rows = []
    for root in archives:
        root = plain(Path(root))
        handoff._immutable(root)
        for child in sorted(p for p in root.iterdir() if p.is_dir()):
            row = dict(path=str(child))
            phase = station.phase(child)
            # 站点服务的签收件说明本批已经受理，也说明它是哪项研究。
            signed = (child / "research-accepted.json").exists()
            if signed:
                study = handoff._input(child, "research-accepted.json").get("study")
                require(type(study) is str and len(study) == 64, "03 §4.2：签收件缺研究摘要")
                row["study_sha256"] = study
            returned = (child / "round-1.json").exists()
            if returned:
                record = experience.load(plain(child))
                require(row.setdefault("study_sha256", digest(record["study"])) == digest(record["study"]),
                        "03 §1.1：签收与实际研究不符")
                # 04 §4：进展只读，供排优先级用。目标达成仍按 02 §6 的正式判定。
                row.update(returned=True, evidence=record["evidence"], goals=record["goals"])
            if phase == "stopped":
                handoff._input(child, "research-stopped.json")
                row["state"] = "stopped"
            elif returned:
                # 04 §4。一次读取可以入库多批，但只有处置页引用的原件才完成分析。
                indexed = receipts.get(str(child)) == record["evidence"]
                row["state"] = "completed"
                if indexed:
                    row["state"] = "analyzed" if record["evidence"] in decisions else "indexed"
                if signed and phase == "await_closing":
                    row["await_closing"] = True
            elif any(child.glob("closing-*.json")):
                require(not signed, "03 §1.1：站点批次的清账缺完整独立回传")
                # 清账件只证明服务停下并结清了账。没有回传件就是没有结果。
                row["state"] = "closed_without_result"
            else:
                row["state"] = "accepted" if signed else "unsettled"
            rows.append(row)
    return rows


def open_batches(marks, runs):
    """记过提交或服务已签收、尚无结果的批次。按批次跟踪，采纳记录、新提案和历史回执都盖不住。"""
    found = {}
    for mark in marks:
        if mark["stage"] == "submitted":
            found[mark["batch"]] = mark["study_sha256"]
        elif mark["stage"] in ("failed", "abandoned"):
            # 带批次时只了结那一批。不带批次时了结本题此前记下的提交。
            found = {batch: key for batch, key in found.items()
                     if batch != mark["batch"] and (mark["batch"] or key != mark["study_sha256"])}
    # 服务签收是独立证据，自报的失败盖不住它。
    found.update((r["path"], r["study_sha256"]) for r in runs if r["state"] == "accepted")
    ended = {r["path"] for r in runs if r["state"] in ENDED}
    return [dict(study_sha256=key, batch=batch) for batch, key in found.items() if batch not in ended]


def lifecycle(study, decision, excluded, history, runs, marks, waiting, adopted, review, held=()):
    """返回当前题目的执行状态。独立回传优先于自报记录，自报记录优先于代码树里的采纳情况。"""
    key = digest(study)
    status = decision.get("status")
    mine = [r for r in runs if r.get("study_sha256") == key]
    if any(r["state"] == "completed" for r in mine):
        return "completed"
    # 未结批次优先于历史回执。同一研究改代码后复跑，研究摘要不变。
    if any(b["study_sha256"] == key for b in waiting):
        return "submitted"
    # 本题和父题可以同时到达。顶层状态必须指向当前研究，不能借父题的处置清掉待办。
    pending = [item for item in review if item["study"] == key]
    if pending:
        if not any(item["same_version"] for item in pending) or (
                decision.get("parent") == key and status == "receipt_not_comparable"):
            return "not_comparable"
        return "pending_review"
    if any(digest(r["study"]) == key and r["evidence"] not in excluded for r in history):
        if status in ("needs_hypothesis", "stop", "hold") and decision["parent"] == key:
            return status
        return "not_comparable" if status in ("receipt_not_comparable", "await_feedback") else "analyzed"
    # 批次已有回传件的提交记录已经了结，不能让缺陷复验前的旧记录冒充在途。
    settled = {r["path"] for r in runs if r["state"] == "analyzed"}
    last = next((m for m in reversed(marks) if m["study_sha256"] == key and m["batch"] not in settled
                 and m["stage"] in ("submitted", "failed", "abandoned", "adopted")), None)
    wait = [b["resumable"] for b in held if b["study_sha256"] == key]
    if wait:
        return "resumable" if all(wait) else "blocked"
    if last and last["stage"] in ("failed", "abandoned"):
        return last["stage"]
    if last and last["stage"] == "submitted":
        # 未结批次已在上面处理。走到这里，该批次已经结束而没有本题的结果。
        return "failed" if last["batch"] in {r["path"] for r in runs if r["state"] in HALTED} else "unknown"
    halted = {r["path"] for r in mine if r["state"] in HALTED}
    if halted:
        if not last:
            return "failed"
        # 采纳记录带着当时看得到的终结批次，不比较研究机和服务端的时钟。
        if last.get("halted") is None:
            return "unknown"
        if halted - set(last["halted"]):
            return "failed"
    # 依据回执可能在提出候选之后才被排除，不等下一轮研究改写处置。
    if status in ("basis_defective", "withdrawn") or decision.get("evidence") in excluded:
        return "basis_defective"
    # 有说不清归属的批次时，任何"尚未提交"的推断都可能导致重复训练。
    claimed = {m["batch"] for m in marks if m["batch"]}
    if any(r["state"] == "unsettled" and r["path"] not in claimed for r in runs):
        return "unknown"
    return "adopted" if adopted else "generated"


# 这些状态下没有待核实的实验，未完成的开发就是眼前要续做的事。
IDLE = ("empty", "generated", "adopted", "analyzed", "needs_hypothesis", "stop", "hold", "failed",
        "abandoned", "basis_defective", "not_comparable")
ADVICE = {
    "empty": "尚无研究记忆和采纳的研究。读研究计划与公开结果，提出可证伪假设并登记首个研究。",
    "developing": "算法开发未完成。对照交接记录和未提交改动续做，通过测试后重新登记研究，再进入实验。",
    "blocked": "本题依赖的 PR 尚未合入。保留分支和本页上下文，不提交依赖它的实验；从其他候选、反例或新假设里另选可执行方向继续。",
    "resumable": "本题依赖的 PR 已合入主干。同步主干，核对执行端安装的受保护版本，重新编译登记后按授权提交，并记 submitted。",
    "generated": "本候选尚未采纳和提交。复核假设与对照，按授权采纳到 recipes/next_transfer.json。",
    "adopted": "研究已写进代码树，但没有提交记录。先向执行端核实是否已提交；确认没有后按授权提交，并记 submitted。",
    "submitted": "已记为提交，尚无回传件。向执行端核实是在跑、失败还是未受理；核实前不得重复提交或重训。",
    "unknown": "有归属或先后说不清的批次。向执行端核实它们对应哪项研究、现在是否有效，核实前不提交新训练。",
    "completed": "回传件已到、尚未分析。运行给出的研究轮次命令。",
    "pending_review": "本题回执已读取但尚未逐件处置。按 pending_review 中对应证据的命令复核。",
    "analyzed": "本题回执已分析。按最后一次交接处置继续。",
    "needs_hypothesis": "当前搜索空间已无可用候选。分析停滞原因和反例，提出新假设，必要时实现新组件后重新登记。",
    "stop": "按预登记判据停止本题。保留负例，换问题或新机制。",
    "hold": "证据不完整。先补齐目标有效数、接收链或复验，再决定方向。",
    "not_comparable": "有本题回执但与当前版本、输入或对照组不可比。指定 --reference，或在生成版本上复核。",
    "failed": "本题执行失败或被服务中止，没有可引用的结果。查明原因，在原授权范围内修正后重新登记，不重复投递同一批。",
    "abandoned": "本题已放弃。从本轮其他候选、历史反例或新假设里选下一题。",
    "basis_defective": "依据回执已标记缺陷或所在批次已中止。不采纳原候选，换种子复验当前研究。",
    "evidence_unverifiable": "记忆、回传件或安装配方核对失败，不能据此推断进度。先按 reason 修复。",
}


def brief(root, code, *, model=None):
    """新会话的第一份材料。只给当前题目和要紧线索，历史结论按需另查。"""
    where = settings(root)
    marks = progress(root)
    last = marks[-1] if marks else None
    result = dict(schema="research-brief-v1", workspace=str(root), memory=str(where["memory"]),
                  checkpoint=last, execution_authorized=False)
    head = git(code, "status", "--porcelain", "--untracked-files=all")
    result["code"] = dict(commit=git(code, "rev-parse", "HEAD"), branch=git(code, "rev-parse", "--abbrev-ref", "HEAD"),
                          uncommitted=head.splitlines()[:20] if head else [], source=guard.code_digest(code))
    try:
        bodies = list(pages(where["memory"]))
        known = bodies[-1]["archives"] if bodies else []
        # 首次登记的回传根目录记忆里还没有，须一并交给恢复流程核验。
        state, history = cycle.restore(where["memory"], where["archive"], [], None)
        # 恢复时会把新到的回执一并读入，是否分析过须看最后一页记忆里的登记。
        decisions = {b["decision"]["evidence"] for b in bodies if b["decision"].get("decision")}
        runs = batches(state["archives"], bodies[-1]["receipts"] if bodies else {}, decisions)
        installed = research.installed_recipes(code)
    except (Blocked, OSError) as exc:
        return dict(result, state="evidence_unverifiable", reason=str(exc),
                    advice=ADVICE["evidence_unverifiable"])
    log = inquiry.journal(inquiry.agenda(history), state["events"])
    # 排除集含缺陷和中止批次两类。简报的 defects 只列处置记录标过缺陷的。
    excluded = set(log["excluded"])
    defects = sorted({t["event"]["evidence"] for t in log["trace"] if t["event"]["action"] == "defect"})
    decision = state.get("decision") or {}
    frozen = _frozen(code)
    current = state.get("pending") or (frozen and frozen["study"])
    # 研究记忆把待采纳提案单独存放，收到匹配回传前当前题目不变。要跟进的是提案。
    study = state.get("offer") or current
    waiting = open_batches(marks, runs)
    held = blocked(marks, code)
    result.update(blocked=held,
                  rounds=state["sequence"], archives=state["archives"],
                  # 已分析且结清的批次不再列出，避免简报随历史增长。
                  batches=[r for r in runs if r["state"] != "analyzed" or r.get("await_closing")],
                  defects=defects, in_flight=waiting,
                  notes=state["notes"][-3:])
    # 多批同时到达时逐件列出可复核依据，不按目录顺序猜测真实末批。
    review = []
    for batch in runs:
        if batch["state"] != "indexed" or batch["evidence"] in excluded:
            continue
        record = next(r for r in history if r["evidence"] == batch["evidence"])
        proof = record["provenance"]
        same = bool(proof and proof["source"] == result["code"]["source"])
        review.append(dict(study=batch["study_sha256"], evidence=batch["evidence"],
                           source=proof and proof["source"], same_version=same,
                           action=record["primary"]["action"], diagnosis=inquiry.diagnosis(record),
                           conditions=inquiry.precedents(record,[record]) if proof else [],
                           factor=record["study"]["factor"], execution_authorized=False))
    result["pending_review"] = review
    if decision:
        result["decision"] = {k: decision[k] for k in ("status", "parent", "evidence", "recipient")}
        if "delivery" in decision:
            result["decision"]["delivery"] = decision["delivery"]
        result["decision"]["action"] = decision["decision"] and decision["decision"]["action"]
    if study:
        adopted = digest(study) in installed
        result["study"] = dict(sha256=digest(study), factor=study["factor"], level=study["level"],
                               question=study["question"], scope=study["data"], seeds=study["seeds"],
                               adopted=adopted,
                               proposed_from=digest(current) if digest(current) != digest(study) else None)
        result["state"] = lifecycle(study, decision, excluded, history, runs, marks, waiting, adopted, review, held)
    else:
        result["state"] = "empty"
    if (last and last["stage"] == "developing" and result["state"] in IDLE
            and (not study or last["study_sha256"] == digest(study))):
        result["state"] = "developing"
    result["advice"] = ADVICE[result["state"]]
    changed = decision.get("source") not in (None, result["code"]["source"])
    result["code"]["changed_since_last_round"] = changed
    warnings = []
    if review:
        warnings.append("有已读取但未逐题处置的回执，见 pending_review。按原实现复核异版证据，禁止重复提交。")
    if changed:
        warnings.append("交付代码与上一轮不同：旧回执在当前版本只作线索。开发完成后重新登记；"
                        "要复核旧结论，请在生成它的提交上运行研究轮次。")
    if frozen and frozen.get("source") != result["code"]["source"]:
        warnings.append("采纳的冻结计划来自另一份代码，提交前须用 rsi.research --register 重新编译。")
    if result["state"] != "completed" and any(r["state"] == "completed" for r in runs):
        warnings.append("另有回传件尚未分析，先运行研究轮次读入，再决定提交。")
    for item in held:
        if item["resumable"]:
            warnings.append(f"PR {item['pull']} 已合入，可恢复研究 {item['study_sha256'][:12]}："
                            f"{item['then']}。执行端未安装对应版本前仍会拒收。")
        elif item["merged"]:
            warnings.append(f"PR {item['pull']} 已合入，但研究 {item['study_sha256'][:12]} 依赖的其他 PR 尚未合入，继续暂缓。")
        else:
            warnings.append(f"PR {item['pull']} 仍待合入，只暂缓研究 {item['study_sha256'][:12]}，不影响其他方向。")
    if waiting:
        warnings.append("有已提交或已签收、尚无结果的批次（见 in_flight），核实前不提交新训练。")
    for run in runs:
        if run["state"] == "stopped" and run.get("returned"):
            warnings.append(f"批次 {run['path']} 已被服务中止却带有回传件。该回执不匹配提案、不作对照、不计票。")
    if any(r.get("await_closing") for r in runs):
        warnings.append("有站点批次回传已到但尚未清账（见 batches），清账前站点不接收下一批。")
    result["warnings"] = warnings
    try:
        # 登记里的待办，只提醒，不影响 state。register 依赖本模块，用到时再导入。
        from rsi import register
        result["todo"] = register.todo(root)
    except (Blocked, OSError) as exc:
        result["todo"] = None
        warnings.append(f"研究登记读不出，待办未列出：{exc}")
    try:
        # 04 §4。策略、证据或底层模型有变化才留新的一页，平时只核对。
        result["snapshot"] = snapshot.keep(code, where["memory"], model=model, archives=state["archives"])
        if not result["snapshot"]["agent"]:
            # 未登记是如实的未知，不是要处理的异常，不进 warnings。
            result["snapshot"]["note"] = "底层模型未登记，快照按未知记录。知道时用 --model 补一次，不要猜。"
    except (Blocked, OSError, ValueError) as exc:
        # 留快照是附带工作，失败只提示，不挡住科研。
        result["snapshot"] = None
        warnings.append(f"本次没有留下历史快照：{exc}")
    # 首轮把仓库采纳的研究导出到工作区。已有文件是研究者的草案，不覆盖，只指出不一致。
    if not state.get("pending") and study:
        draft = root / "study.json"
        if not draft.exists():
            save(draft, study)
        elif _digest_of(draft) != digest(study):
            warnings.append("工作区草案 study.json 与当前题目不一致。--study 指向草案，运行前核对；"
                            "要改用当前题目，先挪走草案。")
    result["command"], result["command_notes"] = command(root, where, state, known, bodies, history, excluded,
                                                         study, current, marks, result["code"]["source"])
    for item in review:
        # 为同版待办生成显式参照命令。多来源不能借用上一题的对照，也不覆盖当前草案。
        if item["same_version"]:
            target = root/"review"/(item["study"]+".json")
            record = next(r for r in history if r["evidence"] == item["evidence"])
            save(target,record["study"])
            item["command"] = ["python3","-m","tools.research_agent","--memory",str(where["memory"]),
                               "--out",result["command"][result["command"].index("--out")+1],
                               "--study",str(target),"--reference",item["evidence"]]
    return result


def _digest_of(path):
    """草案可能正改到一半。读不出来按不一致处理，不让简报失败。"""
    try:
        return digest(read(path))
    except (Blocked, OSError):
        return None


def command(root, where, state, known, bodies, history, excluded, study, current, marks, source):
    """给出下一次研究轮次的参数。记住的对照要重新核验适用性，不适用就丢掉并说明。"""
    out, n = root / "rounds", state["sequence"] + 1
    while (out / f"{n:04}").exists():
        n += 1
    args = ["python3", "-m", "tools.research_agent", "--memory", str(where["memory"]),
            "--out", str(out / f"{n:04}")]
    notes = []
    if where["archive"] and str(where["archive"]) not in known:
        args += ["--archive", str(where["archive"])]
    if not state.get("pending"):
        args += ["--study", str(root / "study.json")]
        notes.append("尚无研究记忆。--study 指向工作区草案，运行前核对它就是要研究的问题")
    reference, extra = remembered(bodies, history, excluded, study, current, marks, source)
    if reference:
        args += ["--reference", reference]
    elif reference == "":
        notes.append("同范围有多组输入版本且记住的对照已不适用，须核对后指定 --reference")
    return args + extra, notes


def remembered(bodies, history, excluded, study, current, marks, source):
    """返回（仍适用的工作对照, 其他交接参数）。空字符串表示需要对照但没有可继承的。"""
    # 取本题最近一次带参数的记录。中间记一页不带参数的进度，不应丢掉已作的选择。
    # 研究轮次分析的是当前题目，跟踪的可能是由它提出的候选，两者的记录都算本题。
    keys = {digest(doc) for doc in (study, current) if doc}
    extra = next((list(m["arguments"]) for m in reversed(marks)
                  if m["study_sha256"] in keys and m["arguments"]), [])
    chosen = []
    while "--reference" in extra:  # 重复给出时 argparse 取最后一个
        at = extra.index("--reference")
        chosen, extra = extra[at+1:at+2], extra[:at] + extra[at+2:]
    eligible = {r["evidence"]: digest(r["provenance"]) for r in history
                if study and r["evidence"] not in excluded and r.get("provenance")
                and r["provenance"]["source"] == source and r["study"]["data"] == study["data"]
                and r["study"]["recipe"]["algorithm"] == study["recipe"]["algorithm"]}
    # 只有一组输入版本时无须指定。多带一个参数，本轮标记缺陷时反而会指向已排除的回执。
    if not chosen and len(set(eligible.values())) > 1:
        # 上一次实际计票的回执就是当时的工作对照。往前找到最近一次非空的为止。
        chosen = next((b["decision"]["used"] for b in reversed(bodies) if b["decision"]["used"]), [])
    reference = next((key for key in chosen if key in eligible), None)
    if reference is None and len(set(eligible.values())) > 1:
        reference = ""
    return reference, extra


def reused(root):
    """决策追溯：每轮检索了什么、采纳了什么、影响了哪一题，以及那一题后来的独立回传。"""
    where = settings(root)
    state, history = cycle.restore(where["memory"], where["archive"], [], None)
    excluded = inquiry.journal(inquiry.agenda(history), state["events"])["excluded"]
    return trace.follow(where["memory"], history, progress(root), excluded)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="研究工作区目录，约定见 AGENTS.md")
    parser.add_argument("--memory", type=Path, help="首次定位时登记工作区外的记忆目录")
    parser.add_argument("--archive", type=Path, help="首次定位时登记服务只读回传根目录")
    parser.add_argument("--stage", choices=STAGES, help="追加一页交接记录，须同时给 --intent 和 --next")
    parser.add_argument("--intent")
    parser.add_argument("--next", dest="next_action")
    parser.add_argument("--study", help="交接记录对应的研究摘要，默认当前题目")
    parser.add_argument("--batch", type=Path, help="执行端投递本批回传的目录")
    parser.add_argument("--pull", type=int, help="仅用于 blocked：等待合入的 PR 编号，候选提交取当前 HEAD")
    parser.add_argument("--keep", action="append", default=[],
                        help="交给下一会话的研究参数，逐个给出，例如 --keep=--strategy --keep=local")
    parser.add_argument("--why", help="为什么选择、继续、暂停、放弃或切换这个方向")
    parser.add_argument("--use", action="append", default=[],
                        help="实际采纳的历史经验，写成 来源=它影响了哪项决策。来源是回执摘要、批次编号或 06 条目")
    parser.add_argument("--learned", action="append", default=[], help="本轮新增的可复用知识，可重复给出")
    parser.add_argument("--adjust", help="下一轮科研策略因此有什么变化")
    parser.add_argument("--model", help="当前研究智能体的底层模型标识，记入历史快照")
    parser.add_argument("--trace", action="store_true", help="只输出决策与经验复用的追溯结果")
    args = parser.parse_args()
    root, code = plain(args.root), guard.SOURCE
    noted = args.why or args.use or args.learned or args.adjust
    require(args.stage or not (args.intent or args.next_action or args.study or args.batch or args.keep
                          or args.pull or noted),
            "04 §4：记录进度须指定 --stage")
    if args.memory or args.archive:
        configure(root, args.memory, args.archive)
    if args.stage:
        checkpoint(root, code, stage=args.stage, intent=args.intent, next_action=args.next_action,
                   study=args.study, batch=args.batch, arguments=args.keep, pull=args.pull,
                   why=args.why, uses=args.use, learned=args.learned, adjust=args.adjust)
    print(canonical(reused(root) if args.trace else brief(root, code, model=args.model)).decode())


if __name__ == "__main__":
    main()
