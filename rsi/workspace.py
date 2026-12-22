"""04 §4。研究工作区的定位、简报和交接记录。不跑研究、不派发、不签发，证据只读。

研究结论仍只在 `rsi.cycle` 的追加索引里。这里另记的进度日志只回答"Codex 做到哪一步了"，
是交接线索，不是执行凭据：任务完成与否只认服务只读投递的回传件。

放在 rsi/ 而不是 tools/：tools/ 计入交付源码摘要，改一行就会让冻结计划和既有回执全部失配。
"""
import argparse
from datetime import datetime, timezone
import subprocess
from pathlib import Path

from rsi import cycle, experience, guard, handoff, inquiry
from rsi.schema import Blocked, canonical, digest, fields, plain, read, require, save

CONFIG = "workspace.json"
SCHEMA = "research-progress-v1"
# 只收人能自报的节点。"已完成" 不在其中，它只能由独立回传件证明。
STAGES = ("developing", "adopted", "submitted", "failed", "abandoned", "analyzing")
# 可随交接记录带给下一会话的研究参数。输出、记忆和回传目录由工作区决定，不在这里覆盖。
ARGUMENTS = ("--reference", "--strategy", "--limit", "--discover", "--scale-by", "--tolerance",
             "--levels", "--replica")
FROZEN = Path("recipes") / "next_transfer.json"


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
    rows, previous = [], None
    for n, path in enumerate(sorted((root / "progress").glob("*.json")), 1):
        entry = read(plain(path))
        fields(entry, "body sha256")
        body = entry["body"]
        require(path.name == f"{n:08}.json" and entry["sha256"] == digest(body) and body["previous"] == previous,
                "04 §4：研究交接记录损坏或缺页")
        previous = entry["sha256"]
        rows.append(body)
    return rows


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


def checkpoint(root, code, *, stage, intent, next_action, study=None, batch=None, arguments=()):
    """在关键节点追加一页。代码位置从仓库读取，不靠研究者抄写。"""
    require(stage in STAGES, f"04 §4：阶段只能是 {'、'.join(STAGES)}；实验完成只认独立回传件")
    require(all(type(v) is str and v.strip() for v in (intent, next_action)), "04 §4：须写明研究意图和下一步")
    arguments = list(arguments)
    require(all(type(a) is str and a and (not a.startswith("-") or a.split("=")[0] in ARGUMENTS)
                for a in arguments) and (not arguments or arguments[0].startswith("-")),
            f"04 §4：只可交接研究参数 {' '.join(ARGUMENTS)}")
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
    changed = git(code, "status", "--porcelain", "--untracked-files=all")
    body = dict(schema=SCHEMA, previous=digest(rows[-1]) if rows else None, stage=stage, study_sha256=study,
                intent=intent, next_action=next_action, batch=str(plain(batch)) if batch else None,
                arguments=arguments, commit=git(code, "rev-parse", "HEAD"),
                branch=git(code, "rev-parse", "--abbrev-ref", "HEAD"),
                uncommitted=changed.splitlines() if changed else [],
                written=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    # 独占创建。并发会话抢到同一页时报冲突，不互相覆盖。
    save(root / "progress" / f"{len(rows)+1:08}.json", dict(body=body, sha256=digest(body)))
    return body


def _frozen(code, name=None):
    """仓库里当前采纳的冻结研究。它只说明采纳了什么，不说明是否提交过。"""
    path = code / (FROZEN.with_name(name) if name else FROZEN)
    doc = read(path) if path.exists() else {}
    return doc if isinstance(doc.get("study"), dict) else None


def _installed(code, key):
    """研究是否已写进代码树。站点流程把待选配方按研究摘要预先安装。"""
    for doc in (_frozen(code), _frozen(code, f"research_{key}.json")):
        if doc and digest(doc["study"]) == key:
            return doc
    return None


def batches(archives, receipts):
    """逐批按服务投递的文件归类。目录存在本身不代表在跑，更不代表成功。"""
    rows = []
    for root in archives:
        root = plain(Path(root))
        if not root.is_dir():
            rows.append(dict(path=str(root), state="unreachable"))
            continue
        for child in sorted(p for p in root.iterdir() if p.is_dir()):
            if (child / "round-1.json").exists():
                record = experience.load(plain(child))
                rows.append(dict(path=str(child), study_sha256=digest(record["study"]),
                                 evidence=record["evidence"],
                                 state="analyzed" if receipts.get(str(child)) == record["evidence"]
                                 else "completed"))
                continue
            row = dict(path=str(child))
            # 站点服务的签收件说明本批已经受理，也说明它是哪项研究。
            if (child / "research-accepted.json").exists():
                study = handoff._input(child, "research-accepted.json").get("study")
                require(type(study) is str and len(study) == 64, "03 §4.2：签收件缺研究摘要")
                row["study_sha256"] = study
            if (child / "research-stopped.json").exists():
                row["state"] = "stopped"
            elif any(child.glob("closing-*.json")):
                # 清账件只证明服务停下并结清了账。没有回传件就是没有结果。
                row["state"] = "closed_without_result"
            else:
                row["state"] = "accepted" if "study_sha256" in row else "unsettled"
            rows.append(row)
    return rows


def lifecycle(study, decision, excluded, history, runs, marks, adopted):
    """返回当前题目的执行状态。独立回传优先于自报记录，自报记录优先于代码树里的采纳情况。"""
    key = digest(study)
    status = decision.get("status")
    mine = {r["state"] for r in runs if r.get("study_sha256") == key}
    if "completed" in mine:
        return "completed"
    if "accepted" in mine:
        return "submitted"
    if any(digest(r["study"]) == key and r["evidence"] not in excluded for r in history):
        if status in ("needs_hypothesis", "stop", "hold") and decision["parent"] == key:
            return status
        return "not_comparable" if status in ("receipt_not_comparable", "await_feedback") else "analyzed"
    # 批次已有回传件的提交记录已经了结，不能让缺陷复验前的旧记录冒充在途。
    settled = {r["path"] for r in runs if r["state"] == "analyzed"}
    last = next((m for m in reversed(marks) if m["study_sha256"] == key and m["batch"] not in settled
                 and m["stage"] in ("submitted", "failed", "abandoned", "adopted")), None)
    if last and last["stage"] in ("failed", "abandoned"):
        return last["stage"]
    if last and last["stage"] == "submitted":
        closed = {r["path"] for r in runs if r["state"] in ("closed_without_result", "stopped")}
        return "failed" if last["batch"] in closed else "submitted"
    # 服务签收过而中止或空清账，没有交接记录也能认定失败。重新采纳的记录排在其后。
    if not last and mine & {"stopped", "closed_without_result"}:
        return "failed"
    if status in ("basis_defective", "withdrawn"):
        return "basis_defective"
    # 有说不清归属的批次时，任何"尚未提交"的推断都可能导致重复训练。
    claimed = {m["batch"] for m in marks if m["batch"]}
    if any(r["state"] == "unsettled" and r["path"] not in claimed for r in runs):
        return "unknown"
    return "adopted" if adopted else "generated"


def in_flight(marks, history, runs, key):
    """当前题目之外、记过提交或服务已签收而尚无结果的研究。新一轮提案不能盖住它们。"""
    done = {digest(r["study"]) for r in history}
    ended = {r["path"] for r in runs
             if r["state"] in ("completed", "analyzed", "closed_without_result", "stopped")}
    latest = {m["study_sha256"]: m for m in marks
              if m["stage"] in ("submitted", "failed", "abandoned", "adopted")}
    found = {k: dict(study_sha256=k, batch=m["batch"]) for k, m in latest.items()
             if m["stage"] == "submitted" and (m["batch"] not in ended if m["batch"] else k not in done)}
    found.update((r["study_sha256"], dict(study_sha256=r["study_sha256"], batch=r["path"]))
                 for r in runs if r["state"] == "accepted")
    found.pop(key, None)
    return list(found.values())


# 这些状态下没有待核实的实验，未完成的开发就是眼前要续做的事。
IDLE = ("empty", "generated", "adopted", "analyzed", "needs_hypothesis", "stop", "hold")
ADVICE = {
    "empty": "尚无研究记忆和采纳的研究。读研究计划与公开结果，提出可证伪假设并登记首个研究。",
    "developing": "算法开发未完成。对照交接记录和未提交改动续做，通过测试后重新登记研究，再进入实验。",
    "generated": "本候选尚未采纳和提交。复核假设与对照，按授权采纳到 recipes/next_transfer.json。",
    "adopted": "研究已写进代码树，但没有提交记录。先向执行端核实是否已提交；确认没有后按授权提交，并记 submitted。",
    "submitted": "已记为提交，尚无回传件。向执行端核实是在跑、失败还是未受理；核实前不得重复提交或重训。",
    "unknown": "有归属不明的未结批次。先核实它们对应哪项研究，核实前不提交新训练。",
    "completed": "回传件已到、尚未分析。运行给出的研究轮次命令。",
    "analyzed": "本题回执已分析。按最后一次交接处置继续。",
    "needs_hypothesis": "当前搜索空间已无可用候选。分析停滞原因和反例，提出新假设，必要时实现新组件后重新登记。",
    "stop": "按预登记判据停止本题。保留负例，换问题或新机制。",
    "hold": "证据不完整。先补齐目标有效数、接收链或复验，再决定方向。",
    "not_comparable": "有本题回执但与当前版本、输入或对照组不可比。指定 --reference，或在生成版本上复核。",
    "failed": "本题执行失败且无结果。查明原因，在原授权范围内修正后重新登记，不重复投递同一批。",
    "abandoned": "本题已放弃。从本轮其他候选、历史反例或新假设里选下一题。",
    "basis_defective": "依据回执已标记缺陷。不采纳原候选，换种子无缺陷复验当前研究。",
    "evidence_unverifiable": "记忆或回传件核对失败，不能据此推断进度。先修复只读投递或记忆链。",
}


def brief(root, code):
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
        state, history = cycle.restore(where["memory"], None, [], None)
        archives = list(state["archives"])
        if where["archive"] and str(where["archive"]) not in archives:
            archives.append(str(where["archive"]))
        # 恢复时会把新到的回执一并读入，是否分析过须看最后一页记忆里的登记。
        runs = batches(archives, bodies[-1]["receipts"] if bodies else {})
    except (Blocked, OSError) as exc:
        return dict(result, state="evidence_unverifiable", reason=str(exc),
                    advice=ADVICE["evidence_unverifiable"])
    excluded = set(inquiry.journal(inquiry.agenda(history), state["events"])["excluded"])
    decision = state.get("decision") or {}
    frozen = _frozen(code)
    current = state.get("pending") or (frozen and frozen["study"])
    # 研究记忆把待采纳提案单独存放，收到匹配回传前当前题目不变。要跟进的是提案。
    study = state.get("offer") or current
    result.update(rounds=state["sequence"], archives=archives,
                  # 已分析的批次不再列出，避免简报随历史增长。
                  batches=[r for r in runs if r["state"] != "analyzed"], defects=sorted(excluded),
                  notes=state["notes"][-3:])
    if decision:
        result["decision"] = {k: decision[k] for k in ("status", "parent", "evidence", "recipient")}
        if "delivery" in decision:
            result["decision"]["delivery"] = decision["delivery"]
        result["decision"]["action"] = decision["decision"] and decision["decision"]["action"]
    if study:
        adopted = _installed(code, digest(study)) is not None
        result["study"] = dict(sha256=digest(study), factor=study["factor"], level=study["level"],
                               question=study["question"], scope=study["data"], seeds=study["seeds"],
                               adopted=adopted,
                               proposed_from=digest(current) if digest(current) != digest(study) else None)
        result["state"] = lifecycle(study, decision, excluded, history, runs, marks, adopted)
    else:
        result["state"] = "empty"
    if (last and last["stage"] == "developing" and result["state"] in IDLE
            and (not study or last["study_sha256"] == digest(study))):
        result["state"] = "developing"
    result["advice"] = ADVICE[result["state"]]
    changed = decision.get("source") not in (None, result["code"]["source"])
    result["code"]["changed_since_last_round"] = changed
    warnings = []
    if changed:
        warnings.append("交付代码与上一轮不同：旧回执在当前版本只作线索。开发完成后重新登记；"
                        "要复核旧结论，请在生成它的提交上运行研究轮次。")
    if frozen and frozen.get("source") != result["code"]["source"]:
        warnings.append("采纳的冻结计划来自另一份代码，提交前须用 rsi.research --register 重新编译。")
    if result["state"] != "completed" and any(r["state"] == "completed" for r in runs):
        warnings.append("另有回传件尚未分析，先运行研究轮次读入，再决定提交。")
    result["in_flight"] = in_flight(marks, history, runs, study and digest(study))
    if result["in_flight"]:
        warnings.append("另有已提交或已签收、尚无结果的研究（见 in_flight），核实前不提交新训练。")
    result["warnings"] = warnings
    # 首轮把仓库采纳的研究导出到工作区。已有文件是研究者的草案，不覆盖。
    if not state.get("pending") and study and not (root / "study.json").exists():
        save(root / "study.json", study)
    result["command"], result["command_notes"] = command(root, where, state, bodies, history, excluded,
                                                         study, current, marks, result["code"]["source"])
    return result


def command(root, where, state, bodies, history, excluded, study, current, marks, source):
    """给出下一次研究轮次的参数。记住的对照要重新核验适用性，不适用就丢掉并说明。"""
    out, n = root / "rounds", state["sequence"] + 1
    while (out / f"{n:04}").exists():
        n += 1
    args = ["python3", "-m", "tools.research_agent", "--memory", str(where["memory"]),
            "--out", str(out / f"{n:04}")]
    notes = []
    if where["archive"] and str(where["archive"]) not in state["archives"]:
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
    if "--reference" in extra:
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
    parser.add_argument("--keep", action="append", default=[],
                        help="交给下一会话的研究参数，逐个给出，例如 --keep=--strategy --keep=local")
    args = parser.parse_args()
    root, code = plain(args.root), guard.SOURCE
    require(args.stage or not (args.intent or args.next_action or args.study or args.batch or args.keep),
            "04 §4：记录进度须指定 --stage")
    if args.memory or args.archive:
        configure(root, args.memory, args.archive)
    if args.stage:
        checkpoint(root, code, stage=args.stage, intent=args.intent, next_action=args.next_action,
                   study=args.study, batch=args.batch, arguments=args.keep)
    print(canonical(brief(root, code)).decode())


if __name__ == "__main__":
    main()
