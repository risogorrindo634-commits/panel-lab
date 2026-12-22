"""04 §4。给研究 Agent 的只读上下文、候选与开放分析。没有执行、签名和定案能力。"""
import argparse
from pathlib import Path

from rsi import cycle, experience, guard, inquiry, levels, memory, native_windows, priors, research, strategies
from rsi.schema import digest, fields, read, require, save
from tools import research_benchmark, research_memory, research_records


def context(code, study, history, reference=None, events=()):
    library, _ = research_memory.library(code)
    source = code/"doc"/"research"
    public = research_benchmark.catalog(source)
    previous = library[-1]
    goal = research_records._proposal(code, previous["key"])["goal"]
    scope = study["data"]
    # 处置先于范围选择。跨窗复核不改变同窗统计、预算、候选生成的资格。
    cases = inquiry.journal(inquiry.agenda(history), events)
    clean = [r for r in history if r["evidence"] not in cases["excluded"]]
    valid = strategies.comparable(code, study, clean, reference)
    source = guard.code_digest(code)
    windows = [r for r in clean if r.get("provenance") and r["provenance"]["source"] == source
               and r["study"]["recipe"]["algorithm"] == study["recipe"]["algorithm"]
               and experience.window_scope(r["study"]["data"]) == experience.window_scope(scope)
               and (r["study"]["data"] != scope or r in valid)]
    best = inquiry.working(study,valid)
    tried = sorted({r["study"]["factor"] for r in valid if r["study"]["data"] == scope
                    and r["study"]["recipe"]["algorithm"] == study["recipe"]["algorithm"]})
    arms, _ = research.design(study)
    task = scope["tasks"][0]
    suffix = "-w"+str(scope["anchors"][0]) if len(scope["anchors"])>1 else ""
    configs = {a:memory.fingerprint(arms[a+"-"+task+suffix]) for a in ("candidate","ablation","random")}
    target = dict(key="proposal", number=previous["number"]+1, proposal=digest(study),
                  direction="target" if study["factor"].startswith("pretrain.") else "time",
                  scope=dict(scope, task=task, seeds=study["seeds"]),
                  design=memory.design("candidate", "random", configs, configs["random"],
                                       [study["factor"]], [("candidate","random"),("candidate","ablation")]))
    gaps = [dict(candidate=r["candidate"], evidence=r["evidence"], phase=r["phase"],
                 anchor=p["anchor"], reference=k, remaining=.2-v["mean_d_auc"])
            for r in public["reports"] if r["dataset"] == scope["dataset"] and r["task"] == task
            for p in r["periods"] for k,v in p["contrasts"].items()]
    local = [dict(key=r["key"], direction=r["direction"], outcome=r["outcome"],
                  mechanisms=r["mechanisms"], action=r["action"], evidence=r["evidence"],
                  positive_controls=[p for p in r["pairs"] if p["auc"] == p["ap"] == "+++"])
             for r in library]
    return dict(schema="research-context-v1", goal="用用户历史周期状态预训练，复验下游收益及泛化",
                working_reference=best[0] if len(best)==1 else dict(name=goal["reference"], scope=previous["scope"],
                    source=previous["study"], historical_only=True),
                cohort_references=best, journal=cases, usable=[r["evidence"] for r in valid],
                challenge=dict(threshold=.2, comparison="strictly_greater", references=["same_input","frozen"],
                               gap=gaps or None, available_reports=public["reports"]),
                hypothesis=study["question"], priors=priors.catalog(), observations=local,
                recall=memory.recall(library, target),
                unresolved=[r["key"] for r in local if r["outcome"] == "insufficient"],
                counterexamples=[r["key"] for r in local if r["outcome"] == "exclude"],
                explored=tried, unexplored=sorted(set(study["search"])-set(tried)),
                matched={k:levels.scaling(valid, k) for k in ("parameters", "updates", "card_hours")},
                transfer_hints=cycle.recall(study, history, {r["evidence"] for r in valid},
                                            cases["excluded"], source),
                feedback=history, windows=experience.across_windows(windows),
                capabilities=native_windows.discover(code), execution_authorized=False, registrable=False)


def note(value, history):
    fields(value, "evidence hypothesis confounders defects next_test")
    require(any(row["evidence"] == value["evidence"] for row in history)
            and all(isinstance(v,str) and v.strip() for v in value.values()), "04 §4：研究解释缺少证据或反例")
    return dict(status="open", kind="hypothesis", content=value, sha256=digest(value), registrable=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, help="首次必填，后续默认恢复上轮选定的研究")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--feedback", type=Path, action="append", default=[])
    parser.add_argument("--memory", type=Path, help="研究宿主追加索引目录，重启时继续指定同一目录")
    parser.add_argument("--archive", type=Path, help="服务只读回传根目录，每个子目录一轮")
    parser.add_argument("--choose", help="按本轮候选研究摘要选择下一题草案")
    parser.add_argument("--note", type=Path)
    parser.add_argument("--journal", type=Path)
    parser.add_argument("--reference", help="选定本版同范围的回执摘要")
    parser.add_argument("--discover", action="store_true")
    parser.add_argument("--scale-by", choices=("parameters","updates","card_hours"))
    parser.add_argument("--tolerance", type=float, default=0.)
    parser.add_argument("--levels", type=Path)
    parser.add_argument("--replica", type=Path, action="append", default=[],
                        help="05 §3：与主研究共同绑定 L4 的单窗 L3 子计划，可重复指定")
    parser.add_argument("--strategy", choices=strategies.STRATEGIES, default="adaptive")
    parser.add_argument("--limit", type=int, default=8)
    args = parser.parse_args()
    require(not args.replica or args.levels, "05 §3：跨域复验需要完整分级预登记")
    code = guard.SOURCE
    state, history = cycle.restore(args.memory, args.archive, args.feedback, args.journal)
    doc = read(args.study) if args.study else state.get("pending")
    require(isinstance(doc, dict), "04 §4：首次运行须指定研究计划")
    cycle.separate(state, args.memory, args.out)
    result = context(code, doc, history, args.reference, state["events"])
    result["plan"] = research.compile_plan(code, doc)
    valid = [r for r in history if r["evidence"] in result["usable"]]
    active = [c["factor"] for c in result["journal"]["cases"] if c["evidence"] in result["usable"]
              and c["state"] in ("open","retest")
              and c["result"] in ("retain","disputed","counterexample")]
    space = inquiry.extend(code,doc,result["explored"], history=valid) if args.discover else doc
    require(args.scale_by or args.tolerance == 0, "04 §4：须登记匹配尺度")
    if args.scale_by:
        result["pilots"] = levels.budget_design(doc,args.scale_by,valid,args.tolerance)
        space = dict(space,matching=dict(axis=args.scale_by,tolerance=args.tolerance))
    result["rejected"] = []

    def propose(space):
        return strategies.propose(code, space, valid, strategy=args.strategy, limit=args.limit,
                                  priorities=active, rejected=result["rejected"], parent=doc)

    candidates = propose(space)
    if not candidates and not args.discover and strategies.disposition(doc, valid) in ("pivot", "explore"):
        space = inquiry.extend(code, space, result["explored"], history=valid)
        candidates = propose(space)
    result.update(search=space["search"], candidates=candidates)
    if args.note:
        result["analysis"] = note(read(args.note), history)
    if args.levels:
        result["preregistration"] = levels.register(read(args.levels)["levels"])
        if args.replica:
            plans = [result["plan"]] + [research.compile_plan(code, read(path)) for path in args.replica]
            clean = [r for r in history if r["evidence"] not in result["journal"]["excluded"]]
            result["bound"] = levels.replication(result["preregistration"], plans, clean)
        else:
            result["bound"] = levels.bind(result["preregistration"], doc)
    cycle.finish(result, state, args.memory, args.out, args.choose)


if __name__ == "__main__":
    main()
