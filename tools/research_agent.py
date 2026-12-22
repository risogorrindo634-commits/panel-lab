"""04 §4。给研究 Agent 的只读上下文、候选与开放分析。没有执行、签名和定案能力。"""
import argparse
from pathlib import Path

from rsi import experience, guard, levels, memory, native_windows, priors, research, strategies
from rsi.schema import digest, fields, read, require, save
from tools import research_benchmark, research_memory, research_records


def context(code, study, history):
    library, _ = research_memory.library(code)
    source = code/"doc"/"research"
    public = research_benchmark.catalog(source)
    previous = library[-1]
    goal = research_records._proposal(code, previous["key"])["goal"]
    scope = study["data"]
    tried = sorted({r["study"]["factor"] for r in history if r["study"]["data"] == scope
                    and r["study"]["recipe"]["algorithm"] == study["recipe"]["algorithm"]})
    arms, _ = research.design(study)
    task = scope["tasks"][0]
    configs = {a:memory.fingerprint(arms[a+"-"+task]) for a in ("candidate","ablation","random")}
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
                working_reference=dict(name=goal["reference"], scope=previous["scope"], source=previous["study"]),
                challenge=dict(threshold=.2, comparison="strictly_greater", references=["same_input","frozen"],
                               gap=gaps or None, available_reports=public["reports"]),
                hypothesis=study["question"], priors=priors.catalog(), observations=local,
                recall=memory.recall(library, target),
                unresolved=[r["key"] for r in local if r["outcome"] == "insufficient"],
                counterexamples=[r["key"] for r in local if r["outcome"] == "exclude"],
                explored=tried, unexplored=sorted(set(study["search"])-set(tried)),
                matched={k:levels.scaling(history, k) for k in ("parameters", "updates", "card_hours")},
                feedback=history, windows=experience.across_windows(history),
                capabilities=native_windows.discover(code), execution_authorized=False, registrable=False)


def note(value, history):
    fields(value, "evidence hypothesis confounders defects next_test")
    require(any(row["evidence"] == value["evidence"] for row in history)
            and all(isinstance(v,str) and v.strip() for v in value.values()), "04 §4：研究解释缺少证据或反例")
    return dict(status="open", kind="hypothesis", content=value, sha256=digest(value), registrable=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--feedback", type=Path, action="append", default=[])
    parser.add_argument("--note", type=Path)
    parser.add_argument("--levels", type=Path)
    parser.add_argument("--strategy", choices=strategies.STRATEGIES, default="adaptive")
    parser.add_argument("--limit", type=int, default=8)
    args = parser.parse_args()
    code, doc = guard.SOURCE, read(args.study)
    history = [experience.load(folder) for folder in args.feedback]
    result = context(code, doc, history)
    result["plan"] = research.compile_plan(code, doc)
    result["candidates"] = strategies.propose(code, doc, history, strategy=args.strategy, limit=args.limit)
    if args.note:
        result["analysis"] = note(read(args.note), history)
    if args.levels:
        result["preregistration"] = levels.register(read(args.levels)["levels"])
    save(args.out/"context.json", result)


if __name__ == "__main__":
    main()
