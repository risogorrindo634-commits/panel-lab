"""04§3：独立配对主力 E 的训练内诊断。不可计作强树或跨期结论。"""
from rsi.schema import digest


def design(goal, recipe):
    return dict(schema="transfer-incumbent-v1", reference=goal["incumbent_reference"],
                task=goal["task"], seeds=goal["seeds"], inputs=goal["inputs_sha256"],
                recipe=digest(recipe), anchor=goal["train_ends"][0])


def verify(code, event):
    """从安装的单窗配方复算 E 身份，逐份核验训练、独立推理和结算。"""
    from math import fsum
    from rsi import guard, pwm_pilot, research
    from rsi.recorded import bounded, valid_hash
    from rsi.schema import fields, number, require

    fields(event, "packet summary budget_id promoted")
    body, summary = event["packet"], event["summary"]
    plan = summary["proposal"]
    goal, classes = plan["goal"], plan["classes"]
    fields(goal, "route dataset inputs_sha256 task train_ends evidence_sha256 transfer incumbent_reference "
                 "seeds labels test_queries promoted hypothesis counterexample stop study_sha256")
    frozen = research.installed_recipes(code).get(valid_hash(goal["incumbent_reference"]))
    require(frozen and frozen["schema"] == research.V2
            and frozen["source"] == classes["source"] == guard.code_digest(code),
            "00§5.3：主力单网所配对的研究不在本版")
    doc = frozen["study"]
    data, task, seeds = doc["data"], goal["task"], goal["seeds"]
    end, = goal["train_ends"]
    recipe = pwm_pilot.public_plan(code, dict(train_ends=[end]))["pair"]["joint_E"]
    expected = design(goal, recipe)
    require(task == "drop_50" and task in data["tasks"] and data["anchors"] == [end]
            and data["dataset"] == goal["dataset"] and data["split"] == goal["labels"] == "train"
            and doc["recipe"]["finetune"]["val_fraction"] == recipe["train"]["val_fraction"] == .25
            and doc["recipe"]["finetune"].get("label_fraction", 1) == 1
            and seeds == doc["seeds"] and len(set(seeds)) == len(seeds) >= 3
            and digest(plan["pair"]) == digest({"joint_E": recipe}) and classes["recipes"] == {"joint_E": digest(recipe)}
            and body["schema"] == "transfer-incumbent-report-v1"
            and body["study_sha256"] == goal["study_sha256"] == digest(expected)
            and summary["graph"] == valid_hash(body["graph"]) and summary["feedback"] == digest(body)
            and isinstance(body["env"], str) and body["env"].strip()
            and not any((body["queries"], summary["queries"], event["promoted"], body["promoted"],
                         body["registrable"], goal["test_queries"], goal["promoted"])),
            "04§3：主力单网登记、训练范围或回传不符")
    rows = body["rows"]
    train = {r["job"]: r for r in rows if r["role"] == "train"}
    infer = [r for r in rows if r["role"] == "predict"]
    require(len(rows) == 2*len(seeds) == len({valid_hash(r["job"]) for r in rows})
            == len({valid_hash(r["receipt"]) for r in rows})
            and len(train) == len(infer) == len(seeds) == body["trials"] == body["predictions"] == summary["own_trials"]
            and {r["seed"] for r in train.values()} == set(seeds)
            and {r["parent"] for r in infer} == set(train)
            and all(r["arm"] == "joint_E" and r["task"] == task and 0 < number(r["hours"]) <= 2 for r in rows)
            and summary["own_hours"] == body["card_hours"]
            and abs(fsum(r["hours"] for r in rows) - body["card_hours"]) < 1e-8,
            "03§4.2：主力单网缺种子、重复记录、推理父链或用量不符")
    for row in train.values():
        require(row["anchor"] == end and row["recipe_sha256"] == digest(recipe)
                and number(row["users"], integer=True, minimum=1) and valid_hash(row["population"])
                and valid_hash(row["validation"]), "04§3：主力单网时点、人群或配方不符")
        bounded(row["val_auc"])
        bounded(row["val_ap"])
    proof = dict(source=classes["source"], env=body["env"], inputs=valid_hash(goal["inputs_sha256"]),
                 evidence=valid_hash(goal["evidence_sha256"]))
    return dict(study=expected, evidence=digest(body), provenance=proof)


def report(code, series, network, incumbent):
    """只接收同账本的两份独立签收投递。不同发布版本保留各自摘要，不给出 G1 判定。"""
    from statistics import fmean
    from rsi import experience, handoff, same_input, station
    from rsi.schema import require

    events = []
    for folder, source in ((network, None), (incumbent, code)):
        receipt = station.inspect(folder, series, incumbent_code=source)
        require(receipt and receipt["status"] == "closed" and receipt["accepted"],
                "03§4.2：主候选和 E 均须完成签收与清账")
        event = handoff._input(folder, "round-1.json")
        require(digest(event["packet"]) == receipt["evidence"], "03§1.1：核验期间投递变化")
        events.append(event)
    left, right = events
    for name in ("job", "receipt"):
        require({r[name] for r in left["packet"]["rows"]}.isdisjoint(r[name] for r in right["packet"]["rows"]),
                "03§1.1：候选和对照重复使用任务或回执")
    ref = verify(code, right)
    record, _, net, rows = same_input.aligned(left, right, ref, .25)
    seeds = ref["study"]["seeds"]
    result = dict(scope="train_holdout", task=ref["study"]["task"], anchor=ref["study"]["anchor"],
                  seeds=seeds, selected="joint_E", network=record["evidence"], control=ref["evidence"],
                  sources=[record["provenance"]["source"], ref["provenance"]["source"]],
                  registrable=False, promoted=False, queries=0)
    for metric in ("val_auc", "val_ap"):
        x, y = [net[s][metric] for s in seeds], [rows["joint_E", s][metric] for s in seeds]
        result[metric] = dict(network=fmean(x), incumbent=fmean(y),
                              incumbent_delta=experience.effects([a-b for a, b in zip(x, y, strict=True)]))
    return result


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    from rsi.schema import canonical

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code", type=Path, required=True)
    parser.add_argument("--series", required=True)
    parser.add_argument("--network", type=Path, required=True)
    parser.add_argument("--incumbent", type=Path, required=True)
    args = parser.parse_args()
    print(canonical(report(args.code, args.series, args.network, args.incumbent)).decode())
