"""04§3、02§7。只读独立清账投递的训练内对照，不读标签、预测或模型，不作正式判定。"""
import argparse
from pathlib import Path
from statistics import fmean

from rsi import experience, goals, graphs, guard, handoff, station, window_controls
from rsi.recorded import bounded, training_choice, valid_hash
from rsi.schema import canonical, digest, fields, number, require


def verify(code, event):
    """复算完整网格和登记身份。签收和跨批计量复用 station.inspect。"""
    fields(event, "packet summary budget_id promoted")
    body, summary = event["packet"], event["summary"]
    plan = summary["proposal"]
    goal, classes = plan["goal"], plan["classes"]
    seeds, task = goal["seeds"], goal["task"]
    end, = goal["train_ends"]
    require(task == "drop_50" and len(set(seeds)) == len(seeds) >= 3
            and all(type(s) is int for s in seeds) and "continuation" not in goal
            and goal["labels"] == "train" and not goal["test_queries"] and not goal["promoted"],
            "01§8：非独立同窗训练内对照")
    search = window_controls._search(code, [end])
    pair = {r["arm"]: r["recipe"] for r in search["grid"]}
    search["trials"] = count = len(pair)*len(seeds)
    design = dict(schema="transfer-tree-v1", search=search, reference=valid_hash(goal["tree_reference"]),
                  task=task, seeds=seeds, inputs=valid_hash(goal["inputs_sha256"]))
    require(body["schema"] == "transfer-tree-report-v1" and body["study_sha256"] == goal["study_sha256"] == digest(design)
            and digest(classes["tree_search"]) == digest(search) and digest(plan["pair"]) == digest(pair)
            and classes["recipes"] == {k:digest(v) for k,v in pair.items()}
            and classes["source"] == guard.code_digest(code) and summary["graph"] == valid_hash(body["graph"])
            and summary["feedback"] == digest(body) and isinstance(body["env"], str) and body["env"].strip()
            and not any((body["predictions"], body["queries"], summary["queries"], event["promoted"],
                         body["promoted"], body["registrable"], summary["own_hours"], body["card_hours"])),
            "03§1.1：来源、冻结网格或零卡时反馈不符")
    rows = body["rows"]
    require(len(rows) == count == summary["own_trials"] == body["trials"]
            == len({valid_hash(r["job"]) for r in rows}) == len({valid_hash(r["receipt"]) for r in rows})
            and {(r["arm"], r["seed"]) for r in rows} == {(a,s) for a in pair for s in seeds},
            "04§3：漏臂、缺种子或回执重复")
    for r in rows:
        require(r["role"] == "train" and r["task"] == task and r["anchor"] == end and r["hours"] == 0
                and r["recipe_sha256"] == digest(pair[r["arm"]]) and number(r["seconds"]) > 0
                and number(r["users"], integer=True, minimum=1) and valid_hash(r["population"])
                and valid_hash(r["validation"]), "04§3：训练身份、样本或计量不符")
        bounded(r["val_auc"])
        bounded(r["val_ap"])
    proof = dict(source=classes["source"], env=body["env"], inputs=design["inputs"],
                 evidence=valid_hash(goal["evidence_sha256"]))
    return dict(study=design, evidence=digest(body), provenance=proof)


def compare(network, control, tree):
    """先核每个入选和未入选的臂，按原登记顺序破同分，禁止逐种子事后选优。"""
    record = experience.analyze(network)
    doc, design = record["study"], tree["study"]
    data, task, seeds = doc["data"], design["task"], design["seeds"]
    goal = control["summary"]["proposal"]["goal"]
    origin = network["summary"]["proposal"]["goal"]
    require(tree["evidence"] == digest(control["packet"]) and record["provenance"]
            and network["budget_id"] == control["budget_id"] and design["reference"] == digest(doc)
            and seeds == doc["seeds"] and task in data["tasks"] and data["dataset"] == goal["dataset"]
            and data["anchors"] == goal["train_ends"] and data["split"] == "train"
            and data["history"] == 12 and data["span"] == 4
            and data["available_at"] == [data["anchors"][0]+data["span"]]
            and all(origin[k] == goal[k] for k in ("dataset", "transfer", "inputs_sha256", "evidence_sha256"))
            and record["provenance"]["env"] == tree["provenance"]["env"]
            and doc["recipe"]["finetune"]["val_fraction"] == design["search"]["fraction"],
            "01§8：研究、输入范围、留出或环境不匹配")
    return _paired(record, network, task, seeds, data["anchors"][0], design["search"]["grid"],
                   control["packet"]["rows"], tree["evidence"])


def combined_plan(plan, pair):
    """04§3：从预登记常量复算八臂，防止回放时漏掉落后配置或调换破同分顺序。"""
    from rsi import first_round, research
    goal, classes = plan["goal"], plan["classes"]
    doc = classes["study"]
    seeds = doc["seeds"]
    grid = []
    for family in first_round.FAMILIES:
        for size in (31, 63):
            recipe = dict(first_round.tree_recipe(family, size), joint=False)
            grid.append(dict(arm=f"{family}_{size}", recipe=recipe, recipe_sha256=digest(recipe)))
    search = first_round.tree_search(grid, doc["data"]["anchors"][0])
    search["trials"] = count = len(grid)*len(seeds)
    expected = {**pair, **{r["arm"]: r["recipe"] for r in grid}}
    require(doc["schema"] == research.V2 and valid_hash(graphs.attached_tree(goal))
            and goal["task"] == "drop_50" and goal["task"] in doc["data"]["tasks"]
            and goal["train_ends"] == doc["data"]["anchors"] and goal["dataset"] == doc["data"]["dataset"]
            and goal["seeds"] == seeds and len(set(seeds)) == len(seeds) >= 3
            and goal["labels"] == "train" and not goal["test_queries"] and not goal["promoted"]
            and doc["recipe"]["finetune"]["val_fraction"] == search["fraction"]
            and doc["recipe"]["finetune"].get("label_fraction", 1) == 1
            and digest(classes["tree_search"]) == digest(search)
            and classes["recipes"] == {k: digest(v) for k,v in expected.items()},
            "04§3：同图主任务、强树网格或留出登记不符")
    return expected, count


def combined_result(event, record, nodes):
    plan = event["summary"]["proposal"]
    goal, grid = plan["goal"], plan["classes"]["tree_search"]["grid"]
    seeds, task = goal["seeds"], goal["task"]
    controls = [r for r in event["packet"]["rows"] if r["arm"] not in nodes]
    require(len(controls) == len(seeds)*len(grid)
            and {(r["arm"], r["seed"]) for r in controls} == {(a["arm"], s) for a in grid for s in seeds},
            "04§3：同图强树漏臂或种子重复")
    for r in controls:
        require(r["role"] == "train" and r["task"] == task and r["hours"] == 0 and number(r["seconds"]) > 0
                and r["recipe_sha256"] == digest(plan["pair"][r["arm"]]),
                "03§4：同图强树角色、配方或用量不符")
        bounded(r["val_auc"])
        bounded(r["val_ap"])
    return _paired(record, event, task, seeds, goal["train_ends"][0], grid, controls, record["evidence"])


def _paired(record, network, task, seeds, end, grid, controls, evidence):
    arm = "candidate-"+task
    finding, = [f for f in record["findings"] if f["comparison"] == [arm, "random-"+task]]
    require(finding["attributable"], "04§4：预训练缺少可归因的匹配随机对照")
    net = {r["seed"]:r for r in network["packet"]["rows"] if r["role"] == "train" and r["arm"] == arm}
    rows = {(r["arm"], r["seed"]): r for r in controls}
    for (_, s), row in rows.items():
        require(net[s]["training"] == row["population"] and all(row[k] == net[s][k]
                for k in ("task", "anchor", "validation", "population", "users")),
                "01§8：对照监督样本、种子、留出或时点不一致")
    arms = [a["arm"] for a in grid]
    scores = {a:{s:rows[a,s]["val_auc"] for s in seeds} for a in arms}
    best = training_choice(scores, candidates=arms, seeds=seeds)
    result = {}
    for metric in ("val_auc", "val_ap"):
        x, y = [net[s][metric] for s in seeds], [rows[best,s][metric] for s in seeds]
        result[metric] = dict(network=fmean(x), tree=fmean(y), random_delta=finding[metric],
                              tree_delta=experience.effects([a-b for a,b in zip(x,y,strict=True)]))
    return dict(anchor=end, task=task, seeds=seeds, selected=best,
                selected_rows={s: dict(rows[best, s]) for s in seeds},
                network=record["evidence"], control=evidence, **result)


def progress(windows):
    # 不用一窗的超额抵消另一窗的落后。G0 未复现时保留树读数但不宣布追平。
    passed = []
    for key in ("G0", "G1", "G2"):
        reference = "random_delta" if key == "G0" else "tree_delta"
        if not windows or not all(goals.meets(w["val_auc"][reference]["mean"], goals.stage(key)) for w in windows):
            break
        passed.append(key)
    return passed


def report(code, series, pairs):
    windows, protocols, seen, jobs_seen = [], set(), set(), set()
    for net_dir, tree_dir in pairs:
        events = []
        sources = [(net_dir, None)]
        if tree_dir is not None:
            sources.append((tree_dir, code))
        for folder, source in sources:
            receipt = station.inspect(folder, series, tree_code=source)
            require(receipt and receipt["status"] == "closed" and receipt["accepted"],
                    "03§4.2：需要同账本完整签收和清账")
            event = handoff._input(folder, "round-1.json")
            require(digest(event["packet"]) == receipt["evidence"], "03§1.1：核验期间回传变化")
            receipts = {r["receipt"] for r in event["packet"]["rows"]}
            jobs = {r["job"] for r in event["packet"]["rows"]}
            require(not seen.intersection(receipts) and not jobs_seen.intersection(jobs), "03§1.1：重复使用回执")
            seen.update(receipts)
            jobs_seen.update(jobs)
            events.append(event)
        network = events[0]
        if tree_dir is None:
            record = experience.analyze(network)
            require("same_input" in record and record["provenance"]["source"] == guard.code_digest(code),
                    "04§3：缺同图强树或发布版本不符")
            windows.append(record["same_input"])
        else:
            require(graphs.attached_tree(network["summary"]["proposal"]["goal"]) is None,
                    "04§3：同图结果不得另选独立树")
            control = events[1]
            windows.append(compare(network, control, verify(code, control)))
        proposal = network["summary"]["proposal"]
        doc = proposal["classes"]["study"]
        data = doc["data"]
        proof = network["packet"]["provenance"]
        protocols.add(digest([proof["source"], proof["env"], proposal["goal"]["transfer"],
                              experience.window_scope(data), doc["recipe"], doc["seeds"], doc["ablation"],
                              doc.get("variants"), doc.get("matching"), doc["feedback"]["metric"]]))
    windows.sort(key=lambda w:w["anchor"])
    require(len(windows) >= 2 and len(protocols) == 1 and
            all(y["anchor"]-x["anchor"] >= data["span"] for x,y in zip(windows, windows[1:])),
            "04§4：需要至少两个同协议、预测期互不重叠的窗口")
    return dict(scope="train_holdout", windows=windows, passed=progress(windows),
                registrable=False, promoted=False, queries=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code", type=Path, required=True)
    parser.add_argument("--series", required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--pair", nargs=2, action="append", type=Path)
    group.add_argument("--joint", action="append", type=Path, help="已签收并清账的同图目录，每窗一次")
    args = parser.parse_args()
    print(canonical(report(args.code, args.series, args.pair or [(p, None) for p in args.joint])).decode())
