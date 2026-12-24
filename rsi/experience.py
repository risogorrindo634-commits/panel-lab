"""04 §4、05 §3。仅从独立服务投递的末轮开发回传提取机制线索，绝不据此晋级。"""
from collections import defaultdict
from math import fsum
from statistics import fmean, pstdev

from rsi import decisions, goals, graphs, handoff, levels, memory, overlay, research
from rsi.recorded import bounded, valid_hash
from rsi.schema import WEEKLY_SECONDS, digest, fields, number, plain, require


def effects(values):
    """描述已配对的观测差异，不代替评测器的置信区间与判定。"""
    signs = ["+" if v > 0 else "-" if v < 0 else "0" for v in values]
    direction = {"+": "positive", "-": "negative", "0": "flat"}.get(signs[0], "mixed")
    return dict(direction=direction if len(set(signs)) == 1 else "mixed", n=len(values),
                deltas=values, mean=fmean(values), spread=pstdev(values), worst=min(values))


def load(inbox, *, history=()):
    """部署端隔离写入。研究宿主只读固定名称；无独立投递时不从工作区补证。"""
    handoff._immutable(plain(inbox))
    handoff._immutable(plain(inbox).parent)
    return analyze(handoff._input(plain(inbox), "round-1.json"), history=history)


def lineage(packet, plan):
    """旧版归档允许复读，缺少身份的材料只作历史提示。"""
    p = packet.get("provenance")
    if p is None:
        require(plan["classes"]["study"]["schema"] == research.VERSION, "03 §1.1：缺研究版本证据")
        return None
    fields(p, "source env inputs evidence registration")
    goal = plan["goal"]
    require(valid_hash(p["source"]) == plan["classes"].get("source", p["source"])
            and valid_hash(p["inputs"]) == goal["inputs_sha256"]
            and valid_hash(p["evidence"]) == goal["evidence_sha256"]
            and isinstance(p["env"], str) and p["env"].strip()
            and p["registration"] == digest(research.registration(plan["classes"]["study"])),
            "03 §1.1：版本、分级、环境或输入来源不符")
    return {k:p[k] for k in ("source","inputs","evidence","env")}


def comparisons(doc):
    for task in doc["data"]["tasks"]:
        left = "candidate-"+task
        yield task, left, "ablation-"+task, doc["factor"]
        yield task, left, "random-"+task, "initialization"
        if research.has_untrained_arm(doc):
            yield task, "ablation-"+task, "untrained-"+task, "control_initialization"
    for i, variant in enumerate(doc.get("variants", [])):
        task = variant["task"]
        left = f"variant{i}-"+task
        yield task, left, f"random{i}-"+task, "initialization"
        yield task, left, "candidate-"+task, "variant"+str(i)


def missing_signals(row):
    signals = row.get("signals")
    if not signals:
        return ["unknown"]
    fields(signals, "required counts missing")
    required = signals["required"]
    require(required and len(set(required)) == len(required) and set(required) <= signals["counts"].keys(),
            "04 §4：预训练目标未登记或缺有效数")
    missing = [k for k in required if not number(signals["counts"][k], integer=True)]
    require(missing == signals["missing"], "04 §4：空目标标记与有效数冲突")
    return missing


def interactions(doc, table, findings):
    """04 §4。逐种子拆开随机组因素效应和预训练增量，不把四臂当成独立重复。"""
    rows = []
    if not research.has_untrained_arm(doc):
        return rows
    for task in doc["data"]["tasks"]:
        if any(not f["attributable"] for f in findings if f["task"] == task
               and f["factor"] in (doc["factor"], "initialization", "control_initialization")):
            continue
        row = dict(task=task, factor=doc["factor"], seeds=doc["seeds"])
        for metric in ("val_auc", "val_ap"):
            def delta(a, b):
                return [table[a+"-"+task,s][metric]-table[b+"-"+task,s][metric] for s in doc["seeds"]]
            pre = delta("candidate", "ablation")
            rand = delta("random", "untrained")
            row[metric] = dict(pretrained=effects(pre), random=effects(rand),
                               interaction=effects([p-r for p,r in zip(pre,rand,strict=True)]))
        rows.append(row)
    return rows


def analyze(event, *, history=()):
    fields(event, "packet summary budget_id promoted")
    packet, summary = event["packet"], event["summary"]
    plan = summary["proposal"]
    doc = plan["classes"]["study"]
    pair, nodes = research.design(doc)
    proof = lineage(packet, plan)
    count = doc["resources"]["trials"]
    extra = 0
    expected = pair
    attached = {}
    paired = graphs.attached_tree(plan["goal"]) is not None
    if paired:
        from rsi import same_input
        expected, extra = same_input.combined_plan(plan, pair)
    elif "extension" in plan["goal"]:
        # 03§4.2：其他附加训练只核对登记与计量，不替编排方解释结论，也不混入原研究的观测。
        attached = plan["classes"]["attached"]
        require(attached and not set(attached).intersection(pair), "04§4：附加臂与原研究重名")
        expected = {**pair, **{k: plan["pair"][k] for k in attached}}
        extra = len(attached)*len(doc["seeds"])
    predicted = count + sum(expected[k].get("estimator") != "lightgbm" for k in attached)*len(doc["seeds"])
    require(len(doc["data"]["anchors"]) == 1 and packet["study_sha256"] == digest(doc) == plan["goal"]["study_sha256"]
            and digest(expected) == digest(plan["pair"]) and nodes == plan["classes"]["nodes"]
            and not any((event["promoted"], packet["promoted"], packet["registrable"], packet["queries"]))
            and summary["feedback"] == digest(packet) and summary["graph"] == valid_hash(packet["graph"])
            and packet["trials"] == summary["own_trials"] == count + extra and packet["predictions"] == predicted,
            "04 §4：计划、配方、配对或反馈身份不符")
    require(summary["own_hours"] == packet["card_hours"], "03 §4：本批计量与结算不一致")
    if not extra:
        return observations(doc, packet, proof, pair, nodes, history=history)
    rows = packet["rows"]
    require(len(rows) == count + extra + predicted == len({valid_hash(r["job"]) for r in rows})
            == len({valid_hash(r["receipt"]) for r in rows}), "03§4：同图作业或回执缺失、重复")
    network = [r for r in rows if r["arm"] in nodes]
    others = [r for r in rows if r["arm"] not in nodes]
    spent = fsum(number(r["hours"]) for r in others)
    result = observations(doc, packet, proof, pair, nodes, network_rows=network, history=history,
                          others=spent)
    if not paired:
        require({(r["arm"], r["seed"]) for r in others if r["role"] == "train"}
                == {(k, s) for k in attached for s in doc["seeds"]}, "04§4：附加训练漏臂或缺种子")
        result["attached"] = others
        return result
    result["same_input"] = same_input.combined_result(event, result, nodes)
    if doc["recipe"]["algorithm"]["name"] == "next":
        from rsi import strong_control
        result["six_arm"] = strong_control.summarize_observation(result, history=history)
        result["strong_control_decision"] = strong_control.research_decision(result, history=history)
    return result


def observations(doc, packet, proof, pair, nodes, *, network_rows=None, history=(), others=0):
    """04 §4。只计算机制观测。站点调用必须先经 analyze 核验独立投递、方案与结算。"""
    count = doc["resources"]["trials"]
    rows = packet["rows"] if network_rows is None else network_rows
    require(len(rows) == 2*count == len({valid_hash(r["receipt"]) for r in rows})
            == len({valid_hash(r["job"]) for r in rows})
            and all(0 < number(r["hours"]) <= min(WEEKLY_SECONDS / 3600, (doc["resources"]["seconds"]+1)/3600) for r in rows)
            and abs(fsum(r["hours"] for r in rows)+others-packet["card_hours"]) < 1e-8
            and packet["card_hours"] <= doc["resources"]["card_hours"],
            "03 §4：缺少独立回执或成本不平")
    trains = {r["job"]: r for r in rows if r["role"] == "train"}
    predictions = [r for r in rows if r["role"] == "predict"]
    require(len(trains) == len(predictions) == count and {r["parent"] for r in predictions} == set(trains)
            and all((r["task"], r["arm"]) == (trains[r["parent"]]["task"], trains[r["parent"]]["arm"])
                    for r in predictions), "03 §1.1：预测缺父链或跨臂")
    seeds, anchor = doc["seeds"], doc["data"]["anchors"][0]
    table = {}
    scale = []
    for row in trains.values():
        arm, seed = row["arm"], number(row["seed"], integer=True)
        require(arm in nodes and nodes[arm]["task"] == row["task"] and row["anchor"] == anchor
                and seed in seeds and (arm, seed) not in table, "04 §4：种子、任务或锚点未配对")
        for key in ("val_auc", "val_ap"):
            bounded(row[key])
        for key in ("validation", "population"):
            valid_hash(row[key])
        for key in ("parameters", "slots", "users", "supervised_steps", "peak_bytes"):
            number(row[key], minimum=1, integer=True)
        ft = pair[arm]["finetune"]
        expected_steps = ((row["users"]+ft["batch_size"]-1)//ft["batch_size"])*ft["epochs"]
        require((number(row["steps"], integer=True) > 0) == pair[arm]["pretrain"]["enabled"]
                and row["supervised_steps"] == expected_steps and (row["steps"] or row["behavior"] is None),
                "03 §4：优化步数与登记阶段不符")
        require(number(row["seconds"]) > 0, "03 §4：缺少实际耗时")
        if proof:
            require(number(row["epochs"],integer=True) == ft["epochs"]
                    and valid_hash(row["training"]) and number(row["pretrain_seconds"]) >= 0
                    and number(row["finetune_seconds"]) > 0, "04 §4：登记轮次、实际训练范围或计时不符")
        table[arm, seed] = row
    missing = {}
    for (arm, seed), row in table.items():
        ft = pair[arm]["finetune"]
        parent = nodes[arm]["parent"]
        origin = table[parent,seed] if parent else row
        if proof:
            require(row["parent"] == (origin["job"] if parent else None)
                    and origin["training"] == row["training"] and origin["validation"] == row["validation"],
                    "03 §1.1：接收方父链、种子或留出不匹配")
        absent = [] if ft["initialization"] == "random" else missing_signals(origin)
        if absent:
            missing[arm,seed] = absent
        phase = "reuse" if parent else "joint" if row["steps"] else "random"
        table[arm,seed] = dict(row, behavior=origin["behavior"])
        scale.append(dict(arm=arm, seed=seed, task=row["task"], device=row["device"], users=row["users"], parameters=row["parameters"],
                          **(proof or {}), phase=phase, scope=digest(doc["data"]), anchor=anchor,
                          training=row.get("training"), population=row["population"], validation=row["validation"],
                          parent=origin["job"] if parent else None, receipt=row["receipt"], job=row["job"],
                          recipe_sha256=digest(pair[arm]),
                          pretrain_job=origin["job"] if phase != "random" else None,
                          pretrain_seconds=row.get("pretrain_seconds"), finetune_seconds=row.get("finetune_seconds"),
                          signals=origin.get("signals"), model=pair[arm]["model"], label_fraction=ft.get("label_fraction", 1.),
                          history=doc["data"]["history"], tokens_per_user=row["slots"]*doc["data"]["history"],
                          visible_slots_upper=row["slots"]*(pair[arm]["model"].get("context") or doc["data"]["history"]),
                          # 独立计量仍按本路记账。跨来源实验的比较成本另列，不能重复结算。
                          origin_device=origin["device"],
                          chain_updates=origin["steps"]+row["supervised_steps"],
                          chain_hours=row["hours"]+(origin["hours"] if parent else 0),
                          pretrain_updates=row["steps"], finetune_updates=row["supervised_steps"],
                          updates=row["steps"]+row["supervised_steps"], card_hours=row["hours"],
                          peak_bytes=row["peak_bytes"], seconds=row["seconds"],
                          users_per_second=(row["users"]*ft["epochs"]/row["finetune_seconds"] if proof else None),
                          holdout=origin["behavior"], val_auc=row["val_auc"], val_ap=row["val_ap"]))
    constraint = doc.get("matching")
    matched = levels.match(scale, **constraint) if constraint else []
    def comparable(task, seed):
        return not constraint or any(r["task"] == task and r["seed"] == seed and
            {r["left"],r["right"]} == {"candidate-"+task,"ablation-"+task} for r in matched)

    unmatched = [dict(task=t,seed=s) for t in doc["data"]["tasks"] for s in seeds if not comparable(t,s)]
    findings = []
    for task, left, right, factor in comparisons(doc):
        pairs = [(table[left, s], table[right, s]) for s in seeds]
        different_labels = pair[left]["finetune"].get("label_fraction") != pair[right]["finetune"].get("label_fraction")
        require(all(a["validation"] == b["validation"] and a.get("training") == b.get("training")
                    and (different_labels or (a["population"] == b["population"] and a["users"] == b["users"]))
                    for a,b in pairs), "01 §8：配对人群不一致")
        changes = {k: effects([a[k]-b[k] for a,b in pairs]) for k in ("val_auc", "val_ap")}
        relation = []
        insufficient = not proof or any((arm,s) in missing for arm in (left,right) for s in seeds)
        if factor == doc["factor"] and any(not comparable(task,s) for s in seeds):
            insufficient = True
        for seed, (a,b) in zip(seeds, pairs, strict=True):
            x, y = a["behavior"], b["behavior"]
            if (not insufficient and x and y and x["counts"] == y["counts"] and x["counts"].get("V1")
                    and pair[left]["model"].get("context") == pair[right]["model"].get("context")):
                reductions = {k:number(y["losses"][k])-number(x["losses"][k])
                              for k,n in x["counts"].items() if n}
                relation.append(dict(seed=seed, one_step_error_reduction=reductions["V1"],
                                     error_reduction=reductions, downstream=a["val_auc"]-b["val_auc"],
                                     downstream_ap=a["val_ap"]-b["val_ap"]))
        if insufficient:
            for item in changes.values():
                item["direction"] = "insufficient"
        findings.append(dict(task=task, factor=factor, comparison=[left,right], attributable=not insufficient,
                             differences=overlay.differences(pair[right]["finetune"], pair[left]["finetune"]),
                             signs=memory.paired_signs(table,left,right,seeds), behavior_pairs=relation, **changes))
    keep = [f["comparison"] for f in findings if f["val_auc"]["direction"] == f["val_ap"]["direction"] == "positive"]
    # 04 §4。主假设只看预登记消融。初始化或局部任务有收益仍单列复验。
    tier = levels.completion(doc, trains, rows, not missing and not unmatched) if proof else None
    primary = decisions.evaluate(doc, findings, bool(tier and tier["consider_next"]))
    confounders = ["初始化和额外计算同时变化", "训练内留出不证明时间外迁移"]
    ft_cfg = doc["recipe"]["finetune"]
    if ft_cfg.get("freeze_epochs", 0) >= ft_cfg.get("epochs", 1) or ft_cfg.get("epochs", 0) <= 2:
        confounders.append("匹配随机对照处于全程冻结或短微调区间，须结合充分监督强对照 B（E−B）验证预训练净价值")
    record = dict(primary=primary, schema="research-observation-v1", study=doc, evidence=digest(packet), scale=scale,
                  provenance=proof, missing=[dict(arm=k[0],seed=k[1],signals=v) for k,v in missing.items()],
                  unmatched=unmatched,
                  tier=tier,
                  findings=findings, interactions=interactions(doc, table, findings),
                  # 04 §4：只报告相对随机初始化和相对预登记对照的收益与阶段性目标进展，不参与任何判定。
                  # 四个维度里只有本轮消融和随机初始化在回传里。强树那一维由研究上下文从已核验的
                  # 公开基准报告自动取数（tools/research_agent.context），当前最佳可比工作要跨轮比，
                  # 两者都不在本批回传里，这里按未知留空（rsi/goals.py）。
                  goals=goals.from_findings(findings, factor=doc["factor"], tasks=doc["data"]["tasks"]),
                  retain_for_retest=keep, hours=packet["card_hours"],
                  confounders=confounders,
                  next_test=("缺少完整归因证据，暂停推进" if primary["action"] == "hold"
                             else doc["feedback"]["follow_up" if primary["supported"] else "reject"]),
                  status="open", registrable=False, promoted=False)
    if doc["recipe"]["algorithm"]["name"] == "next":
        from rsi import strong_control
        record["six_arm"] = strong_control.summarize_observation(record, history=history)
        record["strong_control_decision"] = strong_control.research_decision(record, history=history)
    return record


def window_scope(data):
    """04 §4。只允许平移物理窗口，标签发布相对时延也要一致。"""
    return dict({k: v for k, v in data.items() if k not in ("anchors", "available_at")},
                delay=data["available_at"][0] - data["anchors"][0])


def across_windows(history):
    """逐窗列明各自输入和来源，只作跨期诊断，不合并为同批种子。"""
    groups = defaultdict(dict)
    for record in history:
        doc, proof = record["study"], record["provenance"]
        if not proof:
            continue
        scope = window_scope(doc["data"])
        metric = doc["feedback"]["metric"]
        for f in record["findings"]:
            if not f["attributable"]:
                continue
            key = digest([proof["source"], proof["env"], scope, doc["recipe"], doc["ablation"],
                          doc["seeds"], doc.get("matching"), doc.get("variants"), decisions.rule(doc), metric,
                          f["task"], f["factor"], f["comparison"]])
            windows = groups[key]
            anchor, = doc["data"]["anchors"]
            require(anchor not in windows, "04 §4：重复的同窗实验不可追加计票")
            windows[anchor] = dict(task=f["task"], factor=f["factor"], evidence=record["evidence"],
                                   provenance=proof, comparison=f["comparison"], metric=metric,
                                   mean=f[metric]["mean"])
    return [dict(windows=[dict(anchor=k, **v) for k,v in sorted(g.items())],
                 stability=effects([g[k]["mean"] for k in sorted(g)])) for g in groups.values()]
