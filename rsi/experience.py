"""04 §4、05 §3。仅从独立服务投递的末轮开发回传提取机制线索，绝不据此晋级。"""
from collections import defaultdict
from math import fsum
from statistics import fmean, pstdev

from rsi import handoff, memory, research
from rsi.recorded import bounded, valid_hash
from rsi.schema import digest, fields, number, plain, require


def effects(values):
    """描述已配对的观测差异，不代替评测器的置信区间与判定。"""
    signs = ["+" if v > 0 else "-" if v < 0 else "0" for v in values]
    direction = {"+": "positive", "-": "negative", "0": "flat"}.get(signs[0], "mixed")
    return dict(direction=direction if len(set(signs)) == 1 else "mixed", n=len(values),
                deltas=values, mean=fmean(values), spread=pstdev(values), worst=min(values))


def load(inbox):
    """部署端隔离写入。研究宿主只读固定名称；无独立投递时不从工作区补证。"""
    handoff._immutable(plain(inbox))
    return analyze(handoff._input(plain(inbox), "round-1.json"))


def analyze(event):
    fields(event, "packet summary budget_id promoted")
    packet, summary = event["packet"], event["summary"]
    plan = summary["proposal"]
    doc = plan["classes"]["study"]
    pair, nodes = research.design(doc)
    count = doc["resources"]["trials"]
    require(len(doc["data"]["anchors"]) == 1 and packet["study_sha256"] == digest(doc) == plan["goal"]["study_sha256"]
            and digest(pair) == digest(plan["pair"]) and nodes == plan["classes"]["nodes"]
            and not any((event["promoted"], packet["promoted"], packet["registrable"], packet["queries"]))
            and summary["feedback"] == digest(packet) and summary["graph"] == valid_hash(packet["graph"])
            and packet["trials"] == packet["predictions"] == summary["own_trials"] == count,
            "04 §4：计划、配方、配对或反馈身份不符")
    rows = packet["rows"]
    require(len(rows) == 2*count == len({valid_hash(r["receipt"]) for r in rows})
            == len({valid_hash(r["job"]) for r in rows})
            and all(0 < number(r["hours"]) <= min(2, (doc["resources"]["seconds"]+1)/3600) for r in rows)
            and abs(fsum(r["hours"] for r in rows)-packet["card_hours"]) < 1e-8
            and summary["own_hours"] == packet["card_hours"] <= doc["resources"]["card_hours"],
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
        table[arm, seed] = row
        scale.append(dict(arm=arm, seed=seed, task=row["task"], device=row["device"], users=row["users"], parameters=row["parameters"],
                          model=pair[arm]["model"], label_fraction=ft.get("label_fraction", 1.),
                          history=doc["data"]["history"], tokens_per_user=row["slots"]*doc["data"]["history"],
                          updates=row["steps"]+row["supervised_steps"], card_hours=row["hours"],
                          peak_bytes=row["peak_bytes"], seconds=row["seconds"],
                          users_per_second=row["users"]*pair[arm]["finetune"]["epochs"]/row["seconds"],
                          holdout=row["behavior"], val_auc=row["val_auc"], val_ap=row["val_ap"]))
    findings = []
    for task in doc["data"]["tasks"]:
        left = "candidate-"+task
        for control, factor in (("ablation", doc["factor"]), ("random", "initialization")):
            right = control+"-"+task
            pairs = [(table[left, s], table[right, s]) for s in seeds]
            require(all(a["population"] == b["population"] and a["validation"] == b["validation"]
                        and a["users"] == b["users"] for a,b in pairs), "01 §8：配对人群不一致")
            changes = {k: effects([a[k]-b[k] for a,b in pairs]) for k in ("val_auc", "val_ap")}
            # 只比较共同评估的秩预测诊断，训练 Loss 不进入候选排序。
            relation = []
            for seed, (a, b) in zip(seeds, pairs, strict=True):
                x, y = a["behavior"], b["behavior"]
                if x and y and x["counts"] == y["counts"] and x["counts"]["V1"]:
                    relation.append(dict(seed=seed, one_step_error_reduction=number(y["losses"]["V1"])-number(x["losses"]["V1"]),
                                         downstream=a["val_auc"]-b["val_auc"]))
            findings.append(dict(task=task, factor=factor, comparison=[left,right],
                                 signs=memory.paired_signs(table,left,right,seeds), behavior_pairs=relation, **changes))
    keep = [f["comparison"] for f in findings if f["val_auc"]["direction"] == f["val_ap"]["direction"] == "positive"]
    return dict(schema="research-observation-v1", study=doc, evidence=digest(packet), scale=scale,
                findings=findings, retain_for_retest=keep, hours=packet["card_hours"],
                confounders=["初始化和额外计算同时变化", "训练内留出不证明时间外迁移"],
                next_test=doc["feedback"]["follow_up" if keep else "reject"],
                status="open", registrable=False, promoted=False)


def across_windows(history):
    """同一配方、消融、任务、数据定义和种子才能跨窗汇总，保留最差窗口和证据。"""
    groups = defaultdict(dict)
    for record in history:
        doc = record["study"]
        data = doc["data"]
        scope = {k:v for k,v in data.items() if k not in ("anchors","available_at")}
        for f in record["findings"]:
            key = digest([scope, doc["recipe"], doc["ablation"], doc["seeds"], f["task"], f["factor"]])
            windows = groups[key]
            anchor, = data["anchors"]
            require(anchor not in windows, "04 §4：重复的同窗实验不可追加计票")
            windows[anchor] = dict(task=f["task"], factor=f["factor"], evidence=record["evidence"],
                                   mean=f["val_auc"]["mean"])
    return [dict(windows=[dict(anchor=k, **v) for k,v in sorted(g.items())],
                 stability=effects([g[k]["mean"] for k in sorted(g)])) for g in groups.values()]
