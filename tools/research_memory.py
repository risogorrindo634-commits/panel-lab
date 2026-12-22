"""04 §4、07 §3.6 和 §5.4。由已批准的公开对照提取研究记忆，供提案前按需检索。

只接收指定的公开摘录和版本库内已经校验的索引。方向来自成对的末轮指标，
不读模型、评测标签或私有日志。历史证据只用于起草，不能改变训练权限和判定。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

from rsi import memory
from rsi.schema import digest
from tools import research_pages as pages
from tools import research_records as records


def _check(ok, message):
    if not ok:
        raise ValueError("04 §4、07 §5.4：研究记忆" + message)


def _inputs(source):
    plans = pages._plans(pages.read(source / "rounds.json"))
    specs = pages.health_catalog(plans)
    notes = records.checked(pages.read(source / "health-records.json"), specs, pages.TOPIC_COUNT)
    tree = pages._tree_reference(pages.read(source / "tree-reference.json"), plans)
    # 复用首轮已审摘要，不用首轮的任务图摘要代替成绩摘要。
    matches = re.findall(rb"^const pilotReview='([a-f0-9]{64})'$", pages.read(source / "viewer.js"), re.M)
    _check(len(matches) == 1, "缺少首轮配对凭据")
    proofs = dict(tree["coverage"])
    proofs[pages.PILOT_STUDY] = matches[0].decode()
    return plans, specs, {n["key"]: n for n in notes["records"]}, proofs


def _scan(source, publication, code=None, *, windows=False):
    """只从核验过的连续批次提取允许比较的方向；遇到旧快照、在途或故障时保留前缀。"""
    plans, specs, notes, proofs = _inputs(source)
    packet = json.loads(pages.read(publication), object_pairs_hook=pages._unique)
    _check(type(packet) is dict and set(packet) <= {
        "schema", "shell", "study", "formal", "pilot", "bridge", "grouping", "followups", "system"}
        and type(packet.get("schema")) is int and packet["schema"] == 1 and packet.get("study") == pages.REVIEWED
        and re.fullmatch("[0-9a-f]{16}", str(packet.get("shell", ""))), "要求公开快照")
    pages.validate(packet["formal"])
    more = packet.get("followups", [])
    _check(type(more) is list and len(more) <= len(plans), "轮次未登记")
    first = [packet.get(k) for k in ("pilot", "bridge", "grouping")]
    runs = first + more
    catalog, batches = None, []
    if "system" in packet:
        # 07§5.4。资源样本与不同窗口的训练不进入五窗模型记忆。
        from tools import system_monitor
        catalog = system_monitor.catalog(source)
        system_monitor.previous_snapshot(packet["system"], catalog, plans, runs)
        batches = packet["system"]["batches"]
    code = source.parents[1] if code is None else code
    anchor = records._proposal(code, "pilot")["pair"]["pwm_mean"]
    compact = []
    for index, run in enumerate(runs):
        if run is None:
            _check(index < 3 and all(x is None for x in runs[index:]), "缺失前序研究")
            break
        if index == 0:
            pages.validate_pilot(run)
        elif index == 1:
            pages.validate_bridge(run, first[0])
        elif index == 2:
            pages.validate_grouping(run, first[1], first[0])
        else:
            pages.validate_followup(run, plans[index - 3], runs[:index])
        if not run["verified"] or run["stop"]:
            _check(index == len(runs) - 1 or not any(runs[index+1:]), "不得跳过未完轮次")
            break
        spec = specs[index]
        signed = [[r[k] for k in ("arm", "seed", "receipt", "val_auc", "val_ap")] for r in run["rows"]]
        proof = digest(signed)
        if run["study"] not in proofs or not notes.get(spec["key"], {}).get("note", {}).get("reviewed"):
            break
        _check(proof == proofs[run["study"]], "公开成绩与原配对凭据不符")
        rows = {(r["arm"], r["seed"]): r for r in run["rows"]}
        design = memory.describe(records._proposal(code, spec["key"]), anchor)
        _check(design["configs"] == notes[spec["key"]]["configs"], "原配方与公开设计不符")
        compact.append([spec["key"], proof, design["mechanisms"],
                        [memory.paired_signs(rows, a, b, pages.SEEDS)
                         for a, b in sorted(spec["pairs"])]])
    if windows and batches:
        _check(len(compact) == len(specs), "窗口批次之前的五窗证据不完整")
    return compact, catalog, batches


def checked_windows(source, publication, code):
    """07 §5.4。一次读取并核对两段历史，不跨越缺失的五窗证据。"""
    _, catalog, batches = _scan(source, publication, code, windows=True)
    return catalog, batches


def extract(source, publication, code=None):
    """07 §5.4。五窗索引仍然只取原来的方向，不附加窗口摘录。"""
    return _scan(source, publication, code)[0]


def encode(cases):
    """每轮一行，复核时只检查追加的批次。"""
    rows = (json.dumps(item, ensure_ascii=False, separators=(",", ":")) for item in cases)
    return ("[\n" + ",\n".join(rows) + "\n]\n").encode()

CASES_SHA256 = "07647f662af6319f1ccb20620d0284b48e9c3f8b4181f19e47fc0025bf0a28f8"


def checked_cases(source):
    """旧记录可缺索引。没有原命题、公开取舍和完整方向时，不制造结论。"""
    _, specs, notes, proofs = _inputs(source)
    raw = pages.read(source / "memory-cases.json")
    _check(pages.digest(raw) == CASES_SHA256, "摘录摘要不符")
    compact = json.loads(raw)
    _check(type(compact) is list and len(compact) <= len(specs) and encode(compact) == raw, "索引结构不符")
    results = {}
    for spec, entry in zip(specs, compact):
        _check(type(entry) is list and len(entry) == 4, "条目缺项")
        key, proof, changes, pairs = entry
        _check(type(changes) is list and all(type(x) is str and re.fullmatch("[a-z][a-z_0-9]{0,47}", x)
                                             for x in changes) and changes == sorted(set(changes)), "机制表异常")
        _check(spec["key"] == key and proof == proofs.get(spec["study"]) and proof is not None
               and type(pairs) is list and len(pairs) == len(spec["pairs"]), "研究来源不符")
        note = notes.get(key, {}).get("note")
        signals = []
        for item, allowed in zip(pairs, sorted(spec["pairs"]), strict=True):
            _check(type(item) is list and len(item) == 4 and tuple(item[:2]) == allowed
                   and all(type(x) is str and re.fullmatch(r"[+0-]{3}", x) for x in item[2:]),
                   "配对、种子方向或字段不符")
            a, b, auc, ap = item
            signals.append(dict(a=a, b=b, auc=auc, ap=ap, test=bool(note and [a, b] in note["test"])))
        if note and note["reviewed"]:
            results[key] = dict(evidence=proof, mechanisms=changes, pairs=signals, action=note["action"],
                                outcome=memory.observation([x for x in signals if x["test"]]))
    return results


def _scope(spec, goal):
    return dict(contract=spec["contract"], task=goal["task"], dataset="yambda_5b",
                split="train_holdout", inputs="y5b-weekly-v1-5w-346-h19", anchors=goal["train_ends"],
                seeds=goal["seeds"], protocol=goal["metric_source"])


def directions(source):
    """方向由研究路径原表提供。未登记的问题不靠名称或自然语言猜测。"""
    table = pages.read(source / "viewer.js").decode().split("const branchFamilies=", 1)[-1]
    families = json.loads(table.split("\nfunction branchGroups", 1)[0])
    mapping = {}
    for key, _, _, topics in families:
        _check(re.fullmatch("[a-z][a-z_0-9]*", key), "方向标识异常")
        for topic in topics:
            _check(type(topic) is int and 1 <= topic <= pages.TOPIC_COUNT and topic not in mapping, "方向归属冲突")
            mapping[topic] = key
    return mapping


def _public_history(source):
    """用独立核对后的配方指纹恢复可公开的对照目录。"""
    facts = checked_cases(source)
    _, specs, notes, _ = _inputs(source)
    mapping = directions(source)
    anchor = notes["pilot"]["configs"]["pwm_mean"] if "pilot" in notes else None
    history = []
    for number, spec in enumerate(specs, 1):
        key = spec["key"]
        if key not in facts:
            continue
        row, case = notes[key], facts[key]
        design = memory.design(row["primary"], row["working"], row["configs"], anchor, case["mechanisms"],
                               spec["pairs"])
        # 此索引仅覆盖同留出、同列及同配对种子的历史，范围外的提案交给 proposed。
        item = dict(number=number, key=key, study=spec["study"], proposal=None, direction=mapping.get(spec["topic"]),
                    scope=dict(contract=row["contract"], inputs=row["scope"]), design=design, **case)
        history.append(item)
    return history


def _links(brief):
    """仅投影历史链接和已登记配对。网页在实际核对过的研究记录里显示方向和结果。"""
    selected = []
    for hit in brief["reminders"]:
        link = hit["match"]
        selected.append(dict(key=hit["key"], status=hit["status"], roles=link["prior_roles"],
                             components=link["components"], mechanisms=link["mechanisms"],
                             pairs=[[p["a"], p["b"]] for p in hit["pairs"]]))
    return dict(key=brief["target"], matches=brief["matches"], hits=selected)


def public_map(source):
    history = _public_history(source)
    return [_links(memory.recall(history[:i], item)) for i, item in enumerate(history)]


def _window_basis(source, spec, visible):
    """重建提案冻结时的配置。单窗须用实际的非联合训练指纹，跨范围只作线索。"""
    history = _public_history(source)
    _check(type(visible) is int and 1 <= visible <= len(history), "可见历史长度无效")
    history = history[:visible]
    _check([r["number"] for r in history] == list(range(1, visible+1)), "历史证据不连续")
    origin = next((r for r in history if r["key"] == spec["design"]), None)
    single = "same_window_as" in spec
    next_keys = {"next_supervised": "pwm_next_joint", "next_full": "pwm_next_full",
                 "next_rate": "pwm_next_full_lr"}
    next_single = spec["design"] in next_keys
    if next_single:
        _check(not single and spec["primary"] == next_keys[spec["design"]] and spec.get("memory", {"use": []})["use"] == [],
               "NEXT 独立末窗拒绝容量批次或跨范围复用")
    if single:
        _check(spec["design"] == "boundary" and spec["primary"] == "pwm_boundary_half_step"
               and spec.get("memory", {"use": []})["use"] == [], "末窗不能继承容量核对或多窗配对")
    if single or (origin is None and (next_single or spec["design"] in (
            "rhythm", "cadence", "projection", "weekalign", "boundary", "analog", "query", "survival"))):
        # 第一次换机制时只复算冻结的提案，不能把它放进既有研究历史或捏造结果。
        code = source.resolve().parents[1]
        draft = records._proposal(code, spec["design"])
        if single or next_single:
            from rsi import pwm_pilot
            # 这里仅计算配方指纹。实际截止周由登记表和提案摘要共同绑定。
            draft = pwm_pilot.for_training_windows(draft, {"train_ends": draft["goal"]["train_ends"][-1:]})
        anchor = records._proposal(code, "pilot")["pair"]["pwm_mean"]
        origin = dict(design=memory.describe(draft, anchor),
                      pairs=[dict(a=a, b=b) for a, b in draft["classes"]["contrasts"].values()])
    _check(origin is not None and origin["design"]["primary"] == origin["design"]["configs"].get(spec["primary"]),
           "新窗口没有冻结的对照设计")
    target = dict(key="scheduled", number=visible+1, scope=dict(transfer=True), proposal=spec["proposal"],
                  design=origin["design"])
    brief = _links(memory.recall(history, target))
    _check(all(x["status"] == "transfer" for x in brief["hits"]), "跨范围误用同条件结论")
    return history, origin, brief


def window_links(source, spec):
    """07 §5.4。公开登记只留提案、可见前缀、检索摘要和显式采用的配对。"""
    note = spec.get("memory")
    if note is None:
        return None
    pages.exact(note, "visible retrieval use")
    history, origin, brief = _window_basis(source, spec, note["visible"])
    _check(note["retrieval"] == digest([spec["proposal"], note["visible"], brief]), "提案检索摘要不符")
    use = note["use"]
    if use is not None:
        _check(type(use) is list and len(use) <= len(brief["hits"]), "采纳记录格式错误")
        seen = set()
        for item in use:
            _check(type(item) is list and len(item) == 3 and all(type(x) is str for x in item), "采纳记录字段异常")
            key, left, right = item
            hit = next((h for h in brief["hits"] if h["key"] == key), None)
            _check(hit is not None and key not in seen and [left, right] in hit["pairs"], "采纳必须来自检索到的配对")
            seen.add(key)
            prior = next(h for h in history if h["key"] == key)
            _check(any(p["a"] == left and p["b"] == right for p in origin["pairs"]) and
                   all(prior["design"]["configs"][k] == origin["design"]["configs"][k] for k in (left, right)),
                   "采用的两个配置必须在目标中按原方向完整复验")
    return brief


def window_note(code, scope, proposal, use=None, *, historical_weekpair=False, same_window_as=None):
    """在开发反馈之前记录选用的线索。缺失与明确未采用分开，不能从命中或结果补填。"""
    from rsi import pwm_pilot

    source = code / "doc" / "research"
    result = proposed(code, scope, historical_weekpair=historical_weekpair)
    _check(result["proposal"] == proposal, "提案或联合训练范围不符")
    # 04 §4。实际执行入口只选一份提案。旧版回放必须显式指明，不能按摘要试遍所有版本。
    main = pwm_pilot.WEEKPAIR_MAIN if historical_weekpair else pwm_pilot.public_plan(code, scope)["goal"]["primary"]
    names = {pwm_pilot.WEEKPAIR_MAIN: "weekpair", pwm_pilot.RHYTHM_MAIN: "rhythm",
             pwm_pilot.CADENCE_MAIN: "cadence", pwm_pilot.PROJECTION_MAIN: "projection",
             pwm_pilot.ALIGN_MAIN: "weekalign", pwm_pilot.BOUNDARY_MAIN: "boundary",
             pwm_pilot.ANALOG_MAIN: "analog", pwm_pilot.QUERY_MAIN: "query",
             pwm_pilot.SURVIVAL_MAIN: "survival", pwm_pilot.NEXT_MAIN: "next_supervised",
             pwm_pilot.FULL: "next_full", pwm_pilot.RATE_FULL: "next_rate"}
    _check(main in names, "尚未登记该主候选的结构")
    name = names[main]
    if name in ("next_supervised", "next_full", "next_rate"):
        _check(len(scope["train_ends"]) == 1 and use == [] and same_window_as is None,
               "NEXT 只接受单窗自有视图，不复用跨范围结论")
    else:
        _check((len(scope["train_ends"]) == 1) == (same_window_as is not None), "提案或联合训练范围不符")
    plan = pwm_pilot.for_training_windows(records._proposal(code, name), scope)
    _check(digest(plan) == proposal, "提案摘要与登记设计不一致")
    spec = dict(design=name, primary=plan["goal"]["primary"], proposal=proposal)
    if same_window_as is not None:
        from tools import system_monitor
        # 此处允许在容量核对结束前做提案前检索。公开登记另须前序摘要和不同的回执。
        catalog = system_monitor.catalog(source)
        prior = next((p for p in catalog["studies"] if p["key"] == same_window_as), None)
        _check(prior is not None and prior["design"] == "weekpair" and prior["memory"] is None
               and prior["task"] == scope["task"] and name == "boundary" and use == []
               and catalog["preparations"][prior["prep"]] == [scope["dataset"], "capacity", scope["train_ends"]],
               "末窗与前序全人群准备范围不符或借用了旧配对")
        spec["same_window_as"] = same_window_as
    _, origin, _ = _window_basis(source, spec, result["visible"])
    _check(origin["design"]["configs"] == {arm: memory.fingerprint(c) for arm, c in plan["pair"].items()},
           "窗口配置已改变，不能按旧设计登记")
    expected = {(p["a"], p["b"]) for p in origin["pairs"]}
    _check({tuple(ab) for ab in plan["classes"]["contrasts"].values()} == expected, "对照设计已改变")
    visible = result["visible"]
    links = _links(result)
    spec["memory"] = dict(visible=visible, retrieval=digest([proposal, visible, links]), use=use)
    _check(window_links(source, spec) == links, "公开索引与现场检索不一致")
    return spec["memory"]


def _brief(history, target, limit):
    """只自动关联先验库中同名的机制。类别相近、键不同不推断为同一条教训。"""
    from rsi import priors

    prior = [priors.profile(k) for k in target["design"]["mechanisms"] if k in priors.FOCUS]
    return dict(memory.recall(history, target, limit=limit), priors=prior)


def library(code, *, before=None, source=None):
    """还原被冻结的历史条件及配置。按轮次截断，回放不使用目标轮的决策和成绩。"""
    source = code / "doc" / "research" if source is None else source
    _, specs, notes, _ = _inputs(source)
    facts = checked_cases(source)
    mapping = directions(source)
    # 从已核对的第一轮中取得常驻骨干，不使用后续最好的模型作为历史起点。
    anchor = records._proposal(code, "pilot")["pair"]["pwm_mean"]
    history = []
    for number, spec in enumerate(specs, 1):
        if before is not None and number >= before:
            break
        key = spec["key"]
        if key not in facts:
            continue
        plan = records._proposal(code, key)
        design = memory.describe(plan, anchor)
        stamp = notes[key]
        _check(design["mechanisms"] == facts[key]["mechanisms"] and design["configs"] == stamp["configs"]
               and stamp["primary"] == plan["goal"]["primary"]
               and stamp["scope"] == _scope(spec, plan["goal"])["inputs"], "历史配方发生变化")
        history.append(dict(number=number, key=key, study=spec["study"], scope=_scope(spec, plan["goal"]),
                            direction=mapping.get(spec['topic']), design=design, **facts[key]))
    return history, anchor


def preview(code, spec, *, limit=4, citations=()):
    """提案前只提供已发生的证据。匹配回放默认不使用人工列出的引用。"""
    source = code / "doc" / "research"
    _, specs, _, _ = _inputs(source)
    number = next(i for i, row in enumerate(specs, 1) if row["study"] == spec["study"])
    history, anchor = library(code, before=number)
    plan = records._proposal(code, spec["key"])
    target = dict(key=spec["key"], study=spec["study"], number=number, proposal=digest(plan),
                  scope=_scope(spec, plan["goal"]), direction=directions(source).get(spec["topic"]),
                  design=memory.describe(plan, anchor), previous=citations)
    return _brief(history, target, limit)


def check_scope(scope):
    """04 §4。历史检索与新提案按相同的输入字段核对观测边界。"""
    fields = {"dataset", "route", "task", "train_ends", "evidence_sha256", "inputs_sha256"}
    _check(type(scope) is dict and set(scope) == fields and scope["route"] == "pwm-public-v1"
           and scope["task"] == "drop_50" and type(scope["dataset"]) is str
           and re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}", scope["dataset"])
           and all(type(scope[k]) is str and re.fullmatch("[a-f0-9]{64}", scope[k])
                   for k in ("inputs_sha256", "evidence_sha256")), "新范围必须绑定训练侧登记和实际投影")
    ends = scope["train_ends"]
    _check(type(ends) is list and ends and all(type(i) is int and i >= 0 for i in ends)
           and ends == sorted(set(ends)), "新训练窗不合法")


def proposed(code, scope, *, limit=4, historical_weekpair=False):
    """新窗口按实际目标复算配方指纹。只把其他范围的结果当作待复验线索。"""
    from rsi import pwm_pilot
    from rsi.schema import TARGET_CONTRACT_SET

    check_scope(scope)
    # 仅用于复算已登记的历史提案。默认始终以实际执行入口为准，摘要不符时不切换。
    old = pwm_pilot.weekpair_proposal(code / "recipes") if historical_weekpair else None
    plan = pwm_pilot.for_training_windows(old, scope) if historical_weekpair else pwm_pilot.public_plan(code, scope)
    history, anchor = library(code)
    target = dict(key="scheduled", number=1+max((x["number"] for x in history), default=0),
                  proposal=digest(plan), design=memory.describe(plan, anchor),
                  scope=dict(_scope({"contract": TARGET_CONTRACT_SET}, plan["goal"]), dataset=scope["dataset"],
                             inputs=scope["inputs_sha256"], evidence=scope["evidence_sha256"]))
    return _brief(history, target, limit)


def replay(code, *, limit=4):
    """逐轮盲回放。引用仅在检索结束后用于比对，非引用不能当作假阳性。"""
    source = code / "doc" / "research"
    _, specs, notes, _ = _inputs(source)
    history, _ = library(code)
    visible = {r["key"] for r in history}
    cases = []
    for spec in specs:
        if spec["key"] not in visible:
            continue
        before = preview(code, spec, limit=limit)
        recalled = [i["key"] for i in before["reminders"]]
        previous = notes[spec["key"]]["note"]["previous"]
        neighbor = before["predecessor"]
        cases.append(dict(key=spec["key"], before=before["before"], shown=recalled,
                          cited=previous, matched=[k for k in previous if k in recalled],
                          previous_only=[k for k in previous if k not in recalled and neighbor and neighbor["key"] == k]))
    return dict(limit=limit, rounds=len(cases), citations=sum(len(x["cited"]) for x in cases),
                matched=sum(len(x["matched"]) for x in cases),
                previous_only=sum(len(x["previous_only"]) for x in cases), cases=cases,
                training_authorized=False, registrable=False)


def explain(brief):
    """为 Agent 生成短交接。先给依据、适用范围和反例，再给待回答问题。"""
    labels = {"counterexample": "同配置有反证", "recheck": "同配置复核",
              "transfer": "换范围须复验", "related": "相关线索"}
    results = {"support": "支持", "exclude": "排除", "insufficient": "证据不足", "unknown": "未知"}
    text = [f"提案 {brief['target']} 可见 {brief['visible']} 轮，命中 {brief['matches']} 轮。"]
    actions = {"continue": "继续", "pause": "暂停", "repeat": "复验", "end": "结束",
               "pivot": "转向", "revise": "修改假设"}
    previous = brief.get("predecessor")
    if previous:
        text.append(f"上轮交接 · {previous['key']} · {results[previous['outcome']]} · "
                    f"{actions.get(previous['action'], '行动未登记')} · {previous['evidence'][:12]}（按时间单列）")
    for prior in brief.get("priors", []):
        text.append(f"先验 {prior['factor']} · {prior['priors_check']['justification']}")
    for hit in brief["reminders"]:
        link = hit["match"]
        cause = link["prior_roles"] + link["components"] or link["mechanisms"]
        why = "、".join(cause) if cause else ("已引用" if link["cited"] else "同方向")
        text.append(f"第 {hit['number']} 轮 {hit['key']} · {labels[hit['status']]} · "
                    f"原命题{results[hit['outcome']]} · {actions.get(hit['action'], '行动未登记')} · "
                    f"{why} · {hit['evidence'][:12]}")
        if link["differences"]:
            text.append("  条件不同 · " + "、".join(link["differences"]))
        for row in hit["pairs"]:
            text.append(f"  {row['a']} − {row['b']}   AUC {row['auc']}   AP {row['ap']}")
    if brief["explain_repeat"]:
        text.append("先交代原反例、这次改变了什么、能够否定新解释的配对。")
    if not brief["matches"]:
        text.append("没有相近的可核验记录。不能据此断言提案新颖。")
    text.append("只用于研究设计。按原登记保留对照，分别核验新范围的假设及停止条件。")
    return "\n".join(text)


def main(argv=None):
    """从已核验发布重建索引，或在已有研究、现场新排布上生成只读交接。"""
    from rsi.schema import read

    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--code", required=True, type=Path)
    command = parser.add_mutually_exclusive_group(required=True)
    command.add_argument("--key", help="回放指定轮次提案前能看到的证据")
    command.add_argument("--scope", type=Path, help="已冻结的新训练范围")
    command.add_argument("--replay", action="store_true", help="盲检索与实际历史引用逐轮比较")
    command.add_argument("--refresh", type=Path, help="从经核验的公开最新快照输出追加后的索引")
    command.add_argument("--check", type=Path, help="核对公开最新快照和全量索引")
    parser.add_argument("--limit", type=int, default=4)
    parser.add_argument("--window-note", action="store_true", help="输出已冻结窗口提案的公开记忆登记")
    parser.add_argument("--same-window-as", help="独立末窗所用训练视图的容量核对编号，只关联输入")
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--use-pair", nargs=3, action="append", metavar=("来源", "候选", "对照"),
                        help="提案阶段明确采用的检索配对，可重复指定")
    choice.add_argument("--no-pairs", action="store_true", help="明确未采用检索配对，缺省表示未登记")
    parser.add_argument("--historical-weekpair", action="store_true", help="只复算原交叉对照的多窗记录")
    parser.add_argument("--proposal-sha256", help="与现场已冻结的完整提案摘要交叉核对")
    parser.add_argument("--text", action="store_true", help="生成中文简报")
    args = parser.parse_args(argv)
    source = args.code / "doc" / "research"
    _check(args.proposal_sha256 is None or args.scope is not None, "仅能在现场范围核对冻结提案")
    _check(not args.historical_weekpair or args.window_note, "旧配方仅供原多窗记录复算")
    _check(args.same_window_as is None or args.window_note, "末窗来源仅供窗口提案登记")
    if args.window_note:
        _check(args.scope and args.proposal_sha256 and args.limit == 4 and not args.text,
               "多窗登记需要现场范围、提案摘要和默认检索条件")
        result = window_note(args.code, read(args.scope), args.proposal_sha256, [] if args.no_pairs else args.use_pair,
                             historical_weekpair=args.historical_weekpair, same_window_as=args.same_window_as)
        print(pages.encode(result).decode(), end="")
        return
    _check(args.use_pair is None and not args.no_pairs, "只能为冻结多窗登记选择配对")
    if args.refresh or args.check:
        previous = checked_cases(source)
        old = json.loads(pages.read(source / "memory-cases.json"))
        new = extract(source, args.refresh or args.check, args.code)
        _check(len(previous) == len(old) and new[:len(old)] == old, "旧证据缺失或被替换，拒绝覆盖")
        if args.check:
            _check(new == old, "有未汇入的已核验轮次")
            print(f"研究记忆核对通过，共 {len(new)} 轮。")
        else:
            print(encode(new).decode(), end="")
        return
    if args.replay:
        result = replay(args.code, limit=args.limit)
        if args.text:
            print(f"回放 {result['rounds']} 轮，原记录引用 {result['citations']} 条，"
                  f"独立找回 {result['matched']} 条，仅由上轮交接找回 {result['previous_only']} 条。")
        else:
            print(json.dumps(result, ensure_ascii=False, indent=2))
        return
    if args.key:
        _, specs, _, _ = _inputs(source)
        spec = next((r for r in specs if r["key"] == args.key), None)
        _check(spec is not None, "没有对应研究")
        result = preview(args.code, spec, limit=args.limit)
    else:
        result = proposed(args.code, read(args.scope), limit=args.limit)
        _check(args.proposal_sha256 is None or args.proposal_sha256 == result["proposal"],
               "当前代码重建的提案与已登记提案不符")
    print(explain(result) if args.text else json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
