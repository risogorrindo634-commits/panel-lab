"""04 §4、03 §4.2：研究产出与记忆有效性的六个数。只报告，不决策。

**这六个数不接任何闸门。** 派发与停机看 `rsi/dag_ledger.halt_reason` 和 `launcher/` 的租约核验，
判定看 `evaluator/`，晋级看 00 §8.1。一旦产出率能影响派发或判定，被度量的一方就同时在
出题和打分，这些数立刻不再可信（方案 W2「不要做」）。`tests/test_research_productivity.py`
有一条静态扫描，保证 `evaluator/`、`rsi/decisions.py`、`rsi/levels.py`、`rsi/judge.py`、
`rsi/plan.py`、`rsi/propose.py` 都不导入本模块。

六个数的分母各不相同，不能相加，也不能合成一个总分：

| 指标 | 分子 | 分母 |
| --- | --- | --- |
| 重复实验率 `duplicates` | 同配置、同上游、同输入、同种子的训练里第二次起的卡时 | 本轮结算卡时 |
| 复验命中率 `replication` | 登记采用的旧配对在本批同配置同方向重现的条数 | 登记的采用数里已核对的 |
| 采用影响率 `influence` | 检索命中里提案主候选或机制键确实不同的条数 | 检索命中数 |
| 重启恢复率 `restarts` | 无人干预即恢复出可执行状态的跨会话接续次数 | 跨会话接续次数 |
| 每卡时可判定结论数 `conclusions` | 归因成立且方向为正或负的配对 | 本轮结算卡时 |
| 证据不足率 `conclusions` | 归因不成立或方向混合的配对 | 本批全部配对 |

**重启恢复率现在一律是 `null`。** 没有任何东西在产生它的记录：原本打算记录的那个独立重建命令
已撤回，接续只走 `python3 -m rsi.workspace`（AGENTS.md 第九节）。将来要补这个数，必须按真实的
跨会话自主科研接续结果统计——**一条命令退出码为 0 不等于科研恢复成功**，简报照样可能把状态记成
`evidence_unverifiable` 或给出错的下一步。所以这里宁可留 `null`，也不拿命令是否跑通充数。

读数时记住五件事：

1. **分母为零不给数。** 0/0 不是 0，给 `null` 并写明原因，不外推（验收 3）。
2. **分子和分母必须是同一批实验。** 回传先按回执摘要去重（口径同 `rsi/cycle.restore` 的
   「同一回执不得多次计票」），再核对合计卡时与账本范围内的结算卡时；对不上、没有账本、
   或有批次被中止/缺陷排除规则剔掉时，`decidable_per_card_hour` 一律给 `null`，
   原因写在 `decidable_per_card_hour_reason`。宁可不给数，也不拿两个范围相除。
3. **失败的试验照计，无效的实验不计。** 失败也占卡时，也可能是重复，两边都不剔除
   （AGENTS.md 第七节）；把失败从分母里去掉能凭空抬高产出率，所以这里没有任何按 `code`
   过滤的分支。但中止批次和已判缺陷的回执不是「失败的试验」而是无效证据，照
   `rsi.inquiry.journal(...)["excluded"]` 这一份现成的排除集剔出分子，它们的卡时仍在账本里，
   于是产出率转 `null` 并点名是哪几份——这正是上面第 2 条要的效果。
4. **账本有在途预留时整份报告标 `provisional`。** 预留的卡时还不知道花在什么上，
   此时的产出率只是下界（03 §4.2）。
5. **「采用影响率」只说提案与那一轮的设计不同，不证明是检索导致的改变。** 名字里的「影响」
   是相关，不是因果；要因果得做对照回放，本模块不做。

方向一律照抄 `rsi.experience.analyze` 和公开索引里已核验的符号，本模块不算任何指标（护栏 3）。
以 AUC 为准的那几个数另列 AP。
"""

from __future__ import annotations

from rsi import memory
from rsi.dag_ledger import outstanding, totals
from rsi.schema import digest, number, require

SCHEMA = "research-productivity-v1"
#: `rsi.experience.effects` 的方向里只有这两个算可判定结论。
DECIDABLE = ("positive", "negative")
#: 证据不足的两种写法：缺归因证据，或逐种子方向不一致。
UNDECIDED = ("insufficient", "mixed")
METRICS = ("val_auc", "val_ap")
#: 以哪个指标作为单值口径。两个指标都在 `by_metric` 里逐项列出。
HEADLINE = "val_auc"


def _rate(part, whole):
    """分母为零时不给数。"""
    return None if not whole else round(part / whole, 9)


def unique_batches(batches) -> tuple[list, list]:
    """按回执摘要去重。

    同一摘要出现两次只计一次（口径同 `rsi/cycle.restore` 的「同一回执不得多次计票」）；
    同一摘要却有两份不同的内容时直接拒收，不挑一份用。
    """
    kept, repeats = [], []
    for batch in batches:
        same = next((b for b in kept if b["evidence"] == batch["evidence"]), None)
        if same is None:
            kept.append(batch)
        else:
            require(digest(same) == digest(batch),
                    f"04 §4：回执 {batch['evidence']} 有两份内容不同的记录，无法确定统计范围",
                    "PREMISE_FAILED")
            repeats.append(batch["evidence"])
    return kept, repeats


def attribution(batches, book, *, dropped=()) -> str | None:
    """核对分子分母是不是同一批实验。对不上就给原因，调用方据此把产出率压成 `null`。"""
    if book is None:
        return "没有账本（未给 rows），卡时分母无从核对"
    if dropped:
        return (f"已按中止和缺陷排除规则剔除 {sorted(dropped)}：这些批次的卡时仍在账本范围内，"
                "分子分母不是同一批实验")
    counted = round(sum(number(b["card_hours"]) for b in batches), 9)
    settled = book["card_hours"]
    if not settled:
        return None if not counted else f"账本范围内结算卡时为零，却有 {counted} 卡时的回传"
    if abs(counted - settled) > 1e-6:
        return (f"回传合计 {counted} 卡时与账本范围内已结算的 {settled} 卡时不一致，"
                "分子分母不是同一统计范围")
    return None


def direction(signs: str) -> str:
    """公开索引里的逐种子符号串转方向，口径同 `rsi.experience.effects`。"""
    require(isinstance(signs, str) and signs and set(signs) <= set("+-0"),
            f"04 §4：{signs!r} 不是逐种子方向符号串", "PREMISE_FAILED")
    if len(set(signs)) > 1:
        return "mixed"
    return {"+": "positive", "-": "negative", "0": "flat"}[signs[0]]


def _training(plan, trial) -> str:
    """同一次训练的身份：配置摘要、上游、输入、种子四项。

    不取账本自己的 `fingerprint`：那一项里含交付源码摘要和环境编号（`rsi/plan.fingerprint`），
    代码一改就不同，换版本重跑同一个实验反而查不出来，而那正是要查的浪费。账本另按
    `fingerprint` 拒绝同一账本内的重复登记（`rsi/dag_ledger._check` 的 `prints`），
    所以单个账本、单个版本里这个数通常恒为 0，要跨版本或跨账本看才有意义。
    """
    config = plan["manifest"]["candidate" if trial["arm"] == "candidate" else "reference"]
    return digest([memory.fingerprint(config) if config else None, trial["arm"], trial["seed"],
                   digest([plan["train"], plan["evaluation"]]), sorted(plan["parents"])])


def duplicates(rows, *, round_id=None, budget_id=None) -> dict:
    """重复实验率。上游不同不算重复：换了父卡或换了输入就是另一个实验。"""
    plans = {r["card_id"]: r for r in rows if r["event"] == "plan"}
    seen, repeats, spent = {}, [], 0.0
    for row in rows:
        if row["event"] != "settled":
            continue
        if round_id is not None and row["round_id"] != round_id:
            continue
        if budget_id is not None and row.get("budget_id") != budget_id:
            continue
        key = _training(plans[row["card_id"]], row)
        first = seen.setdefault(key, row["trial_id"])
        if first != row["trial_id"]:
            spent += row["card_hours"]
            repeats.append(dict(training=key, first=first, again=row["trial_id"],
                                card_hours=row["card_hours"], code=row["code"]))
    spent = round(spent, 9)
    book = totals(rows, round_id=round_id, budget_id=budget_id)
    return dict(distinct_trainings=len(seen), repeated=len(repeats), repeated_card_hours=spent,
                total_card_hours=book["card_hours"], rate=_rate(spent, book["card_hours"]), repeats=repeats)


def conclusions(batches) -> dict:
    """每卡时可判定结论数与证据不足率。只抄方向，自相矛盾的记录直接拒绝。"""
    buckets = {metric: dict(decidable=0, undecided=0, flat=0) for metric in METRICS}
    rows = []
    for batch in batches:
        for pair in batch["pairs"]:
            row = dict(evidence=batch["evidence"], task=pair["task"], factor=pair["factor"],
                       comparison=pair["comparison"], attributable=pair["attributable"])
            for metric in METRICS:
                shown = pair["direction"][metric]
                # 04 §4：analyze 对缺归因证据的配对把两个指标的方向都写成 insufficient。
                require((shown == "insufficient") == (not pair["attributable"]),
                        f"04 §4：{pair['comparison']} 的归因标记与 {metric} 方向自相矛盾，"
                        "证据不足的配对不能计成结论", "PREMISE_FAILED")
                name = "decidable" if shown in DECIDABLE else "undecided" if shown in UNDECIDED else "flat"
                buckets[metric][name] += 1
                row[metric] = shown
            rows.append(row)
    counted = buckets[HEADLINE]
    return dict(comparisons=len(rows), decidable=counted["decidable"], undecided=counted["undecided"],
                insufficient_rate=_rate(counted["undecided"], len(rows)), by_metric=buckets, pairs=rows)


def replication(registrations, batches, history) -> dict:
    """复验命中率。`use` 为空列表是「明确未采用」，为 null 是「未登记」，两者都不进分母。"""
    cases = {item["key"]: item for item in history}
    rows = []
    for entry in registrations:
        for source, candidate, control in entry["use"] or ():
            case = cases.get(source)
            require(case is not None,
                    f"04 §4：{entry['key']} 登记引用的 {source} 轮不在已核验索引里", "PREMISE_FAILED")
            configs = case["design"]["configs"]
            require(candidate in configs and control in configs,
                    f"04 §4：{source} 轮没有 {candidate} 或 {control} 这两臂", "PREMISE_FAILED")
            prior = next((p for p in case["pairs"] if (p["a"], p["b"]) == (candidate, control)), None)
            require(prior is not None,
                    f"04 §4：{source} 轮没有登记 {candidate} − {control} 这个配对", "PREMISE_FAILED")
            # 公开索引的字段名没有 val_ 前缀，两边同指 AUC。
            expected = direction(prior[HEADLINE.removeprefix("val_")])
            row = dict(study=entry["key"], source=source, pair=[candidate, control],
                       prior_direction=expected, checked=True, reproduced=False, reason=None)
            batch = next((b for b in batches if b["proposal"] == entry["proposal"]), None)
            found = batch and next((p for p in batch["pairs"] if (p["left"], p["right"])
                                    == (configs[candidate], configs[control])), None)
            if expected not in DECIDABLE:
                # 原配对逐种子方向就不一致，本来没有可复验的方向。算进分母只会让这个数恒为 0。
                row.update(checked=False, reason=f"原配对方向为 {expected}，没有可复验的方向")
            elif batch is None:
                # 没有这一批的回传就是没核对过，不是没重现：不进分母，否则缺证据会显示成失败。
                row.update(checked=False, reason="本批回传不在输入里，无法核对")
            elif found is None:
                row["reason"] = "本批没有同配置的配对"
            elif not found["attributable"]:
                row["reason"] = "本批该配对缺归因证据"
            elif found["direction"][HEADLINE] != expected:
                row["reason"] = f"本批方向为 {found['direction'][HEADLINE]}"
            else:
                row["reproduced"] = True
            rows.append(row)
    checked = [row for row in rows if row["checked"]]
    hits = sum(1 for row in checked if row["reproduced"])
    return dict(registered=len(rows), checked=len(checked), unchecked=len(rows) - len(checked),
                reproduced=hits, rate=_rate(hits, len(checked)), uses=rows)


def influence(briefs) -> dict:
    """采用影响率。只说提案与命中那一轮的设计不同，不证明是检索导致的改变。"""
    rows = []
    for brief in briefs:
        target = brief["design"]
        for hit in brief["reminders"]:
            primary = hit["design"]["primary"] != target["primary"]
            mechanisms = sorted(set(hit["design"]["mechanisms"]) ^ set(target["mechanisms"]))
            rows.append(dict(study=brief["key"], hit=hit["key"], changed_primary=primary,
                             mechanism_differences=mechanisms, changed=bool(primary or mechanisms)))
    changed = sum(1 for row in rows if row["changed"])
    return dict(hits=len(rows), changed=changed, rate=_rate(changed, len(rows)), matches=rows)


def restarts(records=()) -> dict:
    """重启恢复率。一次跨会话接续一条记录，没恢复出可执行状态的那次也要在分母里。

    目前没有生产者，`records` 一律是空的，这个数就是 `null`（见模块说明）。保留记录口径是为了
    将来有真实接续结果时按同一套算：`status="ready"` 只能表示无人干预就恢复出了可执行状态，
    不能用一条命令的退出码顶替。
    """
    rows = []
    for item in records:
        require(item.get("schema") == "research-restart-v1" and item.get("status") in ("ready", "blocked"),
                "04 §4：重启记录不是 research-restart-v1", "PREMISE_FAILED")
        rows.append(dict(status=item["status"], sequence=item.get("sequence"), problem=item.get("problem")))
    recovered = sum(1 for row in rows if row["status"] == "ready")
    return dict(restarts=len(rows), recovered=recovered, rate=_rate(recovered, len(rows)),
                blocked=[row for row in rows if row["status"] != "ready"],
                reason=None if rows else "暂无跨会话接续记录：待按真实接续结果统计，"
                                         "不把单条命令的退出码当成科研恢复成功")


def check(result) -> None:
    """发布前自检：在途预留必须标暂定，结论数必须与逐项方向一致，归属不明时产出率必须为空。"""
    require((result["decidable_per_card_hour"] is None) or not result["decidable_per_card_hour_reason"],
            "04 §4：分子分母归属无法核对时产出率必须为 null", "PREMISE_FAILED")
    book = result["ledger"]
    pending = bool(book and (book["reserved_trials"] or book["reserved_hours"] or book["outstanding"]))
    require(result["provisional"] == pending,
            "03 §4.2：账本有在途预留时产出率只能标为暂定（provisional），不做外推", "PREMISE_FAILED")
    output = result["output"]
    for metric, bucket in output["by_metric"].items():
        decidable = [r for r in output["pairs"] if r["attributable"] and r[metric] in DECIDABLE]
        require(bucket["decidable"] == len(decidable) and sum(bucket.values()) == len(output["pairs"]),
                f"04 §4：{metric} 的可判定结论数与逐项方向不符，"
                "证据不足的配对不能计入结论", "PREMISE_FAILED")


def observed(event, analysis) -> dict:
    """把一批回传压成度量用的最小记录：提案摘要、各臂配置摘要、逐配对方向。

    配置摘要的口径与公开登记一致（`tools/research_memory.window_note` 也按
    `memory.fingerprint(plan["pair"][arm])` 核对），否则旧配对对不上新批次。
    """
    plan = event["summary"]["proposal"]
    configs = {arm: memory.fingerprint(config) for arm, config in plan["pair"].items()}
    pairs = [dict(task=found["task"], factor=found["factor"], comparison=found["comparison"],
                  attributable=found["attributable"], left=configs[found["comparison"][0]],
                  right=configs[found["comparison"][1]],
                  direction={metric: found[metric]["direction"] for metric in METRICS})
             for found in analysis["findings"]]
    return dict(proposal=digest(plan), evidence=analysis["evidence"], card_hours=analysis["hours"],
                configs=configs, pairs=pairs)


def report(*, rows=None, batches=(), registrations=(), briefs=(), records=(),
           history=(), excluded=(), round_id=None, budget_id=None) -> dict:
    """汇总六个数。只报告：返回值里没有任何动作、门槛或建议。

    卡时按给定范围算，在途按整个账本算（`dag_ledger.outstanding` 不分轮次）：
    宁可多报一次在途，也不让别轮的未结算预留把本轮的产出率算成定稿。

    `excluded` 接 `rsi.inquiry.journal(...)["excluded"]`：中止批次和已判缺陷的回执不进结论。
    """
    batches, repeated = unique_batches(list(batches))
    drop = set(excluded)
    dropped = [b["evidence"] for b in batches if b["evidence"] in drop]
    batches = [b for b in batches if b["evidence"] not in drop]
    book = None if rows is None else dict(outstanding=sorted(outstanding(rows)),
                                          **totals(rows, round_id=round_id, budget_id=budget_id))
    output = conclusions(batches)
    hours = book and book["card_hours"]
    unverifiable = attribution(batches, book, dropped=dropped)
    result = dict(
        schema=SCHEMA, scope=dict(round_id=round_id, budget_id=budget_id, batches=len(batches),
                                  evidence=[b["evidence"] for b in batches], duplicate_receipts=repeated,
                                  excluded=sorted(dropped)),
        provisional=bool(book and (book["reserved_trials"] or book["reserved_hours"] or book["outstanding"])),
        ledger=book,
        duplicates=None if rows is None else duplicates(rows, round_id=round_id, budget_id=budget_id),
        replication=replication(registrations, batches, history),
        influence=influence(briefs),
        restarts=restarts(records),
        output=output,
        decidable_per_card_hour=None if unverifiable else _rate(output["decidable"], hours),
        decidable_per_card_hour_reason=unverifiable,
        card_hours=hours,
        registrable=False, promoted=False)
    check(result)
    return result
