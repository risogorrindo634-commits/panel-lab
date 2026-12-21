"""04§3、02§7：多窗训练的强树对照草案。只读覆盖和已核验的训练汇总。

调参前冻结四个特征族、叶数和种子，选择只复用首轮方案。核验服务另行检查原始
回执及访问记录。本模块没有执行、发令、签名或判定能力，不调用训练或评测入口。
"""

import argparse
from pathlib import Path
import sys

from rsi import first_round, window_search
from rsi.policy import SEEDS
from rsi.recorded import training_choice, valid_hash
from rsi.schema import (Blocked, TARGET_CONTRACT_SET, canonical, digest, fields, identifier,
                        number, plain, read, legacy_recipe as recipe, require)


def _search(code, ends):
    """04§3：单窗也用原八套参数，只按训练入口要求关闭联合开关。"""
    grid = first_round._grid(plain(code) / "recipes")
    if len(ends) == 1:
        for row in grid:
            row["recipe"] = dict(row["recipe"], joint=False)
            row["recipe_sha256"] = digest(row["recipe"])
    return first_round.tree_search(grid, ends[-1])


def _protocol(code, manifest):
    # model.columns.check_activity 和 gbdt.activity 共用十二周历史。训练锚点数仍由来源决定。
    require(manifest["history_weeks"] == 12, "01§3、04§3：当前有效次数特征族需要十二周历史")
    ends = manifest["train_ends"]
    return dict(contract_set=TARGET_CONTRACT_SET, evidence_sha256=digest(manifest),
                dataset=manifest["dataset"], task=manifest["task"], train_ends=ends,
                anchors=[f"W{end}" for end in ends], split="train_holdout", seeds=SEEDS.copy(),
                tree_search=_search(code, ends), required_references=["frozen", "same_input"],
                predictions=0, test_queries=0, share_authorized=False,
                state="draft", training_authorized=False, registrable=False, promoted=False)


def plan(code, source):
    """04§4：按来源一次给出所有候选的搜索规则，不依据模型得分增删配置。"""
    choices = window_search.schedules(source)["choices"]
    return {layout: _protocol(code, manifest) for layout, manifest in choices.items()}


def _bind(protocol, delivery):
    """复用已核验的单网训练人群摘要。视图、监督行和留出名单三个维度分别核对。"""
    packet, summary = delivery["packet"], delivery["summary"]
    proposal = summary["proposal"]
    goal, pair = proposal["goal"], proposal["pair"]
    require(goal["seeds"] == SEEDS and all(type(s) is int for s in goal["seeds"])
            and number(summary["queries"], integer=True) == 0
            and {"joint_E", "joint_J"} < set(pair) and goal["primary"] in pair
            and goal["reference"] in pair and goal["primary"] != goal["reference"],
            "04§3：须同时具备原主力单网、容量对照和登记的配对种子")
    require(number(packet["predictions"], integer=True) == 0 and number(packet["queries"], integer=True) == 0
            and number(packet["trials"], integer=True) == len(packet["rows"]),
            "01§8、04§3：只接收无推理、无查询的完整训练摘要")
    # 04 §3。仅命名的单窗两阶段设计允许历史目标。完整提案已与事前摘要逐项核过。
    history = protocol.get("purpose") in ("single_next_full", "prior_next_full", "first_next_full", "first_next_rate")
    train = pair[goal["primary"]]["train"]
    for name, config in pair.items():
        recipe(config)
        require(config["name"] == name
                and (history or (config["train"] == train and not train.get("pretrain_epochs")))
                and config["train"]["val_fraction"] == protocol["tree_search"]["fraction"]
                and not config["model"].get("tasks"),
                "04§3：树对照只匹配相同留出比例的主任务单网监督")
    rows = packet["rows"]
    sizes = {(number(row["n_train"], integer=True, minimum=1),
              number(row["n_val"], integer=True, minimum=1)) for row in rows}
    require(len(sizes) == 1, "04§3：单网各臂的监督行数或留出人数不同")
    trained, held = sizes.pop()
    bound = dict(protocol, schema_version="m9-window-control-draft-v1",
                protocol_sha256=digest(protocol), inputs_sha256=valid_hash(goal["inputs_sha256"]),
                population_sha256=valid_hash(rows[0]["population"]),
                validation_sha256=valid_hash(packet["holdout_sha256"]),
                n_train=trained, n_val=held, primary=identifier(goal["primary"]),
                working_control=identifier(goal["reference"]),
                study_sha256=valid_hash(packet["study_sha256"]),
                registration_sha256=valid_hash(packet["registration_sha256"]),
                feedback_sha256=digest(packet))
    requests = {role: digest(dict(proposal=bound, reference=role))
                for role in protocol["required_references"]}
    return dict(bound, requests=requests)


def prior_manifest(source):
    """01 §8、04 §4。按覆盖选择最近一个标签区间不与末窗重叠、且当时已知的锚点。"""
    dense = window_search.schedules(source)["choices"]["dense"]
    end = dense["train_ends"][-1]
    earlier = [week for week in dense["train_ends"] if week + 4 <= end
               and dense["available_at"][str(week)] <= end]
    require(earlier, "01 §8：没有与末窗标签不重叠且届时已知的训练锚点")
    week = earlier[-1]
    return dict(dense, train_ends=[week], available_at={str(week): dense["available_at"][str(week)]})


def first_manifest(source):
    """01 §8、04 §4。用记录起点的完整历史核对边界效应，不按模型成绩改选更晚的周。"""
    dense = window_search.schedules(source)["choices"]["dense"]
    first = dense["complete_weeks"][0] + dense["history_weeks"] - 1
    earlier, = prior_manifest(source)["train_ends"]
    # 首、前、末三段标签均须不交叠。若第一段不可见，不能找后面某个更有利的替补。
    require(first in dense["train_ends"] and first + 4 <= earlier
            and dense["available_at"][str(first)] <= earlier,
            "01 §8：起始历史不完整、首窗标签未及时揭晓或与前窗重叠")
    return dict(dense, train_ends=[first], available_at={str(first): dense["available_at"][str(first)]})


def single(code, source, scope, verified=None, *, design="boundary", prior=False, first=False):
    """04 §3–4。末窗机制研究只复用准备端的视图，不能消费同一视图的容量测量成绩。"""
    from rsi import pwm_pilot, window_capacity

    require(type(prior) is bool and type(first) is bool and not (prior and first)
            and (not (prior or first) or design == "next_full" or (first and design == "next_rate"))
            and (design != "next_rate" or first),
            "04 §4：独立的时间稳定性研究只接受两阶段主候选")
    build = first_manifest if first else prior_manifest if prior else window_capacity.manifest
    manifest = build(source)
    fields(scope, "route dataset task train_ends evidence_sha256 inputs_sha256")
    require(scope["route"] == "pwm-public-v1" and scope["evidence_sha256"] == digest(manifest)
            and all(canonical(scope[k]) == canonical(manifest[k]) for k in ("dataset", "task", "train_ends")),
            "01 §8、04 §4：独立末窗必须是本来源的最晚完整训练窗，首窗和前窗必须与预选非重叠范围一致")
    valid_hash(scope["inputs_sha256"])
    # 绑定命名提案。单窗只关闭联合开关，不复用容量批次的差分设计，不随默认入口切换。
    factories = {"boundary": pwm_pilot.boundary_proposal, "next_supervised": pwm_pilot.next_supervised_proposal,
                 "next_full": pwm_pilot.next_full_proposal, "next_rate": pwm_pilot.next_rate_proposal}
    require(type(design) is str and design in factories, "04 §4：独立末窗提案未登记")
    frozen = pwm_pilot.for_training_windows(factories[design](plain(code)/"recipes"), scope)
    if design == "next_rate":
        require(digest(frozen) == digest(pwm_pilot.public_plan(code, scope)),
                "04 §4：学习率复核必须与原首窗的来源、输入和协议完全匹配")
    purpose = ("first_" if first else "prior_" if prior else "single_") + design
    protocol = dict(_protocol(code, manifest), purpose=purpose,
                    proposal_sha256=digest(frozen), inputs_sha256=scope["inputs_sha256"],
                    selection_eligible=False)
    if verified is None:
        return protocol
    fields(verified, purpose)
    delivery = verified[purpose]
    require(digest(delivery["summary"]["proposal"]) == protocol["proposal_sha256"],
            "04 §4：末窗研究的具体配置、主候选或数据与事前提案不同")
    reports = window_search._deliveries({purpose: manifest}, verified)
    window_search._paired_tables({purpose: manifest}, reports)
    return _bind(protocol, delivery)


def bind(code, source, verified):
    """输入须为执行端核验过的整批回传。缺排布可先准备其余对照，不让部分结果参与选窗。"""
    planned = plan(code, source)
    reports = window_search.deliveries(source, verified)
    # 同一个实验若已交付多种排布，留出和候选的核对与原选窗入口相同。
    window_search.select(source, reports)
    require(verified, "04§3：没有已核验的训练批次，不能声明有匹配树对照")
    return {key: _bind(planned[key], verified[key]) for key in planned if key in verified}


def nominate(code, source, verified, layout, reports):
    """02§7：每次重建请求。不得拿别的排布、对照身份或留出名单的回执补数。"""
    proposals = bind(code, source, verified)
    require(identifier(layout) in proposals, "04§3：没有相同排布的单网完整回传")
    proposal = proposals[layout]
    fields(reports, "reference inputs_sha256 tuning")
    role = reports["reference"]
    require(role in proposal["required_references"] and reports["inputs_sha256"] == proposal["inputs_sha256"],
            "04§3：强树身份或有序视图与本次对照不符")
    # 即使两组树的基础网格相同，角色也要分别绑定。此入口无权判定签名产物可共享。
    request = proposal["requests"][role]
    tuning = reports["tuning"]
    grid, scores, evidence = first_round.tuning_scores(request, proposal["tree_search"], tuning)
    require(tuning["validation_sha256"] == proposal["validation_sha256"]
            and all(r["population_sha256"] == proposal["population_sha256"] for r in tuning["trials"]),
            "04§3：树与单网的逐窗监督行或末窗留出名单不同")
    network = {r["receipt"] for r in verified[layout]["packet"]["rows"]}
    require(network.isdisjoint(r["record_sha256"] for r in tuning["trials"]),
            "04§2：独立强树不得复用单网训练回执")
    selected = training_choice(scores, candidates=list(grid), seeds=proposal["seeds"])
    return dict(state="draft", reference=role, selection=selected, recipe_sha256=grid[selected],
                proposal_sha256=request, reports_sha256=evidence, training_authorized=False,
                share_authorized=False, registrable=False, promoted=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--feedback", type=Path)
    parser.add_argument("--single-scope", type=Path, help="独立末窗研究的已冻结训练范围，不参与排布选择")
    parser.add_argument("--single-design", choices=("boundary", "next_supervised", "next_full", "next_rate"),
                        help="指定单窗设计，缺省保持已登记的减半对照")
    anchor = parser.add_mutually_exclusive_group()
    anchor.add_argument("--prior", action="store_true", help="两阶段时间稳定性检查，使用最近的完整非重叠前窗")
    anchor.add_argument("--first", action="store_true", help="两阶段起点检查，使用数据起点的完整历史且标签不与前窗重叠")
    parser.add_argument("--layout")
    parser.add_argument("--reports", type=Path)
    args = parser.parse_args(argv)
    try:
        require((args.reports is None) == (args.layout is None)
                and (args.reports is None or args.feedback is not None),
                "04§3：复核调参须同时提供完整回传、排布和独立树回执")
        source = read(plain(args.source))
        require(args.single_design is None or args.single_scope is not None, "04 §4：独立设计须指定末窗")
        require(not (args.prior or args.first) or (
                    args.single_scope is not None and args.single_design in ("next_full", "next_rate")),
                "04 §4：首窗和前窗检查须指定独立单窗范围和两阶段设计")
        if args.single_scope is not None:
            require(args.layout is None, "04 §4：独立末窗不参与排布的调参复核")
            result = single(args.code, source, read(plain(args.single_scope)),
                            None if args.feedback is None else read(plain(args.feedback)),
                            design=args.single_design or "boundary", prior=args.prior, first=args.first)
        elif args.feedback is None:
            result = plan(args.code, source)
        else:
            feedback = read(plain(args.feedback))
            if args.reports is None:
                result = bind(args.code, source, feedback)
            else:
                result = nominate(args.code, source, feedback, args.layout, read(plain(args.reports)))
        print(canonical(result).decode())
    except Blocked as exc:
        print(f"04§3：无法核对多窗强树对照（{exc.code}）", file=sys.stderr)
        return 2
    except (ValueError, OSError, KeyError, TypeError, AttributeError, IndexError) as exc:
        print(f"04§3：无法核对多窗强树对照（{type(exc).__name__}）", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
