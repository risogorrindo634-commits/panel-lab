"""03§4.1、04§4：末窗全人群训练的容量核对，独立于密度选优。

由同一份训练覆盖和同一末窗派生，不缩人群或历史，不改训练配方、轮数和种子。
这里只能生成准备清单、复核已签回的实际耗时。没有签发、重试或跨期判定能力。
"""

import argparse
import math
from pathlib import Path

from rsi import window_controls, window_search
from rsi.schema import WEEKLY_SECONDS, canonical, digest, fields, number, read, require


def manifest(source):
    """若已登记的排布中包含同一个单窗，直接沿用，拒绝重复派发。"""
    schedule = window_search.schedules(source)
    end = schedule["holdout_week"]
    layouts = schedule["choices"]
    require(all(item["train_ends"] != [end] for item in layouts.values()),
            "03§4.2：现有排布已经包含该单窗，不另建重复任务")
    return dict(layouts["dense"], train_ends=[end],
                available_at={str(end): source["available_at"][str(end)]})


def review(code, source, verified):
    """只估计时限压力。不得按单窗的 AUC、AP 增减正式候选或回填其他排布。"""
    candidate = manifest(source)
    choices = {"capacity": candidate}
    fields(verified, "capacity")
    reports = window_search._deliveries(choices, verified)
    window_search._paired_tables(choices, reports)
    delivery = verified["capacity"]
    packet = delivery["packet"]
    protocol = window_controls._protocol(code, candidate)
    bound = window_controls._bind(protocol, delivery)
    train = delivery["summary"]["proposal"]["pair"][bound["primary"]]["train"]
    steps = number(train["epochs"], integer=True, minimum=1)
    size = number(train["batch_size"], integer=True, minimum=1)
    expected = steps * ((bound["n_train"] + size - 1) // size)
    costs = []
    for row in packet["rows"]:
        cost = number(row["card_hours"])
        require(0 < cost <= WEEKLY_SECONDS / 3600 and number(row["expected_steps"], integer=True) == expected,
                "03§4：单个任务的时限或登记步数不符")
        costs.append(cost)
    require(math.isclose(math.fsum(costs), packet["card_hours"], rel_tol=1e-12),
            "03§4.2：单窗试验逐条计费与本轮账本不一致")
    # 用最慢任务作压力情景，分片大小、利用率、固定初始化和用户数随窗口变化。
    # 该乘积既不是完工预测也不是成本上界，服务必须另行预留和核验每一次执行。
    scenarios = {}
    for name, layout in window_search.schedules(source)["choices"].items():
        count = len(layout["train_ends"])
        hours = max(costs) * count
        scenarios[name] = dict(windows=count, equal_window_hours=hours, above_two_hours=hours > 2)
    return dict(schema="m9-window-capacity-v1", evidence_sha256=digest(candidate),
                source_sha256=digest(source), feedback_sha256=digest(packet),
                protocol_sha256=bound["protocol_sha256"], train_ends=candidate["train_ends"],
                trials=len(costs), hours=packet["card_hours"], slowest_hours=max(costs),
                expected_steps=expected, scenarios=scenarios, selection_eligible=False,
                test_queries=0, training_authorized=False, registrable=False, promoted=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--code", type=Path)
    parser.add_argument("--feedback", type=Path)
    args = parser.parse_args(argv)
    require((args.feedback is None) == (args.code is None), "03§4：核对容量需要代码和完整训练回传")
    source = read(args.source)
    result = manifest(source) if args.feedback is None else review(args.code, source, read(args.feedback))
    print(canonical(result).decode())


if __name__ == "__main__":
    main()
