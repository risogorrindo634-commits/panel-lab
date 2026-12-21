"""04 §4、07 §5.4。只从已登记方案产生多窗研究评测索引。

登记命令在研究工作区读取准备端的训练范围摘要，不读训练回执或用户数据。
发布端只复算公开方案，核对范围标识与提案绑定。两份原始输入摘要均不发布。
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from rsi import memory
from rsi.schema import digest
from tools import research_pages as pages
from tools import research_memory, system_monitor, window_recall


INDEX = "dd17f04d7fad9ebb0e0977f4e9ae7eb802b5efdd390b55849611bb791f59b3f1"
LABELS = {
    "weekpair": ("target", "factorial"),
    "rhythm": ("trajectory", "factorial"),
    "cadence": ("trajectory", "factorial"),
    "projection": ("field", "factorial"),
    "weekalign": ("time", "factorial"),
    "boundary": ("target", "factorial"),
    "analog": ("time", "ablation"),
    "query": ("field", "capacity"),
    "survival": ("trajectory", "ablation"),
    "next_supervised": ("time", "ablation"),
    "next_full": ("target", "ablation"),
    "next_rate": ("target", "ablation"),
}


def _check(condition, detail):
    pages.require(condition, "04 §4、07 §5.4 窗口评测" + detail)


def _context(catalog, i):
    spec = catalog["studies"][i]
    _check(not system_monitor._capacity(catalog, i), "不能给容量核对打分")
    dataset, _, ends = catalog["preparations"][spec["prep"]]
    return dict(route="pwm-public-v1", dataset=dataset, task=spec["task"], train_ends=ends)


def _identity(spec, public, group):
    # 身份变化时不能按设计名续用。保留整份训练配置，包括单窗与联合训练的差异。
    goal, pair = public["goal"], public["pair"]
    _check(goal["primary"] == spec["primary"] and list(pair)[:3] == ["joint_E", "joint_J", spec["primary"]]
           and spec["version"] in system_monitor.WINDOW_CONTRACTS, "候选、对照或版本不符")
    train = pair["joint_E"]["train"]
    _check(train["batch_size"] == 512
           and train["epochs"] == 10 and train["joint"] is (len(goal["train_ends"]) > 1), "训练协议不符")
    bound = [spec[k] for k in ("key", "study", "proposal", "version", "design", "release")]
    return digest([group, bound, public])


def bind(code, catalog, key, scope):
    """在提案登记时复算已发布的实际提案。只输出一条可公开的单向绑定。"""
    research_memory.check_scope(scope)
    i = next((i for i, x in enumerate(catalog["studies"]) if x["key"] == key), -1)
    _check(i >= 0, "找不到实验")
    spec = catalog["studies"][i]
    context = _context(catalog, i)
    _check(all(scope[k] == v for k, v in context.items()), "与原准备清单不一致")
    plan = window_recall._proposal(code, scope, spec["design"])
    _check(digest(plan) == spec["proposal"], "提案摘要不符")
    goal = {k: v for k, v in plan["goal"].items() if k != "primary"}
    protocol = window_recall.training_protocol(code, plan, spec["version"])
    group = digest([spec["version"], goal, protocol])
    visible = dict(plan, goal={k: v for k, v in plan["goal"].items()
                               if k not in ("inputs_sha256", "evidence_sha256")})
    return [group, _identity(spec, visible, group)]


def checked(source, catalog):
    """只有完整命中的研究批才提供可比身份。未登记批次仍保留逐项开销入口。"""
    raw = pages.read(source / "window-health.json")
    _check(pages.digest(raw) == INDEX, "公开索引摘要不符")
    index = json.loads(raw, object_pairs_hook=pages._unique)
    studies = catalog["studies"]
    _check(type(index) is dict and set(index) <= {s["key"] for s in studies}, "含有未知实验")
    result = {}
    for i, spec in enumerate(studies):
        key = spec["key"]
        if key not in index:
            continue
        row = index[key]
        _check(type(row) is list and len(row) == 2 and all(
            type(v) is str and re.fullmatch("[0-9a-f]{64}", v) for v in row), "记录格式无效")
        group, seal = row
        public = window_recall._proposal(source.resolve().parents[1], _context(catalog, i), spec["design"])
        window_recall.training_protocol(source.resolve().parents[1], public, spec["version"])
        _check(seal == _identity(spec, public, group), "提案绑定已变化")
        configs = {k: memory.fingerprint(c) for k, c in public["pair"].items()}
        direction, method = LABELS.get(spec["design"], (None, None))
        result[key] = dict(group=group, configs=configs, direction=direction, method=method)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code", type=Path, required=True)
    parser.add_argument("--scope", type=Path, required=True, help="准备端训练范围摘要")
    parser.add_argument("--key", required=True)
    args = parser.parse_args(argv)
    code = args.code.resolve()
    catalog = system_monitor.catalog(code / "doc" / "research")
    scope = json.loads(pages.read(args.scope), object_pairs_hook=pages._unique)
    print(json.dumps({args.key: bind(code, catalog, args.key, scope)}, allow_nan=False))


if __name__ == "__main__":
    main()
