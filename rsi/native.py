"""03 §5.1、04 §4。宿主只组合 JSON，独立进程展开实际模型配置。计划和执行沿用 M9。"""
import argparse
from functools import lru_cache
from itertools import product
from pathlib import Path
import subprocess

from rsi import guard, overlay
from rsi.propose import make_card
from rsi.schema import Blocked, canonical, decode, digest, fields, identifier, plain, read, require, save

ROUTES = {"native": "next", "native-baseline": "baseline", "native-huber": "next_huber",
          "native-focal": "focal_loss", "native-last": "last_pool", "native-combined": "combined",
          "native-matched": "matched"}
LINEAGES = {"synth-" + key: key for key in ROUTES}


@lru_cache(maxsize=48)
def _resolve(code, source, task, payload, periods=None):
    # 缓存只保存不可变字节。代码树、任务或任一输入变化都必须重新预检。
    cmd = guard.argv("tools.algorithms", "--task", task, "--resolve-json", payload.decode())
    if periods is not None:
        cmd = [*cmd, "--periods", str(periods)]
    proc = subprocess.run(cmd, cwd=code, capture_output=True, timeout=60)
    if proc.returncode:
        reason = decode(proc.stdout).get("reason") if proc.stdout else "目标版本缺少配置解析器"
        raise Blocked(f"03 §5.1：原生配置预检失败，{reason}")
    return proc.stdout


def resolve(code, task, arms, *, source=None, periods=None):
    source = source or guard.code_digest(code)
    task = identifier(task)
    require(isinstance(arms, list) and arms, "03 §5.1：不能预检空候选集")
    result = []
    # 限制单次命令行长度。传递的只有公开配置，禁止使用面板、路径或密钥。
    for index in range(0, len(arms), 16):
        group = arms[index:index + 16]
        data = decode(_resolve(code, source, task, canonical(group), periods))
        require(data.get("valid") is True and data.get("execution_authorized") is False
                and len(data["effective"]) == len(group), "03 §5.1：缺预检结果或越权")
        for arm, effective in zip(group, data["effective"], strict=True):
            require(digest(arm["algorithm"]) == digest(effective["algorithm"]), "03 §5.1：算法版本不符")
            result.append(effective)
    return result


def grid(code, task, base, space, *, source=None):
    """显式轴序决定探索顺序。枚举前核对默认值，合法组合还须经目标版本逐项解码。"""
    matched = "matched_factors" in space
    fields(space, "base_sha256 axes matched_factors" if matched else "base_sha256 axes")
    require("algorithm" in base and "ablation" not in base and "checkpoint" not in base, "03 §5.1：只从独立原生基线展开")
    source = source or guard.code_digest(code)
    return _expand(task, base, space, source, lambda rows: resolve(code, task, rows, source=source))


def _expand(task, base, space, source, resolver):
    """04 §4。原生配方与登记窗口共用同一套基线、轴、实际差异及去重检查。"""
    matched = "matched_factors" in space
    initial, = resolver([base])
    require(digest(initial) == space["base_sha256"], "03 §5.1：搜索基线摘要不符")
    axes = {}
    require(isinstance(space["axes"], list) and space["axes"], "04 §4：搜索空间为空")
    for item in space["axes"]:
        require(isinstance(item, list) and len(item) == 2 and isinstance(item[0], str)
                and item[0].count(".") == 1, "04 §4：搜索轴格式错误")
        key, values = item
        section, field = key.split(".")
        require(section in ("model", "pretrain", "finetune") and field in initial[section]
                and key not in axes and isinstance(values, list) and len(values) > 1
                and len(set(map(digest, values))) == len(values)
                and digest(values[0]) == digest(initial[section][field]), "03 §5.1：轴重复、未知或首值偏离基线")
        axes[key] = values
    # 同窗预训练和随机初始化必须成对切换。显式列出被撤销的全部配置，不能捎带预算或结构。
    if matched:
        require(digest(axes) == digest({"pretrain.enabled": [True, False]})
                and initial["model"].get("mode") == "matched"
                and initial["finetune"]["initialization"] == "pretrained"
                and initial["finetune"]["history_aux"] == 0,
                "03 §5.1：匹配对照只允许切换预训练及对应初始化")
    arms, declared = [], []
    for seq in product(*axes.values()):
        patch = {}
        changes = []
        for key, value in zip(axes, seq, strict=True):
            if digest(value) != digest(axes[key][0]):
                section, field = key.split(".")
                patch.setdefault(section, {})[field] = value
                changes.append(key)
        if matched and changes:
            patch["finetune"] = {"initialization": "random"}
            changes = space["matched_factors"]
        arms.append(overlay.merge(base, patch))
        declared.append(changes)
    actual = resolver(arms)
    table = {}
    for raw, effective, changes in zip(arms, actual, declared, strict=True):
        key = digest(effective)
        require(key not in table, "03 §5.1：候选展开后重复")
        delta = {} if not table else overlay.freeze(initial, effective, changes)["changes"]
        table[key] = dict(recipe=raw, effective=effective, changes=delta)
    return dict(task=task, source=source, baseline=digest(initial), arms=table,
                space=space, execution_authorized=False, registrable=False)


def factor(key):
    if key == "model.pooling":
        return "native_pool"
    return {"pretrain": "native_history", "model": "native_model", "finetune": "native_fit"}[key.split(".")[0]]


def _feedback(policy, rows, lineage, grid_hash):
    plans = [r for r in rows if r["event"] == "plan"]
    receipts = [r for r in rows if r["event"] == "receipt"]
    require(len(plans) == len(receipts), "03 §4.2：原生父卡尚未结案", "POLICY_BLOCKED")
    for plan, receipt in zip(plans, receipts, strict=True):
        comparisons = [r for r in rows if r["event"] == "comparison" and r["card_id"] == plan["card_id"]]
        require(plan["lineage_id"] == receipt["lineage_id"] == lineage
                and plan["round_id"] == receipt["round_id"] == policy["round_id"]
                and plan["manifest"]["native"]["grid_sha256"] == grid_hash
                and plan["card_id"] == receipt["card_id"] and receipt["code"] == "DONE"
                and receipt["factor"] == plan["manifest"]["factor"]
                and receipt["registrable"] is False and receipt["promoted"] is False
                and [r["panel"] for r in comparisons] == policy["judge_anchors"]
                and all(r["signed"] is True and r["question_sha256"] == plan["question_sha256"]
                        and r["judgement"]["verdict"] in ("通过", "未通过", "证据不足") for r in comparisons)
                and [r["judgement"]["verdict"] for r in comparisons] == receipt["feedback"],
                "02 §6、04 §4：搜索范围或双期签名反馈不符", "PREMISE_FAILED")
    return plans, receipts[-1] if receipts else None


def propose(runtime, policy, rows, route):
    """只在合成开发环境重训两臂。上一卡两期均支持才优先从候选扩展，否则先查其对照。"""
    guard.development(runtime, policy)
    require(route in ROUTES and "budget_id" not in policy["budget"], "00 §4：原生演练不接收外部授权")
    # 07 §1。搜索轴只随开发检出，必须从受检版本读取，缺失时禁止回退到宿主。
    root = runtime.code / "doc" / "algorithms" / "recipes"
    filename = ROUTES[route] + ".json"
    recipe_name = "next.json" if route == "native-matched" else filename
    doc = grid(runtime.code, policy["task"], read(root / recipe_name), read(root / "search" / filename),
               source=runtime.source_sha256)
    nodes = doc["arms"]
    lineage = "synth-" + route
    grid_hash = digest(doc)
    plans, parent = _feedback(policy, rows, lineage, grid_hash)
    seen = [doc["baseline"]] + [p["manifest"]["native"]["candidate"] for p in plans]
    start = seen[-1] if not parent or all(v == "通过" for v in parent["feedback"]) else (
        plans[-1]["manifest"]["native"]["reference"])
    for left in dict.fromkeys([start, *seen]):
        for key, values in doc["space"]["axes"]:
            section, field = key.split(".")
            for value in values:
                if value == nodes[left]["effective"][section][field]:
                    continue
                patch = {section: {field: value}}
                factors = doc["space"].get("matched_factors", [key])
                if "matched_factors" in doc["space"]:
                    if value:
                        continue  # 唯一逆向边回到已查过的对照。
                    patch["finetune"] = {"initialization": "random"}
                effective = overlay.merge(nodes[left]["effective"], patch)
                right = digest(effective)
                if right in seen or right not in nodes:
                    continue
                before = nodes[left]["effective"]
                change = overlay.freeze(before, effective, factors)["changes"]
                control = nodes[left]["recipe"]
                chosen = dict(nodes[right]["recipe"], ablation=dict(
                    task=policy["task"], baseline=control, base_sha256=left, changes=change))
                checked, = resolve(runtime.code, policy["task"], [chosen], source=runtime.source_sha256)
                require(digest(checked) == right, "03 §5.1：消融复算不一致")
                question = f"只改变 {key}，由 {before[section][field]} 改为 {value}，两期均支持吗？"
                if "matched_factors" in doc["space"]:
                    question = "取消同窗预训练并按匹配的随机初始化微调，其他条件固定，两期均支持吗？"
                card = make_card(policy, chosen, factor(key), question, parent,
                                 reference="base-" + left[:16], lineage=lineage)
                card["disclosures"].append("合成搜索空间摘要 " + grid_hash + "，对照摘要 " + left)
                return card, chosen, control, dict(grid_sha256=grid_hash, reference=left, candidate=right,
                                                  factor=key, changes=change, algorithm=effective["algorithm"])
    raise Blocked("04 §4：已登记原生空间用完，不重复训练", "BUDGET_EXCEEDED")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("recipe", "space", "out"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--task", required=True)
    args = parser.parse_args()
    doc = grid(guard.SOURCE, args.task, read(args.recipe), read(args.space))
    save(plain(args.out) / "grid.json", doc)
    print(canonical(dict(count=len(doc["arms"]), grid_sha256=digest(doc), execution_authorized=False)).decode())


if __name__ == "__main__":
    main()
