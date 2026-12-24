"""07§5。科研主线登记（doc/research/mainlines.json）的校验与反例。"""
import copy
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SOURCE = REPO / "doc" / "research"
_spec = importlib.util.spec_from_file_location("mainline", SOURCE / "mainline.py")
mainline = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mainline)

REGISTRY = json.loads((SOURCE / "mainlines.json").read_text(encoding="utf-8"))


def _evidence_items(data):
    for line in data["lines"]:
        for claim in [line["hypothesis"], *line["discoveries"], line.get("caveat", {})]:
            yield from claim.get("evidence", [])
        yield from line["nextEvidence"]
        for node in line["nodes"]:
            yield from node["evidence"]


def _study(data):
    """按登记里的早期引句拼一份研究摘录，只用来检验核对逻辑。"""
    batches, groups = {}, {}
    for item in _evidence_items(data):
        if "batch" in item:
            entry = batches.setdefault(str(item["batch"]), {})
        elif "question" in item:
            entry = groups.setdefault(item["question"], {"id": item["question"]})
        else:
            continue
        entry[item["field"]] = entry.get(item["field"], "") + item["quote"] + "\n"
    return {"batches": batches, "groups": list(groups.values())}


def test_registry_matches_sources_and_viewer():
    """仓库里的引句逐字存在，每个登记过的批次都有去向，页面里的副本没有过期。"""
    mainline.validate(REGISTRY, study=_study(REGISTRY))
    viewer = (SOURCE / "viewer.js").read_text(encoding="utf-8")
    assert mainline.render(viewer, REGISTRY) == viewer
    run = subprocess.run([sys.executable, str(SOURCE / "mainline.py"), "--check"], capture_output=True)
    assert run.returncode == 0, run.stderr.decode()


def _line(data, key):
    return next(x for x in data["lines"] if x["id"] == key)


def _node(data, line, key):
    return next(x for x in _line(data, line)["nodes"] if x["id"] == key)


def _break(data, change):
    change(data)
    return data


@pytest.mark.parametrize("change, reason", [
    # 新一批结果登记后不归纳，这里就要拦住。
    (lambda d: d["unfiled"].pop("vc"), "还没有归纳"),
    (lambda d: _node(d, "columns", "projection").update(rounds=[]) or _node(d, "columns", "align").update(rounds=[]),
     "还没有归纳"),
    (lambda d: d["unfiled"].update(y9="重复"), "既进了主线"),
    (lambda d: _node(d, "readout", "mean").update(rounds=["y99"]), "未登记的批次"),
    # 引句和依据。
    (lambda d: _node(d, "readout", "token")["evidence"][0].update(quote="这句话原文里根本没有写过"), "找不到"),
    (lambda d: _node(d, "ema", "plain")["evidence"][0].update(quote="这句话批次说明里没有写过"), "找不到"),
    (lambda d: _node(d, "readout", "token")["evidence"][0].update(file="README.md"), "doc/ 下"),
    (lambda d: _node(d, "readout", "token").update(evidence=[]), "没有依据"),
    (lambda d: _line(d, "ema")["discoveries"][0].update(evidence=[{"file": "recipes/joint_E.json", "absent": "moe"}]),
     "实际已经有了"),
    # 指标不手写。
    (lambda d: _line(d, "readout").update(finding="总量读出把 AUC 提高了 0.0012。"), "指标数值"),
    (lambda d: _node(d, "readout", "total").update(note="提高 0.0012"), "指标数值"),
    (lambda d: d["findings"][0].update(title="提高 0.0029"), "指标数值"),
    # 原假设和额外发现分开，验证范围分开。
    (lambda d: _line(d, "readout")["hypothesis"].pop("verdict"), "原假设"),
    (lambda d: _line(d, "readout").update(discoveries=[]), "分开写"),
    (lambda d: _line(d, "readout")["ladder"].pop("locked"), "验证状态"),
    (lambda d: _line(d, "readout")["ladder"].update(cross="maybe"), "验证状态"),
    # 演进图的形状。
    (lambda d: _line(d, "behavior").update(nodes=_line(d, "behavior")["nodes"][:2]), "3 至 7"),
    (lambda d: _node(d, "readout", "mean").update({"from": ["total"]}), "更靠上"),
    (lambda d: _node(d, "readout", "total").update({"from": []}), "从哪一步来"),
    (lambda d: _node(d, "readout", "windows").update({"from": ["mean"]}), "穿过"),
    (lambda d: _node(d, "readout", "delta").update(lane=0), "同一格"),
    (lambda d: _node(d, "readout", "mean").update(short="一个超过十个字的很长的短标题"), "超过十个字"),
    # 引用关系。
    (lambda d: _node(d, "readout", "mean").update(reading="nope"), "未登记的读数"),
    (lambda d: d["readings"].update(orphan={"type": "pair", "items": [["y9", "a", "b"]], "expect": "up"}),
     "没有任何地方引用"),
    (lambda d: d["readings"]["volume_total"].update(expect="great"), "声称的方向"),
    (lambda d: _line(d, "columns").update(algorithms=["d9.none"]), "算法地图"),
    # 读数没公开的通过记录只能引用声明过的那一处。
    (lambda d: _node(d, "pretrain", "frozen").update(evidence=[{"reported": "G1"}]), "没有在 mission.json 声明"),
    (lambda d: d["findings"][0].update(line="nope"), "指向某条主线"),
    # 科研优先级：有新批次要复核，P0 过关要重排，排列从高到低。
    (lambda d: d["priorities"].update(reviewedThrough="y11"), "复核优先级"),
    (lambda d: d["next"][0].update(goal="G0"), "已记录通过"),
    (lambda d: d["next"][0].pop("goal"), "哪一级目标"),
    (lambda d: d["next"][0].update(goal="G9"), "未知的目标层级"),
    (lambda d: d["next"].reverse(), "从 P0 起"),
    (lambda d: d["next"].pop(0), "从 P0 起"),
    (lambda d: d["next"][1].update(priority="P3"), "优先级须是"),
    (lambda d: d["next"][1].pop("priority"), "指向某条主线"),
])
def test_invalid_registry_is_rejected(change, reason):
    data = _break(copy.deepcopy(REGISTRY), change)
    with pytest.raises(ValueError, match=reason):
        mainline.validate(data, study=_study(REGISTRY))


def _table(**arms):
    """虚构读数：每个实验臂给三个种子的 (AUC, AP)。"""
    return {"y9": {name: dict(zip(mainline.SEEDS, values)) for name, values in arms.items()}}


BASE = [(0.700, 0.500)] * 3
UP = [(0.701, 0.501)] * 3
ONE_DOWN = [(0.701, 0.501), (0.699, 0.501), (0.701, 0.501)]
DOWN = [(0.699, 0.499)] * 3


@pytest.mark.parametrize("expect, values, ok", [
    ("up", UP, True), ("up", ONE_DOWN, False), ("up", DOWN, False),
    ("down", DOWN, True), ("down", ONE_DOWN, False),
    ("auc-up", UP, True), ("auc-up", ONE_DOWN, False),
    ("auc-down", DOWN, True), ("auc-down", UP, False),
    ("none-up", ONE_DOWN, True), ("none-up", UP, False),
    ("mixed", ONE_DOWN, True), ("mixed", UP, False), ("mixed", DOWN, False),
])
def test_claimed_direction_must_match_every_seed(expect, values, ok):
    data = {"readings": {"r": {"type": "pair", "items": [["y9", "cand", "ref"]], "expect": expect}}}
    wrong = mainline.check_readings(data, _table(cand=values, ref=BASE), {})
    assert (not wrong) is ok, wrong


def test_missing_seed_is_not_a_reading():
    data = {"readings": {"r": {"type": "pair", "items": [["y9", "cand", "ref"]], "expect": "up"}}}
    wrong = mainline.check_readings(data, _table(cand=UP[:2], ref=BASE), {})
    assert wrong == ["r：公开快照里缺读数"]


def test_only_arm_claim_fails_once_another_arm_also_beats_the_main_net():
    data = {"readings": {"r": {"type": "sole", "batch": "y9", "arm": "cand",
                               "against": ["joint_E", "joint_J"], "expect": "up"}}}
    table = _table(cand=UP, joint_E=BASE, joint_J=BASE)
    assert not mainline.check_readings(data, table, {})
    table["y9"]["other"] = dict(zip(mainline.SEEDS, UP))
    assert "别的实验臂" in mainline.check_readings(data, table, {})[0]


def test_stopped_unverified_and_excluded_batches_give_no_reading(tmp_path):
    """停发、未核验和排除计分的批次在公开快照里有数也不取。"""
    rows = [{"arm": "joint_E", "seed": seed, "state": "settled", "val_auc": 0.7, "val_ap": 0.5} for seed in mainline.SEEDS]
    windows = json.loads((SOURCE / "window-studies.json").read_text(encoding="utf-8"))["studies"]
    excluded = next(i for i, s in enumerate(windows) if s.get("exclusion"))
    batches = [{"progress": {"verified": True, "stop": False, "rows": rows}} for _ in range(excluded + 1)]
    latest = {
        "pilot": {"verified": False, "stop": False, "rows": rows},
        "bridge": {"verified": True, "stop": True, "rows": rows},
        "grouping": {"verified": True, "stop": False, "rows": [{**rows[0], "state": "running"}]},
        "followups": [], "system": {"batches": batches},
    }
    (tmp_path / "latest.json").write_text(json.dumps(latest), encoding="utf-8")
    (tmp_path / "study-x.json").write_text(json.dumps({"runs": {"a": {"arm": "A0", "seed": 17, "exit": 1,
                                                                      "auc": 0.7, "ap": 0.5}},
                                                       "batches": {}, "groups": []}), encoding="utf-8")
    table = mainline.tables(tmp_path)[0]
    assert set(table) == {s["key"] for s in windows[:excluded] if not s.get("exclusion")}


def test_page_shows_both_views_and_keeps_deep_links():
    js = (SOURCE / "viewer.js").read_text(encoding="utf-8")
    assert '<a href="#routes"' in js and '<a href="#routes/graph"' in js
    assert "科研主线" in js and "全部实验关系图" in js
    assert "['evolution','node','path'].includes(k)" in js
    # 内容安全策略不放行内联样式，排版只能用样式类。
    section = js.split("// ——— 科研主线（07§5）———", 1)[1].split("const moelink=", 1)[0]
    assert "style=" not in section
