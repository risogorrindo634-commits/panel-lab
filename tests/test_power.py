"""W4：最小可检测效应（只报告，04 §4、06 §1#1）。"""
import ast
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest

from rsi import experience, guard, handoff, power, research, schema
from rsi.power import INSUFFICIENT
from tools import power as tool
from test_m9_round import _call, checkout  # noqa: F401  checkout 是夹具
from test_research_protocol import ROOT, STUDY

SIGMA = 0.0004  # 单个种子的噪声标准差，量级取自公开的逐种子读数


def records(*, groups=12, device="cpu", panel="synth/A01", task="churn", sigma=SIGMA, seed=0, tag="c"):
    rng = np.random.default_rng(seed)
    return [dict(device=device, panel=panel, task=task, config=f"{tag}{g}", seed=s,
                 auc=0.7 + 0.001 * g + sigma * rng.standard_normal(),
                 ap=0.4 + 0.001 * g + 2 * sigma * rng.standard_normal(),
                 receipt=f"{tag}-{device}-{panel}-{task}-{g}-{s}")
            for g in range(groups) for s in (17, 29, 43)]


def report(**kwargs):
    rule, seeds = kwargs.pop("rule", "all_seeds"), kwargs.pop("seeds", 3)
    return tool.estimate(records(**kwargs), seeds=seeds, rule=rule)


def covering(**kwargs):
    """覆盖提案全部判定期（synth/A01 与 synth/A02）的 MDE 报告。

    `report()` 只造 A01 那一期，对两个判定期的提案就是覆盖不全，整体可判定性按未知处理。
    要验「低于/高于 MDE」本身时得用这一份，否则验的是覆盖不全那条路径。
    """
    rule, seeds = kwargs.pop("rule", "all_seeds"), kwargs.pop("seeds", 3)
    rows = records(**kwargs) + records(panel="synth/A02", tag="b", **kwargs)
    return tool.estimate(rows, seeds=seeds, rule=rule)


def policy(**change):
    base = dict(scope="synthetic", backend="cpu", task="churn", seeds=[17, 29, 43],
                judge_anchors=["synth/A01", "synth/A02"])
    return dict(base, **change)


# —— 最重要的一条反例：MDE 不得流进判定 ——

def _imports_power(source: str) -> bool:
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            # 相对导入在 rsi/ 里同样指向 rsi.power。
            module = ("rsi" + ("." + node.module if node.module else "")) if node.level else node.module or ""
            names = [module] + [f"{module}.{a.name}" for a in node.names]
        else:
            continue
        if any(n.split(".")[:2] in (["rsi", "power"], ["tools", "power"]) for n in names):
            return True
    return False


def test_design_seeds_match_contract_and_evaluator():
    """02 §6.1。计划副本、宿主和评测端的种子下限必须与契约一致。"""
    from evaluator import verdict

    assert power.MIN_SEEDS == tool.MIN_SEEDS == verdict.MIN_SEEDS == 3


def test_judgement_never_reads_mde():
    """04 §4：MDE 只是提案阶段的参考，不能放宽或收紧判定。"""
    files = [*sorted((ROOT / "evaluator").rglob("*.py")), ROOT / "rsi/decisions.py", ROOT / "rsi/levels.py",
             ROOT / "rsi/judge.py"]
    assert len(files) > 5
    assert not [str(p) for p in files if _imports_power(p.read_text(encoding="utf-8"))]


@pytest.mark.parametrize("line", ["from tools import power", "import rsi.power", "from rsi import power", "from rsi.power import detectable",
                                  "from . import power", "from .power import admit",
                                  "def f():\n    from rsi import levels, power"])
def test_scan_catches_an_inserted_import(line):
    source = (ROOT / "rsi/decisions.py").read_text(encoding="utf-8")
    assert not _imports_power(source)
    assert _imports_power(source + "\n" + line + "\n")


# —— 零效应样本 ——

def _null(**kwargs):
    return tool.null_sample(power.groups(records(**kwargs)), "auc")


def test_null_sample_is_symmetric_and_counts_pairs():
    null, pairs = _null(groups=4)
    assert pairs == 12 and null.size == 24 and abs(float(null.mean())) < 1e-15


def test_too_few_pairs_give_no_number():
    with pytest.raises(schema.Blocked, match="证据不足以估计 MDE"):
        _null(groups=3)
    with pytest.raises(schema.Blocked, match="证据不足以估计 MDE"):
        tool.estimate(records(groups=3), seeds=3)


def test_repeated_copies_do_not_add_evidence():
    """同一回执、或逐字节相同的重跑，不能把样本数撑大。"""
    once = records(groups=3)
    copies = [dict(r, config="again-" + r["config"], receipt="again-" + r["receipt"]) for r in once]
    assert len(power.groups(once + once + copies)) == 3
    with pytest.raises(schema.Blocked, match="证据不足以估计 MDE"):
        tool.estimate(once + copies, seeds=3)


def test_identical_seeds_are_not_noise():
    with pytest.raises(schema.Blocked, match="全是 0"):
        _null(sigma=0.0)


@pytest.mark.parametrize("other,match", [(dict(panel="synth/A02"), "跨期波动"), (dict(device="npu"), "跨设备"),
                                         (dict(task="drop_50"), "不同任务")])
def test_mixed_distributions_are_refused(other, match):
    mixed = power.groups(records(groups=6)) + power.groups(records(groups=6, tag="d", seed=1, **other))
    with pytest.raises(schema.Blocked, match=match):
        tool.null_sample(mixed, "auc")


def test_report_keeps_devices_and_anchors_apart():
    result = tool.estimate(records() + records(device="npu", tag="n", seed=1)
                            + records(panel="synth/A02", tag="a", seed=2), seeds=3)
    assert [(e["device"], e["panel"]) for e in result["entries"]] == [
        ("cpu", "synth/A01"), ("cpu", "synth/A02"), ("npu", "synth/A01")]
    assert all(e["metrics"]["auc"]["pairs"] == 36 for e in result["entries"])


def test_unresolved_domain_is_left_out():
    """01 §9：时间边界没核清的数据域不当零效应样本。"""
    result = tool.estimate(records() + records(panel="vk_lsvd/W20", tag="v"), seeds=3)
    assert result["excluded"] == ["cpu/vk_lsvd/W20/churn"] and len(result["entries"]) == 1
    with pytest.raises(schema.Blocked, match="时间边界"):
        _null(panel="vk_lsvd/W20")


# —— MDE ——

@pytest.mark.parametrize("rule,at_zero", [("all_seeds", 0.125), ("mean", 0.5)])
def test_power_at_the_reported_mde(rule, at_zero):
    null, _ = _null(groups=40)
    bound = tool.minimum_detectable(null, 3, rule)
    assert tool.support_probability(null, bound, 3, rule) >= 0.8
    assert tool.support_probability(null, 0.9 * bound, 3, rule) < 0.8
    assert tool.support_probability(null, 0.0, 3, rule) == pytest.approx(at_zero, abs=0.02)


def test_magnitude_from_seed_noise():
    """σ_seed = 0.0004 时，全同向规则的 MDE 应在千分之零点几到千分之四之间。"""
    bound = report(groups=40)["entries"][0]["metrics"]["auc"]["mde"]
    assert 0.0004 < bound < 0.004
    assert bound == pytest.approx(1.46 * 2 ** 0.5 * SIGMA, rel=0.3)


def test_more_seeds_raise_the_all_seeds_mde_and_lower_the_mean_mde():
    null, _ = _null(groups=40)
    all_seeds = [tool.minimum_detectable(null, n, "all_seeds") for n in (3, 5, 9)]
    mean = [tool.minimum_detectable(null, n, "mean") for n in (3, 5, 9)]
    assert all_seeds == sorted(all_seeds) and mean == sorted(mean, reverse=True)


def test_direction_matches_the_research_rule():
    """向量化的判定须与 rsi.experience.effects 的同向结论一致。"""
    for sample in np.random.default_rng(3).standard_normal((200, 3)):
        row = experience.effects(sample.tolist())
        assert (row["direction"] == "positive") == bool(tool._statistic(sample, "all_seeds") > 0)
        assert (row["mean"] > 0) == bool(tool._statistic(sample, "mean") > 0)


def test_selection_over_parallel_configs():
    null, _ = _null(groups=40)
    one, many = (tool.selection_bias(null, 3, n, "all_seeds") for n in (1, 50))
    assert one["p_any_supported"] == pytest.approx(0.125, abs=0.03) and many["p_any_supported"] > 0.99
    assert many["expected_max_mean_delta"] > one["expected_max_mean_delta"] + SIGMA


@pytest.mark.parametrize("seeds", [1, 2])
def test_fewer_than_three_seeds(seeds):
    with pytest.raises(schema.Blocked, match="02 §6.1"):
        tool.estimate(records(), seeds=seeds)


# —— 只报告：记录，不挡任何提案 ——

def _bound(**kwargs):
    return report(groups=40, sigma=0.0009, **kwargs)["entries"][0]["metrics"]["auc"]["mde"]


def test_small_effect_needs_more_seeds_only_under_the_mean_rule():
    """0.0005 的预期效应在 3 个种子下检不出；均值聚合加够种子后检得出。"""
    assert not power.detectable(0.0005, _bound(rule="mean", seeds=3))
    assert power.detectable(0.0005, _bound(rule="mean", seeds=12))
    # 全同向规则下加种子救不了它：要过的关更多。
    assert not power.detectable(0.0005, _bound()) and not power.detectable(0.0005, _bound(seeds=12))


def test_undetectable_effect_is_recorded_not_refused():
    """核心反例：低于 MDE 只记一条说明，照常返回记录，不抛错、不拦排队。"""
    evidence = covering(groups=40)
    low = power.assess(policy(), expected_effect=0.0005, report=evidence)
    assert low["detectable"] is False and low["advisory"] is True
    assert low["expected_effect"] == 0.0005 and low["mde"] > 0.0005
    assert any("检测概率" in n and "不拦排队" in n for n in low["notes"])
    record = power.assess(policy(), expected_effect=0.01, report=evidence)
    assert record["detectable"] is True and record["notes"] == []
    assert record["mde"] == max(e["metrics"]["auc"]["mde"] for e in evidence["entries"])
    assert record["mde_sha256"] == schema.digest(evidence) and record["expected_effect"] == 0.01


def test_strictest_anchor_wins():
    quiet, loud = records(groups=40), records(groups=40, panel="synth/A02", tag="l", sigma=4 * SIGMA)
    evidence = tool.estimate(quiet + loud, seeds=3)
    assert power.assess(policy(), expected_effect=0.01, report=evidence)["mde"] == max(
        e["metrics"]["auc"]["mde"] for e in evidence["entries"])


def test_nothing_given_freezes_nothing():
    assert power.assess(policy()) is None


@pytest.mark.parametrize("change", [dict(scope="development"), dict(backend="npu")])
def test_real_proposals_are_not_required_to_bring_either(change):
    """取消强制准入后，真实任务也不再要求必须附 MDE 报告。"""
    assert power.assess(policy(**change)) is None


def test_half_the_material_is_still_recorded():
    """只给预期效应或只给报告都照记：缺的那一半写成 None 并说明，不要求成对出现。"""
    only_effect = power.assess(policy(), expected_effect=0.01)
    assert only_effect["expected_effect"] == 0.01 and only_effect["mde"] is None
    assert only_effect["detectable"] is None
    assert any("没有可比的 MDE" in n and "不据此排优先级" in n for n in only_effect["notes"])
    only_report = power.assess(policy(), report=report(groups=40))
    assert only_report["expected_effect"] is None and only_report["mde"] > 0
    assert only_report["detectable"] is None
    assert any("未登记预期效应" in n for n in only_report["notes"])


@pytest.mark.parametrize("evidence,note", [
    (dict(seeds=5), "不可比"),
    (dict(device="npu"), INSUFFICIENT), (dict(task="drop_50"), INSUFFICIENT),
    (dict(panel="other/A01"), INSUFFICIENT),
    # 同数据域但不是本提案的判定期：只作历史参考，不当 MDE（修复四）。
    (dict(panel="synth/A09"), "其他窗口")])
def test_a_report_that_does_not_cover_this_proposal_gives_no_mde(evidence, note):
    """取不到适用的分列时给 None 和原因，不拿别的分列顶替，也不抛错。"""
    result = power.assess(policy(), expected_effect=0.01, report=report(**evidence))
    assert result["mde"] is None and result["detectable"] is None
    assert any(note in n for n in result["notes"])


def test_mean_rule_report_is_recorded_with_a_caveat():
    """均值规则的 MDE 比逐种子判据低，记下来并说明，不再因此拒收。"""
    result = power.assess(policy(), expected_effect=0.01, report=report(rule="mean"))
    assert result["rule"] == "mean" and result["mde"] > 0
    assert any("按逐种子同向判定" in n and "偏低" in n for n in result["notes"])


def test_edited_report_is_still_refused():
    """放宽的是准入，不是材料核验：改过参数的报告仍然不收。"""
    evidence = report()
    for change in (dict(target_power=0.5), dict(min_pairs=1), dict(registrable=True)):
        with pytest.raises(schema.Blocked):
            power.assess(policy(), expected_effect=0.01, report=dict(evidence, **change))
    edited = deepcopy(evidence)
    edited["entries"][0]["metrics"]["auc"]["mde"] = 0.0
    with pytest.raises(schema.Blocked, match="正数"):
        power.assess(policy(), expected_effect=0.01, report=edited)


def test_the_real_queue_path_never_refuses(tmp_path, capsys, checkout):
    """经 rsi.cli 的排队入口：检不出的提案照样入账本，预期效应和 MDE 一起冻结进计划。"""
    path = tmp_path / "mde.json"
    schema.save(path, covering(groups=40))
    ledger = checkout.parent / "records"
    low = _call(capsys, checkout, "round", "--dry-run", "--mde", str(path), "--expected-effect", "0.0001")
    assert low["status"] == "planned"
    rows = [json.loads(line) for line in next(ledger.rglob("*.jsonl")).read_text().splitlines()]
    (frozen,) = [r for r in rows if r["event"] == "plan"]
    power_note = frozen["manifest"]["power"]
    assert power_note["expected_effect"] == 0.0001 and power_note["detectable"] is False
    assert power_note["partial_coverage"] is False and power_note["missing_windows"] == []
    assert any("检测概率" in n for n in power_note["notes"])


def test_queue_without_any_prereg_material(tmp_path, capsys, checkout):
    """一样材料都不给也能排队，计划里就没有 power 这一项。"""
    result = _call(capsys, checkout, "round", "--dry-run")
    assert result["status"] == "planned"
    rows = [json.loads(line) for line in next((checkout.parent / "records").rglob("*.jsonl")).read_text().splitlines()]
    (frozen,) = [r for r in rows if r["event"] == "plan"]
    assert "power" not in frozen["manifest"]


# —— 命令行：只认服务投递的完整回传 ——

def delivered(tag, noise_seed):
    study = deepcopy(STUDY)
    study["seeds"] = [17, 29, 43]
    study["resources"] = dict(study["resources"], trials=27, card_hours=110)
    pair, nodes = research.design(study)
    goal = dict(study_sha256=schema.digest(study), inputs_sha256="2" * 64, evidence_sha256="7" * 64)
    rng, rows = np.random.default_rng(noise_seed), []
    for name, item in nodes.items():
        for seed in study["seeds"]:
            job = schema.digest([tag, name, seed])
            pre = pair[name]["pretrain"]["enabled"]
            value = 0.6 + SIGMA * rng.standard_normal()
            rows.append(dict(
                parent=schema.digest([tag, item["parent"], seed]) if item["parent"] else None,
                epochs=pair[name]["finetune"]["epochs"], training="1" * 64,
                signals=dict(required=["V1"], counts={"V1": 8}, missing=[]) if pre else None,
                pretrain_seconds=1 if pre else 0, finetune_seconds=2, job=job, arm=name, role="train", hours=.1,
                seed=seed, task=item["task"], receipt=schema.digest([job]), validation="0" * 64,
                population="1" * 64, behavior=dict(counts=dict(V1=8), losses=dict(V1=.4)) if pre else None,
                anchor=11, val_auc=value, val_ap=value, parameters=1024, slots=3, users=8, steps=int(pre),
                supervised_steps=2, device=None, peak_bytes=1024, seconds=24))
            rows.append(dict(job=schema.digest([tag, name, seed, "p"]), arm=name, role="predict", hours=.1,
                             parent=job, receipt=schema.digest([job, "p"]), task=item["task"]))
    count = 27
    provenance = dict(source=guard.code_digest(ROOT), env="synthetic", inputs="2" * 64, evidence="7" * 64,
                      registration=schema.digest(research.registration(study)))
    body = dict(**goal, provenance=provenance, rows=rows, graph="3" * 64, trials=count, predictions=count,
                queries=0, promoted=False, registrable=False, card_hours=.2 * count)
    proposal = dict(pair=pair, goal=goal, classes=dict(nodes=nodes, study=study))
    return dict(packet=body, summary=dict(proposal=proposal, feedback=schema.digest(body), graph=body["graph"],
                own_hours=.2 * count, own_trials=count), budget_id="synthetic", promoted=False)


def _inbox(tmp_path, name, event):
    schema.save(tmp_path / name / "round-1.json", event)
    return tmp_path / name


def _run(tmp_path, *returns, out="work/mde.json"):
    return tool.main(["--code", str(ROOT), "--returns", *map(str, returns), "--out", str(tmp_path / out)])


def test_tool_from_delivered_returns(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(handoff, "_immutable", lambda path: None)
    first, second = _inbox(tmp_path, "r1", delivered("a", 1)), _inbox(tmp_path, "r2", delivered("b", 2))
    assert _run(tmp_path, first, second / "round-1.json") == 0
    result = schema.read(tmp_path / "work/mde.json")
    power.validate(result)
    assert [(e["device"], e["panel"], e["task"]) for e in result["entries"]] == [
        ("cpu", "yambda_5b/11", task) for task in ("drop_50", "drop_75", "drop_days_50")]
    assert all(e["metrics"]["auc"]["pairs"] == 18 for e in result["entries"])


def test_tool_refuses_a_single_small_return(tmp_path, monkeypatch, capsys):
    """一批只有 9 对，重复传同一批也不算数。"""
    monkeypatch.setattr(handoff, "_immutable", lambda path: None)
    only = _inbox(tmp_path, "r1", delivered("a", 1))
    assert _run(tmp_path, only, only) == 2
    assert "证据不足以估计 MDE" in capsys.readouterr().err
    assert not (tmp_path / "work/mde.json").exists()


def test_tool_refuses_projection_and_tampering(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(handoff, "_immutable", lambda path: None)
    event = delivered("a", 1)
    schema.save(tmp_path / "projection/feedback.json", event["packet"])
    assert _run(tmp_path, tmp_path / "projection") == 2
    assert "round-1.json" in capsys.readouterr().err
    event["packet"]["rows"][0]["val_auc"] = 0.9
    assert _run(tmp_path, _inbox(tmp_path, "edited", event)) == 2
    assert "04 §4" in capsys.readouterr().err


def test_tool_needs_independent_delivery(tmp_path, capsys):
    """接收端自己写的文件不算回传。"""
    assert _run(tmp_path, _inbox(tmp_path, "own", delivered("a", 1))) == 2
    assert "只读投递" in capsys.readouterr().err


@pytest.mark.parametrize("out", ["r1/mde.json", "r1/nested/mde.json"])
def test_tool_does_not_write_into_returns(tmp_path, monkeypatch, out, capsys):
    monkeypatch.setattr(handoff, "_immutable", lambda path: None)
    assert _run(tmp_path, _inbox(tmp_path, "r1", delivered("a", 1)), out=out) == 2
    assert not (tmp_path / out).exists()


def test_tool_does_not_write_into_the_code_tree(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(handoff, "_immutable", lambda path: None)
    first, second = _inbox(tmp_path, "r1", delivered("a", 1)), _inbox(tmp_path, "r2", delivered("b", 2))
    target = ROOT / "doc/mde-should-not-exist.json"
    assert tool.main(["--code", str(ROOT), "--returns", str(first), str(second), "--out", str(target)]) == 2
    assert not target.exists() and "可写白名单" in capsys.readouterr().err


# —— 合入前的修复：措辞、窗口、无效证据 ——

def test_below_mde_states_the_detection_probability_only():
    """修复三：低于 MDE 只说预估检测概率低于目标水平，不说判不出来，也不限制证据等级。"""
    low = power.assess(policy(), expected_effect=0.0005, report=covering(groups=40))
    notes = " ".join(low["notes"])
    assert f"检测概率 {power.TARGET_POWER}" in notes
    assert "这不表示本次实验判不出方向" in notes and "不降低真实结果的证据等级" in notes
    # 不得用阶段性目标的证据档位给结论封顶。
    assert "初步观察" not in notes and "稳定复验" not in notes


def test_power_never_imports_the_goal_tiers():
    """修复三：证据等级归 evaluator/ 和 rsi/levels.py，MDE 模块不碰阶段性目标的档位。"""
    source = "\n".join((ROOT / pkg / "power.py").read_text(encoding="utf-8") for pkg in ("rsi", "tools"))
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            assert not [a for a in node.names if "goals" in a.name]
        elif isinstance(node, ast.ImportFrom):
            assert "goals" not in (node.module or "")


def test_mde_prefers_the_applicable_window():
    """修复四：适用窗口和其他窗口同时成列时，只取适用窗口那一列。"""
    here = records(groups=40, panel="synth/A01") + records(groups=40, panel="synth/A02", tag="b")
    old = records(groups=40, panel="synth/A09", tag="o", sigma=4 * SIGMA)
    evidence = tool.estimate(here + old, seeds=3)
    result = power.assess(policy(), expected_effect=0.01, report=evidence)
    applicable = [e for e in evidence["entries"] if e["panel"] in ("synth/A01", "synth/A02")]
    assert result["mde"] == max(e["metrics"]["auc"]["mde"] for e in applicable)
    assert result["history_windows"] == ["synth/A09"] and result["partial_coverage"] is False
    assert any("仅作历史参考" in n for n in result["notes"])
    # 噪声更大的历史窗口没有被当成更严的上界顶替掉。
    assert result["mde"] < max(e["metrics"]["auc"]["mde"] for e in evidence["entries"])


def test_other_windows_alone_give_no_mde():
    """修复四：只有其他窗口时按未知处理，窗口列进 history_windows。"""
    result = power.assess(policy(), expected_effect=0.01, report=report(groups=40, panel="synth/A09"))
    assert result["mde"] is None and result["detectable"] is None
    assert result["history_windows"] == ["synth/A09"]
    assert any("其他窗口" in n and "仅作历史参考" in n for n in result["notes"])
    assert result["windows"] == ["synth/A01", "synth/A02"]


def test_excluded_batches_do_not_enter_the_noise_estimate():
    """修复二：中止或已判缺陷的回执不进零效应配对分布。"""
    analysis = dict(evidence="9" * 64, scale=[], study=dict(data=dict(dataset="synth")))
    assert power.runs(analysis, excluded=["9" * 64]) == []
    assert power.runs(dict(analysis, scale=[]), excluded=[]) == []


# —— 多周期覆盖不全 ——

def test_partial_period_coverage_keeps_the_mde_but_not_the_verdict():
    """覆盖不全：已覆盖周期的 MDE 留作参考，整体 detectable 为 null，并注明缺哪几期。"""
    one = report(groups=40)            # 只有 synth/A01
    result = power.assess(policy(), expected_effect=0.0001, report=one)
    assert result["mde"] == one["entries"][0]["metrics"]["auc"]["mde"] > 0
    assert result["detectable"] is None and result["partial_coverage"] is True
    assert result["covered_windows"] == ["synth/A01"] and result["missing_windows"] == ["synth/A02"]
    assert result["windows"] == ["synth/A01", "synth/A02"]
    note = " ".join(result["notes"])
    assert "只覆盖判定期" in note and "synth/A02" in note and "仅作参考" in note
    assert "不拦排队" in note
    # 覆盖不全时不下「低于 MDE」的结论，也不下「高于」的。
    assert "检测概率" not in note


def test_full_period_coverage_takes_the_strictest_period():
    """全覆盖：仍取各周期里最大（最严）的那个 MDE，detectable 照常给结论。"""
    quiet = records(groups=40, panel="synth/A01")
    loud = records(groups=40, panel="synth/A02", tag="b", sigma=4 * SIGMA)
    evidence = tool.estimate(quiet + loud, seeds=3)
    result = power.assess(policy(), expected_effect=0.01, report=evidence)
    assert result["partial_coverage"] is False and result["missing_windows"] == []
    assert result["covered_windows"] == ["synth/A01", "synth/A02"]
    assert result["mde"] == max(e["metrics"]["auc"]["mde"] for e in evidence["entries"])
    # 最严的那一期来自噪声更大的 A02：没有被安静那期的小 MDE 顶替。
    noisy = next(e for e in evidence["entries"] if e["panel"] == "synth/A02")
    assert result["mde"] == noisy["metrics"]["auc"]["mde"] and result["detectable"] is True


@pytest.mark.parametrize("anchors", [["synth/A01"], ["synth/A01", "synth/A02"]])
def test_coverage_is_judged_against_this_proposal_s_anchors(anchors):
    """覆盖不覆盖只看本提案的 judge_anchors：同一份报告换提案就换结论。"""
    result = power.assess(policy(judge_anchors=anchors), expected_effect=0.01, report=report(groups=40))
    assert result["partial_coverage"] is (len(anchors) > 1)
    assert (result["detectable"] is None) is (len(anchors) > 1)


def test_partial_coverage_still_queues(tmp_path, capsys, checkout):
    """覆盖不全照样排队：只在冻结记录里写清楚，不拦任何提案。"""
    path = tmp_path / "mde.json"
    schema.save(path, report(groups=40))
    result = _call(capsys, checkout, "round", "--dry-run", "--mde", str(path),
                   "--expected-effect", "0.01")
    assert result["status"] == "planned"
    rows = [json.loads(line) for line in
            next((checkout.parent / "records").rglob("*.jsonl")).read_text().splitlines()]
    (frozen,) = [r for r in rows if r["event"] == "plan"]
    assert frozen["manifest"]["power"]["partial_coverage"] is True
    assert frozen["manifest"]["power"]["detectable"] is None
    assert frozen["manifest"]["power"]["missing_windows"] == ["synth/A02"]
