"""分层科研目标的反例（04 §4）。

守三件事：目标只报告不决策（判定路径不许导入它）、低于目标的机制照样能研究、
达到目标的候选拿得到可执行的复验建议。
"""

import ast
from pathlib import Path

import pytest

from rsi import goals, priors, schema


REPO = Path(__file__).resolve().parents[1]
FACTOR = "model.n_bins"


def _finding(task, factor, mean, *, left="candidate-", attributable=True):
    """一条配对观测，形状和 rsi.experience.observations 产出的 findings 一致。"""
    return dict(task=task, factor=factor, comparison=[left + task, "other-" + task],
                attributable=attributable, val_auc=dict(direction="positive", mean=mean),
                val_ap=dict(direction="positive", mean=mean))


# ------------------------------------------------- 验收一：七层目标按方案登记


def test_the_six_stages_and_the_final_challenge_are_registered():
    assert [s.key for s in goals.STAGES] == ["G0", "G1", "G2", "G3", "G4", "G5", "final"]
    assert [s.threshold for s in goals.STAGES] == [0.0, 0.0, 0.004, 0.010, 0.020, 0.050, 0.200]
    # G0 看随机初始化对照，G1–G5 和最终挑战都以同输入强树为参照。
    assert [s.reference for s in goals.STAGES] == ["random_init"] + ["tree"] * 6
    # G0 和最终挑战都要严格大于：ΔAUC 恰为零不算优于随机初始化。G1–G5 是不小于。
    assert [s.strict for s in goals.STAGES] == [True] + [False] * 5 + [True]
    # 只有最终挑战的达成状态限定为正式评测结果。
    assert [s.formal for s in goals.STAGES] == [False] * 6 + [True]
    assert goals.FOCUS == "G2" and goals.stage("G2").threshold == 0.004


def test_final_challenge_is_registered_but_never_judged_here():
    """0.200 仍是登记在表里的长期目标，但本模块最高只记 G5。"""
    assert goals.stage("final").threshold == 0.200 and goals.stage("final").strict
    assert goals.reached({"tree": 0.200}) == "G5"
    assert goals.reached({"tree": 0.2000001}) == "G5"
    assert [s["key"] for s in goals.table() if s["formal_only"]] == ["final"]


def test_stage_goal_and_noise_floor_stay_separate():
    """两个数当前都等于 0.004，但语义不同：改一个不许连带改另一个。"""
    assert goals.stage("G2").threshold == priors.NOISE_FLOOR
    source = (REPO / "rsi" / "goals.py").read_text(encoding="utf-8")
    imported = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            imported |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            imported |= {node.module or ""} | {a.name for a in node.names}
    assert not {n for n in imported if "priors" in n or n == "NOISE_FLOOR"}
    # 阈值写死在本模块，不从经验表取值：改噪声地板不会连带改目标。
    assert "0.004" in source


@pytest.mark.parametrize("deltas,expected", [
    ({"tree": -0.01}, None),
    ({"random_init": 0.001}, "G0"),
    ({"tree": 0.0}, "G1"),
    ({"tree": 0.004}, "G2"),
    ({"tree": 0.0039}, "G1"),
    ({"tree": 0.05}, "G5"),
    # 越级不要求先过前一层：只有强树那一维达到 G3，就记 G3。
    ({"tree": 0.012}, "G3"),
    # 强树对照再大也只记到 G5：最终挑战达没达成是正式评测体系的事。
    ({"tree": 0.3}, "G5"),
    ({}, None),
])
def test_reached_reports_the_highest_stage_met(deltas, expected):
    assert goals.reached(deltas) == expected


def test_missing_dimension_is_never_guessed():
    assert goals.gap({"random_init": 0.5}) is None
    assert goals.assess({"random_init": 0.5})["dimensions"]["tree"] is None
    assert goals.gap({"tree": 0.001}) == pytest.approx(0.003)


def test_unknown_reference_or_stage_is_refused():
    with pytest.raises(schema.Blocked, match="参照系"):
        goals.reached({"gbdt": 0.01})
    with pytest.raises(schema.Blocked, match="参照系"):
        goals.assess({"tree": 0.01, "forest": 0.2})
    with pytest.raises(schema.Blocked, match="阶段性目标"):
        goals.stage("G9")


# ------------------------------------------------- 验收二：低于目标照样研究


def test_a_gain_below_the_focus_goal_is_kept_not_rejected():
    """方案三：收益低于 0.004 的有效机制仍可保留、组合和继续优化。"""
    result = goals.assess({"tree": 0.0012, "transformer": 0.0009, "random_init": 0.002})
    assert result["reached"] == "G1" and result["gap_to_target"] == pytest.approx(0.0028)
    advice = " ".join(result["follow_up"])
    assert "保留该机制" in advice and "继续优化" in advice
    assert "放弃" not in advice.replace("不作放弃处理", "")


def test_nothing_in_the_module_can_refuse_or_queue():
    """只报告不决策：模块里不出现任何停发、拒绝或排队的出口。"""
    source = (REPO / "rsi" / "goals.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    names = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    assert not names & {"admit", "reject", "gate", "block", "promote", "stop"}
    # require 只用于校验输入形状：报错码一律是前提不符，没有任何停发语义的码。
    codes = {n.args[2].value for n in ast.walk(tree)
             if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "require" and len(n.args) > 2}
    assert codes == {"PREMISE_FAILED"}


JUDGEMENT = ("evaluator", "rsi/decisions.py", "rsi/levels.py", "rsi/judge.py", "rsi/premise.py")


def _imports(source: str) -> list[str]:
    found = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            found += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            found += [f"{node.module or ''}.{a.name}" for a in node.names] + [node.module or ""]
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            found.append(node.value)
    return found


def test_judgement_path_never_imports_the_goals():
    """02 §8 护栏 3：判定和分级不读目标表，阶段性目标改不动任何门槛。"""
    files = []
    for name in JUDGEMENT:
        path = REPO / name
        files += [path] if path.is_file() else sorted(path.rglob("*.py")) if path.is_dir() else []
    assert len(files) > 5
    offenders = {str(f.relative_to(REPO)): [n for n in _imports(f.read_text(encoding="utf-8"))
                                            if "goals" in n] for f in files}
    assert not {k: v for k, v in offenders.items() if v}


@pytest.mark.parametrize("line", [
    "from rsi import goals", "import rsi.goals", "from rsi.goals import reached",
    "importlib.import_module('rsi.goals')",
])
def test_scan_catches_a_goals_import_inserted_into_the_judge(line):
    source = (REPO / "rsi" / "decisions.py").read_text(encoding="utf-8")
    assert not [n for n in _imports(source) if "goals" in n]
    assert [n for n in _imports(source + f"\nimport importlib\n{line}\n") if "goals" in n]


# ------------------------------------------------- 验收三：达标候选拿到复验建议


def test_reaching_the_goal_once_is_only_an_observation():
    """区分三档：单次实验最多算初步观察，不能直接认定突破。"""
    result = goals.assess({"tree": 0.006})
    assert result["reached"] == "G2" and result["confirmation"] == goals.OBSERVED
    advice = " ".join(result["follow_up"])
    assert "多种子复验" in advice and "另一个时间锚点" in advice and "跨任务复验" in advice


def test_two_batches_across_two_periods_count_as_replicated():
    result = goals.assess({"tree": 0.006}, batches=2, periods=2)
    assert result["confirmation"] == goals.REPLICATED
    assert any("正式判定" in a and "02 §6" in a for a in result["follow_up"])


@pytest.mark.parametrize("batches,periods", [(1, 1), (2, 1), (1, 2)])
def test_one_batch_or_one_period_is_not_replication(batches, periods):
    assert goals.confirmation(batches=batches, periods=periods) == goals.OBSERVED


def test_formal_judgement_only_comes_from_the_evaluator():
    assert goals.confirmation(judged=True) == goals.JUDGED
    assert goals.confirmation(batches=9, periods=9) == goals.REPLICATED


def test_no_positive_dimension_sends_you_looking_for_confounders():
    advice = " ".join(goals.assess({"tree": -0.01, "random_init": -0.002})["follow_up"])
    assert "混杂和泄漏" in advice


def test_without_a_tree_baseline_the_stage_goal_is_unknown():
    advice = " ".join(goals.assess({"random_init": 0.03})["follow_up"])
    assert "没有同输入强树基线" in advice and "不据此排优先级" in advice


# ------------------------------------------------- 从回传读数整理三个维度


def test_from_findings_maps_the_four_dimensions():
    findings = [_finding("drop_50", "initialization", 0.03), _finding("drop_50", FACTOR, 0.006)]
    report = goals.from_findings(findings, factor=FACTOR, tasks=["drop_50"], tree={"drop_50": 0.005})
    row = report["tasks"][0]
    # 本轮消融进 ablation；transformer 要跨轮对照，不由本批回传填。
    assert row["dimensions"] == {"random_init": 0.03, "ablation": 0.006, "transformer": None,
                                 "tree": 0.005}
    assert row["reached"] == "G2" and row["confirmation"] == goals.OBSERVED
    assert report["target"] == "G2" and report["registrable"] is False
    assert [s["key"] for s in report["stages"]] == [s.key for s in goals.STAGES]


def test_unattributable_pairs_do_not_count_as_measured():
    """不可归因的配对不填进维度，也不充当达成证据。"""
    findings = [_finding("drop_50", "initialization", 0.03, attributable=False),
                _finding("drop_50", FACTOR, 0.9, attributable=False)]
    report = goals.from_findings(findings, factor=FACTOR, tasks=["drop_50"])
    assert report["tasks"][0]["dimensions"] == {"random_init": None, "ablation": None,
                                                "transformer": None, "tree": None}
    assert report["tasks"][0]["reached"] is None


def test_each_task_gets_its_own_row():
    findings = [_finding("drop_50", FACTOR, 0.006), _finding("drop_75", FACTOR, -0.001),
                _finding("drop_50", "initialization", 0.02)]
    report = goals.from_findings(findings, factor=FACTOR, tasks=["drop_50", "drop_75"],
                                 tree={"drop_50": 0.006})
    rows = {r["task"]: r for r in report["tasks"]}
    assert rows["drop_50"]["reached"] == "G2" and rows["drop_75"]["reached"] is None
    assert rows["drop_75"]["dimensions"]["random_init"] is None


# ------------------------------------------------- 合入前的五项修复


def _report(task, delta, *, reference="tree_A", verdict="通过", direction="更高",
            dataset="yambda_5b", phase="locked", anchor=30, candidate="cand", contract="1.9",
            scope="a" * 64):
    """一份已核验的公开基准报告，形状同 tools/research_benchmark.catalog 的 reports。"""
    contrast = dict(reference=reference, mean_d_auc=delta, mean_d_ap=delta / 2,
                    verdict=verdict, direction=direction)
    return dict(dataset=dataset, task=task, phase=phase, contract=contract, scope=scope,
                candidate=candidate, seed_count=3, date="2026-12-20", evidence=f"{anchor:064d}",
                periods=[dict(anchor=anchor, metrics=dict(auc=0.7, ap=0.5, positive_rate=0.2, top5=None),
                              contrasts=dict(frozen=dict(contrast), same_input=dict(contrast)))])


def test_g0_needs_a_strict_gain_over_matched_random_init():
    """修复一：ΔAUC 恰为零不算优于随机初始化。"""
    assert goals.meets(0.0, goals.stage("G0")) is False
    assert goals.meets(1e-9, goals.stage("G0")) is True
    assert goals.reached({"random_init": 0.0}) is None


def test_g0_separates_one_observation_from_a_replication():
    """修复一：单次为正只进 reached，稳定复验才进 established。"""
    once = goals.assess({"random_init": 0.02})
    assert once["reached"] == "G0" and once["established"] is None
    assert once["confirmation"] == goals.OBSERVED
    assert any("稳定优于随机初始化" in a and "单次观察" in a for a in once["follow_up"])
    twice = goals.assess({"random_init": 0.02}, batches=2, periods=2)
    assert twice["reached"] == "G0" and twice["established"] == "G0"
    assert twice["confirmation"] == goals.REPLICATED


def test_the_module_never_marks_the_final_challenge_reached():
    """修复二：无论证据多强，本模块都不给 final，只提示去走正式判定。"""
    plain = goals.assess({"tree": 0.3})
    assert plain["reached"] == "G5" and plain["established"] is None
    assert plain["final_challenge"] == dict(threshold=0.200, judged_elsewhere=True)
    assert any("不判定最终挑战" in a and "02 §6" in a for a in plain["follow_up"])
    # 正式判定的证据档位照记，但达成层级仍封在 G5。
    judged = goals.assess({"tree": 0.3}, judged=True)
    assert judged["reached"] == "G5" and judged["established"] == "G5"
    assert judged["confirmation"] == goals.JUDGED
    assert goals.assess({"tree": 0.3}, batches=9, periods=9)["reached"] == "G5"


def test_no_call_shape_can_get_final_out_of_this_module():
    """修改二的反例：任何入口都拿不到 final 这个达成状态。"""
    assert "final" not in {goals.reached({"tree": d}) for d in (0.2, 0.21, 1.0)}
    assert goals.established({"tree": 1.0}, level=goals.JUDGED) == "G5"
    report = goals.from_findings([], factor=FACTOR, tasks=["go"], reports=[_report("go", 0.9)],
                                 dataset="yambda_5b")
    row = report["tasks"][0]
    assert row["tree_source"]["judged"] is True and row["reached"] == "G5"
    assert all(r["reached"] != "final" for r in report["tasks"])


def test_explicit_tree_numbers_do_not_buy_formal_status():
    """修复二：分析方显式给的强树读数能算进度，但带不来「正式判定」那一档证据强度。"""
    report = goals.from_findings([], factor=FACTOR, tasks=["go"], tree={"go": 0.3})
    row = report["tasks"][0]
    assert row["dimensions"]["tree"] == 0.3 and row["reached"] == "G5"
    assert row["confirmation"] == goals.OBSERVED and row["tree_source"] is None


def test_round_ablation_and_best_comparable_transformer_stay_separate():
    """修复三：本轮匹配消融对照不能顶替当前最佳可比 Transformer 工作对照。"""
    findings = [_finding("go", FACTOR, 0.006)]
    only_ablation = goals.from_findings(findings, factor=FACTOR, tasks=["go"])["tasks"][0]
    assert only_ablation["dimensions"]["ablation"] == 0.006
    assert only_ablation["dimensions"]["transformer"] is None
    assert any("不能互相顶替" in a for a in only_ablation["follow_up"])
    both = goals.from_findings(findings, factor=FACTOR, tasks=["go"],
                              transformer={"go": 0.002})["tasks"][0]
    assert both["dimensions"] == {"random_init": None, "ablation": 0.006,
                                  "transformer": 0.002, "tree": None}
    assert not any("不能互相顶替" in a for a in both["follow_up"])


def test_tree_progress_is_read_from_existing_benchmark_records():
    """修复四：强树那一维自动从已核验的公开基准报告取数，不要求手填。"""
    report = goals.from_findings([_finding("go", FACTOR, 0.001)], factor=FACTOR, tasks=["go"],
                                 reports=[_report("go", 0.21)], dataset="yambda_5b")
    row = report["tasks"][0]
    assert row["dimensions"]["tree"] == 0.21 and row["tree_source"]["reference"] == "tree_A"
    assert row["tree_source"]["evidence"] and row["tree_source"]["judged"] is True
    # 证据档位记成正式判定，但达成层级仍封在 G5：最终挑战不由本模块判。
    assert row["reached"] == "G5" and row["confirmation"] == goals.JUDGED


def test_the_most_conservative_period_wins_and_conflicts_stay_unknown():
    """修复四：多期取最小值；对照树不一致时按未知处理，不挑一份当代表。"""
    rows = goals.from_reports([_report("go", 0.21, anchor=30), _report("go", 0.05, anchor=37)],
                              dataset="yambda_5b", tasks=["go"])
    assert rows["go"]["delta"] == 0.05 and rows["go"]["periods"] == 2
    conflict = goals.from_reports([_report("go", 0.21), _report("go", 0.05, reference="tree_B")],
                                  dataset="yambda_5b", tasks=["go"])
    assert conflict["go"]["delta"] is None and "多棵不同的对照树" in conflict["go"]["reason"]


@pytest.mark.parametrize("reports,dataset", [
    ([], "yambda_5b"),
    ([_report("go", 0.21, dataset="other")], "yambda_5b"),
    ([_report("other_task", 0.21)], "yambda_5b"),
])
def test_no_matching_record_stays_unknown_without_manual_entry(reports, dataset):
    """修复四：没有可靠匹配证据就保持未知，既不外推也不要求人工填写。"""
    rows = goals.from_reports(reports, dataset=dataset, tasks=["go"])
    assert rows["go"]["delta"] is None and rows["go"]["reason"]
    row = goals.from_findings([_finding("go", FACTOR, 0.002)], factor=FACTOR, tasks=["go"],
                              reports=reports, dataset=dataset)["tasks"][0]
    assert row["dimensions"]["tree"] is None and row["progress_known"] is False


def test_unknown_progress_is_never_reported_as_below_the_goal():
    """修复四：目标进度未知时不得同时提示收益低于 G2。"""
    result = goals.assess({"random_init": 0.02, "ablation": 0.006})
    assert result["on_target"] is None and result["progress_known"] is False
    advice = " ".join(result["follow_up"])
    assert "收益低于" not in advice
    assert "按未知处理" in advice and "也不记为低于目标" in advice
    # 真的低于目标时照旧提示，并且仍然建议保留。
    known = goals.assess({"random_init": 0.02, "tree": 0.001})
    assert known["on_target"] is False and known["progress_known"] is True
    assert any("收益低于" in a and "保留该机制" in a for a in known["follow_up"])


def test_main_candidate_keeps_its_random_init_gain_when_variants_exist():
    """修复五：同一任务有多个 variant 初始化对照时，主候选的收益不得被置空。"""
    findings = [_finding("go", "initialization", 0.02),
                _finding("go", "initialization", 0.01, left="variant0-"),
                _finding("go", "initialization", 0.005, left="variant1-"),
                _finding("go", FACTOR, 0.003)]
    row = goals.from_findings(findings, factor=FACTOR, tasks=["go"])["tasks"][0]
    assert row["dimensions"]["random_init"] == 0.02 and row["reached"] == "G0"


def test_a_single_variant_may_stand_in_but_several_may_not():
    """修复五：没有主候选读数时，只有唯一一个 variant 能代表本任务。"""
    one = [_finding("go", "initialization", 0.01, left="variant0-")]
    assert goals.from_findings(one, factor=FACTOR, tasks=["go"])["tasks"][0][
        "dimensions"]["random_init"] == 0.01
    many = one + [_finding("go", "initialization", 0.02, left="variant1-")]
    assert goals.from_findings(many, factor=FACTOR, tasks=["go"])["tasks"][0][
        "dimensions"]["random_init"] is None


# ------------------------------------------------- 修改一：只用可比的那一组报告


@pytest.mark.parametrize("other", [
    dict(candidate="another_net"),   # 换了候选算法
    dict(contract="1.8"),            # 换了契约版本
    dict(scope="b" * 64),            # 换了实验范围
    dict(phase="out_of_time"),       # 换了评测档位
])
def test_reports_from_another_line_are_never_mixed_in(other):
    """修改一：不同算法、契约版本、实验范围或评测档位的报告不混算，按未知处理。"""
    rows = goals.from_reports([_report("go", 0.01), _report("go", 0.21, anchor=37, **other)],
                              dataset="yambda_5b", tasks=["go"])
    assert rows["go"]["delta"] is None
    assert "互不可比" in rows["go"]["reason"] and "哪个候选" in rows["go"]["reason"]
    # 进度按未知走，不会顺手说成「收益低于 G2」。
    row = goals.from_findings([_finding("go", FACTOR, 0.002)], factor=FACTOR, tasks=["go"],
                              reports=[_report("go", 0.01), _report("go", 0.21, anchor=37, **other)],
                              dataset="yambda_5b")["tasks"][0]
    assert row["dimensions"]["tree"] is None and row["progress_known"] is False
    assert not any("收益低于" in a for a in row["follow_up"])


def test_one_comparable_line_can_be_named_explicitly():
    """修改一：混了多条线时，显式指定候选算法等四项就能取回那一条。"""
    mixed = [_report("go", 0.01), _report("go", 0.21, anchor=37, candidate="another_net")]
    picked = goals.from_reports(mixed, dataset="yambda_5b", tasks=["go"], candidate="another_net")
    assert picked["go"]["delta"] == 0.21 and picked["go"]["candidate"] == "another_net"
    assert goals.from_reports(mixed, dataset="yambda_5b", tasks=["go"],
                              candidate="cand")["go"]["delta"] == 0.01
    missing = goals.from_reports(mixed, dataset="yambda_5b", tasks=["go"], candidate="nobody")
    assert missing["go"]["delta"] is None and "相符" in missing["go"]["reason"]


def test_the_comparable_identity_travels_with_the_reading():
    """修改一：取回的读数带上它那条线的身份，报告里看得见是谁的进度。"""
    row = goals.from_reports([_report("go", 0.01), _report("go", 0.005, anchor=37)],
                             dataset="yambda_5b", tasks=["go"])["go"]
    assert {k: row[k] for k in goals.COMPARABLE} == dict(
        candidate="cand", contract="1.9", scope="a" * 64, phase="locked")
    # 同一条线的多个评测期仍取最小的那个。
    assert row["delta"] == 0.005 and row["periods"] == 2
