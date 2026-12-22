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
    # 最终挑战沿用 04 的原文口径：严格大于 0.200。阶段性目标是不小于。
    assert [s.strict for s in goals.STAGES] == [False] * 6 + [True]
    assert goals.FOCUS == "G2" and goals.stage("G2").threshold == 0.004


def test_final_challenge_keeps_the_strict_formal_wording():
    assert goals.reached({"tree": 0.200}) == "G5"
    assert goals.reached({"tree": 0.2000001}) == "final"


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


def test_from_findings_maps_the_three_dimensions():
    findings = [_finding("drop_50", "initialization", 0.03), _finding("drop_50", FACTOR, 0.006)]
    report = goals.from_findings(findings, factor=FACTOR, tasks=["drop_50"], tree={"drop_50": 0.005})
    row = report["tasks"][0]
    assert row["dimensions"] == {"random_init": 0.03, "transformer": 0.006, "tree": 0.005}
    assert row["reached"] == "G2" and row["confirmation"] == goals.OBSERVED
    assert report["target"] == "G2" and report["registrable"] is False
    assert [s["key"] for s in report["stages"]] == [s.key for s in goals.STAGES]


def test_unattributable_pairs_do_not_count_as_measured():
    """不可归因的配对不填进维度，也不充当达成证据。"""
    findings = [_finding("drop_50", "initialization", 0.03, attributable=False),
                _finding("drop_50", FACTOR, 0.9, attributable=False)]
    report = goals.from_findings(findings, factor=FACTOR, tasks=["drop_50"])
    assert report["tasks"][0]["dimensions"] == {"random_init": None, "transformer": None, "tree": None}
    assert report["tasks"][0]["reached"] is None


def test_each_task_gets_its_own_row():
    findings = [_finding("drop_50", FACTOR, 0.006), _finding("drop_75", FACTOR, -0.001),
                _finding("drop_50", "initialization", 0.02)]
    report = goals.from_findings(findings, factor=FACTOR, tasks=["drop_50", "drop_75"],
                                 tree={"drop_50": 0.006})
    rows = {r["task"]: r for r in report["tasks"]}
    assert rows["drop_50"]["reached"] == "G2" and rows["drop_75"]["reached"] is None
    assert rows["drop_75"]["dimensions"]["random_init"] is None
