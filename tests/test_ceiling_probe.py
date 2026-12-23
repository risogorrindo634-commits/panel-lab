"""零训练信息探针的反例（04 §4、01 §8 规则 2）。

探针只测信息源的预测力，不是闸门、不是理论上界、不计入阶段性目标：
本文件最后三节就是这三条的反例。
"""

import ast
import inspect
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from data_tools.synth import SynthConfig, make_panel
from ledger.usage import LedgerError, UsageLedger
from panel_io.hashing import keep_fraction
from panel_io.reader import UserFilter
from panel_io.repertoire import EXTRA
from panel_io.tables import canonical_user_digest
from rsi import ceiling, cli, plan, priors, propose, schema
from tools import ceiling_probe

from tests.test_m9_round import POLICY, _call, checkout  # noqa: F401


REPO = Path(__file__).resolve().parents[1]
MAIN = "drop_50"


def _column(eligible, condition):
    return pd.array([int(c) if ok else None for ok, c in zip(eligible, condition)], dtype="Int8")


def _panel(*, n=600, seed=0, ratios=True, weekly=True):
    """合成一个按收听次数定义主任务和细档列的面板。细档列与主任务同一人群。"""
    panel = make_panel(SynthConfig(n_users=n, n_periods=6, tasks=(MAIN,), seed=seed))
    rng = np.random.default_rng(seed)
    history = rng.poisson(60, n) - 30
    rate = rng.lognormal(np.log(0.7), 0.7, n)
    future = rng.poisson(np.maximum(history, 0) * rate)
    first_week = rng.binomial(future, 0.25)
    eligible = history >= 20

    base = panel.meta_json["tasks"][0]
    panel.labels[MAIN] = _column(eligible, 2 * future < history)
    names = []
    if ratios:
        for k in EXTRA:
            name = f"ratio_{k:02}"
            panel.labels[name] = _column(eligible, 16 * future < k * history)
            names.append((name, base["label_end"]))
    if weekly:
        # 与生产一致：partial_07_k 和 ratio_k 用同一个 1/16 网格，只把分子换成首周计数
        # （adapters/ordinal.py 的 16*f < k*h、tests/test_first_week_risk.py 的首周列）。
        # 换成别的倍数会破坏 model/repertoire_layout.check_week_order 依赖的嵌套关系
        # （F7 ≤ F28，所以 ratio_k 为真时同一个 k 的首周列必为真），探针测到的就不是生产里的那个量。
        for k in range(1, 9):
            name = f"partial_07_{k:02}"
            panel.labels[name] = _column(eligible, 16 * first_week < k * history)
            names.append((name, base["label_start"]))
    for name, end in names:
        task = json.loads(json.dumps(base))
        task.update(name=name, label_end=end, available_at=end)
        task["eval_users"]["file"] = f"eval_users/{name}.parquet"
        panel.meta_json["tasks"].append(task)
    for task in panel.meta_json["tasks"]:
        listed = panel.labels[(panel.labels["split"] == "test") & panel.labels[task["name"]].notna()]
        panel.eval_users[task["name"]] = listed[["user_id"]].reset_index(drop=True)
    panel.refresh_eval_users_digest()
    return panel


def _ledger(panel):
    ledger = UsageLedger()
    meta = ledger.register(meta=panel.meta(), source=panel.source())
    return ledger, meta


def _holdout(panel, fraction=ceiling.HOLDOUT_FRACTION):
    """和 train.py 切验证集的读法一致：主任务标签、val_split 盐。"""
    ledger, meta = _ledger(panel)
    reader = ledger.open_labels(meta, task=MAIN, use="finetune", split="train",
                                user_filter=UserFilter(fraction=fraction, purpose="val_split"))
    return canonical_user_digest(reader.selected_users), reader.n_users


def _tree(folder, data, *, auc=0.62, seed=17, recipe="a" * 64, **change):
    """独立强树训练报告里探针要核对的几项。"""
    digest, n_val = _holdout(data)
    report = dict(estimator="lightgbm", task=MAIN, panel=data.meta().panel_id, seed=seed,
                  recipe_sha256=recipe, val_split=dict(sha256=digest, n_val=n_val),
                  metrics=dict(val_auc=auc), ledger=dict(unsafe_read=[]))
    report.update(change)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "train_report.json").write_text(json.dumps(report), encoding="utf-8")
    return folder


def _report(panel, tmp_path, source="ratio", auc=0.62):
    ledger, meta = _ledger(panel)
    baseline = _tree(tmp_path / f"tree-{source}-{auc}", panel, auc=auc)
    return ceiling_probe.probe(ledger, meta, task=MAIN, source=source, baselines=[baseline])


# ------------------------------------------------- 验收：三项输出与产物隔离


def test_probe_reports_bound_baseline_and_headroom(tmp_path):
    report = _report(_panel(), tmp_path)
    assert report["status"] == "probed"
    assert report["source_auc"]["auc"] > 0.95 and report["baseline"]["auc"] == 0.62
    assert report["headroom_auc"] == pytest.approx(report["source_auc"]["auc"] - 0.62)
    assert report["noise_floor"] == priors.NOISE_FLOOR and report["exceeds_noise_floor"] is True
    assert report["registrable"] is False and report["probe_as_score"] is True
    assert {r["reads"] for r in report["data_usage"]} == {
        f"labels:{t}" for t in (MAIN, *(f"ratio_{k:02}" for k in EXTRA))}
    assert {(r["use"], r["split"]) for r in report["data_usage"]} == {("finetune", "train")}


def test_same_window_source_is_flagged_as_uninformative(tmp_path):
    """ratio_08 就是 drop_50。来源盖住整个标签窗口时，上界接近 1，报告必须说明。"""
    panel = _panel()
    full = _report(panel, tmp_path, source="ratio")
    partial = _report(panel, tmp_path, source="partial_07")
    assert full["source_covers_label_window"] is True and ceiling.SAME_WINDOW in full["warnings"]
    assert full["source_auc"]["auc"] > 0.98
    assert partial["source_covers_label_window"] is False and ceiling.SAME_WINDOW not in partial["warnings"]
    assert 0.5 < partial["source_auc"]["auc"] < full["source_auc"]["auc"]


def test_without_baseline_nothing_is_claimed():
    ledger, meta = _ledger(_panel())
    report = ceiling_probe.probe(ledger, meta, task=MAIN, source="ratio")
    assert report["baseline"] is None and report["headroom_auc"] is None
    assert report["exceeds_noise_floor"] is None


def test_best_recipe_mean_is_the_baseline(tmp_path):
    panel = _panel()
    folders = [_tree(tmp_path / f"{r}-{s}", panel, auc=a, seed=s, recipe=r * 64)
               for r, values in (("a", (0.60, 0.62)), ("b", (0.70, 0.72)))
               for s, a in zip((17, 29), values)]
    ledger, meta = _ledger(panel)
    report = ceiling_probe.probe(ledger, meta, task=MAIN, source="ratio", baselines=folders)
    assert report["baseline"]["auc"] == pytest.approx(0.71) and report["baseline"]["recipes"] == 2


def test_missing_ordinal_columns_is_reported_not_faked():
    ledger, meta = _ledger(_panel(ratios=False, weekly=False))
    report = ceiling_probe.probe(ledger, meta, task=MAIN, source="ratio")
    assert report["status"] == "unsupported" and ceiling.UNSUPPORTED in report["reason"]
    assert "source_auc" not in report and ledger.to_json() == []


# ------------------------------------------------- 红线：只读 train 内的留出


def test_probe_reads_only_train_labels_through_the_ledger(monkeypatch):
    """把账本调用强行改成 test 切分，探针就读不到任何东西，说明没有旁路。"""
    ledger, meta = _ledger(_panel())
    original = ledger.open_labels
    seen = []

    def forced(*args, **kwargs):
        seen.append((kwargs["use"], kwargs["split"]))
        return original(*args, **{**kwargs, "split": "test"})

    monkeypatch.setattr(ledger, "open_labels", forced)
    with pytest.raises(LedgerError, match="01 §8 规则 2"):
        ceiling_probe.probe(ledger, meta, task=MAIN, source="ratio")
    assert seen == [("finetune", "train")] and ledger.to_json() == []


def test_scoring_is_limited_to_the_in_train_holdout(tmp_path):
    panel = _panel()
    report = _report(panel, tmp_path)
    digest, n_val = _holdout(panel)
    train = panel.labels[(panel.labels["split"] == "train") & panel.labels[MAIN].notna()]["user_id"]
    assert report["holdout"]["sha256"] == digest and report["holdout"]["n_users"] == n_val
    assert n_val < len(train)
    assert n_val == sum(keep_fraction(u, 0.25, "val_split") for u in train)


@pytest.mark.parametrize("fraction", [1.0, 0.0, 1.5])
def test_fraction_covering_all_train_is_refused(fraction):
    ledger, meta = _ledger(_panel())
    with pytest.raises(schema.Blocked, match="训练内留出"):
        ceiling_probe.probe(ledger, meta, task=MAIN, source="ratio", fraction=fraction)
    assert ledger.to_json() == []


def test_scoring_the_whole_train_set_is_refused():
    panel = _panel()
    everyone = panel.labels[panel.labels["split"] == "train"]["user_id"].tolist()
    with pytest.raises(schema.Blocked, match="超出了训练内留出"):
        ceiling_probe.require_holdout(everyone, 0.25)


@pytest.mark.parametrize("change", [
    {"estimator": "neural"}, {"task": "silent_1w"}, {"panel": "synth/A01"},
    {"val_split": {"sha256": "0" * 64}}, {"ledger": {"unsafe_read": [{"path": "x"}]}},
    {"metrics": {}}, {"seed": None},
])
def test_incomparable_baseline_is_refused(tmp_path, change):
    panel = _panel()
    folder = _tree(tmp_path / "tree", panel, **change)
    ledger, meta = _ledger(panel)
    with pytest.raises(schema.Blocked):
        ceiling_probe.probe(ledger, meta, task=MAIN, source="ratio", baselines=[folder])


def test_duplicate_or_uneven_seeds_are_refused(tmp_path):
    panel = _panel()
    one = _tree(tmp_path / "one", panel, seed=17)
    again = _tree(tmp_path / "again", panel, seed=17)
    other = _tree(tmp_path / "other", panel, seed=29, recipe="b" * 64)
    ledger, meta = _ledger(panel)
    for folders in ([one, again], [one, other]):
        with pytest.raises(schema.Blocked, match="02 §6.1"):
            ceiling_probe.probe(ledger, meta, task=MAIN, source="ratio", baselines=folders)


# ------------------------------------------------- 产物隔离


def test_report_that_claims_registrable_is_refused(tmp_path):
    report = _report(_panel(), tmp_path)
    for change in ({"registrable": True}, {"probe_as_score": False}, {"registrable": None}):
        bad = {**report, **change}
        for call in (ceiling.validate_report, ceiling.readout, lambda r: ceiling.comparable(r, report)):
            with pytest.raises(schema.Blocked, match="registrable=false"):
                call(bad)


TRAINING_PATHS = ("train.py", "predict.py", "model", "gbdt")
PROBE_MODULES = {"rsi.ceiling", "tools.ceiling_probe"}


def _imported(source: str) -> list[str]:
    """源文件里出现的模块名。含字符串常量，动态导入也算。"""
    found = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            found += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            found += [f"{node.module or ''}.{a.name}" for a in node.names] + [node.module or ""]
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            found.append(node.value)
    return found


def _probe_imports(source: str) -> list[str]:
    found = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [f"{node.module or ''}.{a.name}" for a in node.names] + [node.module or ""]
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            names = [node.value]
        else:
            continue
        found += [n for n in names if n in PROBE_MODULES]
    return found


def test_training_path_never_imports_the_probe():
    """打分列来自标签。训练路径一旦导入探针，就有把标签当特征的通道。"""
    files = []
    for name in TRAINING_PATHS:
        path = REPO / name
        files += [path] if path.is_file() else sorted(path.rglob("*.py"))
    assert len(files) > 5
    offenders = {str(f.relative_to(REPO)): _probe_imports(f.read_text(encoding="utf-8")) for f in files}
    assert not {k: v for k, v in offenders.items() if v}


@pytest.mark.parametrize("line", [
    "from rsi import ceiling", "import rsi.ceiling", "from rsi.ceiling import probe",
    "from tools.ceiling_probe import probe", "from tools import ceiling_probe", "importlib.import_module('rsi.ceiling')",
])
def test_scan_catches_a_probe_import_inserted_into_model(line):
    source = (REPO / "model" / "net.py").read_text(encoding="utf-8")
    assert not _probe_imports(source)
    assert _probe_imports(source + f"\nimport importlib\n{line}\n")


def test_tool_writes_only_a_ceiling_artifact_and_never_trains(tmp_path):
    pytest.importorskip("pyarrow")
    panel = _panel()
    anchor = panel.write(tmp_path / "panel")
    tree = _tree(tmp_path / "tree", panel)
    out = tmp_path / "probe"
    code = ("import sys; from tools import ceiling_probe; "
            "rc = ceiling_probe.main(sys.argv[1:]); "
            "assert not {'torch', 'train', 'predict', 'lightgbm'} & set(sys.modules), sys.modules.keys(); "
            "sys.exit(rc)")
    argv = [sys.executable, "-c", code, "--panel", str(anchor), "--task", MAIN, "--source", "ratio",
            "--baseline", str(tree), "--out", str(out)]
    done = subprocess.run(argv, cwd=REPO, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr
    summary = json.loads(done.stdout)
    assert summary["headroom_auc"] > 0.3 and summary["registrable"] is False
    # 命令行打印的就是 readout：三个限定标志必须在里面，别让人只看见一个大数。
    assert summary["counts_toward_goals"] is False and summary["prediction_time_available"] is False
    assert summary["diagnostic_only"] is True and "同留出人群" in summary["scope"]
    assert ceiling.NOT_A_BOUND in done.stderr and ceiling.FUTURE in done.stderr
    assert ceiling.SAME_WINDOW in done.stderr
    assert [p.name for p in out.iterdir()] == ["ceiling-drop_50-ratio.json"]
    assert not list(tmp_path.rglob("*.safetensors"))
    stored = schema.read(out / "ceiling-drop_50-ratio.json")
    assert stored["registrable"] is False and stored["ledger"]["unsafe_read"] == []
    again = subprocess.run(argv, cwd=REPO, capture_output=True, text=True, timeout=300)
    assert again.returncode == 2 and "不覆盖" in again.stderr


def test_tool_refuses_to_mix_with_other_files(tmp_path):
    out = tmp_path / "shared"
    out.mkdir()
    (out / "train_report.json").write_text("{}")
    with pytest.raises(schema.Blocked, match="独立目录"):
        ceiling_probe._output(out.resolve(), tmp_path.resolve() / "panel", MAIN, "ratio")
    with pytest.raises(schema.Blocked, match="不能放在面板里"):
        ceiling_probe._output(tmp_path.resolve() / "panel" / "out", tmp_path.resolve() / "panel", MAIN, "ratio")


# ------------------------------------------------- 没有闸门：探针不拦任何研究


def test_probe_has_no_admission_entry_point():
    """方案一：取消强制准入。探针模块不再提供任何准入函数，排队路径也不再引用它。"""
    assert not hasattr(ceiling, "admit") and not hasattr(ceiling, "ESTABLISHED_TASKS")
    assert not hasattr(propose, "admit")
    assert "probe" not in inspect.signature(plan.prepare).parameters
    assert "ceiling" not in {n.split(".")[0] for f in (REPO / "rsi" / "propose.py",
                                                      REPO / "rsi" / "plan.py", REPO / "rsi" / "cli.py")
                             for n in _imported(f.read_text(encoding="utf-8"))}
    assert "--probe" not in cli.parser().format_help()


def test_queue_entry_accepts_a_task_without_any_probe(checkout, capsys):
    """真实排队路径：一份探针报告都没有，研究照常排队。这是取消闸门后最该守住的一条。"""
    pytest.importorskip("torch")
    records = checkout.parent / "records"
    planned = _call(capsys, checkout, "round", "--dry-run")
    assert planned["status"] == "planned"
    rows = [json.loads(x) for x in (records / "events.jsonl").read_bytes().splitlines()]
    assert [r["event"] for r in rows if r["event"] in ("plan", "rejected")] == ["plan"]
    assert schema.read(POLICY)["task"] == "churn"


def test_unsupported_or_baseline_free_probe_blocks_nothing(tmp_path):
    """缺细档列、缺强树基线都只是报告里的一行，不影响任何排队、提案或训练。"""
    ledger, meta = _ledger(_panel(ratios=False, weekly=False))
    bare = ceiling_probe.probe(ledger, meta, task=MAIN, source="ratio")
    assert bare["status"] == "unsupported" and ceiling.readout(bare)["source_auc"] is None
    ledger, meta = _ledger(_panel())
    no_tree = ceiling_probe.probe(ledger, meta, task=MAIN, source="ratio")
    row = ceiling.readout(no_tree)
    assert row["baseline_auc"] is None and row["headroom_auc"] is None
    assert any("不能和任何基线相减" in w for w in row["warnings"])


def test_probe_never_counts_toward_goals(tmp_path):
    """方案三：达成情况只认真实实验读数。探针报告自己就写明不计入。"""
    report = _report(_panel(), tmp_path)
    assert report["counts_toward_goals"] is False
    assert ceiling.readout(report)["counts_toward_goals"] is False
    assert ceiling.NOT_A_BOUND in report["warnings"]
    assert "goals" not in report


# ------------------------------------------------- 适用范围与未来信息


def test_report_states_dataset_window_task_population_and_baseline(tmp_path):
    panel = _panel()
    report = _report(panel, tmp_path)
    digest, n_val = _holdout(panel)
    scope = report["scope"]
    assert scope["dataset"] == "synth" and scope["task"] == MAIN and scope["source"] == "ratio"
    assert scope["population"]["sha256"] == digest and scope["population"]["n_users"] == n_val
    assert set(scope["window"]) == {"label_start", "label_end", "available_at"}
    assert set(scope["source_windows"]) == set(report["columns"])
    assert scope["baseline"]["seeds"] == [17] and scope["baseline"]["estimator"] == "lightgbm"


@pytest.mark.parametrize("change", [
    dict(task="other"), dict(panel="synth/A09"), dict(dataset="yambda_5b"),
    dict(window=dict(label_start=9, label_end=12, available_at=12)),
    dict(population=dict(purpose="val_split", n_users=1, sha256="0" * 64, note="换了人群")),
    dict(baseline=None),
])
def test_reports_from_another_range_are_not_comparable(tmp_path, change):
    """跨窗口、跨人群、跨基线的两份报告不能相减，comparable 必须说不。"""
    report = _report(_panel(), tmp_path)
    assert ceiling.comparable(report, report) is True
    other = {**report, "scope": {**report["scope"], **change}}
    assert ceiling.comparable(report, other) is False


def test_future_information_sources_are_never_model_inputs(tmp_path):
    """首周列不覆盖整个标签窗口，但它就在标签窗口里，预测时拿不到。两个标志分开记。"""
    panel = _panel()
    full = _report(panel, tmp_path, source="ratio")
    partial = _report(panel, tmp_path, source="partial_07")
    for report in (full, partial):
        assert report["future_information"] is True
        assert report["prediction_time_available"] is False
        assert ceiling.FUTURE in report["warnings"]
    assert partial["source_covers_label_window"] is False


def test_ratio_probe_matches_panel_tasks():
    assert ceiling.SOURCES["ratio"] == tuple(f"ratio_{k:02}" for k in EXTRA)
