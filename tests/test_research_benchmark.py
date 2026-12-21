"""02 §3–4、07 §5.4。所有附加报告仅为内存反例，不进入公开目录。"""

import copy
from pathlib import Path

import pytest

from tools import research_benchmark as benchmark
from tools import research_pages as pages

SOURCE = Path(__file__).resolve().parents[1] / "doc" / "research"


def _report():
    control = dict(reference="tree_A", mean_d_auc=0.01, mean_d_ap=0.02,
                   verdict="证据不足", direction="持平")
    period = dict(anchor=30, metrics=dict(auc=0.72, ap=0.55, positive_rate=0.2,
                  top5=dict(precision=0.4, recall=0.10, lift=2)),
                  contrasts=dict(frozen=control, same_input=copy.deepcopy(control)))
    return dict(dataset="other", task="go", phase="locked", contract="1.6",
                scope="a"*64, evidence="b"*64, date="2026-01-27", candidate="net_A",
                seed_count=3, periods=[period])


def _read(tmp_path, monkeypatch, reports, **extra):
    raw = pages.encode(dict(schema=1, datasets=dict(yambda_5b="Yambda 5B", other="第三个数据集"),
                            reports=reports, **extra))
    monkeypatch.setattr(benchmark, "REVIEWED", pages.digest(raw))
    (tmp_path / "benchmark.json").write_bytes(raw)
    return benchmark.catalog(tmp_path)


def test_published_catalog_is_pinned(tmp_path):
    public = benchmark.catalog(SOURCE)
    assert {"vk_lsvd", "yambda_5b"}.issubset(public["datasets"])
    (tmp_path / "benchmark.json").write_bytes(pages.read(SOURCE / "benchmark.json")+b" ")
    with pytest.raises(ValueError, match="未经核对"):
        benchmark.catalog(tmp_path)


def test_independent_reports_keep_dataset_phase_and_missingness(tmp_path, monkeypatch):
    locked = _report()
    oot = dict(_report(), phase="out_of_time", evidence="c"*64)
    p = oot["periods"][0]
    p["metrics"].update(top5=None, positive_rate=None)
    p["contrasts"]["same_input"].update(reference="tree_B", mean_d_auc=-0.01)
    oot["periods"].append(dict(p, anchor=45))
    data = _read(tmp_path, monkeypatch, [locked, oot])
    assert data["reports"] == [locked, oot]


@pytest.mark.parametrize("change", [
    lambda r: r.update(phase="train_holdout"),
    lambda r: r.update(phase="synthetic"),
    lambda r: r.update(dataset="unknown"),
    lambda r: r.update(dataset="__proto__"),
    lambda r: r.update(candidate="</script>"),
    lambda r: r.update(candidate="https://localhost"),
    lambda r: r.update(scope="未核对"),
    lambda r: r.update(evidence=None),
    lambda r: r.update(seed_count=True),
    lambda r: r.update(seed_count=0),
    lambda r: r.update(date="2026-02-30"),
    lambda r: r.update(contract="latest"),
    lambda r: r.update(private_log="未公开"),
    lambda r: r.update(periods=[]),
    lambda r: r["periods"].append(dict(r["periods"][0], anchor=32)),
    lambda r: r["periods"][0].update(anchor=0),
    lambda r: r["periods"][0].update(user_id=2),
    lambda r: r["periods"][0]["contrasts"].pop("frozen"),
    lambda r: r["periods"][0]["contrasts"]["frozen"].update(mean_d_auc=0.8),
    lambda r: r["periods"][0]["contrasts"]["frozen"].update(mean_d_auc=0.15),
    lambda r: r["periods"][0]["contrasts"]["frozen"].update(direction="达标"),
    lambda r: r["periods"][0]["contrasts"]["frozen"].update(verdict="未知"),
    lambda r: r["periods"][0]["contrasts"]["same_input"].update(mean_d_ap="0.02"),
    lambda r: r["periods"][0]["metrics"].update(auc=1.01),
    lambda r: r["periods"][0]["metrics"].update(ap=False),
    lambda r: r["periods"][0]["metrics"].update(positive_rate=0),
    lambda r: r["periods"][0]["metrics"].update(positive_rate=None),
    lambda r: r["periods"][0]["metrics"].update(predictions=[0.1]),
    lambda r: r["periods"][0]["metrics"]["top5"].pop("precision"),
    lambda r: r["periods"][0]["metrics"]["top5"].update(lift=1.9),
    lambda r: r["periods"][0]["metrics"]["top5"].update(recall=0.0999),
    lambda r: r["periods"][0]["metrics"]["top5"].update(threshold=0.5),
])
def test_rejects_even_if_file_digest_was_replaced(tmp_path, monkeypatch, change):
    report = _report()
    change(report)
    with pytest.raises(ValueError):
        _read(tmp_path, monkeypatch, [report])


def test_excess_fields_duplicate_reports_and_periods(tmp_path, monkeypatch):
    with pytest.raises(ValueError):
        _read(tmp_path, monkeypatch, [], raw_receipt="未知")
    for edit in ({}, {"candidate": "net_B"}, {"evidence": "d"*64}):
        with pytest.raises(ValueError, match="重复"):
            _read(tmp_path, monkeypatch, [_report(), dict(_report(), **edit)])
    repeat = dict(_report(), phase="out_of_time")
    repeat["periods"] *= 2
    with pytest.raises(ValueError, match="递增"):
        _read(tmp_path, monkeypatch, [repeat])


def test_rejects_duplicate_json_keys(tmp_path, monkeypatch):
    raw = b'{"schema":1,"schema":1,"datasets":{"yambda_5b":"Y"},"reports":[]}'
    (tmp_path / "benchmark.json").write_bytes(raw)
    monkeypatch.setattr(benchmark, "REVIEWED", pages.digest(raw))
    with pytest.raises(ValueError):
        benchmark.catalog(tmp_path)

def test_user_task_proposals_separate_from_reports(tmp_path):
    datasets = benchmark.catalog(SOURCE)["datasets"]
    rows = benchmark.user_tasks(SOURCE, datasets)
    keys = {(r["dataset"], r["task"]) for r in rows}
    assert len(keys) == len(rows) == 8
    assert {("vk_lsvd", "new_pair_1w"), ("yambda_5b", "new_pair_1w"),
            ("yambda_5b", "reactivate_2w")} <= keys
    (tmp_path / "user-tasks.json").write_bytes((SOURCE / "user-tasks.json").read_bytes() + b"\n")
    with pytest.raises(ValueError, match="未经核对"):
        benchmark.user_tasks(tmp_path, datasets)


@pytest.mark.parametrize("change", [
    {"task": "drop_50"}, {"dataset": "other"}, {"role": "已通过"}, {"weeks": True},
    {"weeks": 2}, {"version": 0}, {"positive": "<b>喜欢</b>"}, {"population": ""},
    {"auc": 0.9}, {"source": "private"}, {"task": "reactivate_2w", "weeks": 2},
])
def test_user_task_proposals_reject_ambiguity(tmp_path, monkeypatch, change):
    datasets = benchmark.catalog(SOURCE)["datasets"]
    rows = benchmark.user_tasks(SOURCE, datasets)
    rows[0].update(change)
    raw = pages.encode({"schema": 1, "tasks": rows})
    monkeypatch.setattr(benchmark, "TASKS_REVIEWED", pages.digest(raw))
    (tmp_path / "user-tasks.json").write_bytes(raw)
    with pytest.raises(ValueError):
        benchmark.user_tasks(tmp_path, datasets)
