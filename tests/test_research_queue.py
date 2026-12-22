"""07 §5.4。计划、已登记的实验与现场执行分别核验。"""
import copy
from datetime import datetime, timezone
import json
from pathlib import Path

import pytest

from tools import research_pages as pages
from orchestration import research_queue as queue
from tools import system_monitor as monitor

SOURCE = Path(__file__).resolve().parents[1] / "doc" / "research"


def _index():
    return monitor.catalog(SOURCE)


def _plan(source=SOURCE):
    return json.loads((source / "work-plan.json").read_bytes())


@pytest.mark.parametrize("scope, design, condition", [
    ("y1", "next_schedule", "paired"), ("y1", "next_rate", "paired"),
    ("yfirst", "next_rate", "backup"), ("y9", "next_rate", "parallel_question"),
    ("y3", "survival", "paired"), ("y4", "query", "after_query"),
    ("y4", "survival", "paired"), ("y9", "survival", "after_query"),
    ("yfirst", "next_supervised", "adapter"), ("yfirst", "query", "paired")])
def test_reject_crossed_followup_questions(tmp_path, monkeypatch, scope, design, condition):
    doc = _plan()
    doc["experiments"] = [dict(scope=scope, design=design, condition=condition)]
    raw = pages.encode(doc)
    (tmp_path / "work-plan.json").write_bytes(raw)
    monkeypatch.setattr(queue, "PLAN", pages.digest(raw))
    with pytest.raises(ValueError, match="实验项"):
        queue.catalog(tmp_path, _index())


def test_pending_has_no_execution_evidence():
    latest = dict(study=pages.REVIEWED, schema=1)
    result = queue.checklist(SOURCE, latest, 4102444000)
    assert result["action"] == "refresh" and result["snapshot"] is None
    assert len(result["pending"]) == len(_plan()["experiments"])
    assert set(result["review_due"]) == {r["work"] for r in result["engineering"]}
    assert all("started" not in row and "queued" not in row for row in result["pending"])
    with pytest.raises(ValueError, match="历史"):
        queue.checklist(SOURCE, dict(latest, study="unknown"), 0)
    with pytest.raises(ValueError):
        queue.checklist(SOURCE, dict(latest, system={"batches": []}), 0)


@pytest.mark.parametrize("case", ["extra", "key", "repeated", "wrong", "link", "timestamp", "stage", "order"])
def test_deny_unknown_fields_even_with_new_digest(tmp_path, case, monkeypatch):
    data = _plan()
    # 07 §5.4。已完成的研究会移出当前待办。这里固定合法的未结计划再逐项破坏。
    data["experiments"] = [dict(scope="yfirst", design="next_full", condition="transfer", version="1.9")]
    data["engineering"] = [dict(work="next_pretrain", state="checking", needs="prior_transfer",
                                since=data["reviewed"])]
    row = data["experiments"][0]
    if case == "extra":
        row["started"] = 8
    elif case == "key":
        data["identity"] = "非公开"
    elif case == "repeated":
        data["experiments"].append(row)
    elif case == "wrong":
        row["scope"] = "unknown"
    elif case == "link":
        data["engineering"][0]["needs"] = "<script>"
    elif case == "timestamp":
        data["engineering"][0]["since"] = "2099-01-01T00:00:00Z"
    elif case == "order":
        data["engineering"].append(data["engineering"][0])
    else:
        data["engineering"][0]["state"] = "verified"
    raw = pages.encode(data)
    (tmp_path / "work-plan.json").write_bytes(raw)
    with pytest.raises(ValueError, match="摘要"):
        queue.catalog(tmp_path, _index())
    monkeypatch.setattr(queue, "PLAN", pages.digest(raw))
    with pytest.raises(ValueError):
        queue.catalog(tmp_path, _index())


def test_compaction_does_not_remove_unconfirmed_or_cross_scope(tmp_path, monkeypatch):
    data = _plan()
    # 00 §7。固定这条历史研究原始版本，后续工作清单可独立升版。
    data["version"] = "1.6"
    data["experiments"] = [dict(scope=scope, design="weekalign", condition="paired") for scope in ("y9", "v1")]
    raw = pages.encode(data)
    (tmp_path / "work-plan.json").write_bytes(raw)
    monkeypatch.setattr(queue, "PLAN", pages.digest(raw))
    catalog = copy.deepcopy(_index())
    row = next(s for s in catalog["studies"] if s["key"] == "y9p")
    row["audit"] = None
    monkeypatch.setattr(monitor, "catalog", lambda _: catalog)
    assert queue.compact(tmp_path) == data
    row["audit"] = "1" * 64
    shorter = queue.compact(tmp_path)
    assert shorter["experiments"] == data["experiments"][1:]
    assert shorter["engineering"] == data["engineering"]
    assert _plan(tmp_path) == data
    row["version"] = "1.5"
    assert queue.compact(tmp_path) == data
    row["version"] = data["version"]
    catalog["studies"].append(row)
    with pytest.raises(ValueError, match="多批"):
        queue.compact(tmp_path)


def test_read_latest_checks_real_structure_and_refresh(monkeypatch):
    from test_system_monitor import _case
    payload, _, _, runs = _case()
    latest = dict(schema=1, study=pages.REVIEWED, system=payload, pilot=runs[0], bridge=runs[1],
                  grouping=runs[2], followups=runs[3:])
    date = payload["batches"][0]["progress"]["date"]
    clock = datetime.strptime(date, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp()
    original = copy.deepcopy(latest)
    result = queue.checklist(SOURCE, latest, clock)
    assert result["action"] == "watch_and_prepare" and result["snapshot"]["counts"]["started"] == 16
    assert result["snapshot"]["counts"]["queued"] == 8
    assert queue.checklist(SOURCE, latest, clock+601)["action"] == "refresh"
    assert latest == original
    payload["digest"] = "0" * 64
    with pytest.raises(ValueError):
        queue.checklist(SOURCE, latest, clock)


@pytest.mark.parametrize("bad", ["scope", "condition", "dependency"])
def test_next_full_plan_is_not_supervised_execution(tmp_path, monkeypatch, bad):
    doc = _plan()
    doc["experiments"] = [dict(scope="y1", design="next_full", condition="transfer")]
    doc["engineering"] = [dict(since=doc["reviewed"], state="checking",
                               needs="service_verification", work="next_pretrain")]
    path = tmp_path / "work-plan.json"
    old = dict(design="next_supervised", prep=0, version=doc["version"], task=doc["task"], audit="1"*64)
    defs = dict(preparations=[["yambda_5b", "single", [19]]], studies=[old])

    def accept():
        raw = pages.encode(doc)
        path.write_bytes(raw)
        monkeypatch.setattr(queue, "PLAN", pages.digest(raw))
        return queue.catalog(tmp_path, defs)

    assert accept()["experiments"][0]["index"] is None
    defs["studies"].append(dict(old, design="next_full", audit=None))
    assert accept()["experiments"][0]["index"] == 1
    assert queue.remaining(accept(), {0})["experiments"] == doc["experiments"]
    if bad == "dependency":
        doc["engineering"] = []
    else:
        doc["experiments"][0][bad] = "y9" if bad == "scope" else "adapter"
    with pytest.raises(ValueError):
        accept()

def test_plan_uses_the_version_of_each_open_experiment(tmp_path, monkeypatch):
    doc = _plan()
    row = dict(design="next_full", scope="y1", condition="transfer", version="1.7")
    doc["experiments"] = [row]
    doc["engineering"] = [dict(since=doc["reviewed"], state="checking",
                               needs="stage_feedback", work="next_pretrain")]
    batch = dict(design="next_full", prep=0, version="1.6", task=doc["task"], audit="1"*64)
    definitions = dict(preparations=[["yambda_5b", "single", [19]]], studies=[batch])
    monkeypatch.setattr(monitor, "catalog", lambda _: definitions)

    def remaining():
        raw = pages.encode(doc)
        (tmp_path / "work-plan.json").write_bytes(raw)
        monkeypatch.setattr(queue, "PLAN", pages.digest(raw))
        return queue.compact(tmp_path)["experiments"]

    assert remaining() == [row]
    batch["version"] = "1.7"
    assert remaining() == []
    row["version"] = "1.8"
    assert remaining() == [row]
    batch["version"] = "1.8"
    assert remaining() == []
    row["version"] = "1.9"
    assert remaining() == [row]
    batch["version"] = "1.9"
    assert remaining() == []
    row["version"] = "99.0"
    with pytest.raises(ValueError, match="版本"):
        remaining()


def test_prior_plan_needs_a_separate_verified_batch(tmp_path, monkeypatch):
    doc = _plan()
    doc.update(version="1.8", experiments=[dict(design="next_full", scope="yprior", condition="transfer")],
               engineering=[dict(work="next_pretrain", state="checking", needs="prior_transfer",
                                 since=doc["reviewed"])])
    last = dict(version="1.7", task=doc["task"], design="next_full", prep=0, audit="e"*64)
    specs = dict(preparations=[["yambda_5b", "single", [19]], ["yambda_5b", "prior", [15]]],
                 studies=[last])
    monkeypatch.setattr(monitor, "catalog", lambda _: specs)

    def pending():
        body = pages.encode(doc)
        (tmp_path/"work-plan.json").write_bytes(body)
        monkeypatch.setattr(queue, "PLAN", pages.digest(body))
        return queue.compact(tmp_path)["experiments"]

    assert pending() == doc["experiments"]
    prior = dict(last, version="1.8", prep=1, audit=None)
    specs["studies"].append(prior)
    assert pending() == doc["experiments"]
    prior["audit"] = "d"*64
    assert not pending()
    specs["preparations"][1][1] = "capacity"
    assert pending() == doc["experiments"]
    doc["engineering"][0]["needs"] = "stage_feedback"
    with pytest.raises(ValueError, match="前窗"):
        pending()
    doc["engineering"][0]["needs"] = "prior_transfer"
    doc["experiments"][0]["design"] = "weekalign"
    doc["experiments"][0]["condition"] = "paired"
    with pytest.raises(ValueError, match="实验项"):
        pending()


def test_first_cannot_be_checked_off_by_earlier_studies(tmp_path, monkeypatch):
    doc = _plan()
    item = dict(design="next_full", scope="yfirst", condition="transfer", version="1.9")
    doc["experiments"] = [item]
    doc["engineering"] = [dict(work="next_pretrain", state="checking", needs="prior_transfer",
                               since=doc["reviewed"])]
    raw = pages.encode(doc)
    (tmp_path / "work-plan.json").write_bytes(raw)
    monkeypatch.setattr(queue, "PLAN", pages.digest(raw))
    base = dict(version="1.9", task=doc["task"], design="next_full", prep=0, audit="e"*64)
    definitions = dict(preparations=[["yambda_5b", "prior", [15]], ["yambda_5b", "first", [11]]],
                       studies=[base, dict(base, prep=1, audit=None)])
    monkeypatch.setattr(monitor, "catalog", lambda _: definitions)
    assert queue.compact(tmp_path)["experiments"] == [item]
    definitions["studies"][1]["audit"] = "f"*64
    assert queue.compact(tmp_path)["experiments"] == []
    definitions["preparations"][1][1] = "prior"
    assert queue.compact(tmp_path)["experiments"] == [item]


def test_rate_requires_own_receipt_and_handoff(tmp_path, monkeypatch):
    """04 §4。原问题已经核验不能代结同窗微调干预。"""
    doc, definitions = _plan(), _index()
    doc["experiments"] = [dict(scope="yfirst", design="next_rate", condition="paired", version="1.9")]
    doc["engineering"] = [dict(work="next_schedule", state="checking", needs="paired_rate",
                               since=doc["reviewed"])]

    def check():
        raw = pages.encode(doc)
        (tmp_path / "work-plan.json").write_bytes(raw)
        monkeypatch.setattr(queue, "PLAN", pages.digest(raw))
        return queue.catalog(tmp_path, definitions)

    plan = check()
    row, = plan["experiments"]
    actual = definitions["studies"][row["index"]]
    assert actual["key"] == "y11lr" and actual["paired_with"] == "y11"
    original = next(i for i, s in enumerate(definitions["studies"]) if s["key"] == "y11")
    assert queue.remaining(plan, {original})["experiments"] == doc["experiments"]
    assert not queue.remaining(plan, {row["index"]})["experiments"]
    doc["engineering"] = []
    with pytest.raises(ValueError, match="独立交接"):
        check()
