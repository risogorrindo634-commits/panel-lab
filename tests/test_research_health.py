"""07 §5.4。公开研究评测只登记已知依据。此组不读取运行材料、不执行训练。"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import pytest

from tools import research_pages as pages
from tools import research_records as records

CODE = Path(__file__).resolve().parents[1]
ROOT = CODE / "doc" / "research"


def _sources():
    specs = pages.health_catalog(pages._plans(pages.read(ROOT / "rounds.json")))
    return specs, pages.read(ROOT / "health-records.json")


def _test_local(monkeypatch, body):
    # 只为内存反例计算试验摘要，以便独立验证摘要内的字段规则。
    raw = body if isinstance(body, bytes) else pages.encode(body)
    monkeypatch.setattr(records, "DIGEST", hashlib.sha256(raw).hexdigest())
    return records.checked(raw, _sources()[0], pages.TOPIC_COUNT)


def test_all_published_notes_match_frozen_proposals():
    specs, raw = _sources()
    result = records.checked(raw, specs, pages.TOPIC_COUNT)
    by_key = {p["key"]: p for p in specs}
    assert result["policy"] == dict(window=5, share=.8, wins=0, findings=0)
    for item in result["records"]:
        draft = records.draft(CODE, by_key[item["key"]])
        assert {k: v for k, v in draft.items() if k != "note"} == {k: v for k, v in item.items() if k != "note"}
        assert draft["note"]["reviewed"] is False and draft["note"]["action"] is None
        assert not draft["note"]["test"] and draft["note"]["stop"] is None
        assert set(item["configs"]) == set(by_key[item["key"]]["arms"])
    assert set(by_key) >= {r["key"] for r in result["records"]} >= {"pilot", "volume", "refine", "weekpair"}
    # 04 §4。混合方向下暂停组合，不能将暂停的管理决策补写成全负反证。
    pair = next(r for r in result["records"] if r["key"] == "weekpair")
    assert pair["note"]["reviewed"] and pair["note"]["action"] == "pause"
    assert pair["note"]["previous"] == ["windows", "volume"]
    assert pair["note"]["test"] == [[pair["primary"], name] for name in
                                     ("pwm_volume_total", "pwm_delta1", "pwm_volume_level1")]


def test_draft_has_no_side_effects(capsys, monkeypatch):
    raw = _sources()[1]
    monkeypatch.setattr(sys, "argv", ["research_records", "--code", str(CODE), "--key", "weekpair"])
    records.main()
    row = json.loads(capsys.readouterr().out)
    assert row["primary"] == "pwm_volume_delta1" and row["contract"] == "1.6"
    assert row["working"] == "joint_J"
    assert row["note"]["method"] == "exploration"
    assert row["note"]["previous"] == []
    assert raw == _sources()[1]


def test_record_digest_before_json_and_duplicate_key(monkeypatch):
    specs, raw = _sources()
    with pytest.raises(ValueError, match="摘要"):
        records.checked(raw + b" ", specs, pages.TOPIC_COUNT)
    with pytest.raises(ValueError, match="字段重复"):
        _test_local(monkeypatch, b'{"schema":1,"schema":1}')


@pytest.mark.parametrize("change", [
    lambda root, r, n: root.update(raw_logs=[]),
    lambda root, r, n: r.update(receipt="private"),
    lambda root, r, n: n.update(predictions=[0.1]),
    lambda root, r, n: n.update(hypothesis="https://invalid.example/path"),
    lambda root, r, n: n.update(also=[r["topic"]]),
    lambda root, r, n: n.update(also=[1000]),
    lambda root, r, n: n.update(previous=[r["key"]]),
    lambda root, r, n: n.update(previous=["weekpair"]),
    lambda root, r, n: n.update(method="自由输入"),
    lambda root, r, n: n.update(test=[["joint_J", "joint_E"]]),
    lambda root, r, n: n.update(test=n["test"] * 2),
    lambda root, r, n: n.update(test=[[r["primary"], "not_an_arm"]]),
    lambda root, r, n: n.update(stop=dict(reference="joint_J", rule="all_below", within=True)),
    lambda root, r, n: n.update(stop=dict(reference="joint_J", rule="all_below", within=0)),
    lambda root, r, n: n.update(stop=dict(reference="joint_J", rule="free_text", within=2)),
    lambda root, r, n: n.update(reviewed=False, action="pause"),
    lambda root, r, n: n.update(action="自报成功"),
    lambda root, r, n: n.update(repeat={r["primary"]: dict(because="control", source="paths")}),
    lambda root, r, n: n.update(repeat={"joint_J": dict(because="retry", source="pilot")}),
    lambda root, r, n: n.update(repeat={"joint_J": dict(because="unchanged", source="paths")}),
    lambda root, r, n: n.update(repeat={"joint_J": dict(because="evidence", source="grouping")}),
    lambda root, r, n: r.update(primary="joint_E"),
    lambda root, r, n: r.update(contract="1.6"),
    lambda root, r, n: r.update(scope="another_dataset"),
    lambda root, r, n: r.update(topic=1),
    lambda root, r, n: r["configs"].pop("joint_J"),
    lambda root, r, n: r["configs"].update(joint_E="short"),
    lambda root, r, n: r.update(study="1"*64),
    lambda root, r, n: r.update(release="a"*40),
    lambda root, r, n: root["records"].append(r),
    lambda root, r, n: root["records"].reverse(),
    lambda root, r, n: root["policy"].update(window=False),
    lambda root, r, n: root["policy"].update(share=1.01),
    lambda root, r, n: root["policy"].update(wins=-1),
    lambda root, r, n: root["policy"].update(findings=6),
    lambda root, r, n: root["replications"].append(dict(source=r["key"], candidate=r["primary"],
                                                      reference="joint_J", factor="moe")),
    lambda root, r, n: root["replications"].append(dict(source=r["key"], candidate="joint_E",
                                                      reference="joint_J", factor="moe", verdict="通过")),
])
def test_unknown_inputs_may_not_enter_public_bundle(monkeypatch, change):
    obj = json.loads(_sources()[1])
    row = next(r for r in obj["records"] if r["key"] == "refine")
    change(obj, row, row["note"])
    with pytest.raises(ValueError, match="07 §5.4"):
        _test_local(monkeypatch, obj)


def test_old_directory_keeps_unmapped_study_and_new_thresholds(monkeypatch):
    obj = json.loads(_sources()[1])
    obj["records"] = obj["records"][:2]
    obj["policy"]["share"] = .65
    obj["policy"]["window"] = 7
    assert _test_local(monkeypatch, obj) == obj
    obj["records"] = []
    assert _test_local(monkeypatch, obj)["records"] == []


def test_bundled_assets_and_private_boundary():
    sources = {k: pages.read(ROOT / k) for k in pages.ASSETS}
    plans = pages._plans(pages.read(ROOT / "rounds.json"))
    pages._health_assets(ROOT, sources, plans)
    script = sources["viewer.js"].decode()
    assert set(sources) == set(pages.ASSETS)
    assert "/*__RESEARCH_HEALTH__*/" not in script
    assert "const healthCatalog=" in script and "function healthPage(" in script
    assert b".rh-methods" in sources["study.css"]
    # 科研效能归在「运行与效能」下，由页内切换条进入。早期健康度在「早期档案」里。
    assert "['research-health', '科研效能']" in script
    assert b"connect-src 'self'" in sources["index.html"]
    assert "const memoryLinks=" in script and "function memoryPage(" in script
    for name in ("health.js", "health-view.js", "memory-view.js"):
        source = (ROOT / name).read_text(encoding="utf-8")
        for blocked in ("fetch(", "XMLHttpRequest", "WebSocket", "sendBeacon", "localStorage", "sessionStorage",
                        "train_report.json", "access_log.json", "private_key", "eval(", "document.cookie"):
            assert blocked not in source
    with pytest.raises(ValueError, match="入口"):
        pages._health_assets(ROOT, sources, plans)

def test_next_not_present_returns_null_and_does_not_replace_handwritten_record(monkeypatch, capsys):
    original = _sources()[1]
    data = json.loads(original)
    monkeypatch.setattr(sys, "argv", ["research_records", "--code", str(CODE), "--next"])
    specs = _sources()[0]
    missing = next((p for p in specs if p["key"] not in {r["key"] for r in data["records"]}), None)
    if not missing:
        records.main()
        assert json.loads(capsys.readouterr().out) is None
    removed = data["records"].pop(0)
    data["records"].clear()
    body = pages.encode(data)
    read = pages.read
    monkeypatch.setattr(pages, "read", lambda p: body if p.name == "health-records.json" else read(p))
    monkeypatch.setattr(records, "DIGEST", pages.digest(body))
    records.main()
    draft = json.loads(capsys.readouterr().out)
    assert draft["key"] == removed["key"]
    assert not draft["note"]["reviewed"]
    assert not draft["note"]["test"]
    assert (ROOT / "health-records.json").read_bytes() == original
