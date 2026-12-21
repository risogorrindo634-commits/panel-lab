"""03 §5.1、04 §4。搜索、已登记单因素、签名反馈与原生配置隔离。"""
from copy import deepcopy
import json

import pytest

from rsi import cli, guard, native, plan, schema
from rsi.dag_ledger import Journal, totals
from test_m9_round import POLICY, checkout


ROOT = guard.SOURCE / "doc" / "algorithms" / "recipes"


@pytest.mark.parametrize("path", sorted(ROOT.glob("*.json")), ids=lambda p: p.stem)
def test_native_validation(path):
    data = schema.read(path)
    schema.recipe(data)
    with pytest.raises(schema.Blocked):
        schema.legacy_recipe(data)
    for bad in (dict(data, train={}), dict(data, algorithm=dict(name="bad", version=1)),
                dict(data, finetune=dict(unsafe_read=True))):
        with pytest.raises(schema.Blocked):
            schema.recipe(bad)


@pytest.mark.parametrize("name,count", [("next", 24), ("baseline", 16), ("next_huber", 12),
                                        ("last_pool", 4), ("focal_loss", 4), ("combined", 4)])
def test_matrix(name, count):
    recipe = schema.read(ROOT / (name + ".json"))
    space = schema.read(ROOT / "search" / (name + ".json"))
    doc = native.grid(guard.SOURCE, "churn", recipe, space)
    assert len(doc["arms"]) == count and not doc["execution_authorized"] and not doc["registrable"]
    runtime = guard.Runtime(guard.SOURCE, None, None, {"status": "development"}, doc["source"], "test", None)
    route = next(route for route, base in native.ROUTES.items() if base == name)
    card, candidate, control, info = native.propose(runtime, schema.read(POLICY), [], route)
    assert control == recipe and info["algorithm"] == recipe["algorithm"]
    assert list(candidate["ablation"]["changes"]) == [info["factor"]]
    assert all(schema.digest(arm["effective"]) == key for key, arm in doc["arms"].items())
    for bad in (dict(space, base_sha256="wrong"), dict(space, axes=space["axes"] * 2),
                dict(space, axes=[["model.unknown", [1, 2]]]), dict(space, axes=[["finetune.lr", [.0001, -1]]])):
        with pytest.raises(schema.Blocked):
            native.grid(guard.SOURCE, "churn", recipe, bad)


def test_matched_stages():
    base = schema.read(ROOT / "next.json")
    space = schema.read(ROOT / "search/matched.json")
    doc = native.grid(guard.SOURCE, "churn", base, space)
    assert len(doc["arms"]) == 2
    runtime = guard.Runtime(guard.SOURCE, None, None, {"status": "development"}, doc["source"], "test", None)
    policy = schema.read(POLICY)
    data = native.propose(runtime, policy, [], "native-matched")
    card, candidate, control, info = data
    plan.validate(card, candidate, control, policy, native_inputs=data)
    assert control == base and candidate["pretrain"] == {"enabled": False}
    assert candidate["finetune"] == dict(base["finetune"], initialization="random")
    assert set(info["changes"]) == set(space["matched_factors"])
    from rsi.views import note
    receipt = dict(card_id=card["card_id"], lineage_id=card["lineage_id"], question_id="q",
                   sha256="0" * 64, written_at="2026-12-21", factor=card["factor"], code="TIMEOUT")
    rows = [dict(event="plan", card_id=card["card_id"], manifest=dict(native=info))]
    draft = note(guard.SOURCE, rows, receipt).decode()
    assert "匹配的随机初始化" in draft and "只改变" not in draft
    for bad in (dict(space, matched_factors=[]), dict(space, matched_factors=["pretrain.enabled"]),
                dict(space, axes=space["axes"] + [["finetune.epochs", [2, 5]]])):
        with pytest.raises(schema.Blocked):
            native.grid(guard.SOURCE, "churn", base, bad)


def test_feedback_and_scope(tmp_path):
    system = guard.Runtime(guard.SOURCE, tmp_path, tmp_path, {"status": "development"},
                           guard.code_digest(guard.SOURCE), "test", None)
    policy = schema.read(POLICY)
    first = native.propose(system, policy, [], "native")
    card, chosen, base, info = first
    assert info["factor"] == "pretrain.objective"
    plan.validate(card, chosen, base, policy, native_inputs=first)
    with pytest.raises(schema.Blocked):
        plan.validate(card, chosen, base, policy)
    with pytest.raises(schema.Blocked):
        plan.validate(card, dict(chosen, model={}), base, policy, native_inputs=first)
    for patch in (dict(mode="autonomous"), dict(scope="development"), dict(backend="npu")):
        with pytest.raises(schema.Blocked):
            native.propose(system, dict(policy, **patch), [], "native")
    common = dict(card_id=card["card_id"], lineage_id=card["lineage_id"], round_id=policy["round_id"])
    for verdict, expected in (("通过", info["candidate"]), ("证据不足", info["reference"])):
        rows = [dict(event="plan", manifest=dict(native=info, factor=card["factor"]), question_sha256="q", **common)]
        rows += [dict(event="comparison", signed=True, question_sha256="q", panel=p,
                      judgement=dict(verdict=verdict), **common) for p in policy["judge_anchors"]]
        rows.append(dict(event="receipt", factor=card["factor"], code="DONE", registrable=False,
                         promoted=False, feedback=[verdict] * 2, **common))
        second = native.propose(system, policy, rows, "native")
        assert second[0]["parent_card_ids"] == [card["card_id"]]
        assert second[3]["reference"] == expected and len(second[3]["changes"]) == 1
        for i, edit in ((1, {"signed": False}), (2, {"question_sha256": "old"}),
                        (-1, {"feedback": []}), (-1, {"promoted": True}), (-1, {"code": "TIMEOUT"})):
            bad = deepcopy(rows)
            bad[i].update(edit)
            with pytest.raises(schema.Blocked):
                native.propose(system, policy, bad, "native")


def test_native_drill(checkout, capsys):
    pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    base = checkout.parent / "native"
    assert cli.main(["drill", "--code-root", str(checkout), "--base", str(base),
                     "--route", "native-baseline", "--steps", "1"]) == 0
    summary = json.loads(capsys.readouterr().out)["round"]
    runtime = guard.start(checkout, base / "work", base / "records")
    policy = schema.read(POLICY)
    rows = Journal(runtime, policy).snapshot()
    assert summary["counts"] == totals(rows)
    assert totals(rows)["launched_trials"] == 6 and totals(rows)["queries"] == 2
    assert len(list(runtime.work.rglob("predict_report.json"))) == 12
    assert all(r["signed"] for r in rows if r["event"] == "comparison")
    frozen, = [r for r in rows if r["event"] == "plan"]
    receipt, = [r for r in rows if r["event"] == "receipt"]
    assert receipt["code"] == "DONE" and not receipt["registrable"] and not receipt["promoted"]
    assert frozen["manifest"]["native"]["factor"] == "finetune.objective"
    plan.verify(runtime, policy, frozen)
    path = checkout / "doc/algorithms/recipes/search/baseline.json"
    original = schema.read(path)
    original["axes"].reverse()
    path.write_bytes(schema.canonical(original))
    with pytest.raises(schema.Blocked):
        plan.verify(runtime, policy, frozen)
    # 03 §5.1。宿主自己的原版搜索轴仍在，受检检出缺失时也不能用它兜底。
    path.unlink()
    with pytest.raises(schema.Blocked, match="不是普通文件"):
        plan.verify(runtime, policy, frozen)
