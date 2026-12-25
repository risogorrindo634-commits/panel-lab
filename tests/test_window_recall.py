"""04 §4、07 §5.4。人工反馈只测试同范围检索，不写入研究档案。"""
import json
from pathlib import Path

import pytest

from rsi.schema import TARGET_CONTRACT_SET, digest
from tools import research_memory as archive
from tools import research_pages as pages
from tools import system_monitor as monitor
from tools import window_recall as lookup


CODE = Path(__file__).resolve().parents[1]
SCOPE = dict(route="pwm-public-v1", dataset="yambda_5b", task="drop_50", train_ends=list(range(11, 20)),
             evidence_sha256="a" * 64, inputs_sha256="b" * 64)


def _plan(name, scope=SCOPE):
    return lookup._proposal(CODE, scope, name)


def _setup(*names):
    batches, studies = [], []
    for number, name in enumerate(names):
        plan = _plan(name)
        main = plan["goal"]["primary"]
        rows = []
        for arm in plan["pair"]:
            for i, seed in enumerate(pages.SEEDS):
                rows.append(dict(arm=arm, seed=seed, state="settled", card_hours=0.2, exit_code=0,
                                 val_auc=[0.3, 0.4, 0.5][i] if arm == main else 0.4,
                                 val_ap=0.6 if arm == main else 0.4, expected_steps=123,
                                 parameters=107, peak_bytes=100, receipt=digest([number, arm, seed])))
        key = "case" + str(number)
        studies.append(dict(key=key, prep=0, design=name, study=digest(key), proposal=digest(plan),
                            version=TARGET_CONTRACT_SET, task="drop_50", primary=main, audit=monitor.audit(rows)))
        run = dict(date="2026-12-20T12:25:00Z", study=digest(key), queries=0, predictions=0, stop=False,
                   verified=True, rows=rows)
        batches.append(dict(progress=run))
    catalog = dict(preparations=[["yambda_5b", "dense", SCOPE["train_ends"]]], studies=studies)
    return catalog, batches


def test_replay_preserves_order_ties_and_disagreement_but_never_future():
    catalog, batches = _setup("weekpair", "rhythm", "cadence", "projection")
    result = lookup._history(CODE, SCOPE, _plan("cadence"), catalog, batches)
    assert [r["key"] for r in result["history"]] == ["case0", "case1"]
    row = result["history"][0]
    assert "pwm_volume_total" in row["shared_arms"]
    assert {"joint_E", "joint_J"}.isdisjoint(row["shared_arms"])
    assert [row["primary"], "joint_E", "-0+", "+++"] in row["pairs"]
    assert row["evidence"] == catalog["studies"][0]["audit"]
    assert not result["training_authorized"] and not result["registrable"]
    # 回看结果不随本轮或下一轮的优劣改变。
    assert result == lookup._history(CODE, SCOPE, _plan("cadence"), catalog, batches[:2])
    assert not lookup._history(CODE, SCOPE, _plan("weekpair"), catalog, batches)["history"]
    for key in ("receipt", "val_auc", "val_ap", "card_hours", "inputs_sha256", "evidence_sha256"):
        assert key not in json.dumps(result)


@pytest.mark.parametrize("field", ["inputs_sha256", "evidence_sha256"])
def test_digest_mismatch_on_unchanged_week_numbers(field):
    catalog, batches = _setup("cadence")
    scope = dict(SCOPE, **{field: "c"*64})
    result = lookup._history(CODE, scope, _plan("survival", scope), catalog, batches)
    assert not result["history"]
    assert result["unavailable"] == [["case0", "proposal_mismatch"]]


def test_unknown_and_incompatible_are_not_negative_results():
    catalog, batches = _setup("weekpair", "rhythm", "cadence", "projection", "analog")
    catalog["preparations"].extend([["vk_lsvd", "dense", SCOPE["train_ends"]],
                                    ["yambda_5b", "recent", [17, 18, 19]]])
    one, two, three, four, _ = catalog["studies"]
    one["prep"], two["prep"] = 1, 2
    three["version"], four["task"] = "1.5", "other"
    batches[-1]["progress"].update(verified=False, stop=True)
    result = lookup._history(CODE, SCOPE, _plan("survival"), catalog, batches)
    assert not result["history"] and result["unavailable"] == [["case4", "unverified"]]


def test_cost_only_excluded_even_at_same_anchor():
    catalog, batches = _setup("weekpair")
    catalog["preparations"] = [["vk_lsvd", "capacity", [20]]]
    entry, = catalog["studies"]
    scope = dict(SCOPE, dataset="vk_lsvd", train_ends=[20])
    entry.update(memory=None, proposal=digest(_plan("weekpair", scope)))
    result = lookup._history(CODE, scope, _plan("boundary", scope), catalog, batches)
    assert result["history"] == result["unavailable"] == []


@pytest.mark.parametrize("what", ["score", "study", "arm", "label", "private", "seed", "steps"])
def test_wrong_evidence_or_mapping_fails_closed(what):
    catalog, batches = _setup("cadence")
    run = batches[0]["progress"]
    first = run["rows"][0]
    if what == "score":
        first["val_auc"] += 0.015
    elif what == "study":
        run["study"] = "0"*64
    elif what == "arm":
        catalog["studies"][0]["primary"] = "joint_E"
    elif what == "label":
        run["queries"] = 1
    elif what == "private":
        first["user_id"] = 100
    elif what == "seed":
        first["seed"] = run["rows"][1]["seed"]
    else:
        first["expected_steps"] += 1
    if what != "score":
        catalog["studies"][0]["audit"] = monitor.audit(run["rows"])
    with pytest.raises(ValueError):
        lookup._history(CODE, SCOPE, _plan("survival"), catalog, batches)


def test_legacy_snapshot_and_public_schema(tmp_path, capsys):
    formal = dict(date="2026-01-01T00:00:00+00:00", comparisons=0, queries=0, finish=False,
                  verified=False, stop=False, done=0, cost=0, steps=[], pending=None, evidence=[])
    packet = dict(schema=1, shell="1"*16, study=pages.REVIEWED, formal=formal)
    public, context = tmp_path / "old.json", tmp_path / "scope.json"
    public.write_bytes(pages.encode(packet))
    context.write_bytes(pages.encode(SCOPE))
    call = ["--code", str(CODE), "--publication", str(public), "--scope", str(context), "--design", "survival",
            "--proposal-sha256", digest(_plan("survival"))]
    lookup.main(call)
    brief = json.loads(capsys.readouterr().out)
    assert brief["history"] == brief["unavailable"] == []
    assert archive.extract(CODE / "doc" / "research", public) == []
    for extra in ({"raw": {}}, {"system": {"schema": 1, "batches": []}}):
        public.write_bytes(pages.encode(dict(packet, **extra)))
        with pytest.raises(ValueError):
            lookup.main(call)
    public.write_bytes(pages.encode(packet))
    context.write_text('{"task":"drop_50","task":"drop_50"}')
    with pytest.raises(ValueError):
        lookup.main(call)


def test_no_default_substitution_or_unbound_input(tmp_path):
    missing = tmp_path / "unopened"
    sha = digest(_plan("survival"))
    with pytest.raises(ValueError, match="未找到"):
        lookup.recall(CODE, missing, SCOPE, "not_a_recipe", sha)
    for changes in (dict(inputs_sha256="c"*64), dict(task="other"), dict(raw=True),
                    dict(train_ends=[15, 11]), dict(train_ends=[11, 11]), dict(route="legacy")):
        with pytest.raises(ValueError):
            lookup.recall(CODE, missing, dict(SCOPE, **changes), "survival", sha)
    with pytest.raises(ValueError, match="目标提案摘要"):
        lookup.recall(CODE, missing, SCOPE, "query", sha)


def test_training_protocol_change_blocks_all_old_pairs():
    catalog, batches = _setup("cadence")
    target = _plan("survival")
    for cfg in target["pair"].values():
        cfg["train"]["epochs"] = 8
    brief = lookup._history(CODE, SCOPE, target, catalog, batches)
    assert not brief["history"]
    assert brief["unavailable"] == [["case0", "protocol_mismatch"]]


def test_active_batch_does_not_supply_even_a_partial_pair():
    catalog, batches = _setup("cadence")
    catalog["studies"][0]["audit"] = None
    batches[0]["progress"]["verified"] = False
    result = lookup._history(CODE, SCOPE, _plan("query"), catalog, batches)
    assert not result["history"] and result["unavailable"] == [["case0", "unverified"]]


def test_recall_versions_are_separate_even_with_identical_windows():
    catalog, batches = _setup("weekpair", "rhythm", "cadence")
    catalog["studies"][0]["version"] = "1.6"
    target = _plan("cadence")
    now = lookup._history(CODE, SCOPE, target, catalog, batches)
    old = lookup._history(CODE, SCOPE, target, catalog, batches, version="1.6")
    assert [r["key"] for r in now["history"]] == ["case1"]
    assert [r["key"] for r in old["history"]] == ["case0"]
    assert not now["unavailable"] and not old["unavailable"]
    prior = lookup._history(CODE, SCOPE, target, catalog, batches, version="1.7")
    assert not prior["history"] and not prior["unavailable"]
    previous = lookup._history(CODE, SCOPE, target, catalog, batches, version="1.8")
    assert not previous["history"] and not previous["unavailable"]
    older = lookup._history(CODE, SCOPE, target, catalog, batches, version="1.9")
    assert not older["history"] and not older["unavailable"]
    previous = lookup._history(CODE, SCOPE, target, catalog, batches, version="1.10")
    assert not previous["history"] and not previous["unavailable"]
    assert lookup._history(CODE, SCOPE, target, catalog, batches, version="1.11") == now
    with pytest.raises(ValueError, match="版本"):
        lookup._history(CODE, SCOPE, target, catalog, batches, version="99.0")


def test_no_outcome_is_recalled_when_the_execution_is_excluded(monkeypatch):
    """04 §4。结算记录存在不代表训练结果能成为下一次提案依据。"""
    catalog, batches = _setup("rhythm", "cadence")
    first = catalog["studies"][0]
    for with_flag in (True, False):
        if with_flag:
            first["exclusion"] = "cutoff_and_device"
        else:
            del first["exclusion"]
            monkeypatch.setitem(lookup.monitor.EXCLUSIONS, first["study"], "cutoff_and_device")
        brief = lookup._history(CODE, SCOPE, _plan("cadence"), catalog, batches)
        assert not brief["history"] and brief["unavailable"] == [["case0", "excluded"]]
