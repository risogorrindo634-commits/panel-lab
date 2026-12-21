"""04 §4。人工向量只检查诊断与提案生成，不进入看板、评测器或研究账本。"""
from pathlib import Path

import pytest

from rsi import pwm_pilot as pilot
from rsi.schema import Blocked, digest
from tools import next_review as check
from tools import system_monitor


CODE = Path(__file__).resolve().parents[1]


@pytest.fixture
def snapshot(monkeypatch, tmp_path):
    # 仅替换读档边界，配方绑定和原生展开仍执行实际代码。测试副本不写入公开目录。
    catalog = system_monitor.catalog(CODE / "doc" / "research")
    idx = next(i for i, row in enumerate(catalog["studies"]) if row["key"] == "yf")
    spec = catalog["studies"][idx]
    scores = {pilot.NEXT_MAIN: .75, pilot.RANDOM: .72, pilot.INITIALIZED: .70, pilot.FULL: .71}
    rows = [dict(arm=name, seed=seed, val_auc=score, val_ap=score-.3, state="settled",
                 receipt=digest([name, seed]), card_hours=1., expected_steps=1, parameters=1, peak_bytes=1)
            for name, score in {"joint_E": .76, "joint_J": .77, **scores}.items() for seed in (17, 29, 43)]
    spec["audit"] = system_monitor.audit(rows)
    run = dict(study=spec["study"], verified=True, stop=False, predictions=0, queries=0, rows=rows)
    batches = [None] * idx + [dict(progress=run)]
    monkeypatch.setattr(check.research_memory, "checked_windows", lambda *args: (catalog, batches))
    return run, spec, lambda **kw: check.review(CODE, tmp_path, "yf", **kw)


def test_path_identity_and_six_native_arms(snapshot):
    run, _, review = snapshot
    assert review()["proposal"] is None
    before = digest(run)
    result = review(prepare=True)
    assert result["version"] == "1.7" and result["scope"]["train_ends"] == [19]
    assert not any(result[k] for k in ("execution_authorized", "registrable", "promoted", "test_queries"))
    assert digest(run) == before
    for name, difference in zip(("random_recipe", "initialization", "auxiliary", "original"),
                                (-.03, -.02, .01, -.04), strict=True):
        for metric in ("val_auc", "val_ap"):
            assert result["paired"][name][metric]["per_seed"] == pytest.approx([difference] * 3)
    proposal = result["proposal"]
    assert proposal["trials"] == 27 and proposal["estimated_card_hours"] == 27
    assert not proposal["execution_authorized"] and not proposal["test_queries"]
    assert set(proposal["unchanged"]) == {"joint_E", "joint_J", pilot.NEXT_MAIN}
    assert set(proposal["grids"]) == {pilot.RANDOM, pilot.FULL, pilot.INITIALIZED}
    for name, grid in proposal["grids"].items():
        assert not grid["execution_authorized"] and not grid["registrable"]
        base, changed = grid["arms"].values()
        assert set(changed["changes"]) == {"finetune.lr"} and not base["changes"]
        assert base["effective"]["finetune"]["lr"] == .0001
        ft = changed["effective"]["finetune"]
        assert ft["lr"] == .002 and ft["freeze_epochs"] == 1
        assert ft["history_aux"] == (.1 if name == pilot.FULL else 0)
        assert ft["initialization"] == ("random" if name == pilot.RANDOM else "pretrained")


@pytest.mark.parametrize("arm", [pilot.RANDOM, pilot.FULL])
@pytest.mark.parametrize("metric", ["val_auc", "val_ap"])
def test_one_tie_cancels_rate_search(snapshot, arm, metric):
    run, spec, review = snapshot
    # 只让一个种子持平。均值仍落后，不得只看均值提出方案。
    def last(name):
        return next(r for r in run["rows"] if r["seed"] == 43 and r["arm"] == name)
    last(arm)[metric] = last(pilot.NEXT_MAIN)[metric]
    spec["audit"] = system_monitor.audit(run["rows"])
    result = review(prepare=True)
    assert not result["check_schedule"] and result["proposal"] is None


@pytest.mark.parametrize("bad", ["stop", "queries", "predictions", "partial", "stale", "score", "duplicate"])
def test_ineligible_batch_never_enters_review(snapshot, bad):
    run, spec, review = snapshot
    if bad == "partial":
        run["verified"] = False
    elif bad == "stale":
        run["study"] = digest(["相邻窗"])
    elif bad == "score":
        run["rows"][0]["val_auc"] += .01
    elif bad == "duplicate":
        run["rows"][-1] = run["rows"][-2]
        spec["audit"] = system_monitor.audit(run["rows"])
    else:
        run[bad] = 1
    with pytest.raises(Blocked):
        review(prepare=True)
