"""04 §4、07 §5.4。历史回传导入统一登记：逐位搬运、归并口径和拒绝条件。"""
from copy import deepcopy
import json
from pathlib import Path

import pytest

from rsi import registry, registry_import as history
from rsi.schema import Blocked, digest, read

ROOT = Path(__file__).resolve().parents[1]
RUNS = json.loads((ROOT/"tests/fixtures/registry/public_runs.json").read_text(encoding="utf-8"))["runs"]
TREES = read(ROOT/history.HISTORY)["trees"]
KNOWN = history.studies(ROOT)
AT = "2026-12-25T08:00:00+00:00"


def feed(runs=RUNS, excluded=()):
    return dict(schema="research-feed-v1", at=1798111093, waiting=0, excluded=list(excluded), runs=deepcopy(list(runs)))


def build(source=None, trees=TREES):
    return history.build(source or feed(), KNOWN, trees, at=AT)


def repeated(**change):
    """同一研究的另一批回传。"""
    twin = dict(deepcopy(RUNS[-1]), batch=64, evidence="f"*64, date="2026-12-24T07:16:36Z")
    twin.update(change)
    return feed([*RUNS, twin])


def test_readings_are_carried_bit_for_bit():
    book = build()
    batch = {k: x["batch"] for k, x in book.records["execution"].items()}
    got = [[batch[c["candidate"]["execution"]], c["task"], c["candidate"]["arm"], c["control"]["arm"], c["auc"], c["ap"]]
           for c in book.records["comparison"].values() if c["reference"] != "tree"]
    want = [[r["batch"], f["task"], f["left"], f["right"], *({k: f[m][k] for k in ("mean", "deltas")} for m in ("auc", "ap"))]
            for r in RUNS for f in r["findings"]]
    assert got == want


def test_windows_and_seeds_share_one_question():
    book = build()
    assert len(book.records["question"]) == 1
    assert [d["anchor"] for d in book.records["design"].values() if d["role"] == "network"] == [r["anchor"] for r in RUNS]
    assert {x["batch"] for x in book.records["execution"].values()} == {53, 55, 61, 58, 59}


def test_topic_ignores_wording_but_not_values():
    study = KNOWN[RUNS[0]["study"]]
    reworded = deepcopy(study)
    reworded["question"]["hypothesis"] = "换一种说法"
    changed = deepcopy(study)
    changed["recipe"]["finetune"]["freeze_epochs"] = 9
    assert history.topic(reworded) == history.topic(study) != history.topic(changed)


def test_unknown_identity_is_listed_not_guessed():
    runs = build().records["execution"].values()
    assert all(x["missing"][:3] == list(registry.IDENTITY) and x["rerun"] is None for x in runs)
    assert {x["batch"] for x in runs if x["evidence"] is None} == {58, 59}


def test_same_study_is_one_design_with_two_executions():
    book = build(repeated())
    twins = [x for x in book.records["execution"].values() if x["batch"] in (61, 64)]
    assert len({x["design"] for x in twins}) == 1
    [repeat] = history.gaps(book)["unexplained_repeats"]
    assert repeat["batches"] == [61, 64] and repeat["identical"]


def test_repeat_with_other_readings_is_reported():
    source = repeated()
    effect = source["runs"][-1]["findings"][0]["auc"]
    effect["deltas"] = [x+0.001 for x in effect["deltas"]]
    effect["mean"] = sum(effect["deltas"])/len(effect["deltas"])
    assert not history.gaps(build(source))["unexplained_repeats"][0]["identical"]


def test_excluded_run_does_not_support_goals():
    book = build(feed(excluded=[RUNS[0]["evidence"]]))
    execution = next(k for k, x in book.records["execution"].items() if x["batch"] == 53)
    assert not any(book.usable(k) for k, c in book.records["comparison"].items() if c["candidate"]["execution"] == execution)


@pytest.mark.parametrize("change", [dict(study="0"*64), dict(seeds=[1, 2, 3]), dict(anchor=12), dict(factor="finetune.lr")])
def test_run_must_match_its_study(change):
    with pytest.raises(Blocked):
        build(repeated(**change))


def test_tree_needs_its_network_run():
    with pytest.raises(Blocked, match="找不到对应的网络批次"):
        build(feed(RUNS[1:]))


def test_quotes_exist_in_source():
    registry.check_quotes(build(), ROOT)


def test_studies_reject_tampered_recipe(tmp_path):
    path = next(p for p in (ROOT/"recipes").rglob("research_next_freeze_epochs_lr3e-4.json"))
    doc = read(path)
    doc["study"]["seeds"] = [1, 2, 3]
    target = tmp_path/path.relative_to(ROOT)
    target.parent.mkdir(parents=True)
    target.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(Blocked, match="摘要不符"):
        history.studies(tmp_path)


def test_starting_recipe_is_visible_and_checked_before_first_return(tmp_path):
    path = tmp_path/"recipes"/"next_transfer.json"
    path.parent.mkdir()
    doc = read(ROOT/"recipes"/path.name)
    path.write_text(json.dumps(doc), encoding="utf-8")
    assert history.studies(tmp_path) == {doc["study_sha256"]: doc["study"]}
    doc["study"]["seeds"] = [1]
    path.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(Blocked, match="摘要不符"):
        history.studies(tmp_path)
    path.write_text(json.dumps({"seed": 1}), encoding="utf-8")
    with pytest.raises(Blocked, match="摘要不符"):
        history.studies(tmp_path)
    path.write_bytes((ROOT/"tests/fixtures/legacy/recipes/next_transfer.json").read_bytes())
    assert history.studies(tmp_path) == {}


def test_command_writes_once_and_reproducibly(tmp_path, capsys):
    latest = tmp_path/"latest.json"
    latest.write_text(json.dumps(dict(research=feed())), encoding="utf-8")
    for name in ("a", "b"):
        history.main(["--latest", str(latest), "--code", str(ROOT), "--out", str(tmp_path/name)])
    pages = [[p.read_bytes() for p in sorted((tmp_path/n).iterdir())] for n in ("a", "b")]
    assert pages[0] == pages[1] and len(pages[0]) == len(registry.load(tmp_path/"a").rows)
    with pytest.raises(SystemExit):
        history.main(["--latest", str(latest), "--code", str(ROOT), "--out", str(tmp_path/"a")])
    assert "只导入一次" in capsys.readouterr().err
