"""04 §4。两个独立训练窗的短微调比较只平移时点，不能引用另一窗权重。"""
from copy import deepcopy
from pathlib import Path

import pytest

from launcher import research_link
from rsi import experience, research, schema

ROOT = Path(__file__).resolve().parents[1]
FIRST = ROOT / "recipes/transfer/next/finetune/research_next_freeze_epochs_lr3e-4.json"


@pytest.mark.parametrize("end", [11, 15])
def test_same_short_protocol_and_real_controls(end):
    study = research.window_replica(schema.read(FIRST)["study"], end)
    frozen = research_link.select(ROOT, schema.digest(study))
    plan = research.compile_plan(ROOT, study)
    assert plan["frozen"] == frozen
    assert study["data"]["split"] == "train" and study["data"]["available_at"] == [end + 4]
    assert study["seeds"] == [131, 137, 139] and len(plan["trials"]) == 54
    pair, nodes = plan["pair"], plan["nodes"]
    assert {v["anchor"] for v in nodes.values()} == {end}
    assert [k for k, v in pair.items() if v["pretrain"]["enabled"]] == ["candidate-drop_50"]
    matched = []
    for task, left, right, factor in experience.comparisons(study):
        if "initialization" not in factor:
            continue
        a, b = pair[left], pair[right]
        assert a["model"] == b["model"]
        assert b["finetune"] == dict(a["finetune"], initialization="random")
        assert not b["pretrain"]["enabled"] and not nodes[right]["parent"]
        assert (nodes[left]["parent"] or left) == "candidate-drop_50"
        matched.append((task, a["finetune"]["epochs"], a["finetune"]["freeze_epochs"]))
    assert sorted(matched) == sorted((t, e, f) for t in study["data"]["tasks"]
                                     for e, f in [(2, 2), (2, 1), (1, 1)])


def test_cannot_promote_a_different_window_or_seed_to_replica():
    doc = deepcopy(schema.read(FIRST)["study"])
    shifted = research.window_replica(doc, 15)
    shifted["seeds"][0] += 1
    with pytest.raises(schema.Blocked):
        research_link.select(ROOT, schema.digest(shifted))
    with pytest.raises(schema.Blocked):
        research.design(shifted)
