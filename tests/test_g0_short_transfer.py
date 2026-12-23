"""04 §4。两个独立训练窗的短微调比较只平移时点，不能引用另一窗权重。"""
from copy import deepcopy
from pathlib import Path

import pytest

from launcher import research_link, transfer_jobs
from panel_io import taste
from rsi import development, experience, research, schema

ROOT = Path(__file__).resolve().parents[1]
FIRST = ROOT / "recipes/transfer/next/finetune/research_next_freeze_epochs_lr3e-4.json"


@pytest.mark.parametrize("end", [11, 15])
def test_same_short_protocol_and_real_controls(end):
    study = research.window_replica(schema.read(FIRST)["study"], end)
    frozen = research_link.select(ROOT, schema.digest(study))
    plan = research.compile_plan(ROOT, study)
    assert plan["frozen"] == frozen
    assert study["data"]["split"] == "train" and study["data"]["available_at"] == [end + 4]
    assert study["seeds"] == [128, 129, 130] and len(plan["trials"]) == 54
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


@pytest.mark.parametrize("end", [11, 15])
def test_competing_proposal_must_match_actual_parent_seeds(end):
    """04 §4。能通过单独编译的新种子图，仍不能作为原批的同种子竞争提议。"""
    original = transfer_jobs._recipe(ROOT)["study"]
    parent = research.window_replica(original, end)
    assert research_link.select(ROOT, schema.digest(parent))["study"] == parent
    study = research.window_replica(schema.read(FIRST)["study"], end)
    trace = dict(policy=dict(automatic=True), program=None, chosen="1"*64)
    previous = dict(selection=trace, recipient=trace["chosen"], evidence="2"*64)
    current = dict(study=parent, evidence=previous["evidence"], primary=dict(action="pivot"))
    request = dict(selection=schema.digest(trace), study=study, reason="检验两轮冻结是否保留迁移收益")

    def propose(doc):
        return development.alternative(ROOT, dict(request, study=doc), previous, current, trace)

    assert propose(study)["study_sha256"] == schema.digest(study)
    changed = research.register(dict(study, seeds=[131, 137, 139]), study["variants"])
    with pytest.raises(schema.Blocked, match="不得换种子"):
        propose(changed)


def test_preserve_coverage_and_original_studies():
    """00 §5.3。新入口和原有入口的有效窗口都能按精确身份重建。"""
    initial = transfer_jobs._recipe(ROOT)["study"]
    historical = schema.read(FIRST.with_name("research_next_finetune_lr3e-4.json"))["study"]
    assert historical["seeds"] == [101, 113, 127]
    assert research.register(dict(historical, seeds=initial["seeds"]), historical["variants"]) == initial
    installed = research.installed_recipes(ROOT)
    for parent in (historical, initial):
        for end in taste.TRANSFER_ENDS:
            child = research.window_replica(parent, end)
            assert installed[schema.digest(child)]["study"] == child
