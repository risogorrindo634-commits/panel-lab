"""04 §4。两个独立训练窗的短微调比较只平移时点，不能引用另一窗权重。"""
from copy import deepcopy
from pathlib import Path

import pytest

from launcher import research_link
from panel_io import taste
from rsi import development, experience, research, schema

ROOT = Path(__file__).resolve().parents[1]
FIRST = ROOT / "recipes/transfer/next/finetune/research_next_freeze_epochs_lr3e-4.json"
# 04 §4：竞争提议必须绑定生成时的学习率研究，新首发研究有独立种子。
RETEST = FIRST.with_name("research_next_finetune_lr3e-4_6837d195c7.json")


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
    original = schema.read(RETEST)["study"]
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
    initial = schema.read(RETEST)["study"]
    historical = schema.read(FIRST.with_name("research_next_finetune_lr3e-4.json"))["study"]
    assert historical["seeds"] == [101, 113, 127]
    assert research.register(dict(historical, seeds=initial["seeds"]), historical["variants"]) == initial
    installed = research.installed_recipes(ROOT)
    for parent in (historical, initial):
        for end in taste.TRANSFER_ENDS:
            child = research.window_replica(parent, end)
            assert installed[schema.digest(child)]["study"] == child


@pytest.mark.parametrize("end", taste.TRANSFER_ENDS)
def test_huber_replication_entry_and_matched_windows(end):
    """04 §4。各窗口目标、种子及随机对照保持一致，平移窗口不共享权重。"""
    # 04 §4。保留旧研究原件，首发入口切换不应改写历史复验。
    first = schema.read(ROOT / "recipes/transfer/next/objective/research_next_objective_lr3e-4_10c278d3ef.json")["study"]
    assert first["data"]["anchors"] == [15] and first["seeds"] == [134, 135, 136]
    assert first["factor"] == "pretrain.objective"
    study = research.window_replica(first, end)
    frozen = research_link.select(ROOT, schema.digest(study))
    plan = research.compile_plan(ROOT, study)
    assert plan["frozen"] == frozen and len(plan["trials"]) == 45
    pair = plan["pair"]
    assert pair["candidate-drop_50"]["pretrain"]["objective"] == "huber"
    assert pair["ablation-drop_50"]["pretrain"]["objective"] == "distribution"
    for task in study["data"]["tasks"]:
        candidate, random = pair["candidate-"+task], pair["random-"+task]
        assert random["model"] == candidate["model"]
        assert not random["pretrain"]["enabled"]
        assert random["finetune"] == dict(candidate["finetune"], initialization="random")
    changed = research.register(dict(study, seeds=[134, 135, 137]), study["variants"])
    with pytest.raises(schema.Blocked):
        research_link.select(ROOT, schema.digest(changed))


@pytest.mark.parametrize("end", taste.TRANSFER_ENDS)
def test_full_reference_entry_and_matched_windows(end):
    """04 §4。复算原三任务切片研究，只平移时点，四臂同构且只在微调阶段改变辅助权重。"""
    first = schema.read(FIRST.with_name("research_next_history_aux_lr3e-5_ba500785e6.json"))["study"]
    # 04 §4。先核对旧版独立复验，再逐字段核对新版只改切片。
    prior = schema.read(FIRST.with_name("research_next_history_aux_lr3e-5_4549954d22.json"))["study"]
    assert prior["data"]["anchors"] == [15] and prior["seeds"] == [134, 135, 136]
    replay = research.register(dict(prior, seeds=[137, 138, 139]), prior["variants"])
    assert replay["recipe"]["model"]["micro_batch"] == 4
    archived = research.window_replica(replay, end)
    assert research_link.select(ROOT, schema.digest(archived))["study"] == archived
    updated = deepcopy(replay)
    updated["recipe"]["model"]["micro_batch"] = 32
    assert first == research.register(updated, updated["variants"])
    original = research.window_replica(prior, end)
    assert research_link.select(ROOT, schema.digest(original))["study"] == original
    assert first["factor"] == "finetune.history_aux"
    study = research.window_replica(first, end)
    frozen = research_link.select(ROOT, schema.digest(study))
    plan = research.compile_plan(ROOT, study)
    assert plan["frozen"] == frozen and len(plan["trials"]) == 36
    for task in study["data"]["tasks"]:
        pair = plan["pair"]
        c, d = (pair[arm + "-" + task] for arm in ("candidate", "ablation"))
        assert c["model"] == d["model"] and c["model"]["width"] == 512
        assert c["finetune"]["history_aux"] == .1 and c["finetune"]["aux_objective"] == "both"
        assert d["finetune"] == dict(c["finetune"], history_aux=0., initialization="checkpoint")
        assert plan["nodes"]["ablation-"+task]["parent"] == "candidate-drop_50"
        for arm in ("random", "untrained"):
            control = pair[arm + "-" + task]
            assert control["model"] == c["model"] and not control["pretrain"]["enabled"]
    changed = research.register(dict(study, seeds=[134, 135, 137]), study["variants"])
    with pytest.raises(schema.Blocked):
        research_link.select(ROOT, schema.digest(changed))


def test_w15_tokenizer_transfer_keeps_independent_pretraining_and_matched_controls():
    """04 §4。两种字段编码独立预训练，禁止跨编码借用权重或同时改变辅助损失。"""
    receipt = schema.read(ROOT / "recipes/resume_a375c985edf5.json")
    frozen = research_link.select(ROOT, receipt["recipient"])
    # 00§5.3：第 69 批开发返回件只绑定当时的实现，整件冻结，不为新版本重签。
    # 当前安装须独立重编并逐字段相等。旧返回件仍由 development.recover 拒绝跨版本复用。
    assert schema.digest(receipt) == "49ea06065a7c65efbc8c2d44e18a5be9e65e772b1b8109da79d561e6628c6ba3"
    assert receipt["execution_authorized"] is False and receipt["recipient"] == frozen["study_sha256"]
    study = frozen["study"]
    assert study["data"]["anchors"] == [15] and study["seeds"] == [137, 138, 139]
    assert study["factor"] == "model.tokenizer"
    plan = research.compile_plan(ROOT, study)
    assert plan["frozen"] == frozen and len(plan["trials"]) == 36
    for task in study["data"]["tasks"]:
        for arm, control, tokenizer in [("candidate", "random", "threshold"),
                                        ("ablation", "untrained", "piecewise")]:
            key = f"{arm}-{task}"
            other = f"{control}-{task}"
            recipe, baseline = plan["pair"][key], plan["pair"][other]
            assert recipe["model"] == baseline["model"]
            assert recipe["model"]["tokenizer"] == tokenizer
            assert recipe["finetune"]["history_aux"] == 0
            assert baseline["finetune"] == dict(recipe["finetune"], initialization="random", aux_init="reinit")
            assert not baseline["pretrain"]["enabled"] and not plan["nodes"][other]["parent"]
            assert recipe["pretrain"]["enabled"] == (task == "drop_50")
            assert (plan["nodes"][key]["parent"] or key) == arm + "-drop_50"
    changed = deepcopy(study)
    changed["recipe"]["finetune"]["history_aux"] = .1
    with pytest.raises(schema.Blocked):
        research_link.select(ROOT, schema.digest(changed))
