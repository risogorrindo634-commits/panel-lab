"""04 §4。选题回归。只读仓库内公开配方，回传均为合成。"""
import pytest

from rsi import inquiry, research, schema, strategies
from test_research_evidence import args_at, replay
from test_research_learning import ROOT, observed
from test_research_replication import observation
from test_research_station import DURATION


def studies():
    left = schema.read(ROOT / "recipes/transfer/next/backbone/research_next_backbone_lr1e-4_d88d4ff1bc.json")["study"]
    right = schema.read(ROOT / "recipes/transfer/next/finetune/research_next_finetune_lr3e-4_21e6ea859b.json")["study"]
    return left, right


def test_restore_working_before_search_budget(tmp_path):
    """回到工作对照不应使原本合法的自动扩展整轮报错。"""
    a, b = studies()
    a["recipe"]["model"]["backbone"] = "factored4"
    a["factor"] = "model.tokenizer"
    a["ablation"] = {"model": {"tokenizer": "threshold"}}
    a["search"]["model.tokenizer"] = ["piecewise", "threshold"]
    a["search"]["model.backbone"] = ["factored4", "block4"]
    b["search"]["pretrain.objective"] = ["distribution", "window"]
    a, b = research.register(a), research.register(b)
    for study in (a,b):
        research.compile_plan(ROOT, study)
    history = [observed(a, True), observed(b, False)]
    assert strategies.origin(b,history)["basis"] == "working"
    args = args_at(tmp_path)
    args.limit = 1
    result, key = replay(args,history)
    assert key and result["candidates"][0]["basis"] == "working"
    assert research.respects_pivot(b, result["candidates"][0]["proposal"])


@pytest.mark.parametrize("single_primary", [False, True])
def test_shared_control_already_replicated(tmp_path, single_primary):
    """只有一条局部对照线索，另一项实验已经用新种子复核了相同对照。"""
    a,b = studies()
    b["seeds"] = [131,132,133]
    if single_primary:
        for doc in (a, b):
            doc["feedback"]["rule"]["tasks"] = ["drop_50"]
    a, b = research.register(a), research.register(b)
    def make(doc, score):
        def configure(row):
            arm = row["arm"].split("-")[0]
            value = dict(candidate=score, ablation=.65 if row["task"] == "drop_75" else .5,
                         random=.6, untrained=.6)[arm]
            row.update(val_auc=value,val_ap=value)
        return observation(doc,configure=configure)
    x,y = make(a,.4),make(b,.8)
    assert inquiry.matched_control(x,y)
    assert [(c["factor"],c["task"]) for c in inquiry.agenda([x]) if c["result"]=="retain"] == [
        ("control_initialization","drop_75")]
    assert any(c["task"]=="drop_75" and c["result"]=="retain"
               for c in inquiry.initialization_review(y,[x,y],control=True))
    args = args_at(tmp_path)
    args.limit = 1
    result, key = replay(args,[x,y])
    pick = result["candidates"][0]
    assert key and not (pick["basis"]=="retest" and pick["base_evidence"]==x["evidence"])


def test_policy_can_abstain():
    """可插拔策略不提案时，普通诊断线索不应自行绕过策略。"""
    def configure(row):
        value = {"variant0":.65, "candidate":.55, "random0":.68}.get(row["arm"].split("-")[0],.60)
        row.update(val_auc=value,val_ap=value)
    failed = observation(DURATION,configure=configure)
    assert failed["primary"]["action"]=="pivot"
    space = inquiry.extend(ROOT,DURATION,[DURATION["factor"]],history=[failed])
    assert not strategies.propose(ROOT,space,[failed],parent=DURATION,limit=1,
                                  strategy="abstain",policies={"abstain":lambda rows,rng:[]})


def test_paired_diagnosis_is_independent_of_axis_name():
    """同一组四臂观测，不能因为主因素名称不同而漏掉初始化差距。"""
    _, parent = studies()
    for factor, control in (("finetune.lr", .0001), ("finetune.scheduler", "cosine"),
                            ("model.tokenizer", "threshold")):
        section, key = factor.split(".")
        study = research.register(dict(parent, factor=factor, ablation={section: {key: control}},
                                       search={factor: [parent["recipe"][section][key], control]}))
        research.compile_plan(ROOT, study)
        def fill(row):
            score = dict(candidate=.5, ablation=.55, random=.54, untrained=.60)[row["arm"].split("-")[0]]
            row.update(val_auc=score, val_ap=score)
        record = observation(study, configure=fill)
        assert inquiry.diagnosis(record)["reason"] == "matched_transfer_gap"


def test_retest_cannot_override_policy(tmp_path, monkeypatch):
    """旧题有局部收益时也要遵守策略选择。"""
    from test_research_horizon import objective, partial
    from test_research_learning import current

    history = [partial(objective()), observed(current(), True)]
    args = args_at(tmp_path)
    monkeypatch.setitem(strategies.STRATEGIES, "abstain", lambda rows, rng: [])
    args.strategy = "abstain"
    result, key = replay(args, history)
    assert not key and not result["candidates"]
    assert result["follow_up"][0]["status"] == "pending"


def test_rotation_covers_new_mechanisms():
    """一个目标的多个取值不能挤掉同批其他未试机制。"""
    _, doc = studies()
    expanded = inquiry.extend(ROOT, doc, [], limit=8)
    assert "finetune.freeze_epochs" in expanded["search"]
    rows = strategies.propose(ROOT, expanded, [], parent=doc, limit=5)
    assert len({r["factor"] for r in rows}) == 5
    assert any(r["factor"] in ("finetune.scheduler", "finetune.history_aux") and not r["routine"]
               for r in rows)
