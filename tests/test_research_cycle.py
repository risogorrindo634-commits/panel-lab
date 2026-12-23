"""04 §4。真实算法、CPU 合成面板与独立进程，站点安装、身份和硬件预算使用测试夹具。"""
from copy import deepcopy
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from rsi import cycle, decisions, experience, guard, handoff, research, schema, strategies
from test_research_agent import ROOT, STUDY, packet
from test_research_replication import observation
from test_research_revision import refresh

DURATION = schema.read(ROOT/"tests/fixtures/next/duration.json")


def test_three_rounds(tmp_path):
    """在仓库外切换宿主版本，每轮独立启动进程，实际跑训练、快照、推理、验签与下一轮接收。"""
    site, archive = tmp_path/"site", tmp_path/"archive"
    site.mkdir()
    for folder in (*guard.DELIVERED_DIRS, "rsi", "tests", "doc", "experiments"):
        shutil.copytree(ROOT/folder, site/folder, ignore=shutil.ignore_patterns("__pycache__", "auto"))
    for name in guard.ENTRY_MODULES:
        shutil.copy(ROOT/name, site/name)

    def process(body, *args):
        subprocess.run([sys.executable, "-EsB", "-c", body, *map(str, args)], cwd=site, check=True)

    doc = deepcopy(STUDY)
    doc["data"]["tasks"] = ["drop_50"]
    doc["search"] = {"pretrain.horizon": [4, 1], "model.layers": [6, 3], "model.tokenizer": ["sqrt", "threshold"]}
    study = research.register(doc)
    sources, identities = [], []
    for n in range(3):
        dest = tmp_path/str(n)
        dest.mkdir()
        if n == 1:
            # 工具升级改变交付摘要，保持算法和已结算回执不变。
            with (site/"tools/research_agent.py").open("a") as f:
                f.write("\n# 合成升级演练\n")
            with pytest.raises(schema.Blocked, match="重新登记"):
                research.receive(site, output)
        if n:
            assert schema.digest(study) == hand["recipient"]
            # 版本改变必须显式重新登记，未改变时直接复算原交接。
            flags = ["--plan", output/"next/study.json", "--register"] if n == 1 else ["--handoff", output]
            subprocess.run([sys.executable, "-EsB", "-m", "rsi.research", "--code", site,
                            "--out", dest/"intake", *flags], cwd=site, check=True)
            frozen = schema.read(dest/"intake/next_transfer.json")
            assert frozen["study_sha256"] == hand["recipient"]
        else:
            frozen = research.compile_plan(site, study)["frozen"]
        sources.append(frozen["source"])
        identities.append(frozen["study_sha256"])
        schema.save(site/"recipes/next_transfer.json", frozen, replace=True)
        inbox = archive/str(n)
        process("""
import sys
from pathlib import Path
import pytest
sys.path.insert(0, "tests")
from test_research_protocol import signed_graph
from rsi import schema
with pytest.MonkeyPatch.context() as patch:
    study = schema.read(Path("recipes/next_transfer.json"))["study"]
    signed_graph(Path(sys.argv[1]), patch, study, inbox=Path(sys.argv[2]))
""", dest, inbox)
        output = dest/"host"
        process("""
import sys
from rsi import handoff, schema
from pathlib import Path
from tools import research_agent
# 测试机无独立站点账号，只模拟只读身份检查。生产代码没有开发旁路。
handoff._immutable = lambda p: None
if "--study" in sys.argv:
    schema.save(Path(sys.argv[-1]), schema.read(Path("recipes/next_transfer.json"))["study"])
research_agent.main()
""", "--out", output, "--memory", tmp_path/"memory", "--limit", "2",
                *(["--archive", archive, "--study", dest/"study.json"] if n == 0 else []))
        result = schema.read(output/"context.json")
        hand = schema.read(output/"handoff.json")
        assert hand["parent"] == frozen["study_sha256"] and hand["decision"]["action"] == "pivot"
        assert hand["evidence"] and not hand["execution_authorized"]
        assert len(result["feedback"]) == n+1
        if n:
            assert result["transfer_hints"][0]["reason"] == "version"
            assert len(result["usable"]) == n
        assert hand["status"] == "proposed"
        study = schema.read(output/"next/study.json")
        print("合成轮次", n+1, "主因素", result["plan"]["frozen"]["study"]["factor"],
              "训练数", len(result["plan"]["trials"]), "动作", hand["decision"]["action"], "下一题", study["factor"])
    assert sources[0] != sources[1] == sources[2] and len(set(identities)) == 3
    assert len(list((tmp_path/"memory").glob("*.json"))) == 3


@pytest.mark.parametrize("scenario, expected", [
    ("ap_down", "pivot"), ("aux_down", "advance"), ("negative", "pivot"),
    ("flat_ap", "advance"), ("seed_flat", "pivot"), ("positive", "advance"),
])
def test_current_conditions_drive_search(scenario, expected):
    def configure(row):
        value = .60
        if row["arm"].startswith("candidate-"):
            value = .65
            if scenario == "negative" or (scenario == "aux_down" and row["task"] != "drop_50"):
                value = .55
            if scenario == "seed_flat" and row["seed"] == 17:
                value = .60
        row.update(val_auc=value, val_ap=value)
        if row["arm"] == "candidate-drop_50" and scenario in ("flat_ap", "ap_down"):
            row["val_ap"] = .6 if scenario == "flat_ap" else .52

    record = observation(DURATION, configure=configure)
    assert record["primary"]["action"] == expected
    assert record["next_test"] == DURATION["feedback"]["follow_up" if expected == "advance" else "reject"]
    candidates = strategies.propose(ROOT, DURATION, [record])
    assert len(candidates) == 1
    candidate, = candidates
    proposal = candidate["proposal"]
    assert candidate["decision_evidence"] == [record["evidence"]]
    assert proposal["feedback"]["rule"]["target"] is None
    assert proposal["feedback"]["follow_up"] != DURATION["feedback"]["follow_up"]
    if expected == "advance":
        assert proposal["recipe"]["pretrain"]["epochs"] == 7
        assert proposal["ablation"] == {"pretrain": {"epochs": 5}}
    else:
        assert candidate["changes"] == ["finetune.lr"]
        assert candidate["absorbed"] == DURATION["variants"] and not proposal["variants"]
        pair, _ = research.design(proposal)
        assert len(pair) == 12 and sum(bool(r["pretrain"]["enabled"]) for r in pair.values()) == 1
        assert "untrained-drop_50" in pair and "random-drop_50" in pair


def test_rule_validation_and_hold():
    for change in (dict(tasks=["unknown"]), dict(tasks=[]), dict(target=8), dict(target=2), dict(noninferior="loss"),
                   dict(aggregation="best_seed"), dict(failure="advance"), dict(schema="paired-v2")):
        doc = deepcopy(DURATION)
        doc["feedback"]["rule"].update(change)
        with pytest.raises(schema.Blocked):
            research.register(doc)
    event = packet()
    event["packet"]["rows"][0]["signals"] = None
    record = refresh(event)
    assert record["primary"]["action"] == "hold"
    assert not strategies.propose(ROOT, STUDY, [record])
    old = deepcopy(DURATION)
    del old["feedback"]["rule"]
    old = research.register(old, old["variants"])
    assert decisions.rule(old) == DURATION["feedback"]["rule"]
    assert decisions.rule(dict(old, seeds=[42]))["target"] is None


def test_reverse_weakest_and_spread():
    record = observation(STUDY)
    for task, f in enumerate(r for r in record["findings"] if r["factor"] == STUDY["factor"]):
        f["val_auc"] = dict(f["val_auc"], mean=.05 if not task else -.05, spread=.01*task)
    doc = dict(STUDY, search={"pretrain.horizon": [4, 1], "model.layers": [6, 3]})
    reverse, = strategies.propose(ROOT, doc, [record], strategy="mutation")
    assert reverse["gain"] == pytest.approx(-.05) and reverse["instability"] == 0


def test_restore_originals_and_quarantine(tmp_path, monkeypatch):
    from tools import research_agent

    folder, memory = tmp_path/"event", tmp_path/"memory"
    raw = packet()
    evidence = experience.analyze(raw)["evidence"]
    schema.save(folder/"round-1.json", raw)
    with pytest.raises(schema.Blocked):
        cycle.restore(memory, None, [folder], None)
    monkeypatch.setattr(handoff, "_immutable", lambda path: None)
    case = research_agent.context(ROOT, STUDY, [experience.analyze(raw)])["journal"]["cases"][0]
    issue = dict(case=case["key"], evidence=evidence, action="defect", previous=None, explanation="合成缺陷")
    journal = tmp_path/"events.json"
    schema.save(journal, dict(events=[issue]))
    state, history = cycle.restore(memory, None, [folder], journal)
    result = research_agent.context(ROOT, STUDY, history, events=state["events"])
    result["plan"] = research.compile_plan(ROOT, STUDY)
    result["candidates"] = []
    cycle.finish(result, state, memory, tmp_path/"one")
    restored, history = cycle.restore(memory, None, [], None)
    context = research_agent.context(ROOT, STUDY, history, events=restored["events"])
    assert not context["usable"] and context["transfer_hints"][0]["reason"] == "defect"
    schema.save(journal, dict(events=[]), replace=True)
    with pytest.raises(schema.Blocked, match="回退"):
        cycle.restore(memory, None, [], journal)
    raw["packet"]["rows"][0]["val_auc"] = .5
    refresh(raw)
    schema.save(folder/"round-1.json", raw, replace=True)
    with pytest.raises(schema.Blocked, match="索引"):
        cycle.restore(memory, None, [], None)
    path = memory/"00000001.json"
    entry = schema.read(path)
    entry["body"]["events"] = []
    schema.save(path, entry, replace=True)
    with pytest.raises(schema.Blocked, match="缺页"):
        cycle.restore(memory, None, [], None)


def test_negative_then_diagnostic_then_combination(tmp_path, monkeypatch):
    """预设配对值定向检验选择。不会把这组数当成三轮 CPU 实验的结果。"""
    from tools import research_agent

    archive, memory = tmp_path/"archive", tmp_path/"memory"
    archive.mkdir()
    monkeypatch.setattr(handoff, "_immutable", lambda path: None)
    opening = research.register(DURATION, DURATION["variants"], cards=2)
    schema.save(tmp_path/"study.json", opening)

    def run(index, *args):
        out = tmp_path/str(index)
        monkeypatch.setattr(sys, "argv", ["research_agent", "--out", str(out), "--memory", str(memory),
                                         "--limit", "2", *map(str, args)])
        research_agent.main()
        return schema.read(out/"context.json")

    initial = run(0, "--study", tmp_path/"study.json", "--archive", archive)
    assert initial["continuation"]["status"] == "await_feedback"
    assert not (tmp_path/"0/next").exists()

    def negative(row):
        value = .5 if row["arm"].startswith("candidate") else .6
        row.update(val_auc=value, val_ap=value)

    schema.save(archive/"1/round-1.json", observation(opening, configure=negative, raw_event=True))
    first = run(1)
    diagnostic = first["candidates"][0]["proposal"]
    assert first["continuation"]["decision"]["action"] == "pivot" and diagnostic["factor"] == "finetune.lr"
    schema.save(archive/"2/round-1.json", observation(diagnostic, raw_event=True))
    second = run(2)
    action = second["continuation"]
    assert any("须转向" in r["reason"] for r in second["rejected"])
    assert action["decision"]["supported"] and not second["cohort_references"]
    assert action["retained"] == [dict(factor="finetune.lr", tasks=DURATION["data"]["tasks"],
                                       evidence=action["evidence"], value=.0003)]
    assert all("pretrain.epochs" not in c["changes"] for c in second["candidates"])
    combination = schema.read(tmp_path/"2/next/study.json")
    assert diagnostic["resources"]["cards"] == combination["resources"]["cards"] == 2
    monkeypatch.setattr(sys, "argv", ["research", "--code", str(ROOT), "--out", str(tmp_path/"check"),
                                     "--handoff", str(tmp_path/"2"), "--cards", "3"])
    with pytest.raises(schema.Blocked, match="重新登记"):
        research.main()
    # 后继必须保留实测学习率并检验新机制。结构和预训练目标均可成为配对问题。
    assert combination["recipe"]["finetune"]["lr"] == .0003
    assert combination["factor"] not in (diagnostic["factor"], opening["factor"])
    assert not second["candidates"][0]["routine"]
    assert schema.digest(combination) == action["recipient"]
    assert research.design(combination)[0]["ablation-drop_50"]["finetune"]["lr"] == .0003
    schema.save(archive/"3/round-1.json", observation(combination, raw_event=True))
    third = run(3)
    assert third["continuation"]["parent"] == action["recipient"]
    assert len(third["usable"]) == 3 and third["continuation"]["decision"]["supported"]
    with pytest.raises(schema.Blocked, match="所选候选"):
        run(4, "--choose", "0"*64)
    matrix = tmp_path/"2/next/matrix.json"
    schema.save(matrix, dict(schema.read(matrix), trials=[]), replace=True)
    with pytest.raises(schema.Blocked, match="任务矩阵"):
        research.receive(ROOT, tmp_path/"2")


def test_projected_duplicate_and_stop(tmp_path, monkeypatch):
    monkeypatch.setattr(handoff, "_immutable", lambda path: None)
    raw = packet()
    schema.save(tmp_path/"1/feedback.json", raw["packet"])
    with pytest.raises(schema.Blocked, match="投影"):
        cycle.restore(None, tmp_path, [], None)
    for name in ("1", "2"):
        schema.save(tmp_path/name/"round-1.json", raw)
    with pytest.raises(schema.Blocked, match="多次计票"):
        cycle.restore(None, tmp_path, [], None)
    study = deepcopy(DURATION)
    study["feedback"]["rule"].update(success="stop", target=None)
    study = research.register(study, study["variants"])
    record = observation(study)
    assert record["primary"]["action"] == "stop"
    assert not strategies.propose(ROOT, study, [record])
