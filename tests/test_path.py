"""04 §4。演进路径由配方比对得出。用仓库里真实跑过的研究核对。"""
from copy import deepcopy
import json

from rsi import path, registry_import, registry_public
from rsi.schema import digest
from test_public_feed import ROOT

KNOWN = registry_import.studies(ROOT)


def design(key, study, **more):
    return dict(id=key, dataset=study["data"]["dataset"], question="Q-0001", study=digest(study), recipe=digest(study["recipe"]), **more)


def variant(study, **change):
    """在一份研究上改几项，配方和消融臂一起改，检验的因素不变。"""
    new = deepcopy(study)
    for key, value in change.items():
        group, name = key.split("__")
        new["recipe"][group][name] = value
        new["ablation"].get(group, {}).pop(name, None)
    return new


def base():
    """第 51 批：全程冻结，同批另有只微调两轮的变体。"""
    return next(s for s in KNOWN.values() if s["factor"] == "finetune.freeze_epochs" and s["recipe"]["finetune"]["freeze_epochs"] == 10
                and any(v["finetune"].get("epochs") == 2 for v in s["variants"]))


def walk(*studies, written=()):
    rows = [design(f"D-{i+1:04}", s) for i, s in enumerate(studies)]
    return path.steps(rows, {digest(s): s for s in studies}, written)


def test_the_next_step_starts_from_an_arm_that_was_run():
    frozen = base()
    short = next(s for s in KNOWN.values() if s["factor"] == "finetune.freeze_epochs" and s["recipe"]["finetune"]["epochs"] == 2
                 and s["recipe"]["finetune"]["lr"] == frozen["recipe"]["finetune"]["lr"])
    first, second = walk(frozen, short)
    assert first["after"] is None and first["source"] == "recipe"
    # 两轮微调、只冻首轮是上一批的变体，这一步只把冻结加到两轮。
    assert (second["after"], second["via"]) == ("D-0001", "variant0")
    assert {(c["factor"], c["before"], c["after"]) for c in second["via_changes"]} == {
        ("finetune.epochs", 10, 2), ("finetune.freeze_epochs", 10, 1)}
    assert second["changes"] == [dict(factor="finetune.freeze_epochs", before=1, after=2, tested=True)]


def test_replication_joins_the_step_and_spelled_out_defaults_change_nothing():
    first = base()
    again, plain = deepcopy(first), variant(first, model__width=256, model__event_token=False, model__micro_batch=4)
    again["seeds"] = [7, 8, 9]
    step, = walk(first, again, plain)
    assert step["designs"] == ["D-0001", "D-0002", "D-0003"]


def test_far_recipes_and_other_datasets_start_anew():
    first = base()
    near = variant(first, pretrain__epochs=9)
    far = variant(first, pretrain__epochs=9, pretrain__lr=.5, finetune__batch_size=7, finetune__weight_decay=.3, finetune__dropout=.7)
    other = variant(first, pretrain__epochs=9)
    other["data"] = dict(other["data"], dataset="vk_lsvd")
    steps = walk(first, near, far, other)
    assert [s["after"] for s in steps] == [None, "D-0001", None, None]
    # 顺带改动与本次检验的因素分开标。
    assert {c["factor"]: c["tested"] for c in steps[1]["changes"]} == {"pretrain.epochs": False, "finetune.freeze_epochs": True}


def test_registered_origin_wins_and_missing_recipes_stay_unknown():
    first, second = base(), variant(base(), pretrain__epochs=9)
    row = dict(id="P-0001", design="D-0002", after=None, title="重新起步", reason="换思路", author="agent")
    step = walk(first, second, written=[row])[1]
    assert (step["after"], step["title"], step["source"], step["step"]) == (None, "重新起步", "registered", "P-0001")
    lost = path.steps([design("D-0001", first), design("D-0002", second)], {digest(first): first})[1]
    assert (lost["after"], lost["source"], lost["settings"]) == (None, "unknown", None)
    # 成环的来历不采用，退回配方比对。
    assert walk(first, second, written=[dict(row, design="D-0001", after="D-0002")])[0]["source"] == "recipe"


def test_public_steps_follow_the_live_history():
    """先按浏览器快照当时能看到的配方复原，再以归档后的完整配方核对。"""
    doc = registry_public.validate(json.loads((ROOT/"tests/fixtures/registry-path.json").read_text(encoding="utf-8")))
    rows = sorted((dict(d, question=q["id"]) for q in doc["questions"] for d in q["designs"] if d["role"] == "network"), key=lambda d: d["id"])
    # 生成快照时第 70 批还是入口文件，未被导入，原件标为 unknown。
    old = dict(KNOWN)
    item = next(d for d in rows if d["id"] == "D-0034")
    assert digest(old.pop(item["study"])["recipe"]) == item["recipe"]
    assert path.steps(rows, old) == doc["steps"]
    after = {s["id"]: s["after"] for s in doc["steps"]}
    assert after["D-0014"] == "D-0013" and after["D-0013"] == "D-0001" and after["D-0025"] is None
    # 仅按配方推断时，显存设置不算新算法。除最后一步的归属外其余历史必须一致。
    inferred = deepcopy(doc["steps"])
    assert inferred.pop()["id"] == "D-0034"
    next(s for s in inferred if s["id"] == "D-0025")["designs"].append("D-0034")
    assert path.steps(rows, KNOWN) == inferred


def test_registered_parent_survives_finding_a_formerly_missing_recipe():
    first = base()
    child = variant(first, model__micro_batch=first["recipe"]["model"].get("micro_batch", 4)*2)
    replica = dict(child, seeds=[801, 802, 803])
    written = [dict(id="P-0001", design="D-0002", after="D-0001", title="放大批内分块", reason="核对吞吐", author="agent")]
    older, newer = walk(first, child, replica, written=written)
    assert older["designs"] == ["D-0001"] and older["after"] is None
    assert newer["designs"] == ["D-0002", "D-0003"]
    assert (newer["source"], newer["after"], newer["title"]) == ("registered", "D-0001", "放大批内分块")
    assert len(walk(first, child, replica)) == 1
