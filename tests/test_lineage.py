"""07§5。研究路径登记（doc/research/lineage.json）的校验与反例。"""
import copy
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SOURCE = REPO / "doc" / "research"
_spec = importlib.util.spec_from_file_location("lineage", SOURCE / "lineage.py")
lineage = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lineage)

REGISTRY = json.loads((SOURCE / "lineage.json").read_text(encoding="utf-8"))


def _study(data):
    """按登记里的早期引句拼一份研究摘录，只用来检验核对逻辑。"""
    batches, groups = {}, {}
    for edge in data["edges"]:
        for item in edge["evidence"]:
            if "batch" in item:
                entry = batches.setdefault(str(item["batch"]), {})
                entry[item["field"]] = entry.get(item["field"], "") + item["quote"] + "\n"
            elif "question" in item:
                entry = groups.setdefault(item["question"], {"id": item["question"]})
                entry[item["field"]] = entry.get(item["field"], "") + item["quote"] + "\n"
    return {"batches": batches, "groups": list(groups.values())}


def test_registry_matches_sources_and_viewer():
    """仓库里的引句逐字存在，页面里的副本没有过期。"""
    lineage.validate(REGISTRY, study=_study(REGISTRY))
    viewer = (SOURCE / "viewer.js").read_text(encoding="utf-8")
    assert lineage.render(viewer, REGISTRY) == viewer
    run = subprocess.run([sys.executable, str(SOURCE / "lineage.py"), "--check"], capture_output=True)
    assert run.returncode == 0, run.stderr.decode()


def _first(data, kind, key):
    return next(e for e in data["edges"] if e["type"] == kind and key in e["evidence"][0])


@pytest.mark.parametrize("change, reason", [
    (lambda d: _first(d, "pivot", "file")["evidence"][0].update(quote="这句话原文里根本没有写过"), "找不到"),
    (lambda d: _first(d, "pivot", "file")["evidence"][0].update(file="doc/pwm/none.md"), "不存在"),
    (lambda d: _first(d, "pivot", "file")["evidence"][0].update(file="README.md"), "doc/ 下"),
    (lambda d: _first(d, "pivot", "file").update(evidence=[]), "没有依据"),
    (lambda d: d["edges"][0].update(type="cite"), "不能登记"),
    (lambda d: d["edges"][0].update(type="reuse"), "不能登记"),
    (lambda d: d["edges"][0].update(type="retry"), "不能登记"),
    (lambda d: _first(d, "pivot", "file").update({"from": "y9", "to": "bridge"}), "更早"),
    (lambda d: _first(d, "pivot", "file").update({"from": "y9", "to": "y9"}), "更早"),
    (lambda d: _first(d, "pivot", "file").update({"to": "early:3"}), "更早"),
    (lambda d: _first(d, "pivot", "file").update({"to": "y99"}), "未登记"),
    (lambda d: _first(d, "inherit", "file").pop("mechanism"), "机制"),
    (lambda d: d["edges"].append(copy.deepcopy(d["edges"][0])), "重复"),
    (lambda d: d["edges"][0].update(score=5), "字段"),
    (lambda d: d["lanes"][0]["batches"].pop(), "泳道"),
])
def test_registry_rejects(change, reason):
    data = copy.deepcopy(REGISTRY)
    change(data)
    with pytest.raises(ValueError, match=reason):
        lineage.validate(data)


def test_early_quote_is_checked_against_study():
    """早期批次的引句只能对研究摘录核对；摘录里没有原句就拒绝。"""
    study = _study(REGISTRY)
    edge = next(e for e in REGISTRY["edges"] if "batch" in e["evidence"][0])
    study["batches"][str(edge["evidence"][0]["batch"])][edge["evidence"][0]["field"]] = "换过的内容"
    with pytest.raises(ValueError, match="找不到"):
        lineage.validate(REGISTRY, study=study)


def test_viewer_without_markers_is_rejected():
    viewer = (SOURCE / "viewer.js").read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="标记"):
        lineage.render(viewer.replace(lineage.END, ""), REGISTRY)
