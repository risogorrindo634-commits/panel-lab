"""07§5。算法地图目录的构建前校验，每条规则配一个故意违规的反例。"""
from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "doc" / "research"
_spec = importlib.util.spec_from_file_location("algorithm_map", SOURCE / "algorithm_map.py")
amap = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(amap)
SUMMARY = "doc/2026-12-17阶段总结.md"


@pytest.fixture
def catalog():
    return json.loads((SOURCE / "algorithm-map.json").read_bytes())


def test_catalog_is_valid(catalog):
    amap.validate(catalog)


def _evidence(*items):
    return lambda c: c["nodes"][0].update(evidence=list(items))


@pytest.mark.parametrize("break_it, reason", [
    (lambda c: c["nodes"].append(dict(c["nodes"][0])), "编号重复"),
    (lambda c: c["nodes"][0].update(id="新节点"), "编号不合规"),
    (lambda c: c["nodes"][0].update(route="d9.none"), "路线不存在"),
    (lambda c: c["nodes"][0].update(status="stable"), "字段"),
    (lambda c: c["nodes"][0].update(goals=["G9"]), "目标层级"),
    (lambda c: c["nodes"][0].update(refs=["nowhere"]), "文献库"),
    (lambda c: c["nodes"][0].update(code=["model/nowhere.py"]), "不存在"),
    (lambda c: c["nodes"][0].update(code=["../outside"]), "相对路径"),
    (lambda c: c["nodes"][0].update(summary="提升 0.012345"), "指标数值"),
    (_evidence({"type": "guess", "text": "x"}), "证据类型"),
    (_evidence({"type": "contrast", "candidate": "pwm_nowhere", "reference": "joint_E", "label": "x"}), "未登记的实验臂"),
    (_evidence({"type": "record", "batches": ["x"], "text": "x", "doc": SUMMARY}), "批次号"),
    (_evidence({"type": "plan", "recipe": "doc/research/README.md", "text": "x"}), "recipes"),
    (_evidence({"type": "doc", "doc": SUMMARY, "lean": "positive", "text": "提升 0.987654"}), "找不到"),
    (_evidence({"type": "verdict", "factor": "nowhere", "label": "x"}), "正式问题"),
    (lambda c: c["hypotheses"][0].update(links=["d1.panel.nowhere"]), "不存在的节点"),
    (lambda c: c["roadmap"][0].__setitem__(4, ["H-Z9"]), "不存在的假设"),
    (lambda c: c["refs"].update(bad=["题", "处", "http://example.com"]), "https"),
    (lambda c: c["routes"].append({**c["routes"][0], "id": "d1.empty"}), "没有任何节点"),
])
def test_invalid_catalog_is_rejected(catalog, break_it, reason):
    break_it(catalog)
    with pytest.raises(ValueError, match=reason):
        amap.validate(catalog)


def test_early_evidence_must_exist_in_reviewed_study(catalog):
    with pytest.raises(ValueError, match="没有的对照边"):
        amap.validate(catalog, study={"groups": [{"edges": [{"id": "B0-N0"}]}]})


def test_embedded_catalog_cannot_close_the_script(catalog):
    raw = amap.embed(catalog)
    assert not any(mark in raw for mark in ("<", ">", "&", "\u2028", "\u2029"))
    assert json.loads(raw) == catalog


def test_viewer_copy_is_in_sync(catalog):
    viewer = (SOURCE / "viewer.js").read_bytes().decode()
    assert amap.render(viewer, catalog) == viewer, "运行 python3 doc/research/algorithm_map.py"
    # 反例：目录改了而副本没跟上，必须能查出来。
    catalog["nodes"][0]["name"] += "（改）"
    assert amap.render(viewer, catalog) != viewer
    with pytest.raises(ValueError, match="目录标记"):
        amap.render(viewer.replace(amap.END, ""), catalog)


def test_report_papers_are_all_registered(catalog):
    """报告新增文献时，目录要一起登记，否则页面查不到出处。"""
    report = (ROOT / catalog["report"]).read_text(encoding="utf-8")
    pattern = re.compile(r"arxiv\.org/(?:abs|pdf)/(\d{4}\.\d{4,5})")
    listed = {m for row in catalog["refs"].values() for m in pattern.findall(row[2])}
    assert set(pattern.findall(report)) <= listed


@pytest.mark.parametrize("name", ["doc/algorithms/research-map.md", "doc/research/algorithm-map.md"])
def test_local_links_resolve(name):
    page = ROOT / name
    for target in re.findall(r"\]\(([^)\s]+)\)", page.read_text(encoding="utf-8")):
        if target.startswith(("http://", "https://")):
            continue
        path, _, anchor = target.partition("#")
        file = (page.parent / path) if path else page
        assert file.exists(), f"{name} 链接到不存在的文件 {target}"
        if anchor:
            # 渲染后的 Markdown 只认标题锚点，行号锚点打不开。
            headings = re.findall(r"^#+ (.+)$", file.read_text(encoding="utf-8"), re.M)
            slugs = {re.sub(r"[^\w\- ]", "", h.strip().lower()).replace(" ", "-") for h in headings}
            assert anchor in slugs, f"{name} 链接到不存在的标题 {target}"
