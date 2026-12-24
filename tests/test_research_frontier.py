"""04 §4。备选包不允许带入执行能力，不能用文件名顶替完整配方。"""
import json
from pathlib import Path

import pytest

from experiments.algorithms.frontier import compile_frontier
from rsi import guard, research, schema

ROOT = Path(__file__).resolve().parents[1]


def row():
    origin = schema.read(ROOT/"recipes"/"next_transfer.json")
    return dict(proposal=origin["study"], study_sha256=origin["study_sha256"], execution_authorized=False)


@pytest.mark.parametrize("patch", [dict(execution_authorized=True), dict(study_sha256="0"*64)])
def test_bad_candidate(tmp_path, patch):
    with pytest.raises(schema.Blocked):
        compile_frontier(ROOT, [dict(row(), **patch)], tmp_path/"out")
    assert not (tmp_path/"out").exists()


def test_external_only(tmp_path):
    with pytest.raises(schema.Blocked):
        compile_frontier(ROOT, [row()], ROOT/"recipes"/"auto")
    with pytest.raises(schema.Blocked):
        compile_frontier(ROOT, [row()], tmp_path/"out", 4)


def test_precompile_without_launch(tmp_path):
    out = tmp_path/"out"
    installed = research.installed_recipes(ROOT)
    keys = compile_frontier(ROOT, [row()], out, 1)
    actual = [schema.read(path) for path in out.iterdir()]
    assert set(keys) == {item["study_sha256"] for item in actual}
    assert not set(keys).intersection(installed)
    for item in actual:
        assert item["study"]["data"] == row()["proposal"]["data"]
        assert research.compile_plan(ROOT, item["study"])["frozen"] == item
    with pytest.raises(schema.Blocked):
        compile_frontier(ROOT, [row()], out)


def test_installed_sources():
    source = guard.code_digest(ROOT)
    for key, plan in research.installed_recipes(ROOT).items():
        assert plan["source"] == source and schema.digest(plan["study"]) == key


def test_rebind_only_changes_source(tmp_path, monkeypatch):
    """00§5.3：刷新来源不改排版和其他字段。研究内容被改过时拒绝，不替它盖章。"""
    folder = tmp_path / "recipes"
    folder.mkdir()
    study = dict(factor="x")
    doc = dict(source="a"*64, study=study, study_sha256=schema.digest(study))
    path = folder / "next_transfer.json"
    path.write_text(json.dumps(doc, indent=2) + "\n")
    monkeypatch.setattr(research.guard, "code_digest", lambda code: "b"*64)
    before = path.read_text()
    assert research.rebind(tmp_path) == dict(source="b"*64, changed=1)
    assert path.read_text() == before.replace("a"*64, "b"*64)
    assert research.rebind(tmp_path)["changed"] == 0 and [p.name for p in folder.iterdir()] == [path.name]
    for bad in (dict(doc, study=dict(factor="y")), dict(doc, note="a"*64)):
        path.write_text(json.dumps(bad))
        raw = path.read_bytes()
        with pytest.raises(schema.Blocked):
            research.rebind(tmp_path)
        assert path.read_bytes() == raw
