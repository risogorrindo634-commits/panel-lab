"""04§4、07§5.4：回传件自动公开。只取白名单字段，核验不过就不发布，已公开的读数不改写。"""
from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from rsi import cycle, handoff, public_feed, research, schema, workspace
from rsi.schema import Blocked, digest, read, save
from test_research_replication import observation

ROOT = Path(__file__).resolve().parents[1]
DURATION = read(ROOT / "tests/fixtures/next/duration.json")
AT = 1_800_000_000


@pytest.fixture
def lab(tmp_path, monkeypatch):
    """测试机没有独立站点账号，只模拟投递目录的只读身份检查。回传件和核验都走真实代码。"""
    monkeypatch.setattr(handoff, "_immutable", lambda path: None)
    root, archive = tmp_path / "research", tmp_path / "archive"
    archive.mkdir()
    workspace.configure(root, archive=archive)

    def deliver(name, seeds=(17, 29, 43), at=AT - 1000):
        study = research.register(dict(DURATION, seeds=list(seeds)), DURATION["variants"], cards=2)
        path = archive / name / "round-1.json"
        save(path, observation(study, raw_event=True))
        os.utime(path, (at, at))
        return study

    return type("Lab", (), dict(root=root, archive=archive, deliver=staticmethod(deliver)))


def test_verified_returns_become_public_rows(lab):
    study = lab.deliver("61")
    (lab.archive / "62").mkdir()
    save(lab.archive / "62/research-accepted.json", dict(study="a" * 64))
    before = sorted(p.relative_to(lab.root) for p in lab.root.rglob("*"))
    feed = public_feed.collect(lab.root, now=AT)
    run, = feed["runs"]
    assert run["batch"] == 61 and run["study"] == digest(study) and feed["waiting"] == 1 and feed["excluded"] == []
    assert run["date"] == "2027-01-15T07:43:20Z" and run["factor"] == study["factor"]
    assert {(f["left"], f["right"]) for f in run["findings"]} >= {("candidate-drop_50", "ablation-drop_50"),
                                                                    ("candidate-drop_50", "random-drop_50")}
    assert all(len(f["auc"]["deltas"]) == 3 for f in run["findings"])
    assert sorted(p.relative_to(lab.root) for p in lab.root.rglob("*")) == before       # 只读，不写研究工作区


def test_only_listed_fields_leave_the_host(lab):
    """回传件里的设备、环境、作业、回执、路径和研究者文本都不能出现在公开摘录里。"""
    study = lab.deliver("host-a7")
    raw = read(lab.archive / "host-a7/round-1.json")
    text = json.dumps(public_feed.collect(lab.root, now=AT), ensure_ascii=False)
    packet = raw["packet"]
    secrets = {study["question"]["hypothesis"], str(lab.archive), "host-a7", raw["budget_id"], packet["graph"],
               packet["provenance"]["inputs"], *(r[k] for r in packet["rows"] for k in ("job", "receipt"))}
    assert not [s for s in secrets if s in text] and '"device"' not in text and '"env"' not in text


def _memory(lab, folder):
    """一页已入库该回执的研究记忆。"""
    body = dict(receipts={str(folder): "a" * 64}, events=[], notes=[], archives=[], previous=None, sequence=1,
                decision=dict(recipient=None, parent=digest(DURATION)), pending=DURATION)
    save(lab.root / "memory/00000001.json", dict(body=body, sha256=digest(body)))
    return lab.root / "memory"


def test_unverified_return_is_isolated_unless_already_indexed(lab):
    lab.deliver("61")
    lab.deliver("62", seeds=(5, 7, 11))
    path = lab.archive / "62/round-1.json"
    event = read(path)
    next(r for r in event["packet"]["rows"] if r["role"] == "train")["val_auc"] = .99      # 改数但不重算摘要
    path.write_bytes(schema.canonical(event))
    feed, _, broken = public_feed.gather(lab.root, now=AT)
    assert [r["batch"] for r in feed["runs"]] == [61] and [p.name for p in broken] == ["62"]
    # 已入库的回执后来不符，说明证据被改过，不能当成坏来件跳过。
    with pytest.raises(Blocked, match="不能跳过"):
        cycle.restore(_memory(lab, path.parent), lab.archive, [], None, skip=[path.parent])


def test_stopped_batch_is_published_as_excluded(lab):
    lab.deliver("61")
    save(lab.archive / "61/research-stopped.json", dict(reason="x"))
    feed = public_feed.collect(lab.root, now=AT)
    assert feed["excluded"] == [feed["runs"][0]["evidence"]]


def test_workspace_without_returns_directory_is_refused(tmp_path):
    with pytest.raises(Blocked, match="没有登记回传目录"):
        public_feed.collect(tmp_path / "empty")


def _bad(feed, how):
    feed = deepcopy(feed)
    run = feed["runs"][0]
    how(feed, run, run["findings"][0])
    return feed


@pytest.mark.parametrize("how", [
    lambda f, r, x: f.update(host="n1"), lambda f, r, x: r.update(path="/data"), lambda f, r, x: x.update(note="x"),
    lambda f, r, x: r.update(factor="<script>"), lambda f, r, x: r.update(date="2026-13-01T00:00:00Z"),
    lambda f, r, x: r.update(action="promote"), lambda f, r, x: r.update(batch="host"), lambda f, r, x: r.update(batch=True),
    lambda f, r, x: x["auc"].update(mean=float("nan")), lambda f, r, x: x["auc"].update(mean=2),
    lambda f, r, x: x["auc"]["deltas"].pop(), lambda f, r, x: x["ap"].update(direction="better"),
    lambda f, r, x: f["runs"].append(deepcopy(r)), lambda f, r, x: r.pop("study"), lambda f, r, x: f.update(at=None),
    lambda f, r, x: f.update(excluded=["短"]), lambda f, r, x: r.update(findings=[]),
])
def test_malformed_feed_is_refused(lab, how):
    lab.deliver("61")
    feed = public_feed.collect(lab.root, now=AT)
    with pytest.raises(Blocked):
        public_feed.validate(_bad(feed, how))


def test_published_rows_are_kept(lab):
    lab.deliver("61")
    old = public_feed.collect(lab.root, now=AT)
    # 没有新内容时六小时内不产生新版本，之后只更新同步时间。
    assert public_feed.merge(old, dict(old, at=AT + 1800)) == (old, [])
    assert public_feed.merge(old, dict(old, at=AT + public_feed.REFRESH))[0] == dict(old, at=AT + public_feed.REFRESH)
    lab.deliver("62", seeds=(5, 7, 11), at=AT + 60)
    new = public_feed.collect(lab.root, now=AT + 120)
    merged, changed = public_feed.merge(old, new)
    assert [r["batch"] for r in merged["runs"]] == [61, 62] and changed == []
    # 主机换了目录或只剩一部分原件，线上历史不丢；读数有出入时保留原值并报告。
    partial = dict(new, runs=[r for r in new["runs"] if r["batch"] == 62])
    assert public_feed.merge(merged, partial)[0]["runs"] == merged["runs"]
    drift = deepcopy(new)
    drift["runs"][0]["findings"][0]["auc"]["mean"] = -.5
    kept, changed = public_feed.merge(merged, drift)
    assert kept["runs"] == merged["runs"] and changed == [merged["runs"][0]["evidence"]]
    with pytest.raises(Blocked, match="拒绝回退"):
        public_feed.merge(dict(old, at=AT + 9), old)


def test_republishing_needs_no_training_dependencies(lab, tmp_path):
    """GitHub 上的工作流没有装科学计算库。沿用线上摘录时只能依赖标准库。"""
    lab.deliver("61")
    old, new = tmp_path / "old.json", tmp_path / "new.json"
    old.write_text(json.dumps(public_feed.collect(lab.root, now=AT)))
    run = lambda *args: subprocess.run([sys.executable, "-S", "-B", "-m", "rsi.public_feed", *args], cwd=ROOT,
                                       capture_output=True, text=True)
    result = run("--previous", str(old), "--out", str(new))
    assert result.returncode == 0, result.stderr
    assert json.loads(new.read_text()) == json.loads(old.read_text())
    old.write_text("{}")
    assert run("--previous", str(old), "--out", str(tmp_path / "x.json")).returncode != 0
    assert not (tmp_path / "x.json").exists() and run("--out", str(tmp_path / "y.json")).returncode == 2


def test_host_timer_publishes_without_an_agent():
    unit = (ROOT / "deployment/systemd/research-publish.service").read_text()
    assert "--workspace runs/research" in unit and "--push" in unit and "codex" not in unit
    assert "OnUnitInactiveSec=30min" in (ROOT / "deployment/systemd/research-publish.timer").read_text()
