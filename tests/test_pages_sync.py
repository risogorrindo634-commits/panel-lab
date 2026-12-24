"""07§5：研究页自动重建、核对和失败恢复。用本地裸仓代替远端，不访问网络。"""
import json
from pathlib import Path
import runpy
import subprocess
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
FLOW = ROOT / ".github/workflows/pages.yml"
BUILDER = '''"""替身构建器：产物只由源码和输入决定，与真实构建器同一命令行。"""
import argparse, json
from pathlib import Path
p = argparse.ArgumentParser()
for k in ("source", "study", "progress", "out", "system"): p.add_argument("--" + k, type=Path)
p.add_argument("--followup", type=Path, action="append", default=[])
a = p.parse_args()
latest = dict(formal=json.loads(a.progress.read_text()), system=json.loads(a.system.read_text()),
              followups=[json.loads(x.read_text()) for x in a.followup])
if latest["system"].get("bad"): raise SystemExit("摘录不在已审范围内")
a.out.mkdir()
(a.out / "latest.json").write_text(json.dumps(latest))
(a.out / "index.html").write_text((a.source / "index.html").read_text())
(a.out / a.study.name).write_bytes(a.study.read_bytes())
(a.out / ".nojekyll").write_bytes(b"")
'''


def git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *args],
                          check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def site(tmp_path):
    api = SimpleNamespace(**runpy.run_path(str(ROOT / "deployment/pages_sync.py")))
    remote, repo = tmp_path / "remote.git", tmp_path / "repo"
    git(tmp_path, "init", "-q", "--bare", "-b", "main", str(remote))
    git(tmp_path, "init", "-q", "-b", "main", str(repo))
    git(repo, "remote", "add", "origin", str(remote))
    (repo / "tools").mkdir()
    (repo / "tools/__init__.py").write_text("")
    (repo / "tools/research_pages.py").write_text(BUILDER)
    (repo / "doc/research").mkdir(parents=True)
    page = repo / "doc/research/index.html"

    def source(text):
        page.write_text(text)
        git(repo, "add", "-A")
        git(repo, "commit", "-qm", text)
        git(repo, "push", "-q", "origin", "main")

    source("v1")
    git(repo, "checkout", "-q", "--orphan", "public-pages")
    git(repo, "rm", "-rqf", ".")
    data = dict(formal={}, system=dict(at=100),
                followups=[dict(study="a", verified=True, date="1"), dict(study="b", verified=False, date="2")])
    for name, text in {"latest.json": json.dumps(data), "index.html": "v1", "study-x.json": "{}",
                       ".nojekyll": ""}.items():
        (repo / name).write_text(text)
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "pages")
    git(repo, "push", "-q", "origin", "public-pages")
    git(repo, "checkout", "-q", "main")
    show = lambda name: git(remote, "show", "public-pages:" + name)
    return SimpleNamespace(api=api, remote=remote, repo=repo, source=source, show=show, tmp=tmp_path)


def excerpt(site, name, **row):
    path = site.tmp / name
    path.write_text(json.dumps(row))
    return path


def test_only_changes_are_published(site):
    assert site.api.publish(site.repo, "origin", push=True)["state"] == "unchanged"
    site.source("v2")
    head = git(site.remote, "rev-parse", "public-pages")
    assert site.api.publish(site.repo, "origin")["state"] == "outdated"
    assert git(site.remote, "rev-parse", "public-pages") == head       # 不带 --push 只读
    result = site.api.publish(site.repo, "origin", push=True)
    assert result["state"] == "published" and site.show("index.html") == "v2"
    assert git(site.remote, "rev-parse", "public-pages^") == head      # 追加提交，保留历史
    assert set(git(site.remote, "ls-tree", "--name-only", "public-pages").split()) == set(result["files"])
    assert site.api.publish(site.repo, "origin", push=True)["state"] == "unchanged"


def test_worktree_never_leaks(site):
    # 未合入主干的本地改动和多余文件都不能上线。
    (site.repo / "doc/research/index.html").write_text("草稿")
    (site.repo / "secret.txt").write_text("x")
    assert site.api.publish(site.repo, "origin", push=True)["state"] == "unchanged"
    assert (site.repo / "doc/research/index.html").read_text() == "草稿"


def test_new_data_moves_forward_only(site):
    fresh = excerpt(site, "s.json", at=200)
    batch = excerpt(site, "b.json", study="b", verified=True, date="3")
    more = excerpt(site, "c.json", study="c", verified=False, date="4")
    for state in ("published", "unchanged"):                            # 重复提交同一批不会多出一条
        assert site.api.publish(site.repo, "origin", system=fresh, followup=[batch, more], push=True)["state"] == state
    latest = json.loads(site.show("latest.json"))
    assert latest["system"]["at"] == 200 and [r["study"] for r in latest["followups"]] == ["a", "b", "c"]
    assert latest["followups"][1]["verified"]
    for bad in (dict(system=excerpt(site, "old.json", at=150)),
                dict(followup=[excerpt(site, "a.json", study="a", verified=True, date="9")]),
                dict(followup=[excerpt(site, "c0.json", study="c", verified=False, date="1")])):
        with pytest.raises(site.api.SyncError, match="拒绝"):
            site.api.publish(site.repo, "origin", push=True, **bad)


def test_rejected_build_keeps_the_live_page(site):
    before = git(site.remote, "rev-parse", "public-pages")
    with pytest.raises(site.api.SyncError, match="保留线上旧版.*已审范围"):
        site.api.publish(site.repo, "origin", system=excerpt(site, "x.json", at=300, bad=True), push=True)
    assert git(site.remote, "rev-parse", "public-pages") == before


def test_concurrent_publish_is_rebuilt_not_overwritten(site, monkeypatch):
    # 推送前另有一份新数据上线。须按新数据重建，不能强推覆盖。
    site.source("v2")
    scope = site.api.publish.__globals__
    commit, raced = scope["commit"], []

    def race(repo, parent, out, message):
        new = commit(repo, parent, out, message)
        if not raced:
            raced.append(1)
            other = site.tmp / "other"
            git(site.tmp, "clone", "-q", "-b", "public-pages", str(site.remote), str(other))
            data = json.loads((other / "latest.json").read_text())
            data["system"]["at"] = 500
            (other / "latest.json").write_text(json.dumps(data))
            git(other, "commit", "-qam", "同时发布")
            git(other, "push", "-q", "origin", "public-pages")
        return new

    monkeypatch.setitem(scope, "commit", race)
    monkeypatch.setattr(scope["time"], "sleep", lambda _: None)
    result = site.api.publish(site.repo, "origin", push=True)
    assert result["attempts"] == 2 and site.show("index.html") == "v2"
    assert json.loads(site.show("latest.json"))["system"]["at"] == 500


def test_online_files_are_compared_by_content(site):
    sha = lambda b: site.api.hashlib.sha256(b).hexdigest()
    files = {"index.html": sha(b"new"), "latest.json": sha(b"{}"), ".nojekyll": sha(b"")}
    now, seen = [0], []

    def read(url):
        seen.append(url)
        if "latest" in url and now[0] < 30:
            raise OSError("502")
        return b"{}" if "latest" in url else b"new" if now[0] >= 15 else b"old"

    args = dict(read=read, clock=lambda: now[0], sleep=lambda s: now.__setitem__(0, now[0] + s))
    assert site.api.verify("https://x/", files, timeout=60, **args) == []
    assert now[0] == 30 and not any("nojekyll" in u for u in seen)
    now[0] = 0
    assert site.api.verify("https://x/", files, timeout=10, **args) == ["latest.json"]   # 超时如实报出


def test_workflow_runs_main_only_with_narrow_rights():
    flow = FLOW.read_text()
    assert "pull_request" not in flow and "workflow_run" not in flow       # 候选代码不能取得写权限
    assert "if: github.ref == 'refs/heads/main'" in flow and "ref: main" in flow
    assert "permissions: {}" in flow
    for right in ("statuses", "actions", "pull-requests", "id-token", "checks"):
        assert right + ": write" not in flow
    assert "schedule:" in flow and "--verify" in flow and "--force" not in flow
    code = (ROOT / "deployment/pages_sync.py").read_text()
    assert "--force" not in code and "refs/heads/main\"" not in code.split("def commit")[1]
