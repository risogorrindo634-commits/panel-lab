"""07§5：研究页自动重建、核对和失败恢复。用本地裸仓代替远端，不访问网络。"""
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import textwrap
import threading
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


COLLECTOR = '''"""替身采集器：命令行与 rsi.public_feed 相同。"""
import argparse, json
from pathlib import Path
p = argparse.ArgumentParser()
for k in ("workspace", "previous", "out"): p.add_argument("--" + k, type=Path)
a = p.parse_args()
if a.workspace and (a.workspace / "bad").exists(): raise SystemExit("回传件核验不过")
feed = json.loads(((a.workspace / "feed.json") if a.workspace else a.previous).read_text())
a.out.write_text(json.dumps(feed)); print(json.dumps(dict(changed=feed.get("changed", []))))
'''


def test_returns_reach_the_page_and_survive_rebuilds(site):
    """研究主机送出回传摘录后，工作流用新源码重建时不能把它丢掉。核验不过时线上不动。"""
    (site.repo / "rsi").mkdir()
    (site.repo / "rsi/__init__.py").write_text("")
    (site.repo / "rsi/public_feed.py").write_text(COLLECTOR)
    site.source("v2")
    work = site.tmp / "work"
    work.mkdir()
    feed = dict(at=900, runs=[dict(date="2026-12-24T00:00:00Z")])
    (work / "feed.json").write_text(json.dumps(feed))
    result = site.api.publish(site.repo, "origin", workspace=work, push=True)
    assert result["state"] == "published" and result["data_at"] == 900 and result["research_runs"] == 1
    assert json.loads(site.show("latest.json"))["research"] == feed
    assert site.api.publish(site.repo, "origin", workspace=work, push=True)["state"] == "unchanged"
    site.source("v3")
    assert site.api.publish(site.repo, "origin", push=True)["state"] == "published"          # 工作流没有工作区
    assert json.loads(site.show("latest.json"))["research"] == feed and site.show("index.html") == "v3"
    (work / "bad").write_text("")
    head = git(site.remote, "rev-parse", "public-pages")
    with pytest.raises(site.api.SyncError, match="保留线上旧版.*核验不过"):
        site.api.publish(site.repo, "origin", workspace=work, push=True)
    assert git(site.remote, "rev-parse", "public-pages") == head
    (work / "bad").unlink()
    (work / "feed.json").write_text(json.dumps(dict(feed, at=901, changed=["x"])))
    assert site.api.publish(site.repo, "origin", workspace=work, push=True)["research_changed"] == ["x"]


REGISTRY = '''"""替身登记：命令行与 rsi.registry_public 相同。"""
import argparse, json
from pathlib import Path
p = argparse.ArgumentParser()
for k in ("code", "latest", "previous", "workspace", "repo", "out"): p.add_argument("--" + k, type=Path)
a = p.parse_args()
if a.workspace and (a.workspace / "broken").exists(): raise SystemExit("登记断链")
if a.workspace and not (a.repo / ".git").exists(): raise SystemExit("没有收到仓库")
old = json.loads(a.previous.read_text()).get("registry")
doc = json.loads((a.workspace / "registry.json").read_text()) if a.workspace else old
a.out.write_text(json.dumps(doc))
'''


def test_registry_reaches_the_page_and_survives_rebuilds(site):
    """登记随回传一起上线。工作流没有工作区时沿用线上那份，断链时线上不动。"""
    (site.repo / "rsi").mkdir()
    (site.repo / "rsi/__init__.py").write_text("")
    (site.repo / "rsi/public_feed.py").write_text(COLLECTOR)
    site.source("v2")
    assert "questions" not in site.api.publish(site.repo, "origin", push=True)      # 旧主干没有登记模块
    (site.repo / "rsi/registry_public.py").write_text(REGISTRY)
    site.source("v3")
    assert "registry" not in json.loads(site.show("latest.json"))
    work = site.tmp / "work"
    work.mkdir()
    (work / "feed.json").write_text(json.dumps(dict(at=900, runs=[])))
    book = dict(questions=[dict(id="Q-0001")], problems=[dict(batch=7, reason="坏件")])
    (work / "registry.json").write_text(json.dumps(book))
    result = site.api.publish(site.repo, "origin", workspace=work, push=True)
    assert result["questions"] == 1 and result["registry_problems"] == book["problems"]
    assert json.loads(site.show("latest.json"))["registry"] == book
    site.source("v4")
    site.api.publish(site.repo, "origin", push=True)
    assert json.loads(site.show("latest.json"))["registry"] == book and site.show("index.html") == "v4"
    (work / "broken").write_text("")
    head = git(site.remote, "rev-parse", "public-pages")
    with pytest.raises(site.api.SyncError, match="研究登记未生成，保留线上旧版.*断链"):
        site.api.publish(site.repo, "origin", workspace=work, push=True)
    assert git(site.remote, "rev-parse", "public-pages") == head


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


class _Quiet(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


@pytest.fixture
def pages(site):
    """替身 Pages：只有收到构建请求才把静态分支放上线，与 GITHUB_TOKEN 推送后的真实行为一致。"""
    served, bin_, calls = site.tmp / "served", site.tmp / "bin", site.tmp / "calls"
    served.mkdir()
    bin_.mkdir()
    deploy = f'git --git-dir="{site.remote}" archive public-pages | tar -x -C "{served}"'
    subprocess.run(["bash", "-c", deploy], check=True)
    gh = bin_ / "gh"
    gh.write_text(f'#!/bin/bash\nprintf "%s\\n" "$@" > "{calls}"\n[ -z "$GH_FAIL" ] || exit 1\n{deploy}\n')
    gh.chmod(0o755)
    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(_Quiet, directory=str(served)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    env = dict(os.environ, PATH=f"{bin_}{os.pathsep}{os.environ['PATH']}", GH_TOKEN="x", GITHUB_REPOSITORY="o/r",
               SITE=f"http://127.0.0.1:{server.server_port}", GITHUB_STEP_SUMMARY=str(site.tmp / "summary"),
               NO_PROXY="127.0.0.1", no_proxy="127.0.0.1", GH_FAIL="")
    (site.repo / "deployment").mkdir()
    shutil.copy(ROOT / "deployment/pages_sync.py", site.repo / "deployment")
    yield SimpleNamespace(env=env, served=served, calls=calls)
    server.shutdown()
    server.server_close()


REBUILD = ["api", "-X", "POST", "repos/o/r/pages/builds", "--silent"]


def _workflow_step():
    """从实际工作流取出命令块原样执行，不另抄一份参数。"""
    return textwrap.dedent(FLOW.read_text().rsplit("        run: |\n", 1)[1])


@pytest.mark.skipif(not shutil.which("bash"), reason="需要 bash 执行工作流命令块")
def test_workflow_command_publishes_and_verifies(site, pages):
    site.source("v2")
    run = subprocess.run(["bash", "-e", "-c", _workflow_step()], cwd=site.repo, env=pages.env,
                         capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stdout + run.stderr
    result = json.loads(run.stdout)
    assert result["state"] == "published" and result["online"] is True
    assert pages.calls.read_text().splitlines() == REBUILD          # -X、--silent 原样交给 gh
    assert site.show("index.html") == "v2" == (pages.served / "index.html").read_text()
    assert json.loads((site.tmp / "summary").read_text()) == result
    # 没有变化时只核对线上，不重复请求构建。
    pages.calls.unlink()
    again = subprocess.run(["bash", "-e", "-c", _workflow_step()], cwd=site.repo, env=pages.env,
                           capture_output=True, text=True, timeout=60)
    assert again.returncode == 0 and json.loads(again.stdout)["state"] == "unchanged" and not pages.calls.exists()


def _cli(site, pages, *args, **env):
    return subprocess.run([sys.executable, "deployment/pages_sync.py", "--repo", ".", "--push", "--verify",
                           pages.env["SITE"], "--timeout", "0", *args], cwd=site.repo, env=dict(pages.env, **env),
                          capture_output=True, text=True, timeout=60)


def test_missed_build_is_reported_then_recovered(site, pages):
    """构建请求失败时如实报错。分支已是新版，下一次运行须重新请求构建，不能因没有新提交就跳过。"""
    site.source("v2")
    failed = _cli(site, pages, "--rebuild", "gh", *REBUILD, GH_FAIL="1")
    assert failed.returncode == 1 and "index.html" in json.loads(failed.stdout)["reason"]
    assert (pages.served / "index.html").read_text() == "v1" and site.show("index.html") == "v2"
    fixed = _cli(site, pages, "--rebuild", "gh", *REBUILD)
    assert fixed.returncode == 0, fixed.stdout + fixed.stderr
    assert json.loads(fixed.stdout)["state"] == "unchanged" and (pages.served / "index.html").read_text() == "v2"


def test_command_line_mistakes_stop_before_publishing(site, pages):
    site.source("v2")
    head = git(site.remote, "rev-parse", "public-pages")
    for args in (["--rebuild"], ["--unknown"]):
        assert _cli(site, pages, *args).returncode == 2
    assert git(site.remote, "rev-parse", "public-pages") == head and not pages.calls.exists()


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
