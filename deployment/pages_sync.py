"""07§5。让公开研究页跟上主干和最新公开快照，并核对线上文件。主机和 GitHub Actions 共用。

    python3 deployment/pages_sync.py --repo . --workspace runs/research --push --verify <网址>     # 研究主机，定时
    python3 deployment/pages_sync.py --repo . [--system 新摘录.json] [--followup 新批次.json] --push --verify <网址>

页面源码一律取自远端主干，不取当前工作区。数据取自 `public-pages` 上已核验的快照，可另附一份
新的公开摘录。内容核验仍由 `tools.research_pages` 完成，核验不过时保留线上旧版并报错。
给出 `--workspace` 时，由主干版 `rsi.public_feed` 重新核验回传件并只取白名单字段，写进 `latest.json`
的 `research`。主干版 `rsi.registry_public` 随后同步工作区登记，写进 `registry`。两者都不进构建器：构建器属于冻结配方绑定的交付代码，改动会使旧回执失去可比性。
本文件不随训练包安装，自己不读回传原件、密钥或标签，也不判断研究结论。
"""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request

BRANCH = "public-pages"
PARTS = dict(formal="progress", pilot="pilot", bridge="bridge", grouping="grouping", system="system")
STALE_HOURS = 24


class SyncError(RuntimeError):
    """已说明原因的失败。线上仍是上一份完整快照。"""


def git(repo, *args, data=None, env=None):
    result = subprocess.run(["git", "-C", str(repo), *args], input=data, capture_output=True,
                            env=dict(os.environ, **(env or {})))
    if result.returncode:
        raise SyncError(f"git {args[0]} 失败：{result.stderr.decode(errors='replace').strip()[-400:]}")
    return result.stdout


def export(repo, ref, target):
    """只读取指定提交的文件。拒绝链接，避免把仓库外内容带进公开目录。"""
    target.mkdir(parents=True)
    with tarfile.open(fileobj=io.BytesIO(git(repo, "archive", "--format=tar", ref))) as archive:
        archive.extractall(target, filter="data")
    if any(p.is_symlink() for p in target.rglob("*")):
        raise SyncError(f"{ref} 含有链接，拒绝构建")


def compose(public, scratch, system=None, followup=()):
    """把已公开的快照拆回构建器输入。新摘录只能追加或向前更新，不能让页面回到更早的时间。"""
    latest = json.loads((public / "latest.json").read_bytes())
    args = []
    for field, name in PARTS.items():
        source = system if field == "system" and system else None
        if source is None and field not in latest:
            continue
        doc = json.loads(Path(source).read_bytes()) if source else latest[field]
        if source and "system" in latest and doc["at"] < latest["system"]["at"]:
            raise SyncError("新的系统摘录早于线上数据，拒绝回退")
        path = scratch / (name + ".json")
        path.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
        args += ["--" + name, str(path)]
    rows = list(latest.get("followups", []))
    known = {row["study"]: i for i, row in enumerate(rows)}
    for item in followup:
        row = json.loads(Path(item).read_bytes())
        i = known.get(row["study"])
        if i is None:
            known[row["study"]] = len(rows)
            rows.append(row)
        elif row != rows[i]:
            # 同一批只能向前更新。已核验的读数是历史，不能被后来的摘录改写。
            if rows[i]["verified"] or row["date"] < rows[i]["date"]:
                raise SyncError("该批已经核验或摘录更旧，拒绝改写线上记录")
            rows[i] = row
    for i, row in enumerate(rows):
        path = scratch / f"next-{i:04d}.json"
        path.write_text(json.dumps(row, ensure_ascii=False), encoding="utf-8")
        args += ["--followup", str(path)]
    study, = public.glob("study-*.json")
    return ["--study", str(study), *args]


def build(code, inputs, out):
    result = subprocess.run([sys.executable, "-B", "-m", "tools.research_pages", "--source", "doc/research",
                             *inputs, "--out", str(out)], cwd=code, capture_output=True, text=True)
    if result.returncode:
        raise SyncError("构建核验未通过，保留线上旧版：" + (result.stderr or result.stdout).strip()[-600:])


def attach(code, public, out, scratch, workspace=None):
    """附上研究回传摘录。没有工作区时核验并沿用线上那份，免得工作流重建页面时把它丢掉。"""
    old = json.loads((public / "latest.json").read_bytes()).get("research")
    if old is None and workspace is None:
        return None, []
    args = ["--out", str(scratch / "research-new.json")]
    if old is not None:
        (scratch / "research-old.json").write_text(json.dumps(old), encoding="utf-8")
        args += ["--previous", str(scratch / "research-old.json")]
    if workspace is not None:
        args += ["--workspace", str(workspace)]
    result = subprocess.run([sys.executable, "-B", "-m", "rsi.public_feed", *args], cwd=code,
                            capture_output=True, text=True)
    if result.returncode:
        raise SyncError("研究回传摘录未生成，保留线上旧版：" + (result.stderr or result.stdout).strip()[-600:])
    feed = json.loads((scratch / "research-new.json").read_bytes())
    latest = json.loads((out / "latest.json").read_bytes())
    (out / "latest.json").write_text(json.dumps(dict(latest, research=feed), ensure_ascii=False, sort_keys=True,
                                                separators=(",", ":")) + "\n", encoding="utf-8")
    return feed, json.loads(result.stdout)["changed"]


def register(code, public, out, scratch, workspace=None, repo=None):
    """附上统一登记的公开投影。看板的问题、结论和目标层级都取自它。登记断链或回退时整体停止。"""
    if not (code / "rsi/registry_public.py").exists():
        return None      # 旧版主干没有登记
    args = ["--code", str(code), "--latest", str(out / "latest.json"), "--previous", str(public / "latest.json"),
            "--out", str(scratch / "registry.json")]
    if workspace is not None:
        args += ["--workspace", str(workspace), *(["--repo", str(repo)] if repo else [])]
    result = subprocess.run([sys.executable, "-B", "-m", "rsi.registry_public", *args], cwd=code,
                            capture_output=True, text=True)
    if result.returncode:
        raise SyncError("研究登记未生成，保留线上旧版：" + (result.stderr or result.stdout).strip()[-600:])
    doc = json.loads((scratch / "registry.json").read_bytes())
    if doc is not None:
        latest = json.loads((out / "latest.json").read_bytes())
        (out / "latest.json").write_text(json.dumps(dict(latest, registry=doc), ensure_ascii=False, sort_keys=True,
                                                    separators=(",", ":")) + "\n", encoding="utf-8")
    return doc


def devices(code, public, out, samples=None):
    """07 §5.4。与研究登记共用本次构建。GitHub 重建没有新样本，也须核验并保留未过期的观测。"""
    previous, latest = public / "latest.json", out / "latest.json"
    if samples is None and "devices" not in json.loads(previous.read_bytes()):
        return None
    args = ["--previous", str(previous.absolute()), "--latest", str(latest.absolute())]
    if samples is not None:
        args += ["--samples", str(samples.absolute())]
    result = subprocess.run([sys.executable, "-B", "-m", "deployment.device_samples", *args],
                            cwd=code, capture_output=True)
    if result.returncode:
        raise SyncError("07 §5.4：设备采样未通过核验，保留线上版本")
    return json.loads(latest.read_bytes()).get("devices")


def digests(folder):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(folder.iterdir()) if p.is_file()}


def commit(repo, parent, out, message):
    """不切换任何工作区。用独立索引生成提交，只含本次构建的文件。"""
    with tempfile.TemporaryDirectory() as tmp:
        env = dict(GIT_INDEX_FILE=str(Path(tmp) / "index"), GIT_AUTHOR_NAME="panel-lab pages",
                   GIT_AUTHOR_EMAIL="pages@localhost", GIT_COMMITTER_NAME="panel-lab pages",
                   GIT_COMMITTER_EMAIL="pages@localhost")
        for path in sorted(out.iterdir()):
            blob = git(repo, "hash-object", "-w", "--no-filters", str(path)).decode().strip()
            git(repo, "update-index", "--add", "--cacheinfo", f"100644,{blob},{path.name}", env=env)
        tree = git(repo, "write-tree", env=env).decode().strip()
        return git(repo, "commit-tree", tree, "-p", parent, data=message.encode(), env=env).decode().strip()


def publish(repo, remote, *, system=None, followup=(), workspace=None, samples=None, push=False, attempts=3):
    """重建并推送。期间有别的发布时按最新快照重来，不强推，不覆盖别人的数据。"""
    for attempt in range(1, attempts + 1):
        git(repo, "fetch", "--no-tags", remote, f"+refs/heads/main:refs/remotes/{remote}/main",
            f"+refs/heads/{BRANCH}:refs/remotes/{remote}/{BRANCH}")
        main, live = (git(repo, "rev-parse", f"refs/remotes/{remote}/{b}").decode().strip() for b in ("main", BRANCH))
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            export(repo, main, tmp / "code")
            export(repo, live, tmp / "public")
            (tmp / "scratch").mkdir()
            build(tmp / "code", compose(tmp / "public", tmp / "scratch", system, followup), tmp / "out")
            feed, changed = attach(tmp / "code", tmp / "public", tmp / "out", tmp / "scratch", workspace)
            book = register(tmp / "code", tmp / "public", tmp / "out", tmp / "scratch", workspace, Path(repo).absolute())
            readings = devices(tmp / "code", tmp / "public", tmp / "out", samples)
            files = digests(tmp / "out")
            latest = json.loads((tmp / "out/latest.json").read_bytes())
            times = [part["at"] for part in (latest.get("system"), feed) if part and "at" in part]
            result = dict(source=main, files=files, data_at=max(times, default=None), attempts=attempt)
            if readings is not None:
                result["sampled_at"] = max((p["rows"][-1][0] for p in readings["pools"]), default=None)
            if feed:
                result.update(research_runs=len(feed["runs"]), research_last=feed["runs"][-1]["date"] if feed["runs"] else None)
            if book:
                result.update(questions=len(book["questions"]), registry_problems=book["problems"])
            if changed:
                # 已公开的读数不改写。出入说明核验代码或原件变过，留给研究会话查。
                result["research_changed"] = changed
            if files == digests(tmp / "public"):
                return dict(result, state="unchanged", commit=live)
            new = commit(repo, live, tmp / "out", f"按 {main[:7]} 自动重建研究页\n")
            if not push:
                return dict(result, state="outdated", commit=live)
            try:
                git(repo, "push", remote, f"{new}:refs/heads/{BRANCH}")
            except SyncError as exc:
                error = exc
                time.sleep(attempt)
                continue
            return dict(result, state="published", commit=new)
    raise SyncError(f"连续 {attempts} 次未能推送：{error}")


def fetch(url):
    request = urllib.request.Request(url, headers={"Cache-Control": "no-cache", "User-Agent": "pages-sync"})
    with urllib.request.urlopen(request, timeout=20) as response:
        return response.read()


def verify(site, files, *, timeout, read=fetch, sleep=time.sleep, clock=time.monotonic):
    """推送成功不等于已经上线。逐个核对线上文件摘要，返回仍不一致的文件名。"""
    end = clock() + timeout
    while True:
        wrong = []
        for name, expected in files.items():
            if name == ".nojekyll":  # 仅供 Pages 构建使用，不作为页面内容提供。
                continue
            try:
                body = read(f"{site.rstrip('/')}/{name}?v={expected[:12]}-{int(clock())}")
                if hashlib.sha256(body).hexdigest() != expected:
                    wrong.append(name)
            except OSError:
                wrong.append(name)
        if not wrong or clock() >= end:
            return wrong
        sleep(15)


def rebuild(command):
    """工作流令牌推送的提交不触发分支式 Pages 构建，漏触发时也用同一入口补一次。"""
    result = subprocess.run(command, capture_output=True, text=True)
    return result.returncode == 0


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--remote", default="origin")
    parser.add_argument("--system", type=Path, help="tools.system_monitor 生成的公开摘录")
    parser.add_argument("--device-samples", type=Path, help="迁移批次的 14 整数观测专用目录，只读")
    parser.add_argument("--followup", type=Path, action="append", default=[], help="按登记顺序追加的公开批次摘录")
    parser.add_argument("--workspace", type=Path, help="研究工作区。从已核验的回传件自动生成公开摘录，只在研究主机上用")
    parser.add_argument("--push", action="store_true", help="有变化时推送静态分支，省略时只报告是否过期")
    parser.add_argument("--verify", metavar="URL", help="核对线上文件，超时后请求重新构建并再核对一次")
    parser.add_argument("--timeout", type=int, default=600)
    # 命令自身带 -X、--silent 等选项。REMAINDER 原样收下其后全部参数，因此必须放在最后。
    parser.add_argument("--rebuild", nargs=argparse.REMAINDER, metavar="CMD",
                        help="请求 Pages 重新构建的完整命令，须放在最后，其后的参数全部归它")
    args = parser.parse_args()
    if args.rebuild == []:
        parser.error("--rebuild 后缺少命令")
    try:
        result = publish(args.repo.resolve(), args.remote, system=args.system, followup=args.followup,
                         workspace=args.workspace and args.workspace.resolve(), samples=args.device_samples, push=args.push)
        if args.verify and result["state"] != "outdated":
            if result["state"] == "published" and args.rebuild:
                rebuild(args.rebuild)
            wrong = verify(args.verify, result["files"], timeout=args.timeout)
            if wrong and args.rebuild and rebuild(args.rebuild):
                wrong = verify(args.verify, result["files"], timeout=args.timeout)
            result["online"] = not wrong
            if wrong:
                raise SyncError("线上文件与已推送版本不一致：" + "、".join(wrong))
    except (SyncError, OSError, ValueError, KeyError) as exc:
        print(json.dumps(dict(state="failed", reason=str(exc)), ensure_ascii=False))
        return 1
    age = (time.time() - result["data_at"]) / 3600 if result["data_at"] else None
    result["data_age_hours"] = age and round(age, 1)
    # 页面版本最新不代表科研数据最新。没有新摘录时如实提示，不改写数据时间。
    result["data_stale"] = age is None or age > STALE_HOURS
    del result["files"]
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
