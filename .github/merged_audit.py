"""00 §5.2 第 7、10 项。仅读取 GitHub 的合入证据，不执行候选代码，不写状态。"""
import json
import os
import re
import subprocess
import sys

REPO = "risogorrindo634-commits/panel-lab"
BASE = "bf53a2955a5b6e1ed3aa09608e06ddf761e8f70e"
HEAD = "4891656d730fe0d16c877c43355aad1e68b763a8"
MERGE = "f5400d41526ea4fe72838ca1ad07f0f4ddb6612c"
OWNER = 346497126


def require(ok, reason):
    if not ok:
        raise ValueError("00 §5.2：合入核验失败，" + reason)


def get(path):
    return json.loads(subprocess.check_output(
        ["gh", "api", "repos/" + os.environ["GITHUB_REPOSITORY"] + "/" + path]))


def merged(repo, pull, number, base, head):
    require(pull["state"] == "closed" and pull["merged"] is True and pull["draft"] is False
            and pull["number"] == number and pull["base"]["ref"] == "main"
            and pull["base"]["repo"]["full_name"] == repo
            and pull["base"]["sha"] == base and pull["head"]["sha"] == head, "PR 或提交不符")
    sha = pull["merge_commit_sha"]
    require(all(re.fullmatch("[0-9a-f]{40}", x) for x in (base, head, sha)), "提交格式异常")
    commit = get("git/commits/" + sha)
    # 已由 scope 检查主干是候选的祖先。普通合并和压缩合并均须与受审树逐字节相同。
    require(commit["sha"] == sha and [p["sha"] for p in commit["parents"]] in ([base, head], [base])
            and commit["tree"]["sha"] == get("git/commits/" + head)["tree"]["sha"], "合入父链或内容改变")
    return sha


def replay():
    """仅核对原工作流因合入竞态未写出状态的 #286，禁止传入其他目标。"""
    require(os.environ["GITHUB_REPOSITORY"] == REPO, "目标仓库不符")
    pull = get("pulls/286")
    require(merged(REPO, pull, 286, BASE, HEAD) == MERGE
            and pull["head"]["repo"]["full_name"] == REPO
            and pull["base"]["repo"]["owner"]["id"] == OWNER
            and pull["base"]["repo"]["owner"]["type"] == "User"
            and pull["merged_by"]["id"] == OWNER, "不是原始负责人合入")
    timeline = get("issues/286/timeline?per_page=100")
    require(len(timeline) < 100, "事件未读全")
    ready, = (e for e in timeline if e["event"] == "ready_for_review")
    done, = (e for e in timeline if e["event"] == "merged")
    require(ready["id"] == 40659195191 and done["id"] == 40659203957
            and done["commit_id"] == MERGE and done["created_at"] == pull["merged_at"]
            and all(e["actor"]["id"] == OWNER and e["actor"]["type"] == "User" for e in (ready, done))
            and timeline.index(done) == timeline.index(ready) + 1, "原始采纳事件不匹配")
    audit = get("actions/runs/51725431442")
    require(audit["id"] == 51725431442 and audit["event"] == "pull_request_target"
            and audit["path"] == ".github/workflows/audit.yml" and audit["head_sha"] == HEAD
            and audit["run_attempt"] == 1 and audit["actor"]["id"] == OWNER
            and ready["created_at"] <= audit["created_at"] <= done["created_at"]
            and audit["conclusion"] == "failure", "原始运行不匹配")
    jobs = get("actions/runs/51725431442/jobs")["jobs"]
    scope, = (j for j in jobs if j["name"] == "scope")
    write, = (j for j in jobs if j["name"] == "audit")
    require(scope["conclusion"] == "success" and write["conclusion"] == "failure"
            and [s["name"] for s in write["steps"] if s["conclusion"] == "failure"]
            == ["Run set -euo pipefail"] and write["started_at"] >= done["created_at"], "失败阶段不符")
    examples = get("actions/runs/51725431096")
    require(examples["event"] == "pull_request" and examples["head_sha"] == HEAD
            and examples["path"] == ".github/workflows/protected-examples.yml"
            and examples["conclusion"] == "success", "受保护样例缺失")
    require(not any(s["context"] == "audit-v2" for s in get("commits/" + HEAD + "/statuses?per_page=100")),
            "已有状态，不覆盖")


if __name__ == "__main__":
    if sys.argv[1:] == ["replay-286"]:
        replay()
    else:
        merged(os.environ["GITHUB_REPOSITORY"], json.load(sys.stdin), int(os.environ["PR"]),
               os.environ["BASE_SHA"], os.environ["HEAD_SHA"])
