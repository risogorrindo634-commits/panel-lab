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


FIX_HEAD = "439f729b0f4379f8883f5f99b8677eda658958be"
FIX_MERGE = "f992b45855f730745f1c22533d3b1972d5769aab"


def _incident(number, base, head, merge, ready_id, done_id, run):
    """仅复用两次事故的同一套证据检查。目标不能由事件输入指定。"""
    require(os.environ["GITHUB_REPOSITORY"] == REPO, "目标仓库不符")
    pull = get(f"pulls/{number}")
    require(merged(REPO, pull, number, base, head) == merge
            and pull["head"]["repo"]["full_name"] == REPO
            and pull["base"]["repo"]["owner"]["id"] == OWNER
            and pull["base"]["repo"]["owner"]["type"] == "User"
            and pull["merged_by"]["id"] == OWNER, "不是原始负责人合入")
    timeline = get(f"issues/{number}/timeline?per_page=100")
    require(len(timeline) < 100, "事件未读全")
    ready, = (e for e in timeline if e["event"] == "ready_for_review")
    done, = (e for e in timeline if e["event"] == "merged")
    require(ready["id"] == ready_id and done["id"] == done_id
            and done["commit_id"] == merge and done["created_at"] == pull["merged_at"]
            and all(e["actor"]["id"] == OWNER and e["actor"]["type"] == "User" for e in (ready, done))
            and timeline.index(done) == timeline.index(ready) + 1, "原始采纳事件不匹配")
    audit = get(f"actions/runs/{run}")
    require(audit["id"] == run and audit["event"] == "pull_request_target"
            and audit["path"] == ".github/workflows/audit.yml" and audit["head_sha"] == head
            and audit["run_attempt"] == 1 and audit["actor"]["id"] == OWNER
            and ready["created_at"] <= audit["created_at"] <= done["created_at"]
            and audit["conclusion"] == "failure", "原始运行不匹配")
    jobs = get(f"actions/runs/{run}/jobs")["jobs"]
    scope, = (j for j in jobs if j["name"] == "scope")
    write, = (j for j in jobs if j["name"] == "audit")
    require(scope["conclusion"] == "success" and write["conclusion"] == "failure"
            and [s["name"] for s in write["steps"] if s["conclusion"] == "failure"]
            == ["Run set -euo pipefail"] and write["started_at"] >= done["created_at"], "失败阶段不符")


def replay():
    """#286 修改了受保护包，额外核对原样例。"""
    _incident(286, BASE, HEAD, MERGE, 40659195191, 40659203957, 51725431442)
    examples = get("actions/runs/51725431096")
    require(examples["event"] == "pull_request" and examples["head_sha"] == HEAD
            and examples["path"] == ".github/workflows/protected-examples.yml"
            and examples["conclusion"] == "success", "受保护样例缺失")
    absent(HEAD)


def absent(head):
    statuses = get("commits/" + head + "/statuses?per_page=100")
    require(len(statuses) < 100 and not any(s["context"] == "audit-v2" for s in statuses),
            "已有状态或记录不全，不覆盖")


def transition():
    """#287 由旧审计器处理，只能通过后续已采纳版本核验。"""
    _incident(287, MERGE, FIX_HEAD, FIX_MERGE, 40667902941, 40667913412, 51740128825)
    absent(FIX_HEAD)


if __name__ == "__main__":
    if sys.argv[1:] == ["replay-286"]:
        replay()
    elif sys.argv[1:] == ["replay-287"]:
        transition()
    else:
        merged(os.environ["GITHUB_REPOSITORY"], json.load(sys.stdin), int(os.environ["PR"]),
               os.environ["BASE_SHA"], os.environ["HEAD_SHA"])
