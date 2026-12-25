"""00§4、§5.2：外网代码分级、负责人操作和管理员一次性设置。只用内存与替身，不访问 GitHub。"""

import json
import os
from pathlib import Path
import shutil
import subprocess
import textwrap

import pytest


ROOT = Path(__file__).resolve().parents[1]
GITHUB = ROOT / ".github"


def test_no_github_review_grant():
    flow = (GITHUB/"workflows/audit.yml").read_text()
    assert "pull-requests: write" not in flow and "APPROVE" not in flow
    assert "context=audit-v2" in flow and "m9-full/" not in flow
    assert "PANEL_AUDITOR_ID" not in flow and "  status:" not in flow
    assert "github.event.repository.owner.id" in flow and "github.event.sender.id" in flow
    assert "github.event.action" in flow and "ready_for_review" in flow
    assert "pull_request_review" not in flow and "issues: write" not in flow
    assert ".base.sha == env.BASE_SHA" in flow and ".head.sha == env.HEAD_SHA" in flow
    assert 'git merge-base --is-ancestor "$BASE_SHA" "$HEAD_SHA"' in flow


def _fake_cli(tmp_path, program, **overrides):
    gh = tmp_path / "gh"
    gh.write_text("#!/bin/bash\nset -eu\n" + program)
    gh.chmod(0o700)
    return dict(os.environ, PATH=str(tmp_path)+os.pathsep+os.environ["PATH"], STUB=str(tmp_path), **overrides)


@pytest.mark.parametrize("case", ["ok", "old", "wrong_app", "voting", "moved"])
def test_setup_no_review_keeps_status_checks(tmp_path, case):
    # 只模拟 REST 返回值。主干未安装或检查来源不符时，不能撤销旧审批票。
    if not all(shutil.which(tool) for tool in ("bash", "jq", "git")):
        script = (GITHUB/"setup-governance.sh").read_text()
        assert '"required_approving_review_count": 0' in script and '"require_last_push_approval": false' in script
        return
    env = _fake_cli(tmp_path, r"""
case "$2" in
  */git/ref/heads/main)
    if [[ "$CASE" == moved && -f "$STUB/settings" ]]; then echo def; else echo abc; fi ;;
  */contents/*)
    file=${2#*/contents/}
    if [[ "$CASE" == old ]]; then echo old; else git hash-object "${file%%[?]*}"; fi ;;
  */check-runs*) echo 123 ;;
  */protection)
    echo '{"required_pull_request_reviews":{"required_approving_review_count":1},
      "required_conversation_resolution":{"enabled":true},
      "required_status_checks":{"checks":[{"context":"audit","app_id":null},
        {"context":"checks","app_id":123},{"context":"extra","app_id":456}]}}' ;;
  -X)
    echo "$@" >> "$STUB/calls"
    case "$3:$4" in
      PATCH:*/required_status_checks) cat > "$STUB/settings" ;;
      PATCH:*/required_pull_request_reviews) cat > "$STUB/reviews" ;;
      PUT:*/actions/permissions/workflow) ;;
      *) exit 5 ;;
    esac ;;
  */required_status_checks)
    if [[ "$CASE" == wrong_app ]]; then sed 's/123/321/g' "$STUB/settings"; else cat "$STUB/settings"; fi ;;
  */required_pull_request_reviews) cat "$STUB/reviews" ;;
  */actions/permissions/workflow)
    if [[ "$CASE" == voting ]]; then echo '{}'
    else echo '{"default_workflow_permissions":"read","can_approve_pull_request_reviews":false}'; fi ;;
  *) exit 3 ;;
esac
""", CASE=case)
    run = subprocess.run(["bash",str(GITHUB/"setup-governance.sh"),"owner/repo"],cwd=ROOT,env=env,capture_output=True)
    if case != "ok":
        assert run.returncode and not (tmp_path/"reviews").exists()
        if case == "old":
            assert not (tmp_path/"calls").exists()
        return
    assert run.returncode == 0, run.stderr
    assert json.loads((tmp_path/"reviews").read_bytes()) == dict(
        required_approving_review_count=0, require_last_push_approval=False)
    assert json.loads((tmp_path/"settings").read_bytes()) == dict(strict=True,checks=[
        dict(context="extra",app_id=456),dict(context="audit-v2",app_id=123)])
    assert "can_approve_pull_request_reviews=false" in (tmp_path/"calls").read_text()


@pytest.mark.parametrize("level,case,expected", [
    ("recovery", "ok", "success"), ("recovery", "failure", "failure"), ("recovery", "cancelled", "failure"),
    ("recovery", "none", "failure"), ("recovery", "moved", None), ("recovery", "old", None),
    ("ordinary", "none", "success"), ("equivalent", "ok", "success"),
    ("equivalent", "none", "failure"), ("equivalent", "cancelled", "failure"),
    ("equivalent", "failure", "failure"), ("version", "ok", "failure"), ("other", "ok", "failure"),
    ("ordinary", "old", None), ("protected", "draft", None), ("equivalent", "moved", None),
    ("owner", "closed", None), ("protected", "pr", None), ("protected", "target", None),
    *((level, case, "success" if case == "ok" else "pending")
      for level in ("owner", "protected") for case in
      ("ok", "opened", "reopened", "synchronize", "sender", "actor", "missing", "organization",
       "bot", "again", "dispatch", "zero")),
])
def test_workflow_status(tmp_path, level, case, expected):
    # 从实际工作流取写入步骤。只核对当前 PR 的可信事件，不发出任何真实请求。
    flow = (GITHUB/"workflows/audit.yml").read_text()
    step = textwrap.dedent(flow.rsplit("        run: |\n", 1)[1])
    if not all(shutil.which(tool) for tool in ("bash", "jq")):
        assert "case" in step and "ready_for_review" in step and ".draft | not" in step
        return
    base, head = "a"*40, "b"*40
    pull = dict(state="closed" if case == "closed" else "open", number=8 if case == "pr" else 7,
                draft=case == "draft", user=dict(id=7),
                base=dict(ref="other" if case == "target" else "main", sha="c"*40 if case == "moved" else base),
                head=dict(sha="d"*40 if case == "old" else head))
    (tmp_path/"pr").write_text(json.dumps(pull))
    owner = "" if case == "missing" else "0" if case == "zero" else "51"
    env = _fake_cli(tmp_path, r"""
case "$2" in
  repos/test/repo/pulls/7) cat "$STUB/pr" ;;
  repos/test/repo/statuses/"$HEAD_SHA") echo "$@" > "$STUB/status" ;;
  *) exit 3 ;;
esac
""", GITHUB_REPOSITORY="test/repo", PR="7", BASE_SHA=base, HEAD_SHA=head, LEVEL=level,
        EXAMPLES="success" if case == "ok" else case,
        GITHUB_EVENT_NAME="workflow_dispatch" if case == "dispatch" else "pull_request_target",
        EVENT_ACTION=case if case in ("opened", "reopened", "synchronize") else "ready_for_review",
        OWNER_TYPE="Organization" if case == "organization" else "User",
        OWNER_ID=owner, SENDER_ID="8" if case == "sender" else owner,
        SENDER_TYPE="Bot" if case == "bot" else "User", GITHUB_ACTOR_ID="8" if case == "actor" else owner,
        GITHUB_RUN_ATTEMPT="2" if case == "again" else "1")
    run = subprocess.run(["bash", "-c", step], cwd=ROOT, env=env, capture_output=True)
    status = tmp_path / "status"
    if expected is None:
        assert run.returncode and not status.exists()
    else:
        assert run.returncode == 0, run.stderr
        assert "context=audit-v2 -f state=" + expected in status.read_text()


def test_daily_pr_does_not_require_full_checks():
    # 普通 PR 不触发全套验收，主干分级和回执不得等待已撤下的门禁。
    checks = (GITHUB/"workflows/checks.yml").read_text()
    assert "workflow_dispatch:" in checks and "  push:" not in checks
    assert "paths: ['.github/workflows/checks.yml']" in checks
    flow = (GITHUB/"workflows/audit.yml").read_text()
    assert "pull_request_target:" in flow and "workflows: [checks]" not in flow
    assert "workflows/checks.yml" not in flow and "tools.check --full" not in flow
    assert flow.count("ref: ${{ github.sha }}") == flow.count("actions/checkout@") == 2
    assert "github.event.pull_request.head.sha" in flow and "github.event.pull_request.number" in flow
    assert "workflows: [protected-examples]" in flow
    assert ("(needs.scope.outputs.level == 'equivalent' || needs.scope.outputs.level == 'recovery') "
            "== (github.event_name == 'workflow_run')") in flow
    assert "github.event.workflow_run.path == '.github/workflows/protected-examples.yml'" in flow
    script = (GITHUB/"setup-governance.sh").read_text()
    assert 'context:"checks"' not in script and 'context:"audit-v2"' in script
    assert 'check_name=checks' not in script


def test_equivalence_keeps_its_own_read_only_acceptance():
    # 不能把候选交给有权写状态的 pull_request_target 执行。
    samples = (GITHUB/"workflows/protected-examples.yml").read_text()
    assert "  pull_request:" in samples and "paths: [PROTECTED_VERSION]" in samples
    assert "pull_request_target:" not in samples and "write" not in samples
    assert "persist-credentials: false" in samples and "contents: read" in samples
    assert samples.index("if: steps.scope.outputs.compare == 'true'") < samples.index("pip install")
    assert 'cd "$RUNNER_TEMP/base"' in samples and samples.count("evaluator.cli samples") == 2
    assert 'diff -u "$RUNNER_TEMP/before" "$RUNNER_TEMP/after"' in samples
    assert "python3 -m tools.check --full" in samples


def test_recovery_always_uses_read_only_comparison():
    audit = (GITHUB / "workflows/audit.yml").read_text()
    checks = (GITHUB / "workflows/protected-examples.yml").read_text()
    assert 'elif .recovery then "recovery"' in audit and "needs.scope.outputs.level == 'recovery'" in audit
    assert "equivalent|recovery)" in audit and "github.event_name == 'workflow_run'" in audit
    assert '.equivalent == true or .recovery == true' in checks and 'cd "$RUNNER_TEMP/base"' in checks
    assert 'python3 -m tools.check --full' in checks and 'statuses: write' not in checks


@pytest.fixture
def evidence(monkeypatch):
    import importlib.util
    spec = importlib.util.spec_from_file_location("merged_audit", GITHUB/"merged_audit.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    monkeypatch.setenv("GITHUB_REPOSITORY", m.REPO)
    owner = dict(id=m.OWNER, type="User")
    repo = dict(full_name=m.REPO, owner=owner)
    tree = dict(sha="a"*40)
    docs = {
        "pulls/286": dict(number=286, state="closed", merged=True, draft=False, merged_at="03",
                          merge_commit_sha=m.MERGE, merged_by=owner,
                          head=dict(sha=m.HEAD, repo=repo), base=dict(sha=m.BASE, ref="main", repo=repo)),
        "git/commits/"+m.MERGE: dict(sha=m.MERGE, parents=[dict(sha=m.BASE), dict(sha=m.HEAD)], tree=tree),
        "git/commits/"+m.HEAD: dict(tree=tree),
        "issues/286/timeline?per_page=100": [
            dict(event="ready_for_review", id=40659195191, actor=owner, created_at="01"),
            dict(event="merged", id=40659203957, actor=owner, created_at="03", commit_id=m.MERGE)],
        "actions/runs/51725431442": dict(id=51725431442, event="pull_request_target",
            path=".github/workflows/audit.yml", head_sha=m.HEAD, run_attempt=1, actor=owner,
            created_at="02", conclusion="failure"),
        "actions/runs/51725431442/jobs": dict(jobs=[
            dict(name="scope", conclusion="success"),
            dict(name="audit", conclusion="failure", started_at="04",
                 steps=[dict(name="Run set -euo pipefail", conclusion="failure")])]),
        "actions/runs/51725431096": dict(event="pull_request", head_sha=m.HEAD,
            path=".github/workflows/protected-examples.yml", conclusion="success"),
        "commits/"+m.HEAD+"/statuses?per_page=100": [],
    }
    monkeypatch.setattr(m, "get", docs.__getitem__)
    return m, docs


@pytest.mark.parametrize("case", ["ok", "squash", "closed", "base", "head", "tree", "parents",
                                   "owner", "synchronize", "rerun", "scope", "early", "examples", "existing"])
def test_merged_replay(evidence, case):
    m, docs = evidence
    pr = docs["pulls/286"]
    commit = docs["git/commits/"+m.MERGE]
    events = docs["issues/286/timeline?per_page=100"]
    jobs = docs["actions/runs/51725431442/jobs"]["jobs"]
    if case == "squash":
        commit["parents"].pop()
        assert m.merged(m.REPO, pr, 286, m.BASE, m.HEAD) == m.MERGE
        return
    if case == "ok":
        m.replay()
        return
    if case == "closed":
        pr["merged"] = False
    elif case in ("base", "head"):
        pr[case]["sha"] = "c"*40
    elif case == "tree":
        commit["tree"] = dict(sha="b"*40)
    elif case == "parents":
        commit["parents"].reverse()
    elif case == "owner":
        events[0]["actor"] = dict(id=1, type="User")
    elif case == "synchronize":
        events.insert(1, dict(event="committed"))
    elif case == "rerun":
        docs["actions/runs/51725431442"]["run_attempt"] = 2
    elif case == "scope":
        jobs[0]["conclusion"] = "failure"
    elif case == "early":
        jobs[1]["started_at"] = "02"
    elif case == "examples":
        docs["actions/runs/51725431096"]["conclusion"] = "failure"
    elif case == "existing":
        docs["commits/"+m.HEAD+"/statuses?per_page=100"].append(dict(context="audit-v2", state="failure"))
    with pytest.raises(ValueError):
        m.replay()


@pytest.mark.parametrize("fault", ["none", "wrong_owner", "changed_tree", "old_status", "rerun"])
def test_transition_replay(evidence, fault):
    """00 §5.2。切换版本的历史证据不能与上一批混用。"""
    m, docs = evidence
    pr = docs["pulls/287"] = docs.pop("pulls/286")
    pr.update(number=287, merge_commit_sha=m.FIX_MERGE)
    pr["base"]["sha"] = m.MERGE
    pr["head"]["sha"] = m.FIX_HEAD
    events = docs["issues/287/timeline?per_page=100"] = docs.pop("issues/286/timeline?per_page=100")
    events[0]["id"] = 40667902941
    events[1].update(id=40667913412, commit_id=m.FIX_MERGE)
    docs["git/commits/"+m.FIX_HEAD] = docs.pop("git/commits/"+m.HEAD)
    commit = docs["git/commits/"+m.FIX_MERGE] = docs.pop("git/commits/"+m.MERGE)
    commit.update(sha=m.FIX_MERGE, parents=[dict(sha=m.MERGE), dict(sha=m.FIX_HEAD)])
    audit = docs["actions/runs/51740128825"] = docs.pop("actions/runs/51725431442")
    audit.update(id=51740128825, head_sha=m.FIX_HEAD)
    docs["actions/runs/51740128825/jobs"] = docs.pop("actions/runs/51725431442/jobs")
    docs["commits/"+m.FIX_HEAD+"/statuses?per_page=100"] = []
    if fault == "none":
        m.transition()
        return
    if fault == "wrong_owner":
        audit["actor"] = dict(id=9)
    elif fault == "changed_tree":
        commit["tree"] = dict(sha="c"*40)
    elif fault == "old_status":
        docs["commits/"+m.FIX_HEAD+"/statuses?per_page=100"].append(dict(context="audit-v2"))
    else:
        audit["run_attempt"] = 2
    with pytest.raises(ValueError):
        m.transition()
