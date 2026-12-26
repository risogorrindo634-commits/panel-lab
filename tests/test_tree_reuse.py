"""04 §3：用合成回传检查跨批次强树复用。只模拟投递目录的只读身份。"""
from copy import deepcopy
import subprocess

import pytest

from launcher import pwm_training, transfer_jobs
from rsi import guard, register, registry, registry_import, registry_public, tree_reuse
from rsi.schema import Blocked, digest, read, save
from test_public_feed import AT, ROOT, lab  # noqa: F401
from test_register import NOW, control_sample
from test_research_replication import observation


def test_only_unreachable_neural_bodies_can_differ(tmp_path):
    code = (ROOT/"train.py").read_text()
    path = tmp_path/"train.py"
    def fingerprint(text):
        path.write_text(text)
        return tree_reuse._entry(path)

    changed = code.replace("    from model.adapter import check_training", "    assert False")
    assert changed != code and fingerprint(code) == fingerprint(changed)
    assert fingerprint(code) != fingerprint(code.replace("shuffle=False", "shuffle=True"))
    for edit in (lambda s: s.replace("return _train_trees(", "_train_trees("),
                 lambda s: s.replace("    return train_control(", "    f = _prepare\n    return train_control(")):
        assert fingerprint(edit(code)) != fingerprint(edit(changed))


def _close(folder, event):
    """为合成研究补齐首笔签收和清账，实际回传仍由 station.inspect 复核。"""
    body, summary = event["packet"], event["summary"]
    summary.update(trials=body["trials"], hours=body["card_hours"], queries=0, feedback=digest(body))
    head = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    prior = dict(rounds=0, trials=0, queries=0, card_hours=0)
    ack = dict(schema="research-accepted-v1", budget_id=event["budget_id"], prior=prior, closing="1"*64,
               authorization="a"*64, registration="2"*64, graph=body["graph"], workload="4"*64,
               study=body["study_sha256"], source=guard.code_digest(ROOT), request=None,
               first_job=body["rows"][0]["job"], dispatch="8"*64, commit=head)
    totals = dict(rounds=1, trials=body["trials"], card_hours=body["card_hours"], queries=0)
    closing = dict(authorization="a"*64, generation="e"*64, snapshot="9"*64, closed=True, pending=0, totals=totals)
    save(folder/"round-1.json", event)
    save(folder/"research-accepted.json", ack)
    save(folder/("closing-"+digest(closing)+".json"), closing)


def _setup(lab, tmp_path, monkeypatch, attached):
    ctx, origin, control = control_sample(tmp_path)
    recipes = ROOT/"recipes/transfer/next"
    target = observation(read(recipes/"tokenizer/research_next_tokenizer_lr1e-4_0b463350aa.json")["study"],
                         raw_event=True)
    goal = control["summary"]["proposal"]["goal"]
    for event in (origin, target):
        plan = event["summary"]["proposal"]
        plan["goal"].update({k: goal[k] for k in ("transfer", "dataset", "task", "train_ends", "seeds",
                                                 "labels", "test_queries", "promoted")})
    if attached:
        frozen = read(recipes/"finetune/research_next_freeze_epochs_lr3e-4.json")
        monkeypatch.setattr(transfer_jobs, "_recipe", lambda code: frozen)
        scope = {k: v for k, v in ctx.training_scope.items() if k != "tree_reference"}
        scope.update(inputs_sha256=goal["inputs_sha256"], evidence_sha256=goal["evidence_sha256"])
        joint = pwm_training.proposal(ROOT, scope=transfer_jobs.extended(ROOT, scope, "paired_tree"))
        origin["summary"]["proposal"] = joint
        origin["packet"]["rows"].extend(control["packet"]["rows"])
        origin["packet"]["trials"] += control["packet"]["trials"]
        origin["summary"]["own_trials"] = origin["packet"]["trials"]
    else:
        _close(tmp_path/"trees/103", control)
        register.tree_folders(lab.root, tmp_path/"trees")
    _close(lab.archive/"101", origin)
    _close(lab.archive/"102", target)
    result = register.sync(lab.root, ROOT, now=NOW)
    assert not result["problems"]
    return result["book"]


@pytest.mark.parametrize("attached", [False, True])
def test_append_only_comparison(lab, tmp_path, monkeypatch, attached):
    book = _setup(lab, tmp_path, monkeypatch, attached)
    before = registry_public.project(book, at=AT, source="workspace", waiting=0, problems=[])
    preview = tree_reuse.review(lab.root, ROOT)
    assert registry.load(register.folder(lab.root)).rows == book.rows
    row, = preview["matched"]
    assert row["batch"] == 102 and row["control_batch"] == (101 if attached else 103)
    assert row["auc"]["deltas"] == pytest.approx([.01]*3) and row["ap"]["mean"] == pytest.approx(.21)
    assert tree_reuse.review(lab.root, ROOT, apply=True) == dict(preview, applied=True)
    assert not tree_reuse.review(lab.root, ROOT, apply=True)["matched"]
    after = register.sync(lab.root, ROOT, now=NOW)["book"]
    assert after.rows[:-1] == book.rows and after.records["execution"] == book.records["execution"]
    added = after.rows[-1]
    key = added["id"]
    c = added["record"]
    assert added["kind"] == "comparison" and after.usable(key)
    assert c["basis"]["kind"] == "reuse" and c["basis"]["original"] == row["original"]
    for change in (dict(control=dict(c["control"], arm="tree-替换")),
                   dict(basis=dict(c["basis"], evidence="f"*64)), dict(attributable=False)):
        with pytest.raises(Blocked, match="原始强树"):
            registry.Registry([*book.rows, dict(added, record=dict(c, **change))])
    with pytest.raises(Blocked, match="原始强树"):
        registry_import.Importer(after, {}, at=NOW.isoformat()).add(
            "comparison", **dict(c, basis=dict(c["basis"], original=key)))
    assert not any(q["missing_controls"] for q in after.view()["questions"])
    public = registry_public.project(after, at=AT+1, source="workspace", waiting=0, problems=[])
    assert registry_public.advance(before, public)["comparisons"][-1]["control_batch"] == row["control_batch"]
    # 原网络失效时，即使独立树与新候选仍然可用，也不再把此次复用计入结论。
    x = after.records["comparison"][row["original"]]["candidate"]["execution"]
    registry_import.Importer(after, {}, at=NOW.isoformat()).add(
        "status", execution=x, line="validity", value="defective", reason="原回传有缺陷", proof="d"*64)
    assert not after.usable(key) and not after.usable(row["original"])


def test_no_fallback_if_original_invalid(lab, tmp_path, monkeypatch):
    before = _setup(lab, tmp_path, monkeypatch, False)
    ack = tmp_path/"trees/103/research-accepted.json"
    save(ack, dict(read(ack), source="9"*64), replace=True)
    with pytest.raises(Blocked, match="签收"):
        tree_reuse.review(lab.root, ROOT, apply=True)
    assert registry.load(register.folder(lab.root)).rows == before.rows


def test_reuse_cannot_substitute_identity_or_select_seeds(lab, tmp_path, monkeypatch):
    book = _setup(lab, tmp_path, monkeypatch, False)
    src, = [c for c in book.records["comparison"].values() if c["reference"] == "tree"]

    def load(n):
        from rsi import experience
        run = next(x for x in book.records["execution"].values() if x["batch"] == n)
        archive = tmp_path/"trees" if n == 103 else lab.archive
        event, search, code, tree = tree_reuse._read(archive/str(n), ROOT, run, book.records["design"][run["design"]])
        return event, search, code, tree or experience.analyze(event)

    original, candidate, donor = load(101), load(102), load(103)
    pair = lambda: tree_reuse._pair(candidate, original, donor, src)[0]
    assert pair()
    assert not tree_reuse._pair((*candidate[:2], {}, candidate[3]), original, donor, src)[0]
    event = candidate[0]
    event["summary"]["proposal"]["goal"]["transfer"] = {}
    assert not pair()
    event["summary"]["proposal"]["goal"]["transfer"] = original[0]["summary"]["proposal"]["goal"]["transfer"]
    # 刻意改变一个非首种子的留出人群，更新合成摘要，单看均值无法发现。
    train = next(r for r in event["packet"]["rows"] if r["arm"] == "candidate-drop_50"
                 and r["role"] == "train" and r["seed"] == 130)
    train["validation"] = "f"*64
    candidate[3]["evidence"] = digest(event["packet"])
    with pytest.raises(Blocked, match="留出"):
        pair()
    bad = deepcopy(donor)
    bad[1]["grid"].reverse()
    with pytest.raises(Blocked, match="搜索方案"):
        tree_reuse._pair(candidate, original, bad, src)
