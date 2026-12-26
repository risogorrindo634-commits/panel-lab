"""04§3、03§4.2：只用合成训练投影验证同批异构派发、回传和清账。"""
import subprocess
import time
from types import SimpleNamespace
from copy import deepcopy
from launcher.sandbox import Sandbox

import pytest

from launcher import (campaign, core, device_pool, dispatch, pwm_training, research_plan, round_jobs,
                      training_scope, transfer_jobs, tree_reference)
from rsi import experience, handoff, station
from rsi.schema import Blocked, digest, read
from test_research_replication import observation
from test_yambda_transfer import (case, worker, nodes, pool, export, legacy_recipe, _record, _new_batch,
                                  _bind_devices, prepare, ROOT)
from tools.mandate import apply


def test_joint_graph(tmp_path, monkeypatch):
    pytest.importorskip("lightgbm")
    ctx, net = prepare(tmp_path)
    scope = transfer_jobs.extended(ROOT, ctx.training_scope, "paired_tree")
    plan = pwm_training.proposal(ROOT, scope=scope)
    assert device_pool.workload(plan) == device_pool.workload(net)
    assert device_pool.plan_family(plan) == device_pool.plan_family(net)
    assert device_pool.job_hours(plan, 7199) == device_pool.job_hours(net, 7199)
    pure = dict(ctx.training_scope, tree_reference=net["goal"]["study_sha256"])
    assert scope["extension"]["workload"] == device_pool.workload(pwm_training.proposal(ROOT, scope=pure))
    with pytest.raises(core.LaunchError):
        training_scope.public(dict(pure, extension=scope["extension"]))
    for bad in (dict(scope["extension"], workload="0"*64), dict(scope["extension"], kind="missing")):
        with pytest.raises(Blocked):
            pwm_training.proposal(ROOT, scope=dict(scope, extension=bad))
    root = ctx.paths["views"].parent
    ctx.training_scope, ctx.pair = scope, plan["pair"]
    ctx.budget.update(goal_sha256=digest(plan["goal"]), classes_sha256=digest(plan["classes"]))
    ctx.tune = pwm_training.build(code=ROOT, views=ctx.paths["views"], extension=scope["extension"],
                                  evidence=read(root/"evidence.json"), catalog=read(root/"catalog.json"),
                                  round_id="joint", max_card_hours=device_pool.job_hours(plan, 7199))
    ctx.permit.update(study_sha256=ctx.tune["study_sha256"])
    jobs = ctx.tune["jobs"]
    tree = [j for j in jobs if j["backend"] == "cpu"]
    assert len(tree) == 24 and len(jobs) == len(net["pair"])*6 + 24
    assert not ctx.tune["comparisons"] and all(j["role"] == "train" and not j["model"] for j in tree)
    a, b = jobs[0], tree[0]
    assert a["seed"] == b["seed"] and a["view_sha256"] == b["view_sha256"]
    assert transfer_jobs.request(ctx, a).extra_args == ["--quiet", "--require-npu"]
    req = transfer_jobs.request(ctx, b)
    assert req.extra_args == ["--quiet"]
    for bad in [dict(b, backend="npu"), dict(a, backend="cpu"), dict(b, model=a["fingerprint"])]:
        with pytest.raises(Blocked):
            transfer_jobs.request(ctx, bad)

    # 合成投影上实跑一棵树，仅替代本机缺失的隔离环境和发布附件。
    def checked(who, *, root, formal, isolate_devices):
        assert who == "launcher" and formal and isolate_devices
        return SimpleNamespace(status="verified", env=SimpleNamespace(env_id="synthetic-test"))

    monkeypatch.setattr(core.integrity, "require", checked)
    monkeypatch.setattr(Sandbox, "run", lambda self, cmd, req, code: subprocess.run(cmd, cwd=req.out, check=False))
    log = core._launch(req, sandbox=Sandbox({}, 0, 120, int(time.time())+120))
    assert log["exit_code"] == 0
    ctx.record.update(env_id=log["env_id"], site=dict(seconds=7199))
    row = dict(receipt=digest(log), exit_code=0, cost=0)
    assert transfer_jobs.verify(ctx, b, row) == log
    result = tree_reference.measurement(ctx, b, log, plan)
    assert result["users"] == 8 and result["seed"] == a["seed"]


@pytest.mark.parametrize("fail", [False, True])
def test_concurrent_accounting(nodes, tmp_path, monkeypatch, fail):
    cpu = nodes[0]
    prior = _record()
    root = tmp_path.resolve()/"budget"/prior["budget"]["budget_id"]
    root.mkdir(parents=True)
    batch, closing = _new_batch(prior, apply(root, prior), cpu.settings["evidence"], package=24,
                                catalog=cpu.settings["catalog"])
    frozen = read(ROOT/"recipes/transfer/next/finetune/research_next_freeze_epochs_lr3e-4.json")
    monkeypatch.setattr(transfer_jobs, "_recipe", lambda code: frozen)
    b, t = batch["budget"], batch["template"]
    scope = t["training_only"] = transfer_jobs.extended(ROOT, t["training_only"], "paired_tree")
    plan = pwm_training.proposal(ROOT, scope=scope)
    b.update(goal_sha256=digest(plan["goal"]), classes_sha256=digest(plan["classes"]),
             family_sha256=device_pool.plan_family(plan), workload_sha256=device_pool.workload(plan))
    t["max_card_hours"] = device_pool.job_hours(plan, t["site"]["seconds"])
    for w in batch["workers"]:
        w["acceptance_sha256"] = campaign.station_hash(t, w)
    campaign.limits(batch)
    apply(root, batch, closing=closing)
    assert read(root/"active")["attached"] == scope["extension"]["workload"]
    _bind_devices(nodes, batch, root)
    graph = pwm_training.build(**dict(cpu.settings, max_card_hours=t["max_card_hours"],
                                      extension=scope["extension"]))
    for node in nodes:
        node.training_scope, node.tune = scope, graph
        node.permit["study_sha256"] = graph["study_sha256"]
        node.record["env_id"] = "synthetic"
    network = observation(frozen["study"], raw_event=True)["packet"]["rows"]

    def execute(ctx, job, seconds):
        k = job["fingerprint"]
        assert ctx.backend == job["backend"] and k not in ctx.logs
        assert not job["model"] or ctx.logs[job["model"]]["exit_code"] == 0
        tree = ctx.backend == "cpu"
        ctx.logs[k] = dict(task=job["task_order"][0], role=job["role"], card_hours=0 if tree else .01,
                           exit_code=int(fail and tree), question_id=k)
        return ctx.logs[k]

    def measure(ctx, job, log, plan):
        return dict(arm=job["arm"], seed=job["seed"], anchor=11, population="1"*64, validation="0"*64,
                    users=8, seconds=1, recipe_sha256=job["recipe_sha256"], val_auc=.6, val_ap=.3)

    def network_row(ctx, job, log, plan):
        row, = [r for r in network if r["role"] == "train" and r["arm"] == job["arm"] and r["seed"] == job["seed"]]
        return dict({k:v for k,v in row.items() if k not in ("hours","job","receipt")}, parent=job["model"])

    monkeypatch.setattr(round_jobs, "execute", execute)
    monkeypatch.setattr(transfer_jobs, "verify", lambda ctx, job, row: ctx.logs[job["fingerprint"]])
    monkeypatch.setattr(tree_reference, "measurement", measure)
    monkeypatch.setattr(research_plan, "measurements", network_row)
    with campaign.ledger(cpu, single=True) as (book, commit):
        commit()
        for wave in range(len(graph["jobs"])+1):
            for node in nodes:
                node.ticket = dispatch._ready(node)
            dispatch._tick(cpu, book, commit)
            if book["stop"]:
                break
            sent = set()
            for node in nodes:
                grant = dispatch._message(node, "grant-"+node.ticket)
                if grant:
                    sent.add(node.backend)
                    dispatch._execute(node, node.ticket, grant)
            assert sent
            if not wave:
                assert sent == {"cpu", "npu"}
        assert not book["pending"] and not book["queries"]
        assert book["stop"] == ("failed" if fail else "space_exhausted")
        assert book["hours"] == pytest.approx(b["prior_card_hours"]+sum(r["card_hours"] for r in cpu.logs.values()))
        assert book["trials"] == b["prior_trials"]+sum(r["role"]=="train" for r in cpu.logs.values())
        if fail:
            assert not book["history"]
            return
    assert dispatch._close(cpu)["state"] == "closed"
    event = dispatch._message(cpu, "round-1")
    packet = event["packet"]
    assert packet["trials"] == packet["predictions"] + 24
    result = experience.analyze(event)
    assert result["same_input"]["val_auc"]["tree_delta"]["mean"] == pytest.approx(.01)
    assert result["evidence"] == digest(packet)
    monkeypatch.setattr(handoff, "_immutable", lambda path: None)
    assert station.inspect(cpu.paths["inbox"], event["budget_id"])["status"] == "closed"
    for patch in [dict(hours=1), dict(validation="7"*64), dict(seed=999), dict(role="predict"),
                  dict(receipt=packet["rows"][0]["receipt"])]:
        bad = deepcopy(event)
        bad["packet"]["rows"][-1].update(patch)
        bad["summary"]["feedback"] = digest(bad["packet"])
        with pytest.raises(Blocked):
            experience.analyze(bad)


@pytest.mark.parametrize("field", ["parallel_tree", "attached"])  # 前者是受保护包 24 的历史字段。
@pytest.mark.parametrize("reverse", [False, True])
def test_no_repackaged_grid(tmp_path, reverse, field):
    """03§4.2：无论先独立跑树还是先并行，都不许重放同一工作量。"""
    from tools.mandate import _unseen
    from rsi.schema import save
    scope = dict(policy="example")
    first = dict(seq=1, scope=scope, previous=digest(None), workload_sha256="1"*64)
    second = dict(seq=2, scope=scope, workload_sha256="2"*64)
    if reverse:
        first[field] = second["workload_sha256"]
    else:
        second["attached"] = first["workload_sha256"]
    second["previous"] = digest(first)
    save(tmp_path/"1", first)
    with pytest.raises(core.LaunchError, match="禁止换批"):
        _unseen(tmp_path, second)


def test_joint_windows(tmp_path, monkeypatch):
    """04§3：同图双窗只汇总两份完整投递，拒绝重复窗口和网格重排。"""
    from rsi import same_input
    from rsi.schema import save

    ctx, _ = prepare(tmp_path)
    monkeypatch.setattr(handoff, "_immutable", lambda path: None)
    pairs = []
    for i, suffix in enumerate(("", "_6e462c4e7c"), 1):
        frozen = read(ROOT/f"recipes/transfer/next/finetune/research_next_freeze_epochs_lr3e-4{suffix}.json")
        doc = frozen["study"]
        event = observation(doc, raw_event=True)
        packet, summary = event["packet"], event["summary"]
        origin = summary["proposal"]["goal"]
        scope = dict(ctx.training_scope, inputs_sha256=origin["inputs_sha256"],
                     evidence_sha256=origin["evidence_sha256"], train_ends=doc["data"]["anchors"])
        monkeypatch.setattr(transfer_jobs, "_recipe", lambda code: frozen)
        plan = pwm_training.proposal(ROOT, scope=transfer_jobs.extended(ROOT, scope, "paired_tree"))
        summary["proposal"] = plan
        for row in plan["classes"]["tree_search"]["grid"]:
            for seed in doc["seeds"]:
                key = digest([i, row["arm"], seed])
                packet["rows"].append(dict(task="drop_50", role="train", arm=row["arm"], seed=seed,
                    job=key, receipt=digest(key), hours=0, seconds=2, anchor=scope["train_ends"][0],
                    recipe_sha256=row["recipe_sha256"], population="1"*64, validation="0"*64,
                    users=8, val_auc=.6, val_ap=.35))
        packet["trials"] += 24
        summary.update(own_trials=packet["trials"], trials=100*i, hours=20*i, queries=0, feedback=digest(packet))
        folder = tmp_path/str(i)
        prior = dict(rounds=i-1, trials=100*i-packet["trials"], card_hours=20*i-packet["card_hours"], queries=0)
        closing = dict(authorization="a"*64, generation="e"*64, snapshot="9"*64, closed=True, pending=0,
                       totals=dict(rounds=i, trials=100*i, card_hours=20*i, queries=0))
        ack = dict(schema="research-accepted-v1", budget_id=event["budget_id"], prior=prior, closing="1"*64,
                   authorization="a"*64, registration="2"*64, graph=packet["graph"], workload="4"*64,
                   study=packet["study_sha256"], source=frozen["source"], request=None,
                   first_job=packet["rows"][-1]["job"], dispatch="8"*64, commit="c"*40)
        save(folder/"round-1.json", event)
        save(folder/"research-accepted.json", ack)
        save(folder/("closing-"+digest(closing)+".json"), closing)
        pairs.append((folder, None))
    report = same_input.report(ROOT, "synthetic", pairs)
    assert [w["anchor"] for w in report["windows"]] == [11, 15]
    assert report["passed"] == [] and not report["registrable"]
    with pytest.raises(Blocked):
        same_input.report(ROOT, "synthetic", pairs[:1]*2)
    plan["classes"]["tree_search"]["grid"].reverse()
    with pytest.raises(Blocked):
        experience.analyze(event)
