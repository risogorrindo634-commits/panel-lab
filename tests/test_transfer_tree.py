"""04§3：按单窗任务和原种子独立登记。只用合成训练视图，不读取真实数据。"""
import subprocess
import time
from launcher.sandbox import Sandbox
from types import SimpleNamespace

import pytest

from launcher import core, device_pool, pwm_training, transfer_jobs, training_scope, tree_reference
from rsi.schema import Blocked, digest, read
from test_yambda_transfer import prepare, ROOT


def context(tmp_path):
    ctx, _ = prepare(tmp_path)
    key = read(ROOT/"recipes/transfer/next/finetune/research_next_freeze_epochs_lr3e-4.json")["study_sha256"]
    ctx.training_scope = dict(ctx.training_scope, tree_reference=key)
    plan = pwm_training.proposal(ROOT, scope=ctx.training_scope)
    ctx.pair = plan["pair"]
    ctx.budget.update(goal_sha256=digest(plan["goal"]), classes_sha256=digest(plan["classes"]), prior_card_hours=0)
    path = ctx.paths["views"].parent
    ctx.tune = pwm_training.build(code=ROOT, views=ctx.paths["views"], tree_reference=key,
                                  evidence=read(path/"evidence.json"), catalog=read(path/"catalog.json"),
                                  round_id="control", max_card_hours=device_pool.job_hours(plan, 7199))
    ctx.permit.update(study_sha256=ctx.tune["study_sha256"])
    return ctx, plan


def test_tree_graph(tmp_path):
    ctx, plan = context(tmp_path)
    tree = plan["classes"]["tree_search"]
    assert len(tree["grid"]) == 8 and tree["trials"] == len(ctx.tune["jobs"]) == 24
    assert plan["goal"]["seeds"] == [128, 129, 130]
    assert all(j["backend"] == "cpu" and j["role"] == "train" and j["model"] is None
               and j["task_order"] == ["drop_50"] for j in ctx.tune["jobs"])
    assert device_pool.plan_family(plan)
    tree_reference.capabilities([("drop_50", r) for r in ctx.pair.values()])
    with pytest.raises(Blocked):
        transfer_jobs.request(ctx, dict(ctx.tune["jobs"][0], backend="npu"))
    with pytest.raises(core.LaunchError):
        training_scope.public(dict(ctx.training_scope, continuation={}))
    with pytest.raises(Blocked):
        pwm_training.proposal(ROOT, scope=dict(ctx.training_scope, tree_reference="0"*64))


def test_signed_tree(tmp_path, monkeypatch):
    pytest.importorskip("lightgbm")
    ctx, plan = context(tmp_path)
    monkeypatch.setattr(core.integrity, "require", lambda *a, **kw: SimpleNamespace(
        status="verified", env=SimpleNamespace(env_id="synthetic-test")))
    job = ctx.tune["jobs"][0]
    req = transfer_jobs.request(ctx, job)
    assert req.formal and req.extra_args == ["--quiet"] and not req.init and not req.model
    # 与独立服务的合成测试一样，只替换本机缺少的 Linux 隔离命令。
    monkeypatch.setattr(Sandbox, "run", lambda self, cmd, req, code: subprocess.run(cmd, cwd=req.out, check=False))
    log = core._launch(req, sandbox=Sandbox({}, 0, 120, int(time.time())+120))
    assert log["exit_code"] == 0
    ctx.record.update(env_id=log["env_id"], site=dict(seconds=7199))
    row = dict(receipt=digest(log), exit_code=0, cost=0)
    from launcher import reconcile
    reservation = dict(seconds=120, reserve=0)
    reply = dict(state="finished", log=log, reservation=digest(reservation))
    assert reconcile._charge(ctx, job, reservation, reply, log, row) == 0
    for limit in (None, 7200):
        test = dict(reservation, seconds=limit)
        args = ctx, job, test, dict(reply, reservation=digest(test)), log, row
        if limit is None:
            assert reconcile._charge(*args) == 0
        else:
            with pytest.raises(Blocked):
                reconcile._charge(*args)
    reservation.update(reserve=.01)
    with pytest.raises(Blocked):
        reconcile._charge(ctx, job, reservation, dict(reply, reservation=digest(reservation)), log, row)
    assert transfer_jobs.verify(ctx, job, row) == log
    m = tree_reference.measurement(ctx, job, log, plan)
    assert m["users"] == 8 and m["anchor"] == 11 and m["seed"] == 128
    with pytest.raises(Blocked):
        transfer_jobs.verify(ctx, job, dict(row, cost=.0001))


from launcher import campaign, dispatch, round_jobs
from rsi import same_input
from tools.mandate import apply
from test_yambda_transfer import (case, worker, nodes, pool, export, _record, _new_batch, _bind_devices,
                                  legacy_recipe)


@pytest.mark.parametrize("fail", [False, True])
def test_cpu_metering(nodes, tmp_path, monkeypatch, fail):
    cpu = nodes[0]
    prior = _record()
    root = tmp_path.resolve()/"budget"/prior["budget"]["budget_id"]
    root.mkdir(parents=True)
    batch, closing = _new_batch(prior, apply(root, prior), cpu.settings["evidence"], package=23,
                                catalog=cpu.settings["catalog"])
    b, t = batch["budget"], batch["template"]
    key = read(ROOT/"recipes/transfer/next/finetune/research_next_freeze_epochs_lr3e-4.json")["study_sha256"]
    scope = t["training_only"] = dict(t["training_only"], tree_reference=key)
    plan = pwm_training.proposal(ROOT, scope=scope)
    b.update(goal_sha256=digest(plan["goal"]), classes_sha256=digest(plan["classes"]),
             family_sha256=device_pool.plan_family(plan), workload_sha256=device_pool.workload(plan))
    t["max_card_hours"] = device_pool.job_hours(plan, t["site"]["seconds"])
    for w in batch["workers"]:
        w["acceptance_sha256"] = campaign.station_hash(t, w)
    campaign.limits(batch)
    apply(root, batch, closing=closing)
    _bind_devices(nodes, batch, root)
    graph = pwm_training.build(**dict(cpu.settings, max_card_hours=t["max_card_hours"], tree_reference=key))
    for node in nodes:
        node.training_scope, node.tune = scope, graph
        node.permit["study_sha256"] = graph["study_sha256"]
        node.record["env_id"] = "synthetic"

    def execute(ctx, job, seconds):
        assert ctx.backend == job["backend"] == "cpu"
        assert ctx.device_scope and ctx.record["expires"] is None and seconds is None
        k = job["fingerprint"]
        assert k not in ctx.logs
        ctx.logs[k] = dict(task="drop_50", role="train", card_hours=0, exit_code=int(fail), question_id=k)
        return ctx.logs[k]

    def measurement(ctx, job, log, plan):
        return dict(arm=job["arm"], seed=job["seed"], anchor=11, population="1"*64, validation="0"*64,
                    users=8, seconds=1, recipe_sha256=job["recipe_sha256"], val_auc=.6, val_ap=.3)

    monkeypatch.setattr(round_jobs, "execute", execute)
    monkeypatch.setattr(transfer_jobs, "verify", lambda ctx, job, row: ctx.logs[job["fingerprint"]])
    monkeypatch.setattr(tree_reference, "measurement", measurement)
    with campaign.ledger(cpu, single=True) as (book, commit):
        commit()
        for _ in range(1 if fail else 24):
            cpu.ticket = dispatch._ready(cpu)
            dispatch._tick(cpu, book, commit)
            grant = dispatch._message(cpu, "grant-"+cpu.ticket)
            assert grant
            dispatch._execute(cpu, cpu.ticket, grant)
        dispatch._tick(cpu, book, commit)
        assert book["trials"] == b["prior_trials"] + (1 if fail else 24)
        assert not book["pending"] and not book["queries"] and book["hours"] == b["prior_card_hours"]
        assert book["stop"] == ("failed" if fail else "space_exhausted")
    if not fail:
        assert dispatch._close(cpu)["state"] == "closed"
        event = dispatch._message(cpu, "round-1")
        assert same_input.verify(ROOT, event)["study"]["reference"] == key


def test_same_input(tmp_path, monkeypatch):
    from test_research_replication import observation
    from copy import deepcopy
    ctx, plan = context(tmp_path)
    doc = read(ROOT/"recipes/transfer/next/finetune/research_next_freeze_epochs_lr3e-4.json")["study"]
    net = observation(doc, raw_event=True)
    goal = plan["goal"]
    source = net["summary"]["proposal"]["goal"]
    source.update(transfer=goal["transfer"], dataset=goal["dataset"])
    for k in ("inputs_sha256", "evidence_sha256"):
        goal[k] = source[k]
    design = dict(schema="transfer-tree-v1", search=plan["classes"]["tree_search"], reference=digest(doc),
                  task=goal["task"], seeds=doc["seeds"], inputs=source["inputs_sha256"])
    goal["study_sha256"] = digest(design)
    rows = [dict(job=j["fingerprint"], receipt=digest(j["fingerprint"]), arm=j["arm"], anchor=11,
                 task="drop_50", role="train", hours=0, seed=j["seed"], population="1"*64,
                 validation="0"*64, seconds=11, users=8, val_auc=.6, val_ap=.4,
                 recipe_sha256=j["recipe_sha256"]) for j in ctx.tune["jobs"]]
    body = dict(schema="transfer-tree-report-v1", study_sha256=digest(design), env="synthetic", graph="8"*64,
                queries=0, rows=rows, trials=24, predictions=0, promoted=False, registrable=False, card_hours=0)
    event = dict(packet=body, promoted=False, budget_id=net["budget_id"],
                 summary=dict(proposal=plan, feedback=digest(body), queries=0, graph=body["graph"],
                              own_hours=0, own_trials=24))
    def compare(ev):
        ev["summary"]["feedback"] = digest(ev["packet"])
        return same_input.compare(net, ev, same_input.verify(ROOT, ev))

    w = compare(event)
    assert w["selected"] == rows[0]["arm"] and w["val_auc"]["tree_delta"]["mean"] == pytest.approx(.01)
    assert not same_input.progress([w])  # 虽胜树，尚未胜过随机初始化。
    w["val_auc"]["random_delta"]["mean"] = .01
    for delta, expected in ((-.001, ["G0"]), (0., ["G0", "G1"]), (.004, ["G0","G1","G2"])):
        second = deepcopy(w)
        second["val_auc"]["tree_delta"]["mean"] = delta
        assert same_input.progress([w, second]) == expected
    for patch in (dict(anchor=15), dict(seed=999), dict(receipt=rows[0]["receipt"]), dict(hours=.1),
                  dict(population="2"*64), dict(validation="4"*64), dict(users=7), dict(task="drop_75")):
        corrupt = deepcopy(event)
        corrupt["packet"]["rows"][-1].update(patch)
        with pytest.raises(Blocked):
            compare(corrupt)
    # 两份独立签收、清账和回传。只替换本机测试目录的系统只读权限检查。
    from rsi import handoff, schema, window_controls
    monkeypatch.setattr(handoff, "_immutable", lambda path: None)
    def deliver(ev, seq):
        b, s = ev["packet"], ev["summary"]
        folder = tmp_path/str(seq)
        folder.mkdir()
        s.update(trials=seq*100, hours=seq*20, queries=0, feedback=digest(b))
        prior = dict(trials=s["trials"]-b["trials"], card_hours=s["hours"]-b["card_hours"],
                     rounds=seq-1, queries=0)
        closing = dict(authorization="a"*64, generation="e"*64, snapshot="9"*64, closed=True, pending=0,
                       totals=dict(rounds=seq, trials=s["trials"], card_hours=s["hours"], queries=0))
        ack = dict(schema="research-accepted-v1", budget_id=ev["budget_id"], prior=prior, closing="1"*64,
                   authorization="a"*64, registration="2"*64, graph=b["graph"], workload="4"*64,
                   study=b["study_sha256"], source=plan["classes"]["source"], request=None,
                   first_job=b["rows"][0]["job"], dispatch="8"*64, commit="c"*40)
        schema.save(folder/"round-1.json", ev)
        schema.save(folder/"research-accepted.json", ack)
        schema.save(folder/("closing-"+digest(closing)+".json"), closing)
        return folder

    net_dir = deliver(net, 1)
    tree_dir = deliver(event, 3)
    new = read(ROOT/"recipes/transfer/next/finetune/research_next_freeze_epochs_lr3e-4_6e462c4e7c.json")["study"]
    other = observation(new, raw_event=True)
    other_goal = other["summary"]["proposal"]["goal"]
    other_goal.update(transfer=goal["transfer"], dataset=goal["dataset"])
    shifted = deepcopy(event)
    p = shifted["summary"]["proposal"]
    search = p["classes"]["tree_search"] = window_controls._search(ROOT, [15])
    search["trials"] = 24
    second_key = digest(dict(design, search=search, inputs=other_goal["inputs_sha256"], reference=digest(new)))
    p["goal"].update(train_ends=[15], inputs_sha256=other_goal["inputs_sha256"],
                     tree_reference=digest(new), study_sha256=second_key)
    shifted["packet"]["study_sha256"] = second_key
    for row in shifted["packet"]["rows"]:
        row.update(anchor=15, job=digest(row["job"]), receipt=digest(row["receipt"]))
    pairs = [(net_dir, tree_dir), (deliver(other, 2), deliver(shifted, 4))]
    result = same_input.report(ROOT, "synthetic", pairs)
    assert result["passed"] == [] and len(result["windows"]) == 2 and not result["registrable"]
    with pytest.raises(Blocked):
        same_input.report(ROOT, "synthetic", pairs[:1]*2)
    with pytest.raises(Blocked):
        same_input.report(ROOT, "synthetic", [(net_dir, pairs[1][1]), (pairs[1][0], tree_dir)])
    next(tree_dir.glob("closing-*.json")).unlink()
    with pytest.raises(Blocked):
        same_input.report(ROOT, "synthetic", pairs)
