"""04§3：合成独立 E 对照，复核训练内留出、无标签推理和签名父链。"""
from types import SimpleNamespace

import numpy as np
import pytest

from adapters import transfer_export
from launcher import core, device_pool, freeze, incumbent, pwm_training, training_scope, transfer_jobs
from rsi import transfer_flow
from rsi.schema import Blocked, digest, read, save
from test_yambda_transfer import ROOT, candidate, example, prepare


def context(tmp_path):
    ctx, _ = prepare(tmp_path)
    ids, base, detail = [np.concatenate(a) for a in zip(example(), example(.1, .01))]
    order = np.argsort(ids)
    export = tmp_path/"wide"
    transfer_export.project([(ids[order], base[order], detail[order])],
                            dict(candidate(15), dataset="yambda_5b", transfer_percent=10, supervised_percent=1),
                            dict(name="item_context", max_period=11, sha256="1"*64), export)
    root = tmp_path/"expanded"
    root.mkdir()
    freeze._build({"export": export, "vault": tmp_path/"absent"}, root, ["W11"], training_only=True)
    evidence, catalog = read(root/"evidence.json"), read(root/"catalog.json")
    key = read(ROOT/"recipes/transfer/next/finetune/research_next_freeze_epochs_lr3e-4.json")["study_sha256"]
    ctx.training_scope = dict(training_scope.for_catalog(evidence, catalog), incumbent_reference=key)
    plan = pwm_training.proposal(ROOT, scope=ctx.training_scope)
    ctx.pair = plan["pair"]
    ctx.paths["views"] = root/"views"
    ctx.budget.update(goal_sha256=digest(plan["goal"]), classes_sha256=digest(plan["classes"]))
    ctx.tune = pwm_training.build(code=ROOT, views=ctx.paths["views"], incumbent_reference=key,
                                  evidence=evidence, catalog=catalog, round_id="control",
                                  max_card_hours=device_pool.job_hours(plan, 7199))
    ctx.permit.update(study_sha256=ctx.tune["study_sha256"])
    return ctx, plan


def test_graph(tmp_path):
    ctx, plan = context(tmp_path)
    jobs = ctx.tune["jobs"]
    assert device_pool.plan_family(plan) and device_pool.job_hours(plan, 3599) == 6
    assert [j["seed"] for j in jobs[::2]] == [128, 129, 130]
    assert len(jobs) == 6 and all(j["backend"] == "npu" and j["arm"] == "joint_E" for j in jobs)
    assert all(not a["model"] and b["model"] == a["fingerprint"] for a, b in zip(jobs[::2], jobs[1::2]))
    for patch in (dict(continuation={}), dict(tree_reference="1"*64), dict(incumbent_reference="bad")):
        with pytest.raises(core.LaunchError):
            training_scope.public(dict(ctx.training_scope, **patch))
    with pytest.raises(Blocked):
        transfer_jobs.request(ctx, dict(jobs[0], seed=17))
    with pytest.raises(Blocked):
        pwm_training.proposal(ROOT, scope=dict(ctx.training_scope, incumbent_reference="0"*64))


def test_synthetic_expanded(tmp_path, monkeypatch, capfd):
    ctx, plan = context(tmp_path)
    # 仅在合成投影上用本机 CPU，保留训练、推理、读取记录和签名校验。
    monkeypatch.setattr(core.integrity, "require", lambda *a, **kw: SimpleNamespace(
        status="verified", env=SimpleNamespace(env_id="synthetic-test")))
    parent = None
    for job in ctx.tune["jobs"][:2]:
        req = transfer_jobs.request(ctx, job)
        assert req.formal and "--require-npu" in req.extra_args
        req.extra_args = ["--quiet"]
        log = core.launch(req)
        assert log["exit_code"] == 0
        log = core.verify_access_log(req.out, core.read_key(req.key), req.registry)
        transfer_flow._verify(req.out, log, dict(task=req.task, role=req.role, seed=req.seed, random_init=True),
                              req.recipe, parent)
        if not parent:
            parent = log
            ctx.record["env_id"] = log["env_id"]
            row = incumbent.measurement(ctx, job, log, plan)
            assert row["users"] == 8 and row["seed"] == 128
            assert not read(req.out/"train_report.json")["pretrain_panels"]
    # 正常改展示名不改变训练条件，改训练轮数则不能作为 E 对照。
    recipe = dict(plan["pair"]["joint_E"], name="other", note="仅显示名不同")
    for name, config in (("renamed", recipe), ("changed", dict(recipe, train=dict(recipe["train"], epochs=1)))):
        path = tmp_path/(name+".json")
        save(path, config)
        req = core.LaunchRequest(role="train", panels=[ctx.paths["views"]/"W11/drop_50/train"], seed=128,
            task="drop_50", recipe=path, out=tmp_path/name, key=ctx.key, registry=tmp_path/(name+"-reg"))
        code = core.launch(req)["exit_code"]
        if name == "renamed":
            assert code == 0
            assert read(req.out/"train_report.json")["metrics"] == read(
                ctx.paths["state"]/"outputs"/ctx.tune["jobs"][0]["fingerprint"]/"train_report.json")["metrics"]
        else:
            assert code != 0 and "单阶段对照须匹配单窗 E 参数" in capfd.readouterr().err


from copy import deepcopy
from launcher import campaign, dispatch, round_jobs
from rsi import handoff, incumbent as audit, station
from test_yambda_transfer import (case, worker, nodes, pool, export, legacy_recipe, _record, _new_batch, _bind_devices)
from tools.mandate import apply


@pytest.mark.parametrize("fail", [False, True])
def test_accounting(nodes, tmp_path, monkeypatch, fail):
    cpu = nodes[0]
    prior = _record()
    root = tmp_path.resolve()/"budget"/prior["budget"]["budget_id"]
    root.mkdir(parents=True)
    batch, closing = _new_batch(prior, apply(root, prior), cpu.settings["evidence"], package=24,
                                catalog=cpu.settings["catalog"])
    b, t = batch["budget"], batch["template"]
    key = read(ROOT/"recipes/transfer/next/finetune/research_next_freeze_epochs_lr3e-4.json")["study_sha256"]
    scope = t["training_only"] = dict(t["training_only"], incumbent_reference=key)
    plan = pwm_training.proposal(ROOT, scope=scope)
    b.update(goal_sha256=digest(plan["goal"]), classes_sha256=digest(plan["classes"]),
             family_sha256=device_pool.plan_family(plan), workload_sha256=device_pool.workload(plan))
    t["max_card_hours"] = device_pool.job_hours(plan, t["site"]["seconds"])
    for w in batch["workers"]:
        w["acceptance_sha256"] = campaign.station_hash(t, w)
    campaign.limits(batch)
    apply(root, batch, closing=closing)
    _bind_devices(nodes, batch, root)
    graph = pwm_training.build(**dict(cpu.settings, max_card_hours=t["max_card_hours"], incumbent_reference=key))
    for node in nodes:
        node.training_scope, node.tune = scope, graph
        node.permit["study_sha256"] = graph["study_sha256"]
        node.record["env_id"] = "synthetic"

    def execute(ctx, job, seconds):
        assert ctx.backend == job["backend"] == "npu"
        k = job["fingerprint"]
        assert k not in ctx.logs and (not job["model"] or ctx.logs[job["model"]]["exit_code"] == 0)
        ctx.logs[k] = dict(task="drop_50", role=job["role"], card_hours=.01, exit_code=int(fail), question_id=k)
        return ctx.logs[k]

    def measurement(ctx, job, log, plan):
        return dict(seed=job["seed"], anchor=11, population="1"*64, validation="0"*64,
                    users=8, recipe_sha256=job["recipe_sha256"], val_auc=.6, val_ap=.3)

    monkeypatch.setattr(round_jobs, "execute", execute)
    monkeypatch.setattr(transfer_jobs, "verify", lambda ctx, job, row: ctx.logs[job["fingerprint"]])
    monkeypatch.setattr(incumbent, "measurement", measurement)
    with campaign.ledger(cpu, single=True) as (book, commit):
        commit()
        for _ in range(1 if fail else 2):
            for node in nodes:
                node.ticket = dispatch._ready(node)
            dispatch._tick(cpu, book, commit)
            sent = 0
            for node in nodes:
                grant = dispatch._message(node, "grant-"+node.ticket)
                if grant:
                    dispatch._execute(node, node.ticket, grant)
                    sent += 1
            assert sent == 3
        dispatch._tick(cpu, book, commit)
        assert book["trials"] == b["prior_trials"] + 3 and not book["pending"] and not book["queries"]
        assert book["hours"] == pytest.approx(b["prior_card_hours"] + (.03 if fail else .06))
        assert book["stop"] == ("failed" if fail else "space_exhausted")
    if fail:
        return
    assert dispatch._close(cpu)["state"] == "closed"
    event = dispatch._message(cpu, "round-1")
    assert audit.verify(ROOT, event)["study"]["reference"] == key
    monkeypatch.setattr(handoff, "_immutable", lambda path: None)
    assert station.inspect(cpu.paths["inbox"], event["budget_id"], incumbent_code=ROOT)["status"] == "closed"
    for i, patch in [(1, dict(parent="0"*64)), (0, dict(seed=17)), (0, dict(hours=0)),
                     (1, dict(receipt=event["packet"]["rows"][0]["receipt"])), (0, dict(anchor=15))]:
        bad = deepcopy(event)
        bad["packet"]["rows"][i].update(patch)
        bad["summary"]["feedback"] = digest(bad["packet"])
        with pytest.raises(Blocked):
            audit.verify(ROOT, bad)


def test_report(tmp_path, monkeypatch):
    """两份独立合成投递，种子相同但留出错位也必须拒绝。"""
    from test_research_replication import observation
    from rsi import research

    ctx, plan = context(tmp_path)
    goal = plan["goal"]
    doc = research.installed_recipes(ROOT)[goal["incumbent_reference"]]["study"]
    net = observation(doc, raw_event=True)
    source = net["summary"]["proposal"]["goal"]
    source.update(transfer=goal["transfer"], dataset=goal["dataset"])
    for k in ("inputs_sha256", "evidence_sha256"):
        goal[k] = source[k]
    goal["study_sha256"] = digest(audit.design(goal, plan["pair"]["joint_E"]))
    rows = []
    for job in ctx.tune["jobs"]:
        row = dict(task="drop_50", role=job["role"], receipt=digest(job["fingerprint"]),
                   hours=.1, job=job["fingerprint"], arm="joint_E")
        if job["role"] == "train":
            row.update(anchor=11, seed=job["seed"], population="1"*64, validation="0"*64,
                       recipe_sha256=job["recipe_sha256"], users=8, val_auc=.6, val_ap=.3)
        else:
            row.update(parent=job["model"])
        rows.append(row)
    body = dict(schema="transfer-incumbent-report-v1", study_sha256=goal["study_sha256"], env="synthetic",
                graph=ctx.tune["graph_sha256"], queries=0, rows=rows, trials=3, predictions=3,
                promoted=False, registrable=False, card_hours=.6)
    control = dict(packet=body, promoted=False, budget_id=net["budget_id"],
                   summary=dict(proposal=plan, feedback=digest(body), queries=0, graph=body["graph"],
                                own_hours=.6, own_trials=3))
    monkeypatch.setattr(handoff, "_immutable", lambda path: None)

    def deliver(event, name):
        packet, summary = event["packet"], event["summary"]
        folder = tmp_path/name
        folder.mkdir()
        summary.update(trials=100, hours=20, queries=0, feedback=digest(packet))
        prior = dict(trials=100-packet["trials"], card_hours=20-packet["card_hours"], rounds=1, queries=0)
        closing = dict(authorization="a"*64, generation="e"*64, snapshot="9"*64, closed=True, pending=0,
                       totals=dict(rounds=2, trials=100, card_hours=20, queries=0))
        ack = dict(schema="research-accepted-v1", budget_id=event["budget_id"], prior=prior, closing="1"*64,
                   authorization="a"*64, registration="2"*64, graph=packet["graph"], workload="4"*64,
                   study=packet["study_sha256"], source=plan["classes"]["source"], request=None,
                   first_job=packet["rows"][0]["job"], dispatch="8"*64, commit="c"*40)
        save(folder/"round-1.json", event)
        save(folder/"research-accepted.json", ack)
        save(folder/("closing-"+digest(closing)+".json"), closing)
        return folder

    left = deliver(net, "network")
    right = deliver(control, "incumbent")
    result = audit.report(ROOT, net["budget_id"], left, right)
    assert result["val_auc"]["incumbent_delta"]["mean"] == pytest.approx(.01)
    assert not result["registrable"] and "tree_delta" not in result["val_auc"]
    rows[0]["validation"] = "7"*64
    with pytest.raises(Blocked):
        audit.report(ROOT, net["budget_id"], left, deliver(control, "mismatch"))
    next(right.glob("closing-*.json")).unlink()
    with pytest.raises(Blocked):
        audit.report(ROOT, net["budget_id"], left, right)
