"""03§4.2。合成双机的失败清账，保留真实登记、派号、签名和账本校验。"""
from copy import deepcopy
import sys

import pytest

from launcher import campaign, core, device_pool, dispatch, reconcile, round_jobs, service
from rsi import guard, schema
from test_independent_service import case
from test_m9_campaign import worker
from test_m9_device_pool import _bind_devices, _record
from test_m9_pool_scheduler import pool
from test_m9_public_windows import _new_batch, candidate, export
from test_m9_pwm_training import _wave, nodes
from tools.mandate import apply


@pytest.fixture
def incident(nodes, tmp_path, monkeypatch):
    cpu = nodes[0]
    directory = tmp_path.resolve() / "device" / "joint"
    directory.mkdir(parents=True)
    old = _record()
    record, closing = _new_batch(old, apply(directory, old), candidate(), catalog=cpu.settings["catalog"])
    apply(directory, record, closing=closing)
    _bind_devices(nodes, record, directory)
    for node in nodes:
        node.training_scope = record["template"]["training_only"]
    execute = round_jobs.execute

    def fail_one(ctx, job, seconds):
        log = execute(ctx, job, seconds)
        log.update(exit_code=137 if not ctx.worker["slot"] else 0, wall_seconds=36,
                   recipe_sha256=schema.file_hash(ctx.paths["state"] / "recipes" / (job["fingerprint"] + ".json")),
                   question_id=job["fingerprint"], devices=1, role="train", task="drop_50", seed=job["seed"])
        log["signature"] = core.sign(log, core.read_key(ctx.key))
        return log

    monkeypatch.setattr(round_jobs, "execute", fail_one)
    with campaign.ledger(cpu, single=True) as (book, commit):
        commit()
        assert len(_wave(nodes[:3], book, commit)) == 2
        dispatch._tick(cpu, book, commit)
        assert book["stop"] == "failed" and not book["pending"]
    return cpu, record, book


def test_rollover_after_failure_carries_cost_not_success(incident):
    cpu, record, book = incident
    state = cpu.paths["state"]
    files = {p: p.read_bytes() for p in state.glob("campaign.*")}
    with campaign.ledger(cpu, single=True):
        with pytest.raises(BlockingIOError):
            reconcile.close_failed(cpu)
    with pytest.raises(schema.Blocked):
        dispatch._closing(cpu, book, schema.read(cpu.pin))
    checked = reconcile.close_failed(cpu)
    assert checked["state"] == "checked" and checked["receipt"] is None
    assert not list(cpu.paths["inbox"].iterdir())
    status = dispatch._schedule(cpu)
    assert status["state"] == "blocked" and status["reason"] == "failed" and status["pending"] == 0
    actual = status["closing"]
    assert actual == dispatch._close(cpu)
    assert actual == reconcile.close_failed(cpu, publish=True)
    assert not actual["training_authorized"] and not actual["registrable"] and not actual["promoted"]
    assert actual["failed"] == 1 and actual["billed"] == 2
    assert actual["unissued"] == len(book["graph"]["jobs"]) - 2
    assert actual["totals"] == dict(rounds=61, trials=1602, queries=0, card_hours=pytest.approx(413.52))
    assert files == {p: p.read_bytes() for p in state.glob("campaign.*")}
    receipt = dispatch._message(cpu, actual["receipt"])
    assert receipt == schema.read(cpu.paths["inbox"] / (actual["receipt"] + ".json"))
    assert schema.digest(book) == receipt["snapshot"] and not receipt["pending"]
    assert not (cpu.paths["inbox"] / "round-1.json").exists() and not cpu.queries
    # 原图不能用新编号重跑，不同训练输入才可以承接已扣消耗。
    duplicate = deepcopy(record)
    prior = device_pool.accounting("joint", receipt, duplicate["workers"])
    duplicate["budget"].update(prior)
    with pytest.raises(core.LaunchError, match="重复执行"):
        apply(cpu.pin.parent, duplicate, closing=receipt)
    nxt, _ = _new_batch(record, schema.read(cpu.pin), candidate(19))
    nxt["budget"].update(prior)
    event = apply(cpu.pin.parent, nxt, closing=receipt)
    assert event["prior"] == receipt["totals"]


@pytest.mark.parametrize("change", [
    dict(stop="unsettled"), dict(stop="accounting_error"), dict(stop="space_exhausted"),
    dict(pending={"x": {}}), dict(evaluating=True), dict(history=[{}]), dict(done={}), dict(queries=1),
    dict(hours=0), dict(round_hours=0), dict(trials=1601), dict(used={}), dict(registration="a"*64),
])
def test_never_reinterpret_another_stop_or_incomplete_book(incident, change):
    cpu, _, book = incident
    with pytest.raises(schema.Blocked):
        reconcile._balance(cpu, dict(book, **change))


@pytest.mark.parametrize("issue", ["结算", "错签", "少派发", "无回执", "多回执", "多启动", "配方", "回退", "前滚", "冲突", "成功", "计费"])
def test_refuse_damaged_evidence(incident, issue):
    cpu, _, book = incident
    state = cpu.paths["state"]
    def first(prefix):
        return next(state.glob(prefix + "-*.json"))
    if issue == "结算":
        first("settled").unlink()
    if issue == "错签":
        p = first("reply")
        schema.save(p, dict(schema.read(p), signature="a"*64), replace=True)
    if issue == "少派发":
        first("grant").unlink()
    if issue == "无回执":
        first("reply").unlink()
    if issue == "多回执":
        (state / "reply-orphan.json").write_bytes(first("reply").read_bytes())
    if issue == "多启动":
        (state / ("decision-" + "f"*64 + ".json")).write_bytes(first("decision").read_bytes())
    if issue == "配方":
        next((state / "recipes").glob("*.json")).write_bytes(b"{}")
    if issue == "回退":
        (state / "campaign.lock").write_bytes(b"")
    if issue == "前滚":
        (state / "campaign.next").write_bytes(b"{}")
    if issue == "冲突":
        (state / "closing-else.json").write_bytes(b"{}")
    if issue in ("成功", "计费"):
        with campaign.ledger(cpu, single=True) as (wrong, commit):
            for row in wrong["done"].values():
                row.update({"exit_code": 0} if issue == "成功" else {"cost": .009})
            commit()
    with pytest.raises(schema.Blocked):
        reconcile.close_failed(cpu, publish=True)
    assert not list(cpu.paths["inbox"].iterdir())


def test_original_service_and_maintenance_release_are_both_required(incident, monkeypatch, capsys, tmp_path):
    cpu, record, _ = incident
    monkeypatch.setattr(sys, "argv", ["reconcile", "--approval", "a", "--issuer-uid", "9", "--key", "k",
                                     "--authority", "p", "--trust-root", "t"])
    monkeypatch.setattr(service, "start_isolated", lambda _: None)
    monkeypatch.setattr(service, "verify", lambda *_: record)
    monkeypatch.setattr(service, "load_planner", lambda r: None)
    monkeypatch.setattr(campaign, "prepare", lambda r, a: cpu)
    lock = tmp_path / "ENV_LOCK"
    monkeypatch.setattr(guard, "_attachments", lambda: (None, lock, None))
    expected = record["template"]["env_id"]
    for kind, env, code in (("测试", expected, 2), ("旧版", expected, 2), ("站点", "f"*64, 2),
                            ("伪版", expected, 2), ("正式", expected, 0)):
        lock.write_text("# scope: acceptance-only" if kind == "测试" else "")
        report = dict(status="verified", contract=dict(version="1.8" if kind == "旧版" else "1.10"),
                      protected=dict(version="acceptance-1" if kind == "伪版" else "13"),
                      env=dict(profile="external", env_id=env))
        monkeypatch.setattr(guard, "preflight", lambda *a, **kw: (report, "new", env))
        assert reconcile.main() == code
    assert not list(cpu.paths["inbox"].iterdir()) and "checked" in capsys.readouterr().out
