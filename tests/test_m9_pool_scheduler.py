"""03§4：两台合成主机共用一个预算，真实派发、撤销、结算和回放，不接触实际设备。"""

from copy import copy
from types import SimpleNamespace
import time

import pytest

from launcher import campaign as c, dispatch as d
from rsi import schema
from test_independent_service import case
from test_m9_campaign import worker


@pytest.fixture
def pool(worker, monkeypatch):
    from test_m9_mandate import register, example
    worker.pin = register(worker.key.with_name("control"), example())
    worker.permit["authorization_sha256"] = schema.digest(example())
    monkeypatch.setattr("launcher.intake._trusted", lambda p: p.read_bytes())
    worker.workers = [dict(host="a", slot="cpu"), dict(host="a", slot=0), dict(host="b", slot=0)]
    worker.budget.update(cards=1, rounds=1)
    nodes = []
    for w in worker.workers:
        node = copy(worker)
        node.worker = w
        node.backend = "cpu" if w["slot"] == "cpu" else "npu"
        node.lease_end = time.time()+600
        nodes.append(node)
    return nodes


def test_pool_and_dependencies(pool):
    cpu, a, b = pool
    with c.ledger(cpu, single=True) as (book, commit):
        commit()
        order = []
        for i in range(70):
            for node in pool:
                node.ticket = d._ready(node)
            d._tick(cpu, book, commit)
            if book["stop"]:
                break
            grants = [(n, d._message(n, "grant-"+n.ticket)) for n in pool]
            assert sum(bool(g) for n, g in grants if n.backend == "npu") <= 1
            for n, g in grants:
                if g:
                    job = g["reservation"]["job"]
                    assert n.backend == job["backend"]
                    if job["model"]:
                        assert job["model"] in book["done"]
                    d._execute(n, n.ticket, g)
                    order.append((job["backend"], job["role"]))
        assert order.index(("cpu", "predict")) < max(i for i, j in enumerate(order) if j == ("npu", "train"))
        assert len(order) == 48 and book["stop"] == "round_limit"
        assert book["queries"] == 6 and book["trials"] == 30
    with c.ledger(cpu) as recovered:
        assert recovered == book


def _grant(pool):
    cpu, a, b = pool
    with c.ledger(cpu, single=True) as (book, commit):
        book["graph"]["jobs"] = [dict(j, backend="npu") for j in book["graph"]["jobs"]]
        ticket = d._ready(a)
        d._tick(cpu, book, commit)
        return ticket, d._message(a, "grant-"+ticket)


@pytest.mark.parametrize("reason", ["busy", "lost", "started"])
def test_refuse_and_reassign(pool, monkeypatch, reason):
    cpu, a, b = pool
    ticket, grant = _grant(pool)
    with pytest.raises(schema.Blocked):
        d._execute(b, ticket, grant)
    if reason == "busy":
        monkeypatch.setattr(c, "idle", lambda node: node is not a)
        d._execute(a, ticket, grant)
    if reason == "started":
        assert d._decide(a, grant["reservation"], "start")
    now = time.time()
    monkeypatch.setattr(d.time, "time", lambda: now + (500 if reason == "started" else 61))
    with c.ledger(cpu, single=True) as (book, commit):
        other = d._ready(b)
        d._tick(cpu, book, commit)
        assert book["trials"] == 1 and len(book["pending"]) == 1
        if reason == "started":
            assert book["stop"] == "unsettled" and not d._message(b, "grant-"+other)
            return
        assert book["declined"] == [ticket] and not book["stop"]
        assert d._message(b, "grant-"+other)["reservation"]["job"] == grant["reservation"]["job"]
        d._execute(a, ticket, grant)
        assert not a.logs


def test_tampering_and_wrong_scheduler(pool):
    cpu, a, b = pool
    with pytest.raises(schema.Blocked):
        d.run(b, SimpleNamespace(schedule=True))
    with c.ledger(cpu, single=True) as (book, commit):
        commit()
        d._ready(cpu)
        path = cpu.paths["state"] / ("ready-"+schema.digest(cpu.worker)+".json")
        obj = schema.read(path)
        obj["body"]["until"] += 60
        schema.save(path, obj, replace=True)
        with pytest.raises(schema.Blocked):
            d._tick(cpu, book, commit)


@pytest.mark.parametrize("effect,first", [(-.01, "n_layers"), (.01, "residual")])
def test_feedback_uses_architecture_and_only_one_factor(worker, effect, first):
    from model.config import parse_recipe
    from rsi import continuous
    history = []
    seen = set()
    for index in range(20):
        proposal = continuous.propose(worker.paths["code"], history)
        pair = proposal["pair"]
        key = schema.digest(pair)
        assert key not in seen
        seen.add(key)
        if index == 1:
            assert proposal["change"][1] == first
        for arm, recipe in pair.items():
            parse_recipe(recipe, path=None)
            if history:
                before = history[-1]["proposal"]["pair"][arm]
                assert sum(before[s].get(k) != recipe[s].get(k)
                           for s in ("model", "train") for k in set(before[s]) | set(recipe[s])) == 1
        history.append(dict(graph=str(index), proposal=proposal, floor=index/1000,
                            feedback="a"*64, moe_floor=effect, own_hours=.1))


def test_service_loops_one_budget(pool, monkeypatch):
    """工作进程与调度进程并行模拟，检查卡忙时不阻塞 CPU 或另一台机器。"""
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    cpu, a, b = pool
    stop = Event()
    monkeypatch.setattr(c, "idle", lambda node: node is b)
    monkeypatch.setattr(d.time, "sleep", lambda seconds: stop.wait(.005))
    original = c.service._alive

    def alive(ctx):
        assert not stop.is_set()
        return original(ctx)

    monkeypatch.setattr(c.service, "_alive", alive)

    def serve(ctx, schedule=False):
        return d.run(ctx, SimpleNamespace(schedule=schedule, preflight=False))

    with ThreadPoolExecutor(max_workers=4) as threads:
        actors = [threads.submit(serve, node) for node in pool]
        try:
            result = threads.submit(serve, cpu, True).result(timeout=45)
            assert result["reason"] == "round_limit" and result["trials"] == 30
            assert all(f.result(timeout=5) == result for f in actors)
        finally:
            stop.set()


def test_short_lease_and_cpu_independence(pool, monkeypatch):
    cpu, a, _ = pool

    def check(ctx):
        assert ctx is a
        return True

    monkeypatch.setattr(c, "idle", check)
    a.lease_end = time.time()+10
    assert d._available(cpu) and not d._available(a)


def test_replayed_start_and_duplicate_coordinator(pool):
    cpu, a, _ = pool
    ticket, grant = _grant(pool)
    r = grant["reservation"]
    assert d._decide(a, r, "start")
    assert not d._decide(a, r, "cancel")
    d._execute(a, ticket, grant)
    assert not a.logs
    with c.ledger(cpu, single=True):
        with pytest.raises(BlockingIOError), c.ledger(cpu, single=True):
            pass


def test_disable_after_grant(pool):
    from launcher.core import LaunchError
    cpu, a, _ = pool
    ticket, grant = _grant(pool)
    cpu.pin.with_name("2").touch()
    with pytest.raises(LaunchError):
        d._execute(a, ticket, grant)
    with c.ledger(cpu, single=True) as (book, commit):
        with pytest.raises(LaunchError):
            d._tick(cpu, book, commit)
    assert not a.logs


@pytest.mark.parametrize("body", [
    '{"workers":"listed","jobs":"listed","busy":[0]}',
    '{"workers":"listed","jobs":"listed","busy":[true]}',
    '{"workers":"listed","jobs":"listed","busy":[31]}',
    '{"workers":"listed","jobs":"listed","busy":[]}',
    '{"workers":"shell","jobs":"listed","busy":[2]}',
    '{"workers":"listed","jobs":"shell","busy":[2]}',
    '{"workers":"listed","jobs":"listed","busy":[3],"cards":8}',
    '{"workers":"listed","jobs":"listed","busy":[1],"busy":[2]}',
])
def test_queue_limit(tmp_path, monkeypatch, body):
    monkeypatch.setattr(d.policy, "__file__", str(tmp_path/"launcher/policy.py"))
    path = tmp_path/"scheduler/queue.json"
    path.parent.mkdir()
    path.write_text('{"workers":"reverse","jobs":"listed","busy":[1,5]}')
    assert d.policy.queue()["workers"] == "reverse"
    path.write_text(body)
    with pytest.raises(schema.Blocked):
        d.policy.queue()


@pytest.mark.parametrize("change", [dict(renew_after=60), dict(coordinator=True),
                                    dict(await_grant=0), dict(legacy_idle=11), dict(execute=True)])
def test_orchestration_limits(tmp_path, monkeypatch, change):
    data = d.policy.loops()
    monkeypatch.setattr(d.policy, "__file__", str(tmp_path/"launcher/policy.py"))
    path = tmp_path/"orchestration/loops.json"
    path.parent.mkdir()
    path.write_bytes(schema.canonical({**data, **change}))
    with pytest.raises(schema.Blocked):
        d.policy.loops()


def test_policy_cannot_follow_links(tmp_path, monkeypatch):
    data = d.policy.queue()
    monkeypatch.setattr(d.policy, "__file__", str(tmp_path/"launcher/policy.py"))
    path = tmp_path/"scheduler/queue.json"
    path.parent.mkdir()
    target = tmp_path/"elsewhere"
    target.write_bytes(schema.canonical(data))
    path.symlink_to(target)
    with pytest.raises(schema.Blocked):
        d.policy.queue()


def test_reverse_only_changes_priority(pool, monkeypatch):
    cpu, a, b = pool
    monkeypatch.setattr(d.policy, "queue", lambda: dict(workers="reverse", jobs="reverse", busy=[1]))
    with c.ledger(cpu, single=True) as (book, commit):
        # 与 _grant 相同，将合成调参图放到两张卡上竞争唯一名额。
        book["graph"]["jobs"] = [dict(j, backend="npu") for j in book["graph"]["jobs"]]
        graph = schema.digest(book["graph"])
        jobs = [j for j in book["graph"]["jobs"] if j["backend"] == "npu" and not j["model"]]
        for node in (a, b):
            node.ticket = d._ready(node)
        d._tick(cpu, book, commit)
        assert not d._message(a, "grant-"+a.ticket)
        grant = d._message(b, "grant-"+b.ticket)
        assert grant["reservation"]["job"] == jobs[-1]
        assert book["trials"] == len(book["pending"]) == 1
        assert schema.digest(book["graph"]) == graph


def test_release_unused_offer(pool):
    """03§4.2。两卡竞争最后一个名额，未派发的就绪票应退回且不可再次发单。"""
    cpu, a, b = pool
    with c.ledger(cpu, single=True) as (book, commit):
        book["graph"]["jobs"] = [dict(j, backend="npu") for j in book["graph"]["jobs"]]
        commit()
        for node in (a, b):
            node.shared_slot = node.device_scope = True
            node.ticket = d._ready(node)
        d._tick(cpu, book, commit)
        waiting, = [node for node in (a, b) if not d._message(node, "grant-"+node.ticket)]
        assert book["unassigned"][schema.digest(waiting.worker)] == waiting.ticket
        d._tick(cpu, book, commit)
        assert not d._message(waiting, "grant-"+waiting.ticket)


def test_cpu_waits_for_settlement_but_not_network(pool, monkeypatch):
    """03§4.2。签名回执已生成但尚未结算时不能退出，结算后不必等神经网络。"""
    cpu, node, _ = pool
    with c.ledger(cpu, single=True) as (book, commit):
        cpu.device_scope = cpu.training_only = True
        a, b = book["graph"]["jobs"][:2]
        tree = dict(a, backend="cpu", model=None)
        net = dict(b, backend="npu", model=None)
        book["graph"]["jobs"] = [tree, net]
        book["proposal"] = dict(goal=dict(transfer="test"))
        book["pending"] = {
            a["fingerprint"]: dict(worker=cpu.worker, job=tree),
            b["fingerprint"]: dict(worker=node.worker, job=net),
        }
        commit()
        key = a["fingerprint"]
        path = cpu.paths["state"] / "campaign.json"
        before = []

        def settle(_):
            assert not before
            del book["pending"][key]
            book["done"][key] = dict(exit_code=0, cost=0., receipt="1"*64)
            commit()
            before.append(path.read_bytes())

        monkeypatch.setattr(d, "current", lambda *args: None)
        monkeypatch.setattr(d.time, "sleep", settle)
        out = d.run(cpu, SimpleNamespace(schedule=False, preflight=False))
        assert out == dict(state="cpu_finished", slot="cpu", training_authorized=False)
        assert before == [path.read_bytes()] and not book["stop"]
        assert list(book["pending"]) == [b["fingerprint"]]
        assert not (cpu.paths["state"] / ("ready-"+schema.digest(cpu.worker)+".json")).exists()


def test_cpu_exit_requires_complete_fixed_graph():
    """03§4.2。停发、轮换题目、未就绪、失败和未知状态均不能被解释成正常退席。"""
    cpu = SimpleNamespace(backend="cpu", training_only=True, device_scope=True)
    tree = dict(backend="cpu", fingerprint="t", model="p")
    net = dict(backend="npu", fingerprint="p", model=None)
    book = dict(proposal=dict(goal=dict(transfer="test")), graph=dict(jobs=[net]), pending={}, done={})
    assert d._cpu_finished(cpu, book)
    assert not d._cpu_finished(cpu, dict(book, graph=dict(jobs=[])))
    assert not d._cpu_finished(cpu, dict(book, proposal=dict(goal={})))
    for change in (dict(training_only=False), dict(device_scope=False), dict(backend="npu")):
        assert not d._cpu_finished(SimpleNamespace(**{**vars(cpu), **change}), book)
    book["graph"]["jobs"].append(tree)
    assert not list(d._ready_jobs(book, "cpu")) and not d._cpu_finished(cpu, book)
    for end in ({}, dict(exit_code=124)):
        assert not d._cpu_finished(cpu, dict(book, done={"t": end}))
    book["done"]["t"] = dict(exit_code=0)
    assert d._cpu_finished(cpu, book)
    assert not d._cpu_finished(cpu, dict(book, pending={"t": dict(job=tree)}))


def test_npu_demand():
    train = dict(backend="npu", fingerprint="a", model=None)
    jobs = [train, dict(train, fingerprint="b", model="a"), dict(train, backend="cpu")]
    book = dict(stop=None, graph=dict(jobs=jobs), pending={}, done={}, budget=dict(cards=2),
                proposal=dict(goal=dict(resources=dict(cards=1))))
    assert d.npu_demand(book) == 1
    book["pending"]["other"] = dict(job=train)
    assert not d.npu_demand(book)
    book["pending"] = {"a": dict(job=train)}
    book["budget"]["cards"] = 3
    book["proposal"] = {}
    assert not d.npu_demand(book)
    book["done"]["a"] = book["pending"].pop("a")
    assert d.npu_demand(book) == 1
    book["stop"] = "failed"
    assert not d.npu_demand(book)


def test_idle_release_after_settlement(pool, monkeypatch):
    """03§4.2。签名退票前不让卡，退票后有本卡预留也不让。"""
    from contextlib import contextmanager
    from launcher import mandate

    cpu, a, _ = pool
    a.device_scope = a.training_only = True
    a.pin.with_name("datasets.json").write_text("{}")
    monkeypatch.setattr(d, "current", lambda *args: True)
    monkeypatch.setattr(d, "_available", lambda ctx: True)
    monkeypatch.setattr(d.service, "_check_site", lambda ctx: None)
    held = []

    @contextmanager
    def lock(ctx):
        held.append(1)
        yield
        held.pop()

    monkeypatch.setattr(mandate, "card_lock", lock)
    with c.ledger(cpu, single=True) as (book, commit):
        job = dict(book["graph"]["jobs"][0], backend="npu", model=None)
        book["graph"]["jobs"] = [job]
        commit()
        ticks = []

        def step(seconds):
            ticks.append(seconds)
            assert len(ticks) < 12
            if len(ticks) == 1:
                ticket = d._message(a, "ready-"+schema.digest(a.worker))["ticket"]
                assert held
                book["unassigned"] = {schema.digest(a.worker): ticket}
                book["pending"]["other"] = dict(worker=a.worker, job=job)
                commit()
            elif len(ticks) == 5:
                assert not held
                book["pending"].clear()
                book["done"][job["fingerprint"]] = {}
                commit()

        monkeypatch.setattr(d, "time", SimpleNamespace(sleep=step, monotonic=lambda: len(ticks), time=time.time))
        result = d.run(a, SimpleNamespace(schedule=False, preflight=False, yield_idle=True))
        assert len(ticks) >= 7 and not held
        assert result == dict(state="idle_released", slot=0, training_authorized=False)
