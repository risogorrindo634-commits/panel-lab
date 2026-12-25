"""00§5.3、03§4.2：两套冻结输入、一个编号，分开登记和退出。"""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import os
from types import SimpleNamespace

import pytest

from launcher import core, device_pool, dispatch, mandate, training_scope
from rsi.schema import save, Blocked
from tools.mandate import apply
from test_m9_device_pool import _record, _prior


def study(name, tag, closing=None):
    a = _record(closing, tag=tag)
    b, t = a["budget"], a["template"]
    b.update(workload_sha256=mandate.sha(tag))
    t.update(protected_version="29", catalog_sha256=mandate.sha((name, tag)),
             training_only=dict(route=training_scope.PUBLIC, dataset=name, task="drop_50",
                                inputs_sha256=mandate.sha(name), train_ends=[20], evidence_sha256="e"*64))
    return a


@pytest.fixture
def pair(tmp_path, monkeypatch):
    monkeypatch.setattr("launcher.intake._trusted", lambda p: p.read_bytes())
    folder = tmp_path.resolve()/"joint"
    folder.mkdir()
    y = study("yambda_5b", "y1")
    v = study("vk_lsvd", "v1")
    apply(folder, y)
    return folder, y, v


def test_parallel_restart_and_independent_advance(pair):
    root, y, v = pair
    first = (root/"active").read_bytes()
    stage = apply(root, v, alongside=y, stage=True)
    assert not (root/"active.vk_lsvd").exists()
    assert mandate.current(root/"active", mandate.sha(y), y)
    event = apply(root, v, alongside=y)
    assert stage == event and mandate.current(root/"active.vk_lsvd", mandate.sha(v), v)
    assert first == (root/"active").read_bytes()
    with pytest.raises(core.LaunchError):
        mandate.current(root/"active", mandate.sha(v), v)
    close = _prior(v, event)
    nxt = study("vk_lsvd", "v2", close)
    with pytest.raises(core.LaunchError):
        apply(root, nxt, closing=dict(close, pending=1))
    with pytest.raises(core.LaunchError):
        apply(root, nxt, closing=dict(close, authorization=mandate.sha(y)))
    apply(root, nxt, closing=close)
    assert mandate.current(root/"active.vk_lsvd", mandate.sha(nxt), nxt)
    with pytest.raises(core.LaunchError):
        mandate.current(root/"active.vk_lsvd", mandate.sha(v))
    close_y = _prior(y, mandate.read_state(root/"active", mandate.sha(y)))
    new_y = study("yambda_5b", "y2", close_y)
    apply(root, new_y, closing=close_y)
    assert mandate.current(root/"active", mandate.sha(new_y), new_y)
    assert mandate.current(root/"active.vk_lsvd", mandate.sha(nxt), nxt)


@pytest.mark.parametrize("bad", ["dataset", "truth", "policy", "budget", "work", "view", "parent", "state", "prior"])
def test_refuse_duplicate_or_unverified(pair, bad):
    root, y, v = pair
    if bad == "dataset":
        v["template"]["training_only"]["dataset"] = "yambda_5b"
    elif bad == "truth":
        v["template"]["truth_sha256"] = {"x": "a"*64}
    elif bad == "policy":
        v["budget"]["policy"] = "other"
    elif bad == "budget":
        v["budget"]["budget_id"] = "other"
    elif bad == "work":
        v["budget"]["workload_sha256"] = y["budget"]["workload_sha256"]
    elif bad == "view":
        v["template"]["catalog_sha256"] = y["template"]["catalog_sha256"]
    elif bad == "parent":
        y = deepcopy(y)
        y["budget"]["prior_trials"] += 1
    elif bad == "state":
        v["paths"] = y["paths"]
    else:
        v["budget"]["prior_trials"] = 1
    with pytest.raises(core.LaunchError):
        apply(root, v, alongside=y)
    assert sorted(p.name for p in root.iterdir()) == ["1", "active"]


def test_concurrent_registration_and_slot(pair):
    root, y, v = pair

    def start(_):
        try:
            apply(root, v, alongside=y)
            return True
        except core.LaunchError:
            return False
    with ThreadPoolExecutor(2) as pool:
        assert sum(pool.map(start, range(2))) == 1
    contexts = [SimpleNamespace(pin=root/p, backend="npu", device_scope=True,
                                worker=dict(host="a", slot=0)) for p in ("active", "active.vk_lsvd")]
    with mandate.card_lock(contexts[0]):
        with pytest.raises(BlockingIOError):
            mandate.card_lock(contexts[1])
        contexts[1].worker["host"] = "b"
        with mandate.card_lock(contexts[1]):
            pass
    contexts[1].worker["host"] = "a"
    with mandate.card_lock(contexts[1]):
        pass


def test_signed_total_once(pair, tmp_path):
    root, y, v = pair
    # 主链已有历史，副链从自身零增量起算。
    receipt = _prior(y, mandate.read_state(root/"active", mandate.sha(y)))
    y = study("yambda_5b", "y2", receipt)
    apply(root, y, closing=receipt)
    apply(root, v, alongside=y)
    contexts = {}
    for a, pin in [(y, "active"), (v, "active.vk_lsvd")]:
        name = mandate.dataset(a)
        state = tmp_path/name
        state.mkdir()
        key = state/"key"
        key.write_bytes(os.urandom(32))
        key.chmod(0o600)
        b = a["budget"]
        contexts[name] = SimpleNamespace(pin=root/pin, permit=dict(authorization_sha256=mandate.sha(a)),
                                         paths=dict(state=state), key=key, budget=b)
        body = dict(budget=b, trials=b["prior_trials"]+1, hours=b["prior_card_hours"]+1, queries=0,
                    history=[], pending={"p": dict(reserve=2, job=dict(role="predict", backend="npu"))})
        doc = dict(approval=mandate.sha(a), body=body)
        doc["signature"] = core.sign(doc, core.read_key(key))
        save(state/"campaign.json", doc)
    assert dispatch.joint_usage(root, contexts)["totals"] == dict(
        trials=1602, rounds=60, queries=0, card_hours=415.5, pending=2, reserved_card_hours=4)
    with pytest.raises(Blocked):
        dispatch.joint_usage(root, {"vk_lsvd": contexts["vk_lsvd"]})
    doc["body"]["hours"] = 0
    save(state/"campaign.json", doc, replace=True)
    with pytest.raises(Blocked):
        dispatch.joint_usage(root, contexts)


def test_secondary_rollover_cannot_take_original_state(pair):
    root, y, v = pair
    event = apply(root, v, alongside=y)
    closing = _prior(v, event)
    nxt = study("vk_lsvd", "v2", closing)
    nxt["paths"] = y["paths"]
    with pytest.raises(core.LaunchError, match="状态目录"):
        apply(root, nxt, closing=closing)
    assert mandate.current(root/"active.vk_lsvd", mandate.sha(v))


def test_lost_index_or_wrong_anchor_blocks_dispatch(pair):
    import json
    root, y, v = pair
    apply(root, v, alongside=y)
    registry = root/"datasets.json"
    index = json.loads(registry.read_bytes())
    registry.unlink()
    with pytest.raises(core.LaunchError):
        mandate.current(root/"active", mandate.sha(y))
    save(registry, dict(index, origin="a"*64))
    with pytest.raises(core.LaunchError):
        mandate.current(root/"active.vk_lsvd", mandate.sha(v))
