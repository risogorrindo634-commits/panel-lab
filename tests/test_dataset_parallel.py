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


def test_same_dataset_parallel_lane_shares_readonly_view_and_enforces_guards(pair, tmp_path):
    """00§5.3、03§4.2@1.12：同数据集不同独立研究可用显式通道并行，共享卡锁与只读数据但严禁重复工作量或共用状态目录。"""
    import json
    root, y, _ = pair
    # 同一数据集 yambda_5b、共享同一只读冻结数据视图（catalog_sha256 相同）、不同工作量、独立状态目录。
    y2 = study("yambda_5b", "y_d0038")
    y2["template"]["catalog_sha256"] = y["template"]["catalog_sha256"]
    y2["paths"] = dict(y2["paths"], state=str(tmp_path.resolve()/"state_d0038"/"joint"))

    # 不指定独立通道名时与主通道冲突，必须拒绝。
    with pytest.raises(core.LaunchError, match="独立通道名"):
        apply(root, y2, alongside=y)

    # 非法通道名（大写、路径符、与主通道同名）必须拒绝。
    for bad_lane in ("Yambda_2", "../escape", "yambda_5b", ""):
        with pytest.raises(core.LaunchError):
            apply(root, y2, alongside=y, lane=bad_lane)

    # 合法显式通道名登记成功，不修改主通道 active，且跨通道物理卡锁互斥。
    first = (root/"active").read_bytes()
    ev = apply(root, y2, alongside=y, lane="yambda_5b-d0038")
    assert ev["dataset"] == "yambda_5b" and ev["lane"] == "yambda_5b-d0038"
    assert (root/"active").read_bytes() == first
    assert mandate.current(root/"active.yambda_5b-d0038", mandate.sha(y2), y2)
    assert mandate.current(root/"active", mandate.sha(y), y)
    index = json.loads((root/"datasets.json").read_bytes())
    assert set(index["datasets"]) == {"yambda_5b", "yambda_5b-d0038"}

    # 反例 1：换通道名提交相同工作量（workload_sha256 重复）必须被全局工作量查重拦截。
    dup = study("yambda_5b", "y_dup")
    dup["budget"]["workload_sha256"] = y["budget"]["workload_sha256"]
    dup["paths"] = dict(dup["paths"], state=str(tmp_path.resolve()/"state_dup"/"joint"))
    with pytest.raises(core.LaunchError, match="重复训练"):
        apply(root, dup, alongside=y, lane="yambda_5b-dup")

    # 反例 2：同数据集新通道复用已有通道的状态目录必须拒绝。
    same_state = study("yambda_5b", "y_same_state")
    same_state["paths"] = y2["paths"]
    with pytest.raises(core.LaunchError, match="状态目录"):
        apply(root, same_state, alongside=y, lane="yambda_5b-badstate")

    # 反例 3：同数据集通道续接时必须走本通道清账，不得用主通道清账代替；结转后通道名保持不变。
    close_y2 = _prior(y2, ev)
    y2_next = study("yambda_5b", "y_d0038_next", close_y2)
    y2_next["template"]["catalog_sha256"] = y["template"]["catalog_sha256"]
    y2_next["paths"] = dict(y2_next["paths"], state=str(tmp_path.resolve()/"state_d0038_next"/"joint"))
    with pytest.raises(core.LaunchError):
        apply(root, y2_next, closing=dict(close_y2, authorization=mandate.sha(y)), lane="yambda_5b-d0038")
    ev_next = apply(root, y2_next, closing=close_y2, lane="yambda_5b-d0038")
    assert ev_next["lane"] == "yambda_5b-d0038" and ev_next["seq"] == 2
    assert mandate.current(root/"active.yambda_5b-d0038", mandate.sha(y2_next), y2_next)

    # 联合用量汇总同时覆盖主通道与同数据集并行通道，物理卡锁跨通道互斥。
    ctxs = [SimpleNamespace(pin=root/p, backend="npu", device_scope=True,
                            worker=dict(host="a", slot=0)) for p in ("active", "active.yambda_5b-d0038")]
    with mandate.card_lock(ctxs[0]):
        with pytest.raises(BlockingIOError):
            mandate.card_lock(ctxs[1])

