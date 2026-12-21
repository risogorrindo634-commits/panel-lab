"""03 §4.2。用内存队列模拟乱序结束，只测推进规则。真实启动器与验签见 test_backbone_checkpoint。"""
from pathlib import Path

import pytest

from rsi import transfer_flow as flow
from rsi.schema import Blocked


@pytest.fixture
def queue(tmp_path, monkeypatch, request):
    # 不产生可登记的训练记录，不依赖设备或模型。模拟执行端只返回就绪与退出状态。
    spec = dict(task="main", seed=17, export={"export": True}, targets={
        key: dict(task=key, recipe={"id": key}) for key in ("a", "b", "c")})
    if getattr(request, "param", False):
        spec["predict_primary"] = True
    status, events = {"export": 0}, []
    work = tmp_path / "flow"
    monkeypatch.setattr(flow, "_plan", lambda *_: dict(spec, source="test"))
    monkeypatch.setattr(flow.guard, "code_digest", lambda _: "test")
    monkeypatch.setattr(flow.transfer, "downstream", lambda _, targets, **kw: dict(recipients=targets))
    monkeypatch.setattr(flow, "_verify", lambda *_: None)

    def exchange(request, config, fresh, parent):
        name = request["name"]
        events.append((name, fresh))
        if name not in status:
            return None
        folder = tmp_path / name
        folder.mkdir(exist_ok=True)
        (folder / "access_log.json").write_text("{}")
        return folder, dict(run_id=name, exit_code=status[name], card_hours=.01)

    def advance():
        events.clear()
        return flow.advance(Path(__file__).resolve().parents[1], spec, work, exchange)

    return advance, events, status, work


@pytest.mark.parametrize("queue", [True], indirect=True)
def test_primary_prediction_does_not_barrier_or_retry(queue):
    advance, events, status, _ = queue
    assert advance()["waiting"] == ["primary-predict", "sft-a", "sft-b", "sft-c"]
    status["sft-b"] = 0
    assert advance()["waiting"] == ["primary-predict", "sft-a", "sft-c", "predict-b"]
    assert ("primary-predict", False) in events and ("predict-b", True) in events
    status.update({"primary-predict": 137, "sft-a": 0, "sft-c": 0})
    result = advance()
    assert result["failed"] == ["primary-predict"] and result["waiting"] == ["predict-b"]
    assert not any(fresh for _, fresh in events)
    status["predict-b"] = 0
    assert advance()["state"] == "failed" and not any(fresh for _, fresh in events)


@pytest.mark.parametrize("queue", [True], indirect=True)
def test_primary_needs_successful_export(queue):
    advance, events, status, _ = queue
    status["export"] = 1
    assert advance()["state"] == "failed" and events == [("export", True)]
    assert advance()["state"] == "failed" and events == [("export", False)]


def test_failure_blocks_new_predictions_but_does_not_hide_other_settlements(queue):
    advance, events, status, work = queue
    assert advance()["waiting"] == ["sft-a", "sft-b", "sft-c"]
    status.update({"sft-a": 0, "sft-b": 137})
    result = advance()
    assert result["state"] == "waiting" and result["waiting"] == ["sft-c"]
    assert result["failed"] == ["sft-b"]
    assert events == [(x, False) for x in ("export", "sft-a", "sft-b", "sft-c")]
    assert not (work / "predict-a").exists()
    status["sft-c"] = 0
    done = advance()
    assert done["state"] == "failed" and not done["waiting"]
    assert set(done["completed"]) == {"export", "sft-a", "sft-c"}
    assert advance() == done and not any(fresh for _, fresh in events)


def test_ready_branches_run_while_others_wait_and_issued_predictions_drain(queue):
    advance, events, status, _ = queue
    assert advance()["state"] == "waiting"
    status["sft-c"] = 0
    assert advance()["waiting"] == ["sft-a", "sft-b", "predict-c"]
    assert events[-1] == ("predict-c", True)
    status.update({"sft-a": 1, "sft-b": 0})
    result = advance()
    assert result["failed"] == ["sft-a"] and result["waiting"] == ["predict-c"]
    assert events[-1] == ("predict-c", False)
    status["predict-c"] = 0
    done = advance()
    assert done["state"] == "failed" and "predict-c" in done["completed"]
    assert not any(fresh for _, fresh in events)


@pytest.mark.parametrize("missing", ["export/request.json", "sft-c/request.json", "export/result.json",
                                     "sft-a/result.json", "predict-a/request.json"])
def test_lost_request_or_dependency_never_redispatches(queue, missing):
    advance, events, status, work = queue
    status["sft-a"] = 0
    assert advance()["state"] == "waiting"
    (work / missing).unlink()
    with pytest.raises(Blocked, match="请求|父结果"):
        advance()
    assert not events
