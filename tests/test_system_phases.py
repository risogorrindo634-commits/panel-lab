"""03 §1.1、§4。由合成结算核对五段摘录，不能把其他训练的阶段或任意字段带出。"""

import hashlib
import json
import os
from types import SimpleNamespace

import pytest

from launcher import core, round_service
from rsi.schema import Blocked
from tools.system_phases import PHASES, settled_phase


def _case(root, change=None, *, failure=False):
    # 仅构造本测试目录中的临时消息。没有训练调用、业务日志或线上签发。
    key = root / "fixture"
    key.write_bytes(os.urandom(40))
    key.chmod(0o600)
    ctx = SimpleNamespace(paths={"state": root}, key=key, permit={"authorization_sha256": "d"*64})
    job = dict(role="train", backend="npu", fingerprint="c"*64, seed=17,
               recipe_sha256="e"*64, view_sha256=["f"*64])
    timing = dict(zip(PHASES, (0.157, 1.016, 2., 3., 50.), strict=True))
    timing.update(total_seconds=57, epoch_seconds=[50], cpu_seconds={"staging": 9.0})
    report = dict(timing=timing, task="drop_50", seed=17, recipe_sha256=job["recipe_sha256"],
                  anchors=[dict(view_sha256=job["view_sha256"][0])], other="不得带出")
    if change:
        change(report)
    raw = json.dumps(report).encode()
    path = root / "outputs" / job["fingerprint"] / "train_report.json"
    if not failure:
        path.parent.mkdir(parents=True)
        path.write_bytes(raw)
        path.chmod(0o444)
    log = dict(question_id=job["fingerprint"], task="drop_50", role="train", seed=17, exit_code=int(failure),
               integrity="verified", devices=1, wall_seconds=72, card_hours=.02,
               artifacts={"train_report.json": hashlib.sha256(raw).hexdigest()})
    entry = dict(cost=.02, receipt=core.record_digest(log), exit_code=int(failure))
    round_service._signed(ctx, "settled-"+job["fingerprint"], log, exclusive=True)
    return ctx, job, entry, path


def test_signed_phase_projection_is_only_five_integers(tmp_path):
    ctx, job, entry, path = _case(tmp_path)
    before = path.stat().st_mtime_ns
    assert settled_phase(ctx, job, None) is None
    assert settled_phase(ctx, job, entry) == [157, 1016, 2000, 3000, 50000]
    assert path.stat().st_mtime_ns == before


def test_failed_training_does_not_need_a_report(tmp_path):
    ctx, job, entry, path = _case(tmp_path, failure=True)
    assert not path.exists()
    assert settled_phase(ctx, job, entry) is None


def test_legacy_only_total_is_not_a_phase(tmp_path):
    ctx, job, entry, _ = _case(tmp_path, lambda r: r.update(timing={"total_seconds": 60}))
    assert settled_phase(ctx, job, entry) is None


@pytest.mark.parametrize("bad", [
    lambda r: r["timing"].pop(PHASES[-1]),
    lambda r: r["timing"].update(staging_seconds=True),
    lambda r: r["timing"].update(normalization_seconds=float("nan")),
    lambda r: r["timing"].update(input_setup_seconds=-1),
    lambda r: r["timing"].update(device_setup_seconds=float("inf")),
    lambda r: r["timing"].update(total_seconds=56),
    lambda r: r["timing"].update(total_seconds=100, train_loop_seconds=80),
    lambda r: r.update(seed=29), lambda r: r.update(task="other"), lambda r: r.update(anchors=[]),
    lambda r: r.update(recipe_sha256="a"*64),
])
def test_reject_inconsistent_sealed_report(tmp_path, bad):
    ctx, job, entry, _ = _case(tmp_path, bad)
    with pytest.raises(ValueError, match="03 §1.1"):
        settled_phase(ctx, job, entry)


@pytest.mark.parametrize("fault", ["篡改", "可写", "软链接", "目录缺失", "硬链接", "账目", "非本次", "越界"])
def test_reject_replacement_or_wrong_accounting(tmp_path, fault):
    ctx, job, entry, path = _case(tmp_path)
    if fault == "可写":
        path.chmod(0o644)
    if fault == "篡改":
        path.chmod(0o644)
        path.write_text("{}")
        path.chmod(0o444)
    if fault == "软链接":
        path.rename(tmp_path/"foreign")
        path.symlink_to(tmp_path/"foreign")
    if fault == "目录缺失":
        path.parent.rename(tmp_path/"hidden")
    if fault == "硬链接":
        os.link(path, tmp_path/"copy")
    if fault == "账目":
        entry["cost"] = .03
    if fault == "非本次":
        entry["receipt"] = "8"*64
    if fault == "越界":
        job["fingerprint"] = "../other"
    with pytest.raises(ValueError, match="03 §1.1"):
        settled_phase(ctx, job, entry)


def test_foreign_current_authorization_rejected(tmp_path):
    ctx, job, entry, _ = _case(tmp_path)
    ctx.permit["authorization_sha256"] = "e"*64
    with pytest.raises(Blocked, match="调度消息"):
        settled_phase(ctx, job, entry)

def test_vector_preserves_task_positions_and_binds_to_one_snapshot(tmp_path):
    from tools.system_phases import phase_vector

    ctx, job, entry, _ = _case(tmp_path)
    next_job = dict(job, seed=43, fingerprint="9"*64)
    current = dict(graph={"jobs": [next_job, job]}, pending={next_job["fingerprint"]: {}},
                   done={job["fingerprint"]: entry})
    round_service._signed(ctx, "campaign", current)
    assert phase_vector(ctx, current) == [None, [157, 1016, 2000, 3000, 50000]]
    with pytest.raises(ValueError, match="03 §1.1"):
        phase_vector(ctx, dict(current, done={}))


def test_vector_rejects_duplicate_task(tmp_path):
    from tools.system_phases import phase_vector

    ctx, job, entry, _ = _case(tmp_path)
    current = dict(graph={"jobs": [job, job]}, pending={}, done={job["fingerprint"]: entry})
    round_service._signed(ctx, "campaign", current)
    with pytest.raises(ValueError, match="03 §1.1"):
        phase_vector(ctx, current)
