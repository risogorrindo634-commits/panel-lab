"""03§4.2。站点接回正常退席的执行器。仅建议接卡，租约、验收、独占仍由原入口核验。"""

import json
import time


def released_attempt(log, slot):
    """只接续最后一次正常让卡，保留每次的目录和真实退出码。"""
    attempts = list(log.glob(f"trial-execute-{slot}-*"))
    if not attempts or any(not (p / "rc").is_file() for p in attempts):
        return None
    latest = max(attempts, key=lambda p: int(p.name.split("-")[-1]))
    if (latest / "rc").read_bytes() != b"0\n":
        return None
    expected = dict(state="idle_released", slot=slot, training_authorized=False)
    lines = (latest / "stdout").read_text().splitlines()
    results = [line for line in lines if line.startswith("{")]
    if len(results) == 1 and json.loads(results[0]) == expected:
        return int(latest.name.split("-")[-1]) + 1
    return None


def available_slots(free, marker, *, preferred, demand):
    """只在本机调度目录留短期需求。优先批次停更后自动失效，无权据此签出租约。"""
    slots = sorted(set(free))
    if preferred:
        temp = marker.with_suffix(".tmp")
        temp.write_text(str(demand))
        temp.replace(marker)
    elif marker.exists() and 0 <= time.time() - marker.stat().st_mtime < 90:
        slots = slots[max(0, int(marker.read_text())):]
    return slots


def resume(log, free, account, launch):
    """站点先查本机的历史退出，再复用验签读账和原始单卡启动入口。"""
    attempts = {}
    for slot in free:
        attempt = released_attempt(log, slot)
        if attempt is not None:
            attempts[slot] = attempt
    if not attempts:
        return
    snapshot = account()
    if snapshot["state"] != "working":
        return
    for slot in sorted(attempts)[:snapshot["npu_demand"]]:
        launch(slot, attempts[slot])
