"""03 §3–4、04 §4。切片只改变单次并行量，不能偷偷换训练问题或删掉历史对照。"""
from copy import deepcopy
from pathlib import Path

import pytest

from rsi import research, schema

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("dataset,ends,sizes", [
    ("yambda_5b", (11, 15), (4, 32, 64)),
    ("vk_lsvd", (20,), (4, 32, 64, 128)),
])
def test_registered_micro_batches(dataset, ends, sizes):
    recipes = research.installed_recipes(ROOT)
    if dataset == "vk_lsvd":
        base = recipes[schema.read(ROOT/"recipes/transfer_starts.json")[dataset]]
    else:
        base = schema.read(ROOT/"recipes/next_transfer.json")
    for end in ends:
        original = research.window_replica(base["study"], end)
        for size in sizes:
            changed = deepcopy(original)
            changed["recipe"]["model"]["micro_batch"] = size
            study = research.register(changed, changed["variants"])
            frozen = recipes[schema.digest(study)]
            plan = research.compile_plan(ROOT, study)
            assert frozen == plan["frozen"]
            assert len(plan["trials"]) == len(original["data"]["tasks"]) * 4 * len(original["seeds"])
            assert all(arm["model"]["micro_batch"] == size for arm in plan["pair"].values())
            assert all(arm["finetune"]["batch_size"] == 1024 for arm in plan["pair"].values())
            assert all(arm["pretrain"]["batch_size"] == 2048 for arm in plan["pair"].values()
                       if arm["pretrain"]["enabled"])


def test_micro_batch_change_requires_new_registration():
    study = schema.read(ROOT/"recipes/next_transfer.json")["study"]
    study["recipe"]["model"]["micro_batch"] *= 2
    with pytest.raises(schema.Blocked):
        research.compile_plan(ROOT, study)
