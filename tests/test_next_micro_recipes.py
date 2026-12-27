"""03 §3–4、04 §4。切片只改变单次并行量，不能偷偷换训练问题或删掉历史对照。"""
from copy import deepcopy
from pathlib import Path

import pytest

from panel_io import taste
from rsi import research, schema

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("dataset,ends,sizes,default", [
    ("yambda_5b", taste.TRANSFER_ENDS, (4, 32, 64), 32),
    ("vk_lsvd", (20,), (4, 32, 64, 128), 128),
])
def test_registered_micro_batches(dataset, ends, sizes, default):
    recipes = research.installed_recipes(ROOT)
    # 03 §4。切片复验绑定当时的完整研究，不能随新的种子、任务和因素改变比较口径。
    suffix = "4015b3b642" if dataset == "vk_lsvd" else "ba500785e6"
    base = schema.read(ROOT/f"recipes/transfer/next/finetune/research_next_history_aux_lr3e-5_{suffix}.json")
    assert recipes[base["study_sha256"]] == base
    assert base["study"]["data"]["dataset"] == dataset
    assert base["study"]["recipe"]["model"]["micro_batch"] == default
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
    # 04 §4。即使目标切片已安装，也不能沿用变化前的研究登记。
    study["recipe"]["model"]["micro_batch"] = 64
    with pytest.raises(schema.Blocked):
        research.compile_plan(ROOT, study)
