"""03 §1、§3、§5、04 §2、§4。NEXT 原生微调参数平均（finetune.ema_samples）正反例测试。"""
from __future__ import annotations

from copy import deepcopy
import json
import os
from pathlib import Path

import pytest
import torch

from adapters import transfer_export
from launcher import core
from model.algorithm import Batch, Stage
from model.config import ConfigError, parse_recipe, recipe_sha256
from model.loop import _ParameterEMA
from rsi import research, schema
from test_next_boundaries import net
from test_research_learning import ROOT, current
from test_yambda_transfer import candidate, example


@pytest.fixture(scope="module", autouse=True)
def _single_thread():
    former = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(former)


def _ema_recipe(ema_samples=64, *, readout="contrast", trajectory="causal_delta",
                micro_batch=4, epochs=2, freeze_epochs=1):
    row = deepcopy(current()["recipe"])
    row["model"].update(
        width=256, backbone="block4", group_size=32, event_token=True,
        micro_batch=micro_batch, trajectory=trajectory,
    )
    row["pretrain"].update(objective="events", epochs=1, dropout=0.0, batch_size=8)
    row["finetune"].update(
        epochs=epochs, freeze_epochs=freeze_epochs, dropout=0.0, batch_size=8,
        history_aux=0.0, aux_objective="both", aux_init="inherit",
        scheduler="constant", readout=readout, ema_samples=ema_samples,
    )
    return row


def test_legacy_compat_and_invalid_ema_samples_rejected():
    """旧配方不含 ema_samples 时不自动补键且摘要不变；负数、浮点、布尔等非法值一律拒收。"""
    old_payload = deepcopy(current()["recipe"])
    old_payload["finetune"].pop("ema_samples", None)
    parsed = parse_recipe(old_payload, path=Path("r.json"), tasks=["drop_50"])
    assert "ema_samples" not in parsed.settings.effective()["finetune"]
    assert parsed.sha256 == recipe_sha256(old_payload)

    for bad_value in (-1, -100, 0.5, True, False, "64"):
        bad = deepcopy(old_payload)
        bad["finetune"]["ema_samples"] = bad_value
        with pytest.raises(ConfigError, match="ema_samples"):
            parse_recipe(bad, path=Path("r.json"), tasks=["drop_50"])


def test_ema_respects_freeze_epochs_and_unfreezes_cleanly():
    """冻结期内冻结骨干保持预训练锚点不动，解冻后随主任务有效更新平滑并结算。"""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(61)
        fl, md, rw = net(_ema_recipe(ema_samples=16, micro_batch=0, freeze_epochs=1, epochs=2))
        bt = Batch.features(rw)._replace(label=torch.tensor([1.0, 0.0, 1.0, 0.0]))
        opt = fl.start(md, Stage.FINETUNE)
        ema = _ParameterEMA(md, 16)
        body_init = md.body.norm.scale.detach().clone()

        # 第 1 轮冻结：body 参数不变化，EMA 影子保持初值，readout/head 正常平滑。
        ctx1 = fl.epoch(md, opt, Stage.FINETUNE, 1)
        step1 = fl.step(md, bt, 1)
        opt.zero_grad(set_to_none=True)
        fl.update(opt, step1, ctx1)
        ema.record(step1.count)
        body_shadow = [avg for p, avg in ema.params if p is md.body.norm.scale][0]
        assert torch.equal(md.body.norm.scale, body_init)
        assert torch.equal(body_shadow, body_init)

        # 第 2 轮解冻：body 与 head 均更新，finish 后写回平滑权重（异于末步原始 SGD 权重）。
        ctx2 = fl.epoch(md, opt, Stage.FINETUNE, 2)
        step2 = fl.step(md, bt, 2)
        opt.zero_grad(set_to_none=True)
        fl.update(opt, step2, ctx2)
        ema.record(step2.count)
        raw_head_after = md.head[2].weight.detach().clone()
        ema.finish()
        assert ema.updates == 2
        assert torch.isfinite(md.head[2].weight).all()
        assert not torch.equal(md.head[2].weight, raw_head_after)


def test_launcher_shared_checkpoint_ema_vs_no_ema_repro_and_v2_compile(tmp_path):
    """经签名启动器验证共享快照下 ema_samples > 0 与 0 的同种子复现、独立推理与 v2 研究编译。"""
    export_dir = tmp_path / "data"
    transfer_export.project(
        [example()],
        dict(candidate(15), dataset="yambda_5b"),
        dict(name="item_context", max_period=11, sha256="1" * 64),
        export_dir,
    )
    view = export_dir / "views/W11/drop_50"
    key = tmp_path / "key"
    key.write_bytes(os.urandom(32))
    key.chmod(0o600)
    registry = tmp_path / "registry"

    def run_launch(name, recipe, *, init=None):
        rpath = tmp_path / f"{name}.json"
        schema.save(rpath, recipe)
        out = tmp_path / name
        log = core.launch(core.LaunchRequest(
            role="train", panels=[view / "train"], task="drop_50", seed=31,
            key=key, registry=registry, out=out, recipe=rpath, init=init, extra_args=["--quiet"],
        ))
        return out, log

    parent = _ema_recipe(ema_samples=64, micro_batch=4)
    parent["checkpoint"] = dict(export=True, source_task="", recipient="", source_sha256="")
    p_out, p_log = run_launch("parent_ema", parent)
    assert p_log["exit_code"] == 0
    parent_sha = schema.file_hash(p_out / "access_log.json")

    # 同一预训练快照分别以 ema_samples=64（重复两次验同种子复现）与 ema_samples=0 微调并推理。
    reports = {}
    for tag, val in (("ema_a", 64), ("ema_b", 64), ("no_ema", 0)):
        child = deepcopy(parent)
        child["pretrain"] = {"enabled": False}
        child["finetune"].update(initialization="checkpoint", ema_samples=val)
        child["checkpoint"] = dict(export=False, source_sha256=parent_sha,
                                   source_task="drop_50", recipient="drop_50")
        c_out, c_log = run_launch(tag, child, init=p_out)
        assert c_log["exit_code"] == 0
        rep = json.loads((c_out / "train_report.json").read_text(encoding="utf-8"))
        reports[tag] = rep
        pred_out = tmp_path / f"pred_{tag}"
        plog = core.launch(core.LaunchRequest(
            role="predict", panels=[view / "inference"], task="drop_50",
            key=key, registry=registry, out=pred_out, model=c_out,
            extra_args=["--quiet", "--batch-size", "8"],
        ))
        assert plog["exit_code"] == 0 and (pred_out / "result_0.csv").is_file()

    assert reports["ema_a"]["parameter_ema"]["decay_samples"] == 64
    assert reports["ema_a"]["parameter_ema"]["updates"] > 0
    assert reports["ema_a"]["epochs"][-1]["ema_updates"] > 0
    assert "parameter_ema" not in reports["no_ema"]
    assert "ema_updates" not in reports["no_ema"]["epochs"][-1]
    assert reports["ema_a"]["metrics"]["val_auc"] == pytest.approx(reports["ema_b"]["metrics"]["val_auc"], abs=1e-7)
    assert reports["ema_a"]["metrics"]["val_loss"] == pytest.approx(reports["ema_b"]["metrics"]["val_loss"], abs=1e-7)

    # v2 单因素研究编译（finetune.ema_samples: 64 vs 0，共享快照）。
    base_study = deepcopy(schema.read(ROOT / "recipes/next_transfer.json")["study"])
    base_study["level"] = "L2"
    base_study["seeds"] = [147]
    base_study["factor"] = "finetune.ema_samples"
    base_study["recipe"]["finetune"]["ema_samples"] = 200000
    base_study["ablation"] = {"finetune": {"ema_samples": 0}}
    base_study["search"] = {"finetune.ema_samples": [200000, 0]}
    base_study["question"] = dict(
        hypothesis="同快照微调下启用按有效样本数参数平均（ema_samples）能否抑制末轮过拟合震荡并提升主任务 AUC？",
        direction="increase",
        counterexample="开启参数平均相对关闭的配对 AUC 差为负或 AP 下降。",
        stop="固定末轮判定；单种子仅初筛，正向信号需多种子配对同输入强树复验。",
    )
    reg = research.register(base_study, cards=4)
    study_path = tmp_path / "ema_study.json"
    schema.save(study_path, reg)
    preview = research.preview(ROOT, study_path)
    assert preview["pretraining_runs"] == 1
    assert preview["network_trainings"] == 4
    assert preview["checkpoint_reuses"] == 1
    assert preview["predictions"] == 4
