"""03 §1、§3、§5、04 §2、§4。NEXT 微调逐层余弦调度、随机深度（drop_path）与逐样本排序损失（bce_aucm）正反例测试。"""
from __future__ import annotations

from copy import deepcopy
import math
import os
from pathlib import Path

import pytest
import torch

from adapters import transfer_export
from launcher import core
from model.algorithm import Batch, Stage
from model.config import ConfigError, parse_recipe, recipe_sha256
from model.next_attention import DropPath
from model.objectives import bce_aucm, masked_bce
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


def _reg_recipe(*, scheduler="layerwise_cosine", drop_path=0.1, objective="bce_aucm",
                ema_samples=64, micro_batch=4, epochs=3, freeze_epochs=1):
    row = deepcopy(current()["recipe"])
    row["model"].update(
        width=256, backbone="block4", group_size=32, event_token=True,
        micro_batch=micro_batch, trajectory="causal_delta",
    )
    row["pretrain"].update(objective="events", epochs=1, dropout=0.0, batch_size=8)
    row["finetune"].update(
        epochs=epochs, freeze_epochs=freeze_epochs, dropout=0.0, batch_size=8,
        history_aux=0.0, aux_objective="both", aux_init="inherit",
        scheduler=scheduler, readout="contrast", ema_samples=ema_samples,
        drop_path=drop_path, objective=objective,
    )
    return row


def test_legacy_compat_and_invalid_drop_path_or_schedule_rejected():
    """旧配方不补 drop_path 且摘要不变；越界 drop_path、非法目标或逐层余弦约束违规一律拒收。"""
    old_payload = deepcopy(current()["recipe"])
    old_payload["finetune"].pop("drop_path", None)
    parsed = parse_recipe(old_payload, path=Path("r.json"), tasks=["drop_50"])
    assert "drop_path" not in parsed.settings.effective()["finetune"]
    assert parsed.sha256 == recipe_sha256(old_payload)

    for bad_dp in (-0.01, 0.51, 1.0, float("nan"), True):
        bad = deepcopy(old_payload)
        bad["finetune"]["drop_path"] = bad_dp
        with pytest.raises(ConfigError, match="drop_path"):
            parse_recipe(bad, path=Path("r.json"), tasks=["drop_50"])

    bad_sched = deepcopy(old_payload)
    bad_sched["finetune"].update(scheduler="layerwise_cosine", body_lr_scale=0.5)
    with pytest.raises(ConfigError, match="逐层调度"):
        parse_recipe(bad_sched, path=Path("r.json"), tasks=["drop_50"])

    bad_obj = deepcopy(old_payload)
    bad_obj["finetune"]["objective"] = "pairwise_cross_user"
    with pytest.raises(ConfigError, match="objective"):
        parse_recipe(bad_obj, path=Path("r.json"), tasks=["drop_50"])


def test_bce_aucm_strictly_per_sample_additive_and_masked_safe():
    """bce_aucm 严格逐样本可加（micro_batch 梯度与整批完全一致），隔离补位与 NaN 标签。"""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(13)
        raw_logits = torch.randn(6, requires_grad=True)
        labels = torch.tensor([1.0, 0.0, float("nan"), 1.0, 0.0, 1.0])
        pad = torch.tensor([1.0, 1.0, 1.0, 1.0, 0.0, 1.0])
        batch = Batch(None, None, None, None, None, None, None, pad, labels)

        loss, n = bce_aucm(raw_logits, batch)
        bce, n_bce = masked_bce(raw_logits, batch)
        assert n == 4.0 and n_bce == 4.0
        assert torch.isfinite(loss) and loss.item() > bce.item()
        loss.backward()
        grad_full = raw_logits.grad.clone()
        assert grad_full[2] == 0.0 and grad_full[4] == 0.0

        # 按样本切片求平均必须与整批完全一致（零跨用户耦合，03 §3）。
        s_logits = raw_logits.detach().clone().requires_grad_(True)
        total = torch.tensor(0.0)
        for i in range(0, 6, 2):
            sub = Batch(None, None, None, None, None, None, None, pad[i : i + 2], labels[i : i + 2])
            sub_loss, sub_n = bce_aucm(s_logits[i : i + 2], sub)
            total = total + sub_loss * sub_n
        (total / n).backward()
        torch.testing.assert_close(total / n, loss, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(s_logits.grad, grad_full, atol=1e-6, rtol=1e-6)

        # 全空批返回 0 损失与 0 样本数，不产生 NaN。
        empty = Batch(None, None, None, None, None, None, None, torch.zeros(4), torch.full((4,), float("nan")))
        zero_loss, zero_n = bce_aucm(torch.randn(4), empty)
        assert zero_n == 0.0 and zero_loss.item() == 0.0


def test_layerwise_cosine_schedule_and_droppath_eval_and_repro():
    """逐层余弦学习率单调衰减、DropPath 在评估态恒等且训练态线性递增并保持同种子可复现。"""
    dp_mod = DropPath(0.25)
    x = torch.randn(4, 8, 16)
    dp_mod.eval()
    assert torch.equal(dp_mod(x), x)

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(71)
        fl, md, rw = net(_reg_recipe(scheduler="layerwise_cosine", drop_path=0.2, micro_batch=0, epochs=4, freeze_epochs=1))
        opt = fl.start(md, Stage.FINETUNE)
        probs = [layer.drop_path.drop_prob for layer in md.body.layers]
        assert probs[0] == pytest.approx(0.0)
        assert probs[-1] == pytest.approx(0.2)
        assert probs == sorted(probs)

        # 核验 4 轮学习率：读出组严格余弦衰减，骨干深浅层保持 0.8^d 逐层倍率。
        lrs_by_epoch = []
        for ep in range(1, 5):
            fl.epoch(md, opt, Stage.FINETUNE, ep)
            top = max(g["lr"] for g in opt.param_groups)
            bot = min(g["lr"] for g in opt.param_groups)
            lrs_by_epoch.append((top, bot))
        assert lrs_by_epoch[0][0] > lrs_by_epoch[1][0] > lrs_by_epoch[2][0] > lrs_by_epoch[3][0]
        assert lrs_by_epoch[3][0] == pytest.approx(lrs_by_epoch[0][0] * 0.1, rel=1e-6)
        assert lrs_by_epoch[1][1] < lrs_by_epoch[1][0]

    # 同种子两次训练步骤严格复现（03 §3），且 bce_aucm 在 micro_batch=0 与 2 下一致（drop_path=0 时）。
    def run_once(dp, mb):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(83)
            fl, md, rw = net(_reg_recipe(scheduler="layerwise_cosine", drop_path=dp, objective="bce_aucm",
                                         micro_batch=mb, freeze_epochs=0, epochs=2))
            bt = Batch.features(rw)._replace(label=torch.tensor([1.0, 0.0, 1.0, 0.0]))
            op = fl.start(md, Stage.FINETUNE)
            ctx = fl.epoch(md, op, Stage.FINETUNE, 1)
            step = fl.step(md, bt, 1)
            op.zero_grad(set_to_none=True)
            fl.update(op, step, ctx)
            return step.loss.detach().clone(), md.head[2].weight.detach().clone()

    la, wa = run_once(0.15, 0)
    lb, wb = run_once(0.15, 0)
    assert torch.equal(la, lb) and torch.equal(wa, wb)
    l0, w0 = run_once(0.0, 0)
    lm, wm = run_once(0.0, 2)
    torch.testing.assert_close(l0, lm, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(w0, wm, atol=1e-5, rtol=1e-5)


def test_launcher_shared_checkpoint_layerwise_cosine_droppath_aucm_and_v2_compile(tmp_path):
    """经签名启动器验证共享快照继承下 layerwise_cosine + drop_path + bce_aucm + ema 端到端闭环。"""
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
            role="train", panels=[view / "train"], task="drop_50", seed=37,
            key=key, registry=registry, out=out, recipe=rpath, init=init, extra_args=["--quiet"],
        ))
        return out, log

    parent = _reg_recipe(scheduler="layerwise_cosine", drop_path=0.1, objective="bce_aucm", epochs=2)
    parent["checkpoint"] = dict(export=True, source_task="", recipient="", source_sha256="")
    p_out, p_log = run_launch("parent_reg", parent)
    assert p_log["exit_code"] == 0
    parent_sha = schema.file_hash(p_out / "access_log.json")

    child = deepcopy(parent)
    child["pretrain"] = {"enabled": False}
    child["finetune"].update(initialization="checkpoint", scheduler="layerwise_cosine",
                             drop_path=0.1, objective="bce_aucm")
    child["checkpoint"] = dict(export=False, source_sha256=parent_sha,
                               source_task="drop_50", recipient="drop_50")
    c_out, c_log = run_launch("child_reg", child, init=p_out)
    assert c_log["exit_code"] == 0
    pred_out = tmp_path / "pred_reg"
    plog = core.launch(core.LaunchRequest(
        role="predict", panels=[view / "inference"], task="drop_50",
        key=key, registry=registry, out=pred_out, model=c_out,
        extra_args=["--quiet", "--batch-size", "8"],
    ))
    assert plog["exit_code"] == 0 and (pred_out / "result_0.csv").is_file()

    # v2 单因素研究编译（finetune.scheduler: layerwise_cosine vs constant）。
    base_study = deepcopy(schema.read(ROOT / "recipes/next_transfer.json")["study"])
    base_study["level"] = "L2"
    base_study["seeds"] = [148]
    base_study["factor"] = "finetune.scheduler"
    base_study["recipe"]["finetune"]["scheduler"] = "layerwise_cosine"
    base_study["ablation"] = {"finetune": {"scheduler": "constant"}}
    base_study["search"] = {"finetune.scheduler": ["layerwise_cosine", "constant"]}
    base_study["question"] = dict(
        hypothesis="同快照微调下逐层余弦退火（layerwise_cosine）相对恒定学习率能否缓解过拟合并提升 AUC？",
        direction="increase",
        counterexample="layerwise_cosine 相对 constant 的配对 AUC 差为负或 AP 下降。",
        stop="固定末轮判定；正向信号需多种子配对同输入强树复验。",
    )
    reg = research.register(base_study, cards=4)
    study_path = tmp_path / "reg_study.json"
    schema.save(study_path, reg)
    preview = research.preview(ROOT, study_path)
    assert preview["pretraining_runs"] == 1
    assert preview["network_trainings"] == 4
    assert preview["checkpoint_reuses"] == 1
    assert preview["predictions"] == 4
