"""01 §6、§8、03 §1、§3、§5、04 §2、§4。NEXT 缺席期状态连续演化（model.absence_state=continuous）正反例测试。"""
from __future__ import annotations

from copy import deepcopy
import os
from pathlib import Path

import pytest
import torch

from adapters import transfer_export
from launcher import core
from model.algorithm import Batch, Stage
from model.config import ConfigError, parse_recipe, recipe_sha256
from model.errors import ModelError
from model.next_core import present
from model.next_fields import FieldProjection, causal_silence
from model.next_steps import historical_forward, layer_optimizer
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


def _cont_recipe(absence_state="continuous", *, backbone="block4", trajectory="off",
                 readout="default", objective="events", epochs=2, freeze_epochs=1,
                 micro_batch=0, scheduler="constant", drop_path=0.0, ema_samples=0,
                 ft_objective="bce"):
    row = deepcopy(current()["recipe"])
    row["model"].update(
        width=256, backbone=backbone, group_size=32, event_token=True,
        micro_batch=micro_batch, column_chunks=1,
        trajectory=trajectory, absence_state=absence_state,
    )
    row["pretrain"].update(objective=objective, epochs=1, dropout=0.0, batch_size=8)
    row["finetune"].update(
        epochs=epochs, freeze_epochs=freeze_epochs, dropout=0.0, batch_size=8,
        history_aux=0.0, aux_objective="both", aux_init="inherit",
        scheduler=scheduler, readout=readout, objective=ft_objective,
        ema_samples=ema_samples, drop_path=drop_path,
    )
    return row


@pytest.mark.parametrize("backbone", ("block4", "factored4"))
def test_strict_causality_joint_and_factored(backbone):
    """01 §8：改变未来期 s > t 的数值或在场掩码，对 ≤ t 的隐状态与静默特征影响必须精确为零。"""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(19)
        _, md, rw = net(_cont_recipe("continuous", backbone=backbone, trajectory="causal_delta"))
        with torch.no_grad():
            md.mix.absent_state.normal_(std=0.1)
            md.mix.silence_proj.weight.normal_(std=0.1)
        md.eval()

        bt = Batch.features(rw)
        # 构造既有在场又有中间/尾部缺席的样本。
        pres = bt.present.clone()
        pres[0, 2:4] = 0.0
        pres[1, 6:] = 0.0
        pres[2, :3] = 0.0
        bt = bt._replace(present=pres)

        valid = present(bt)
        coverage = (bt.pad_mask[:, None] > 0.5).expand_as(valid)
        sil_base = causal_silence(valid, coverage)
        sv = md.mix.state_valid(bt)
        h_base = md.body(md.mix(bt), valid, state_valid=sv)
        assert torch.isfinite(h_base).all()

        periods = bt.numeric.size(1)
        for cutoff in (0, periods // 2, periods - 2):
            num_mut = bt.numeric.clone()
            num_mut[:, cutoff + 1 :] = 1e6
            pres_mut = bt.present.clone()
            pres_mut[:, cutoff + 1 :] = 1.0 - pres_mut[:, cutoff + 1 :]
            bt_mut = bt._replace(numeric=num_mut, present=pres_mut)

            valid_mut = present(bt_mut)
            sil_mut = causal_silence(valid_mut, coverage)
            assert torch.equal(sil_base[:, : cutoff + 1], sil_mut[:, : cutoff + 1])

            h_mut = md.body(md.mix(bt_mut), valid_mut, state_valid=md.mix.state_valid(bt_mut))
            torch.testing.assert_close(h_base[:, : cutoff + 1], h_mut[:, : cutoff + 1], atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("readout", ("default", "contrast"))
def test_absent_nan_isolation_and_pad_row_exact_zero(readout):
    """01 §6、§8：缺席期注入 NaN 不污染前向与梯度；补位行（pad_mask=0）输出与槽位严格归零。"""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(31)
        _, md, rw = net(_cont_recipe("continuous", readout=readout))
        with torch.no_grad():
            md.mix.absent_state.normal_(std=0.1)
            md.mix.silence_proj.weight.normal_(std=0.1)
        md.eval()

        bt = Batch.features(rw)
        pres = bt.present.clone()
        pad = bt.pad_mask.clone()
        # 样本 0：末三期缺席；样本 1：补位行（pad_mask=0）。
        pres[0, -3:] = 0.0
        pad[1] = 0.0
        pres[1, :] = 0.0

        num_clean = bt.numeric.clone()
        num_nan = bt.numeric.clone()
        num_nan[0, -3:] = float("nan")
        num_nan[1, :] = float("nan")

        bt_clean = bt._replace(numeric=num_clean, present=pres, pad_mask=pad)
        bt_nan = bt._replace(numeric=num_nan, present=pres, pad_mask=pad)

        sv = md.mix.state_valid(bt_nan)
        valid = present(bt_nan)
        tok = md.mix(bt_nan)
        hid = md.body(tok, valid, state_valid=sv)
        rep = md.representation(bt_nan)
        rep_clean = md.representation(bt_clean)

        assert torch.isfinite(tok).all() and torch.isfinite(hid).all() and torch.isfinite(rep).all()
        torch.testing.assert_close(rep, rep_clean, atol=0.0, rtol=0.0)
        # 缺席期字段槽（0..S-2）精确为零，但状态槽（-1）非零。
        assert tok[0, -3:, :-1].count_nonzero() == 0
        assert hid[0, -3:, :-1].count_nonzero() == 0
        assert hid[0, -1, -1].abs().sum() > 0
        # 补位行所有槽位与表征严格归零。
        assert tok[1].count_nonzero() == 0
        assert hid[1].count_nonzero() == 0
        assert rep[1].count_nonzero() == 0

        # 反向传播所有梯度有限，不受缺席 NaN 污染。
        md.train()
        loss = (md(bt_nan) * pad).square().sum()
        loss.backward()
        for name, param in md.named_parameters():
            if param.grad is not None:
                assert torch.isfinite(param.grad).all(), f"非有限梯度: {name}"


@pytest.mark.parametrize("readout", ("default", "contrast"))
def test_silence_evolution_distinguishes_duration_and_trains_params(readout):
    """缺席连续演化能区分 1 周与 4 周静默，且微调与 decay4 预训练首步均向新参数注入有效梯度。"""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(43)
        _, md, rw = net(_cont_recipe("continuous", readout=readout, objective="decay4"))
        md.eval()

        bt = Batch.features(rw)
        # 构造两个前段数值完全相同的用户：用户 0 仅末 1 期缺席，用户 1 末 4 期缺席。
        num = bt.numeric.clone()
        num[1] = num[0]
        pres = torch.ones_like(bt.present)
        pres[0, -1:] = 0.0
        pres[1, -4:] = 0.0
        bt_pair = bt._replace(numeric=num, present=pres, pad_mask=torch.ones_like(bt.pad_mask))

        # 先验证未训练（零初始化）也能在首步微调反向激活 absent_state 和 silence_proj。
        md.train()
        md.zero_grad(set_to_none=True)
        md(bt_pair).square().mean().backward()
        assert md.mix.absent_state.grad is not None and md.mix.absent_state.grad.abs().sum() > 0
        assert md.mix.silence_proj.weight.grad is not None and md.mix.silence_proj.weight.grad.abs().sum() > 0

        # decay4 预训练直接监督缺席期的连续状态演化。
        md.zero_grad(set_to_none=True)
        loss, terms, _ = historical_forward(md, bt_pair, pretrain=True, objective="decay4")
        assert torch.isfinite(loss) and "decay4" in terms
        loss.backward()
        assert md.mix.absent_state.grad is not None and md.mix.absent_state.grad.abs().sum() > 0
        assert md.mix.silence_proj.weight.grad is not None and md.mix.silence_proj.weight.grad.abs().sum() > 0

        # 注入非零权重后，1 周静默与 4 周静默在锚点期（T-1）状态槽产生明显区分。
        with torch.no_grad():
            md.mix.absent_state.normal_(std=0.1)
            md.mix.silence_proj.weight.normal_(std=0.1)
        md.eval()
        valid = present(bt_pair)
        hid = md.body(md.mix(bt_pair), valid, state_valid=md.mix.state_valid(bt_pair))
        diff = (hid[0, -1, -1] - hid[1, -1, -1]).abs().max().item()
        assert diff > 1e-3


def test_legacy_compat_invalid_value_and_signature_mismatch():
    """旧配方不含 absence_state 键且摘要不变；非法取值与跨模式状态字典加载均拒绝。"""
    old_payload = deepcopy(current()["recipe"])
    old_payload["model"].pop("absence_state", None)
    old_payload["model"].pop("trajectory", None)
    parsed = parse_recipe(old_payload, path=Path("r.json"), tasks=["drop_50"])
    assert "absence_state" not in parsed.settings.effective()["model"]
    assert "trajectory" not in parsed.settings.effective()["model"]
    assert parsed.sha256 == recipe_sha256(old_payload)

    traj_only = deepcopy(old_payload)
    traj_only["model"]["trajectory"] = "causal_delta"
    parsed_traj = parse_recipe(traj_only, path=Path("r.json"), tasks=["drop_50"])
    assert "absence_state" not in parsed_traj.settings.effective()["model"]

    bad = deepcopy(old_payload)
    bad["model"]["absence_state"] = "bidirectional"
    with pytest.raises(ConfigError, match="absence_state"):
        parse_recipe(bad, path=Path("r.json"), tasks=["drop_50"])

    with pytest.raises(ValueError, match="缺席状态演化"):
        FieldProjection([[0, 1]], fields=2, absence_state="bidirectional")

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(59)
        _, md_off, _ = net(_cont_recipe("off"))
        _, md_on, _ = net(_cont_recipe("continuous"))
        assert md_off.mix.absent_state is None and md_off.mix.silence_proj is None
        assert md_on.mix.absent_state is not None and md_on.mix.silence_proj is not None
        assert not torch.equal(md_off.mix.signature, md_on.mix.signature)
        with pytest.raises(ModelError, match="signature"):
            md_on.load_state_dict(md_off.state_dict(), strict=False)


def test_reproducibility_micro_batch_freeze_and_layerwise_lr():
    """03 §3、04 §4：同种子严格复现、micro_batch 一致、冻结期冻结且逐层优化器正确分组与权重衰减。"""
    def run_step(micro_batch):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(83)
            fl, md, rw = net(_cont_recipe("continuous", micro_batch=micro_batch, freeze_epochs=0))
            pres = rw.present.clone()
            pres[0, -2:] = 0.0
            bt = Batch.features(rw)._replace(present=pres, label=torch.tensor([1.0, 0.0, 1.0, 0.0]))
            op = fl.start(md, Stage.FINETUNE)
            ctx = fl.epoch(md, op, Stage.FINETUNE, 1)
            step = fl.step(md, bt, 1)
            op.zero_grad(set_to_none=True)
            fl.update(op, step, ctx)
            return (
                step.loss.detach().clone(),
                md.mix.absent_state.detach().clone(),
                md.mix.silence_proj.weight.detach().clone(),
            )

    la, aa, sa = run_step(0)
    lb, ab, sb = run_step(0)
    lm, am, sm = run_step(2)
    assert torch.equal(la, lb) and torch.equal(aa, ab) and torch.equal(sa, sb)
    torch.testing.assert_close(la, lm, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(aa, am, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(sa, sm, atol=1e-5, rtol=1e-5)

    fl, md, _ = net(_cont_recipe("continuous", freeze_epochs=1, epochs=2))
    op = layer_optimizer(md, 1e-4, 1e-3)
    expected_scale = 0.8 ** (len(md.body.layers) + 1)
    abs_g = [g for g in op.param_groups if any(p is md.mix.absent_state for p in g["params"])]
    sil_g = [g for g in op.param_groups if any(p is md.mix.silence_proj.weight for p in g["params"])]
    assert len(abs_g) == 1 and abs_g[0]["lr_scale"] == pytest.approx(expected_scale) and abs_g[0]["weight_decay"] == 0.0
    assert len(sil_g) == 1 and sil_g[0]["lr_scale"] == pytest.approx(expected_scale) and sil_g[0]["weight_decay"] == pytest.approx(1e-3)
    fl.epoch(md, op, Stage.FINETUNE, 1)
    assert not md.mix.absent_state.requires_grad and not md.mix.silence_proj.weight.requires_grad
    fl.epoch(md, op, Stage.FINETUNE, 2)
    assert md.mix.absent_state.requires_grad and md.mix.silence_proj.weight.requires_grad


def test_launcher_full_stack_checkpoint_predict_and_v2_compile(tmp_path):
    """全栈组合（decay4 + causal_delta + continuous + contrast + layerwise_cosine + drop_path + EMA + bce_aucm）签名启动器端到端验收。"""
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
            role="train", panels=[view / "train"], task="drop_50", seed=29,
            key=key, registry=registry, out=out, recipe=rpath, init=init, extra_args=["--quiet"],
        ))
        return out, log

    parent = _cont_recipe(
        "continuous", trajectory="causal_delta", objective="decay4",
        readout="contrast", micro_batch=4, scheduler="layerwise_cosine",
        drop_path=0.1, ema_samples=8, ft_objective="bce_aucm",
    )
    parent["checkpoint"] = dict(export=True, source_task="", recipient="", source_sha256="")
    p_out, p_log = run_launch("parent_full", parent)
    assert p_log["exit_code"] == 0
    parent_sha = schema.file_hash(p_out / "access_log.json")

    child = deepcopy(parent)
    child["pretrain"] = {"enabled": False}
    child["finetune"].update(initialization="checkpoint")
    child["checkpoint"] = dict(export=False, source_sha256=parent_sha,
                               source_task="drop_50", recipient="drop_50")
    c_out, c_log = run_launch("child_full", child, init=p_out)
    assert c_log["exit_code"] == 0
    pred_out = tmp_path / "pred_full"
    plog = core.launch(core.LaunchRequest(
        role="predict", panels=[view / "inference"], task="drop_50",
        key=key, registry=registry, out=pred_out, model=c_out,
        extra_args=["--quiet", "--batch-size", "8"],
    ))
    assert plog["exit_code"] == 0 and (pred_out / "result_0.csv").is_file()

    # v2 单因素研究编译（model.absence_state: continuous vs off）。
    base_study = deepcopy(schema.read(ROOT / "recipes/next_transfer.json")["study"])
    base_study["level"] = "L2"
    base_study["seeds"] = [146]
    base_study["factor"] = "model.absence_state"
    base_study["recipe"]["model"]["trajectory"] = "off"
    base_study["recipe"]["model"]["absence_state"] = "continuous"
    base_study["ablation"] = {"model": {"absence_state": "off"}}
    base_study["search"] = {"model.absence_state": ["continuous", "off"]}
    base_study["question"] = dict(
        hypothesis="在缺席周保持状态槽严格因果连续演化（absence_state=continuous）能否提升主任务 AUC 并进一步拉开对同输入强树优势？",
        direction="increase",
        counterexample="continuous 相对 off 的配对 AUC 差为负或 AP 下降。",
        stop="固定末轮判定；单种子仅初筛，正向信号需多种子复验并与同输入强树配对。",
    )
    reg = research.register(base_study, cards=4)
    study_path = tmp_path / "absence_study.json"
    schema.save(study_path, reg)
    preview = research.preview(ROOT, study_path)
    assert preview["pretraining_runs"] == 2
    assert preview["network_trainings"] == 4
    assert preview["predictions"] == 4
