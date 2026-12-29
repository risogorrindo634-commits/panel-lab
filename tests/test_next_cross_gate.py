"""01 §6、§8、03 §1、§3、§5、04 §2、§4。NEXT 期内跨槽乘法交互（model.interaction=cross_gate）与 Trend4 尺度标定正反例测试。"""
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
from model.errors import ModelError
from model.next_fields import FieldProjection, quantile_stats
from model.next_history import TREND4_BETA, TREND4_SCALE, Trend4Head
from model.next_steps import layer_optimizer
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


def _cross_gate_recipe(interaction="cross_gate", *, tokenizer="plr", trajectory="causal_delta",
                       absence_state="continuous", readout="pma4", objective="decay4_all",
                       micro_batch=0, freeze_epochs=1, epochs=2):
    row = deepcopy(current()["recipe"])
    row["model"].update(
        width=256, backbone="block4", group_size=8, event_token=True,
        micro_batch=micro_batch, column_chunks=1, tokenizer=tokenizer,
        trajectory=trajectory, absence_state=absence_state, interaction=interaction,
    )
    row["pretrain"].update(objective=objective, epochs=1, dropout=0.0, batch_size=8)
    row["finetune"].update(
        epochs=epochs, freeze_epochs=freeze_epochs, dropout=0.0, batch_size=8,
        history_aux=0.0, aux_objective="both", aux_init="inherit",
        scheduler="layerwise_cosine", readout=readout, objective="bce_aucm",
        ema_samples=0, drop_path=0.0,
    )
    return row


def test_cross_gate_zero_init_equivalence_and_gradient_flow():
    """零初始化出口与 off 前向精确一致；首步激活 cross_out，次步激活全部门控参数。"""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        _, md_off, rw = net(_cross_gate_recipe("off"))
        torch.manual_seed(17)
        _, md_on, _ = net(_cross_gate_recipe("cross_gate"))
        assert md_off.mix.cross_out is None and md_on.mix.cross_out is not None
        assert md_on.mix.cross_out.weight.count_nonzero() == 0

        with torch.no_grad():
            shared = {k: v for k, v in md_off.state_dict().items() if k != "mix.signature"}
            md_on.load_state_dict({**md_on.state_dict(), **shared}, strict=True)
        md_off.eval()
        md_on.eval()
        bt = Batch.features(rw)
        torch.testing.assert_close(md_on(bt), md_off(bt), atol=0.0, rtol=0.0)

        md_on.train()
        opt = torch.optim.SGD(md_on.parameters(), lr=0.1)
        opt.zero_grad(set_to_none=True)
        md_on(bt).square().mean().backward()
        assert md_on.mix.cross_out.weight.grad is not None
        assert md_on.mix.cross_out.weight.grad.abs().sum() > 0
        opt.step()

        opt.zero_grad(set_to_none=True)
        md_on(bt).square().mean().backward()
        for param in (
            md_on.mix.cross_scale,
            md_on.mix.cross_gate.weight,
            md_on.mix.cross_ctx.weight,
            md_on.mix.cross_val.weight,
            md_on.mix.cross_out.weight,
        ):
            assert param.grad is not None and torch.isfinite(param.grad).all() and param.grad.abs().sum() > 0


def test_cross_gate_strict_causality_cross_slot_interaction_and_absent_isolation():
    """01 §8、04 §2：严格期内交互（无未来泄露）、确有跨槽耦合、缺席期/补位行/NaN/遮蔽完全隔离。"""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(29)
        proj = FieldProjection([[0, 1], [2, 3]], fields=4, events=0, dim=32,
                               absence_state="continuous", tokenizer="plr", interaction="cross_gate")
        with torch.no_grad():
            proj.cross_out.weight.normal_(std=0.1)
            proj.plr_w2.normal_(std=0.05)

        x = torch.tensor([
            [[1.0, 2.0, 3.0, 4.0], [2.0, 3.0, 4.0, 5.0], [3.0, 4.0, 5.0, 6.0], [4.0, 5.0, 6.0, 7.0]],
            [[1.0, 2.0, 3.0, 4.0], [float("nan")] * 4, [5.0, 6.0, 7.0, 8.0], [9.0, 10.0, 11.0, 12.0]],
            [[1.0, 2.0, 3.0, 4.0], [2.0, 3.0, 4.0, 5.0], [3.0, 4.0, 5.0, 6.0], [4.0, 5.0, 6.0, 7.0]],
        ], dtype=torch.float32)
        valid = torch.tensor([
            [True, True, True, True],
            [True, False, True, True],
            [False, False, False, False],
        ], dtype=torch.bool)
        coverage = torch.tensor([
            [True, True, True, True],
            [True, True, True, True],
            [False, False, False, False],
        ], dtype=torch.bool)
        missing = ~valid[:, :, None].expand_as(x)
        edges, count = quantile_stats(x.masked_fill(missing, 0.0), ~missing)
        proj.set_stats(edges, count)

        base_tok, _ = proj.project(x.masked_fill(missing, 0.0), missing, valid, size=2, coverage=coverage)
        assert torch.isfinite(base_tok).all()
        # 补位行全零；缺席期字段槽保持全零，状态槽保留连续缺席演化。
        assert base_tok[2].count_nonzero() == 0
        assert base_tok[1, 1, :-1].count_nonzero() == 0
        assert base_tok[1, 1, -1].abs().sum() > 0

        # 严格因果：篡改未来期 t=3，对 t<=2 的全部槽位输出逐比特不变。
        x_future = x.clone()
        x_future[0, 3, :] += 100.0
        fut_tok, _ = proj.project(x_future.masked_fill(missing, 0.0), missing, valid, size=2, coverage=coverage)
        torch.testing.assert_close(fut_tok[0, :3], base_tok[0, :3], atol=0.0, rtol=0.0)

        # 期内跨槽耦合：只改第 0 组列（col 0），同期的第 1 组槽（slot 1）必须产生非零响应。
        x_cross = x.clone()
        x_cross[0, 1, 0] += 50.0
        cross_tok, _ = proj.project(x_cross.masked_fill(missing, 0.0), missing, valid, size=2, coverage=coverage)
        assert not torch.allclose(cross_tok[0, 1, 1], base_tok[0, 1, 1])
        # 且不波及相邻期 t=0 或 t=2。
        torch.testing.assert_close(cross_tok[0, 0], base_tok[0, 0], atol=0.0, rtol=0.0)
        torch.testing.assert_close(cross_tok[0, 2], base_tok[0, 2], atol=0.0, rtol=0.0)

        # 遮蔽单元格严禁经跨槽门控泄露。
        masked = torch.zeros_like(missing)
        masked[0, 1, 0] = True
        m_a, _ = proj.project(x.masked_fill(missing, 0.0), missing, valid, size=2, masked=masked, coverage=coverage)
        m_b, _ = proj.project(x_cross.masked_fill(missing, 0.0), missing, valid, size=2, masked=masked, coverage=coverage)
        assert torch.equal(m_a, m_b)

        # 反向梯度有限，无 NaN 传播。
        base_tok.square().sum().backward()
        for name, param in proj.named_parameters():
            if param.grad is not None:
                assert torch.isfinite(param.grad).all(), f"非有限梯度: {name}"


def test_cross_gate_reproducibility_micro_batch_and_layerwise_lr():
    """03 §3、§4.1：同种子复现、micro_batch 一致、冻结期与逐层学习率及权重衰减归组正确。"""
    def run_step(micro_batch):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(67)
            fl, md, rw = net(_cross_gate_recipe("cross_gate", micro_batch=micro_batch, freeze_epochs=0))
            with torch.no_grad():
                md.mix.cross_out.weight.normal_(std=0.05)
            bt = Batch.features(rw)._replace(label=torch.tensor([1.0, 0.0, 1.0, 0.0]))
            op = fl.start(md, Stage.FINETUNE)
            ctx = fl.epoch(md, op, Stage.FINETUNE, 1)
            step = fl.step(md, bt, 1)
            op.zero_grad(set_to_none=True)
            fl.update(op, step, ctx)
            return step.loss.detach().clone(), md.mix.cross_out.weight.detach().clone()

    la, wa = run_step(0)
    lb, wb = run_step(0)
    lm, wm = run_step(2)
    assert torch.equal(la, lb) and torch.equal(wa, wb)
    torch.testing.assert_close(la, lm, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(wa, wm, atol=1e-5, rtol=1e-5)

    fl, md, _ = net(_cross_gate_recipe("cross_gate", freeze_epochs=1, epochs=2))
    op = layer_optimizer(md, 1e-4, 1e-3)
    expected_scale = 0.8 ** (len(md.body.layers) + 1)
    for param, expect_wd in (
        (md.mix.cross_scale, 0.0),
        (md.mix.cross_gate.weight, 1e-3),
        (md.mix.cross_ctx.weight, 1e-3),
        (md.mix.cross_val.weight, 1e-3),
        (md.mix.cross_out.weight, 1e-3),
    ):
        groups = [g for g in op.param_groups if any(p is param for p in g["params"])]
        assert len(groups) == 1
        assert groups[0]["lr_scale"] == pytest.approx(expected_scale)
        assert groups[0]["weight_decay"] == pytest.approx(expect_wd)

    fl.epoch(md, op, Stage.FINETUNE, 1)
    assert not md.mix.cross_out.weight.requires_grad and not md.mix.cross_scale.requires_grad
    fl.epoch(md, op, Stage.FINETUNE, 2)
    assert md.mix.cross_out.weight.requires_grad and md.mix.cross_scale.requires_grad


def test_cross_gate_legacy_compat_invalid_value_signature_and_trend4_calibration():
    """旧配方摘要不变；非法 interaction 与跨模式加载拒收；Trend4Head 损失尺度标定生效。"""
    old_payload = deepcopy(current()["recipe"])
    parsed = parse_recipe(old_payload, path=Path("r.json"), tasks=["drop_50"])
    assert parsed.sha256 == recipe_sha256(old_payload)

    bad = deepcopy(old_payload)
    bad["model"]["interaction"] = "bilinear_bad"
    with pytest.raises(ConfigError, match="interaction"):
        parse_recipe(bad, path=Path("r.json"), tasks=["drop_50"])

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(73)
        _, md_off, _ = net(_cross_gate_recipe("off"))
        _, md_on, _ = net(_cross_gate_recipe("cross_gate"))
        assert not torch.equal(md_off.mix.signature, md_on.mix.signature)
        with pytest.raises(ModelError, match="signature"):
            md_on.load_state_dict(md_off.state_dict(), strict=False)

    # Trend4Head 标定检验：对典型秩差 |e| ≈ 0.2，标定后损失应比旧版（beta=1.0, scale=1.0）放大至少 25 倍。
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(79)
        head = Trend4Head(fields=4, dim=16)
        with torch.no_grad():
            head.output.weight.zero_()
            head.output.bias.zero_()
        states = torch.randn(2, 12, 16)
        valid = torch.ones(2, 12, dtype=torch.bool)
        coverage = torch.ones(2, 12, dtype=torch.bool)
        bins = torch.tensor([10, 10, 10, 10], dtype=torch.long)
        u = torch.zeros(2, 12, 4)
        u[:, :6, :] = 2.0
        u[:, 6:, :] = 4.0  # 秩差约 0.2
        loss, n = head(states, valid, coverage, u, bins, continuous=True)
        assert n.item() > 0
        assert TREND4_BETA == pytest.approx(0.1) and TREND4_SCALE == pytest.approx(5.0)
        assert loss.item() > 0.35


def test_launcher_wave3_peak_stack_and_v2_compile(tmp_path):
    """经签名启动器跑通 Wave 3 完整极致纯神经栈与 v2 单因素研究编译。"""
    export_dir = tmp_path / "data"
    ids, base, detail = example()
    for t in range(12):
        detail[:, t, 7:14] = 1.0 + (t % 4)
        detail[:, t, :7] = detail[:, t, 7:14]
        base[:, t, :3] = detail[:, t, 7:14].sum(-1, keepdims=True)
    transfer_export.project(
        [(ids, base, detail)],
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
            role="train", panels=[view / "train"], task="drop_50", seed=59,
            key=key, registry=registry, out=out, recipe=rpath, init=init, extra_args=["--quiet"],
        ))
        return out, log

    parent = _cross_gate_recipe("cross_gate", micro_batch=4)
    parent["finetune"].update(ema_samples=8, drop_path=0.15)
    parent["checkpoint"] = dict(export=True, source_task="", recipient="", source_sha256="")
    p_out, p_log = run_launch("parent_w3", parent)
    assert p_log["exit_code"] == 0
    report = json.loads((p_out / "train_report.json").read_text(encoding="utf-8"))
    pre_ep = report["pretraining"]["epochs"][0]
    assert pre_ep["counts"]["trend4"] > 0 and pre_ep["losses"]["trend4"] >= 0.0

    parent_sha = schema.file_hash(p_out / "access_log.json")
    child = deepcopy(parent)
    child["pretrain"] = {"enabled": False}
    child["finetune"].update(initialization="checkpoint")
    child["checkpoint"] = dict(export=False, source_sha256=parent_sha,
                               source_task="drop_50", recipient="drop_50")
    c_out, c_log = run_launch("child_w3", child, init=p_out)
    assert c_log["exit_code"] == 0

    pred_out = tmp_path / "pred_w3"
    plog = core.launch(core.LaunchRequest(
        role="predict", panels=[view / "inference"], task="drop_50",
        key=key, registry=registry, out=pred_out, model=c_out,
        extra_args=["--quiet", "--batch-size", "8"],
    ))
    assert plog["exit_code"] == 0 and (pred_out / "result_0.csv").is_file()

    # v2 单因素研究编译（model.interaction: cross_gate vs off）。
    base_study = deepcopy(schema.read(ROOT / "recipes/research_next_tokenizer_lr6e-5_51ac532fab.json")["study"])
    base_study.pop("registration", None)
    base_study["level"] = "L2"
    base_study["seeds"] = [165]
    base_study["factor"] = "model.interaction"
    base_study["recipe"]["model"]["interaction"] = "cross_gate"
    base_study["ablation"] = {"model": {"interaction": "off"}}
    base_study["search"] = {"model.interaction": ["cross_gate", "off"]}
    base_study["resources"] = dict(seconds=14400, trials=4, cards=4, card_hours=40)
    reg = research.register(base_study, cards=4)
    study_path = tmp_path / "cross_gate_study.json"
    schema.save(study_path, reg)
    preview = research.preview(ROOT, study_path)
    assert preview["pretraining_runs"] == 2
    assert preview["network_trainings"] == 4
    assert preview["predictions"] == 4
