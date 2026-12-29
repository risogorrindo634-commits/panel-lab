"""01 §6、§8、03 §1、§3、§5、04 §2、§4。NEXT 逐列周期+非线性嵌入（model.tokenizer=plr）正反例测试。"""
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
from model.next_fields import FieldProjection, quantile_stats
from model.next_steps import layer_optimizer
from panel_io.reader import chunk_slices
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


def _plr_recipe(tokenizer="plr", *, trajectory="off", absence_state="off",
                micro_batch=0, freeze_epochs=1, epochs=2, objective="events"):
    row = deepcopy(current()["recipe"])
    row["model"].update(
        width=256, backbone="block4", group_size=32, event_token=True,
        micro_batch=micro_batch, column_chunks=1, tokenizer=tokenizer,
        trajectory=trajectory, absence_state=absence_state,
    )
    row["pretrain"].update(objective=objective, epochs=1, dropout=0.0, batch_size=8)
    row["finetune"].update(
        epochs=epochs, freeze_epochs=freeze_epochs, dropout=0.0, batch_size=8,
        history_aux=0.0, aux_objective="both", aux_init="inherit",
        scheduler="constant", readout="default",
    )
    return row


def test_plr_zero_init_equivalence_and_gradient_flow():
    """零初始化出口与 piecewise 前向精确一致；首步即激活 plr_w2，第二步激活全部周期与线性参数。"""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(11)
        _, md_pw, rw = net(_plr_recipe("piecewise"))
        torch.manual_seed(11)
        _, md_plr, _ = net(_plr_recipe("plr"))
        assert md_pw.mix.plr_w2 is None and md_plr.mix.plr_w2 is not None
        assert md_plr.mix.plr_w2.count_nonzero() == 0

        # 对齐共享参数（因为 plr 初始化消耗了额外随机数），核对零初始化前向逐元素等价。
        with torch.no_grad():
            shared = {k: v for k, v in md_pw.state_dict().items() if k != "mix.signature"}
            md_plr.load_state_dict({**md_plr.state_dict(), **shared}, strict=True)
        md_pw.eval()
        md_plr.eval()
        bt = Batch.features(rw)
        torch.testing.assert_close(md_plr(bt), md_pw(bt), atol=0.0, rtol=0.0)

        # 首步反向激活 plr_w2；更新一步后第二步反向激活 plr_freq / plr_w1 / plr_b1。
        md_plr.train()
        opt = torch.optim.SGD(md_plr.parameters(), lr=0.1)
        opt.zero_grad(set_to_none=True)
        md_plr(bt).square().mean().backward()
        assert md_plr.mix.plr_w2.grad is not None and md_plr.mix.plr_w2.grad.abs().sum() > 0
        opt.step()

        opt.zero_grad(set_to_none=True)
        md_plr(bt).square().mean().backward()
        for p in (md_plr.mix.plr_freq, md_plr.mix.plr_w1, md_plr.mix.plr_b1, md_plr.mix.plr_w2):
            assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0


def test_plr_isolates_nans_extremes_and_masked_cells():
    """01 §6、§8、04 §2：极端有限值 ±1e30、缺席期 NaN 与预训练遮蔽单元均隔离且无未来/遮蔽泄露。"""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(23)
        proj = FieldProjection([[0, 1, 2, 3]], fields=4, events=0, dim=32, tokenizer="plr")
        with torch.no_grad():
            proj.plr_w2.normal_(std=0.1)
        x = torch.tensor([
            [[0.0, 0.0, 0.0, 0.0], [1e30, -1e30, -101.0, 5.0], [1.0, 2.0, 3.0, 4.0], [2.0, 3.0, 4.0, 5.0]],
            [[1.0, 2.0, 3.0, 4.0], [float("nan")] * 4, [5.0, 6.0, 7.0, 8.0], [9.0, 10.0, 11.0, 12.0]],
        ], dtype=torch.float32)
        valid = torch.tensor([[True, True, True, True], [True, False, True, True]], dtype=torch.bool)
        missing = ~valid[:, :, None].expand_as(x)
        edges, count = quantile_stats(x.masked_fill(missing, 0.0), ~missing)
        proj.set_stats(edges, count)

        masked = torch.zeros_like(missing)
        masked[0, 2, 1] = True
        masked[1, 3, 2] = True
        x_alt = x.clone()
        x_alt[masked] = x_alt[masked] + 1e6

        tok_a, _ = proj.project(x.masked_fill(missing, 0.0), missing, valid, size=2, masked=masked, supervise=True)
        tok_b, _ = proj.project(x_alt.masked_fill(missing, 0.0), missing, valid, size=2, masked=masked, supervise=True)
        assert torch.isfinite(tok_a).all()
        assert torch.equal(tok_a, tok_b)
        assert tok_a[1, 1].count_nonzero() == 0

        # 缺席 NaN 不污染反向梯度。
        tok_a.square().sum().backward()
        for name, param in proj.named_parameters():
            if param.grad is not None:
                assert torch.isfinite(param.grad).all(), f"非有限梯度: {name}"


def test_plr_chunk_invariance_reproducibility_micro_batch_and_layerwise_lr():
    """03 §3、§4.1：按列分块一致、同种子复现、micro_batch 一致、冻结期与逐层学习率正确归组。"""
    def run_step(micro_batch):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(61)
            fl, md, rw = net(_plr_recipe("plr", trajectory="causal_delta", absence_state="continuous",
                                         micro_batch=micro_batch, freeze_epochs=0))
            with torch.no_grad():
                md.mix.plr_w2.normal_(std=0.05)
            bt = Batch.features(rw)._replace(label=torch.tensor([1.0, 0.0, 1.0, 0.0]))
            op = fl.start(md, Stage.FINETUNE)
            ctx = fl.epoch(md, op, Stage.FINETUNE, 1)
            step = fl.step(md, bt, 1)
            op.zero_grad(set_to_none=True)
            fl.update(op, step, ctx)
            return step.loss.detach().clone(), md.mix.plr_w2.detach().clone()

    la, wa = run_step(0)
    lb, wb = run_step(0)
    lm, wm = run_step(2)
    assert torch.equal(la, lb) and torch.equal(wa, wb)
    torch.testing.assert_close(la, lm, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(wa, wm, atol=1e-5, rtol=1e-5)

    fl, md, rw = net(_plr_recipe("plr", freeze_epochs=1, epochs=2))
    with torch.no_grad():
        md.mix.plr_w2.normal_(std=0.05)
    bt = Batch.features(rw)
    md.mix.chunks = chunk_slices(md.mix.width, 1)
    t1 = md.mix.encode(bt)[0]
    md.mix.chunks = chunk_slices(md.mix.width, 4)
    t4 = md.mix.encode(bt)[0]
    torch.testing.assert_close(t1, t4, atol=1e-5, rtol=1e-5)

    op = layer_optimizer(md, 1e-4, 1e-3)
    expected_scale = 0.8 ** (len(md.body.layers) + 1)
    for param in (md.mix.plr_freq, md.mix.plr_w1, md.mix.plr_b1, md.mix.plr_w2):
        groups = [g for g in op.param_groups if any(p is param for p in g["params"])]
        assert len(groups) == 1 and groups[0]["lr_scale"] == pytest.approx(expected_scale)
    fl.epoch(md, op, Stage.FINETUNE, 1)
    assert not md.mix.plr_w2.requires_grad and not md.mix.plr_freq.requires_grad
    fl.epoch(md, op, Stage.FINETUNE, 2)
    assert md.mix.plr_w2.requires_grad and md.mix.plr_freq.requires_grad


def test_plr_legacy_compat_invalid_value_and_signature_mismatch():
    """旧配方摘要不变；非法 tokenizer 与跨模式加载均被拒绝。"""
    old_payload = deepcopy(current()["recipe"])
    parsed = parse_recipe(old_payload, path=Path("r.json"), tasks=["drop_50"])
    assert parsed.sha256 == recipe_sha256(old_payload)

    bad = deepcopy(old_payload)
    bad["model"]["tokenizer"] = "fourier_bad"
    with pytest.raises(ConfigError, match="tokenizer"):
        parse_recipe(bad, path=Path("r.json"), tasks=["drop_50"])

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(71)
        _, md_pw, _ = net(_plr_recipe("piecewise"))
        _, md_plr, _ = net(_plr_recipe("plr"))
        assert not torch.equal(md_pw.mix.signature, md_plr.mix.signature)
        with pytest.raises(ModelError, match="signature"):
            md_plr.load_state_dict(md_pw.state_dict(), strict=False)


def test_launcher_plr_fullstack_checkpoint_predict_and_v2_compile(tmp_path):
    """经签名启动器跑通 plr + causal_delta + continuous + decay4 + layerwise_cosine + drop_path + EMA + bce_aucm。"""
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

    parent = _plr_recipe("plr", trajectory="causal_delta", absence_state="continuous",
                         objective="decay4", micro_batch=4)
    parent["finetune"].update(scheduler="layerwise_cosine", drop_path=0.1, ema_samples=8, objective="bce_aucm")
    parent["checkpoint"] = dict(export=True, source_task="", recipient="", source_sha256="")
    p_out, p_log = run_launch("parent_plr", parent)
    assert p_log["exit_code"] == 0
    parent_sha = schema.file_hash(p_out / "access_log.json")

    child = deepcopy(parent)
    child["pretrain"] = {"enabled": False}
    child["finetune"].update(initialization="checkpoint")
    child["checkpoint"] = dict(export=False, source_sha256=parent_sha,
                               source_task="drop_50", recipient="drop_50")
    c_out, c_log = run_launch("child_plr", child, init=p_out)
    assert c_log["exit_code"] == 0

    pred_out = tmp_path / "pred_plr"
    plog = core.launch(core.LaunchRequest(
        role="predict", panels=[view / "inference"], task="drop_50",
        key=key, registry=registry, out=pred_out, model=c_out,
        extra_args=["--quiet", "--batch-size", "8"],
    ))
    assert plog["exit_code"] == 0 and (pred_out / "result_0.csv").is_file()

    # v2 单因素研究编译（model.tokenizer: plr vs piecewise）。
    base_study = deepcopy(schema.read(ROOT / "recipes/research_next_trajectory_lr6e-5_7a58e4038e.json")["study"])
    base_study.pop("registration", None)
    base_study["level"] = "L2"
    base_study["seeds"] = [156]
    base_study["factor"] = "model.tokenizer"
    base_study["recipe"]["model"]["tokenizer"] = "plr"
    base_study["ablation"] = {"model": {"tokenizer": "piecewise"}}
    base_study["search"] = {"model.tokenizer": ["plr", "piecewise"]}
    base_study["resources"] = dict(seconds=14400, trials=4, cards=4, card_hours=40)
    reg = research.register(base_study, cards=4)
    study_path = tmp_path / "plr_study.json"
    schema.save(study_path, reg)
    preview = research.preview(ROOT, study_path)
    assert preview["pretraining_runs"] == 2
    assert preview["network_trainings"] == 4
    assert preview["predictions"] == 4
