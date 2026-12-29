"""01 §6、§8、03 §1、§3、§5、04 §2、§4。NEXT 逐列因果时序轨迹编码（model.trajectory=causal_delta）正反例测试。"""
from __future__ import annotations

from copy import deepcopy
import os

import pytest
import torch

from adapters import transfer_export
from launcher import core
from model.algorithm import Batch, Stage
from model.config import ConfigError, parse_recipe, recipe_sha256
from model.errors import ModelError
from model.next_fields import FieldProjection, causal_trajectory, quantile_stats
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


def _traj_recipe(trajectory="causal_delta", *, micro_batch=0, readout="default",
                 objective="events", epochs=2, freeze_epochs=1, column_chunks=1):
    row = deepcopy(current()["recipe"])
    row["model"].update(
        width=256, backbone="block4", group_size=32, event_token=True,
        micro_batch=micro_batch, column_chunks=column_chunks, trajectory=trajectory,
    )
    row["pretrain"].update(objective=objective, epochs=1, dropout=0.0, batch_size=8)
    row["finetune"].update(
        epochs=epochs, freeze_epochs=freeze_epochs, dropout=0.0, batch_size=8,
        history_aux=0.0, aux_objective="both", aux_init="inherit",
        scheduler="constant", readout=readout,
    )
    return row


@pytest.mark.parametrize("periods", (1, 3, 4, 8, 12, 64))
def test_causal_trajectory_strict_causality_and_no_future_leakage(periods):
    """01 §8：改变任意未来期 s > t 的数值，对 ≤ t 的全部因果轨迹输出影响精确为零。"""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        x = torch.randn(4, periods, 6) * 3.0
        obs = torch.ones(4, periods, 6, dtype=torch.bool)
        if periods >= 3:
            obs[0, 1, :] = False
            obs[1, 0, :3] = False
        base = causal_trajectory(x, obs)
        assert base.shape == (4, periods, 6, 4)
        assert torch.isfinite(base).all()
        if periods >= 2:
            for cutoff in (0, periods // 2, periods - 2):
                mutated = x.clone()
                mutated[:, cutoff + 1 :, :] = 1e20
                changed = causal_trajectory(mutated, obs)
                assert torch.equal(base[:, : cutoff + 1], changed[:, : cutoff + 1])


def test_causal_trajectory_isolates_nans_extremes_and_preserves_zero_behavior():
    """01 §6、§8：缺席期注入 NaN、极端有限值 ±1e30 与合法零行为均输出有限且不污染梯度。"""
    x = torch.tensor([
        [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]],                 # 合法全零行为
        [[1e30, -1e30], [-1e30, 1e30], [-101.0, 5.0], [2.0, -101.0]],     # 极端有限数值
        [[1.0, 2.0], [float("nan"), float("nan")], [3.0, 4.0], [5.0, 6.0]],  # 缺席期含 NaN
        [[float("nan"), float("nan")]] * 4,                               # 全缺席用户
    ], dtype=torch.float32)
    obs = torch.tensor([
        [[True, True], [True, True], [True, True], [True, True]],
        [[True, True], [True, True], [True, True], [True, True]],
        [[True, True], [False, False], [True, True], [True, True]],
        [[False, False]] * 4,
    ], dtype=torch.bool)
    out = causal_trajectory(x, obs)
    assert torch.isfinite(out).all()
    assert out[0].count_nonzero() == 0
    assert out[2, 1].count_nonzero() == 0
    assert out[3].count_nonzero() == 0
    # 有效变化行应产生非零轨迹信号。
    assert out[2, 2:].abs().sum() > 0


def test_masked_cells_cannot_leak_into_any_period_during_pretraining():
    """04 §2 反例：历史预训练遮蔽某单元后，篡改该单元原始数值对所有周期的编码令牌影响必须为零。"""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(29)
        proj = FieldProjection([[0, 1, 2, 3]], fields=4, events=0, dim=32, trajectory="causal_delta")
        with torch.no_grad():
            proj.traj_weight.normal_(std=0.1)
        x = torch.randn(3, 8, 4)
        valid = torch.ones(3, 8, dtype=torch.bool)
        valid[0, 2] = False
        edges, count = quantile_stats(x, valid[:, :, None].expand_as(x))
        proj.set_stats(edges, count)

        missing = ~valid[:, :, None].expand_as(x)
        masked = torch.zeros_like(missing)
        masked[0, 3, 1] = True
        masked[1, 1, 2] = True
        masked[2, 5, :] = True

        x_alt = x.clone()
        x_alt[masked] = x_alt[masked] + 1e6
        tok_a, _ = proj.project(x.masked_fill(missing, 0.0), missing, valid, size=2, masked=masked, supervise=True)
        tok_b, _ = proj.project(x_alt.masked_fill(missing, 0.0), missing, valid, size=2, masked=masked, supervise=True)
        assert torch.isfinite(tok_a).all()
        assert torch.equal(tok_a, tok_b)


def test_zero_init_equivalence_first_step_grad_and_chunk_invariance():
    """零初始化与关闭态逐元素一致、首步反向即激活 traj_weight、按列分块结果一致。"""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(41)
        fl_off, md_off, rw = net(_traj_recipe(trajectory="off"))
        torch.manual_seed(41)
        fl_on, md_on, _ = net(_traj_recipe(trajectory="causal_delta"))
        assert md_off.mix.traj_weight is None
        assert md_on.mix.traj_weight is not None
        assert md_on.mix.traj_weight.count_nonzero() == 0

        # 同种子初始化且 traj_weight 全零，评估态初始前向必须与关闭态逐元素完全一致。
        md_off.eval()
        md_on.eval()
        bt = Batch.features(rw)
        out_off = md_off(bt)
        out_on = md_on(bt)
        torch.testing.assert_close(out_on, out_off, atol=0.0, rtol=0.0)

        # 首步反向必须向 traj_weight 注入有限非零梯度。
        md_on.train()
        md_on(bt).square().mean().backward()
        assert md_on.mix.traj_weight.grad is not None
        assert torch.isfinite(md_on.mix.traj_weight.grad).all()
        assert md_on.mix.traj_weight.grad.abs().sum() > 0

        # 按列分块（1 块 vs 4 块）前向输出一致（03 §4.1）。
        with torch.no_grad():
            md_on.mix.traj_weight.normal_(std=0.05)
        from panel_io.reader import chunk_slices
        md_on.mix.chunks = chunk_slices(md_on.mix.width, 1)
        t1 = md_on.mix.encode(bt)[0]
        md_on.mix.chunks = chunk_slices(md_on.mix.width, 4)
        t4 = md_on.mix.encode(bt)[0]
        torch.testing.assert_close(t1, t4, atol=1e-5, rtol=1e-5)


def test_legacy_compat_signature_mismatch_and_invalid_trajectory_rejected():
    """旧配方不含 trajectory 键且摘要不变；非法取值与跨模式权重加载均拒绝。"""
    from pathlib import Path
    old_payload = deepcopy(current()["recipe"])
    old_payload["model"].pop("trajectory", None)
    parsed = parse_recipe(old_payload, path=Path("r.json"), tasks=["drop_50"])
    assert "trajectory" not in parsed.settings.effective()["model"]
    assert parsed.sha256 == recipe_sha256(old_payload)

    bad = deepcopy(old_payload)
    bad["model"]["trajectory"] = "future_peek"
    with pytest.raises(ConfigError, match="trajectory"):
        parse_recipe(bad, path=Path("r.json"), tasks=["drop_50"])

    with pytest.raises(ValueError, match="逐列时序轨迹编码"):
        FieldProjection([[0, 1]], fields=2, trajectory="future_peek")

    # 跨模式状态字典签名不一致，禁止静默加载（03 §1）。
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(53)
        _, md_off, _ = net(_traj_recipe(trajectory="off"))
        _, md_on, _ = net(_traj_recipe(trajectory="causal_delta"))
        assert not torch.equal(md_off.mix.signature, md_on.mix.signature)
        with pytest.raises(ModelError, match="signature"):
            md_on.load_state_dict(md_off.state_dict(), strict=False)


def test_reproducibility_micro_batch_freeze_and_layerwise_lr():
    """03 §3、04 §4：同种子严格复现、micro_batch 一致、冻结期冻结 traj_weight 且逐层优化器正确归组。"""
    def run_step(micro_batch):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(77)
            fl, md, rw = net(_traj_recipe(trajectory="causal_delta", micro_batch=micro_batch, freeze_epochs=0))
            bt = Batch.features(rw)._replace(label=torch.tensor([1.0, 0.0, 1.0, 0.0]))
            op = fl.start(md, Stage.FINETUNE)
            ctx = fl.epoch(md, op, Stage.FINETUNE, 1)
            step = fl.step(md, bt, 1)
            op.zero_grad(set_to_none=True)
            fl.update(op, step, ctx)
            return step.loss.detach().clone(), md.mix.traj_weight.detach().clone()

    la, wa = run_step(0)
    lb, wb = run_step(0)
    lm, wm = run_step(2)
    assert torch.equal(la, lb) and torch.equal(wa, wb)
    torch.testing.assert_close(la, lm, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(wa, wm, atol=1e-5, rtol=1e-5)

    # 冻结期（epoch 1）冻结 mix.traj_weight，解冻期（epoch 2）恢复可训练。
    fl, md, _ = net(_traj_recipe(trajectory="causal_delta", freeze_epochs=1, epochs=2))
    op = layer_optimizer(md, 1e-4, 1e-4)
    mix_group = [g for g in op.param_groups if any(p is md.mix.traj_weight for p in g["params"])]
    assert len(mix_group) == 1
    assert mix_group[0]["lr_scale"] == pytest.approx(0.8 ** (len(md.body.layers) + 1))
    fl.epoch(md, op, Stage.FINETUNE, 1)
    assert not md.mix.traj_weight.requires_grad
    fl.epoch(md, op, Stage.FINETUNE, 2)
    assert md.mix.traj_weight.requires_grad


def test_launcher_decay4_trajectory_contrast_checkpoint_and_v2_compile(tmp_path):
    """经签名启动器跑通 decay4 预训练 + causal_delta + contrast 读出快照继承、无标签推理与 v2 编译。"""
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
            role="train", panels=[view / "train"], task="drop_50", seed=23,
            key=key, registry=registry, out=out, recipe=rpath, init=init, extra_args=["--quiet"],
        ))
        return out, log

    parent = _traj_recipe(trajectory="causal_delta", objective="decay4", readout="contrast", micro_batch=4)
    parent["checkpoint"] = dict(export=True, source_task="", recipient="", source_sha256="")
    p_out, p_log = run_launch("parent_traj", parent)
    assert p_log["exit_code"] == 0
    parent_sha = schema.file_hash(p_out / "access_log.json")

    # 共享快照同时包含 mix.traj_weight，下游继承并完成无标签推理。
    child = deepcopy(parent)
    child["pretrain"] = {"enabled": False}
    child["finetune"].update(initialization="checkpoint", readout="contrast")
    child["checkpoint"] = dict(export=False, source_sha256=parent_sha,
                               source_task="drop_50", recipient="drop_50")
    c_out, c_log = run_launch("child_traj", child, init=p_out)
    assert c_log["exit_code"] == 0
    pred_out = tmp_path / "pred_traj"
    plog = core.launch(core.LaunchRequest(
        role="predict", panels=[view / "inference"], task="drop_50",
        key=key, registry=registry, out=pred_out, model=c_out,
        extra_args=["--quiet", "--batch-size", "8"],
    ))
    assert plog["exit_code"] == 0 and (pred_out / "result_0.csv").is_file()

    # v2 单因素研究编译（model.trajectory: causal_delta vs off）。
    base_study = deepcopy(schema.read(ROOT / "recipes/next_transfer.json")["study"])
    base_study["level"] = "L2"
    base_study["seeds"] = [146]
    base_study["factor"] = "model.trajectory"
    base_study["recipe"]["model"]["trajectory"] = "causal_delta"
    base_study["ablation"] = {"model": {"trajectory": "off"}}
    base_study["search"] = {"model.trajectory": ["causal_delta", "off"]}
    base_study["question"] = dict(
        hypothesis="在混组前增加逐列严格因果时序轨迹编码（causal_delta）能否提升主任务 AUC 并进一步拉开对同输入强树优势？",
        direction="increase",
        counterexample="causal_delta 相对 off 的配对 AUC 差为负或 AP 下降。",
        stop="固定末轮判定；单种子仅初筛，正向信号需多种子复验并与同输入强树配对。",
    )
    reg = research.register(base_study, cards=4)
    study_path = tmp_path / "traj_study.json"
    schema.save(study_path, reg)
    preview = research.preview(ROOT, study_path)
    assert preview["pretraining_runs"] == 2
    assert preview["network_trainings"] == 4
    assert preview["predictions"] == 4
