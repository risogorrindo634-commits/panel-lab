"""01 §8、03 §1、§3、§5、04 §2、§4。NEXT 去偏多尺度活跃与强度衰减预训练目标（decay4）正反例测试。"""
from __future__ import annotations

from copy import deepcopy
import os

import pytest
import torch

from adapters import transfer_export
from launcher import core
from model.algorithm import Batch, Stage
from model.config import ConfigError, parse_recipe
from model.next_dynamics import Dynamics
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


def _decay4_recipe(*, pretrain_objective="decay4", readout="contrast", history_aux=0.0,
                   aux_objective="both", micro_batch=0):
    row = deepcopy(current()["recipe"])
    row["model"].update(width=256, backbone="block4", group_size=32, event_token=True, micro_batch=micro_batch)
    row["pretrain"].update(objective=pretrain_objective, epochs=1, dropout=0.0, batch_size=8)
    row["finetune"].update(
        epochs=2, freeze_epochs=1, dropout=0.0, batch_size=8,
        history_aux=history_aux, aux_objective=aux_objective, aux_init="inherit",
        scheduler="constant", readout=readout,
    )
    return row


def test_decay4_excludes_terminal_enrollment_window_and_uses_strict_halving():
    """12 周窗中排除完全落入末 4 周的入组偏置滑窗，且严格用 2F < H 判定减半。"""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(41)
        dyn = Dynamics(16, "decay4")
        states = torch.randn(2, 12, 16)
        present = torch.ones(2, 12, dtype=torch.bool)
        coverage = torch.ones(2, 12, dtype=torch.bool)

        # 仅篡改第 12 周（索引 11，只落入最后一组目标窗 8..11）的播放量，损失应精确不变。
        vol_a = torch.full((2, 12), 10.0)
        vol_b = vol_a.clone()
        vol_b[:, 11] = 10000.0
        loss_a, n_a = dyn(states, present, coverage, volume=vol_a)
        loss_b, n_b = dyn(states, present, coverage, volume=vol_b)
        assert torch.equal(loss_a, loss_b) and torch.equal(n_a, n_b)

        # 篡改第 11 周（索引 10，落入第 4 组去偏目标窗 7..10）的播放量，损失必须变化。
        vol_c = vol_a.clone()
        vol_c[:, 10] = 10000.0
        loss_c, _ = dyn(states, present, coverage, volume=vol_c)
        assert not torch.equal(loss_a, loss_c)

        # 严格不等号边界检验（在 T=8 单窗下精确核对 2*after == before vs 2*after < before）。
        s8 = torch.zeros(2, 8, 16)
        p8 = torch.ones(2, 8, dtype=torch.bool)
        c8 = torch.ones(2, 8, dtype=torch.bool)
        with torch.no_grad():
            dyn.forecast.weight.zero_()
            dyn.forecast.bias.copy_(torch.tensor([0.0, 0.0, 0.0, 0.0, 3.0]))
        # 样本 0：before=20, after=10（正好减半，非严格下降）；样本 1：before=20, after=9（严格下降）
        v_exact = torch.tensor([[5.0]*4 + [2.5]*4])
        v_drop = torch.tensor([[5.0]*4 + [2.0]*4])
        loss_exact, _ = dyn(s8[:1], p8[:1], c8[:1], volume=v_exact)
        loss_drop, _ = dyn(s8[:1], p8[:1], c8[:1], volume=v_drop)
        # bias[4] = +3.0 倾向正例，因此严格下降的 BCE 显著小于正好减半（负例）的 BCE。
        assert loss_drop.item() < loss_exact.item()


def test_decay4_distinguishes_intensity_drop_where_events_is_blind():
    """两条全程在场序列（25->25 vs 25->7）：events 损失完全相同，decay4 明确区分。"""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(43)
        ev = Dynamics(16, "events")
        d4 = Dynamics(16, "decay4")
        with torch.no_grad():
            d4.forecast.weight.zero_()
            d4.forecast.bias.copy_(torch.tensor([0.0, 0.0, 0.0, 0.0, 2.0]))
        states = torch.randn(1, 12, 16)
        present = torch.ones(1, 12, dtype=torch.bool)
        coverage = torch.ones(1, 12, dtype=torch.bool)
        vol_steady = torch.full((1, 12), 25.0)
        vol_decay = torch.tensor([[25.0]*4 + [7.0]*8])

        ev_steady, _ = ev(states, present, coverage)
        ev_decay, _ = ev(states, present, coverage)
        assert torch.equal(ev_steady, ev_decay)

        d4_steady, _ = d4(states, present, coverage, volume=vol_steady)
        d4_decay, _ = d4(states, present, coverage, volume=vol_decay)
        assert not torch.equal(d4_steady, d4_decay)


@pytest.mark.parametrize("periods", (4, 8, 9, 12))
def test_decay4_handles_short_windows_zero_prefixes_and_absent_rows(periods):
    """短窗、零播放前缀与全缺席行不越界、不除零，前向与反向梯度全部有限。"""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(47)
        dyn = Dynamics(16, "decay4")
        states = torch.randn(3, periods, 16, requires_grad=True)
        present = torch.ones(3, periods, dtype=torch.bool)
        present[0] = False                      # 全缺席
        coverage = torch.ones(3, periods, dtype=torch.bool)
        volume = torch.zeros(3, periods)        # 样本 1 全零前缀（vol_before == 0）
        volume[2] = 12.0
        loss, count = dyn(states, present, coverage, volume=volume)
        assert torch.isfinite(loss) and count >= 0
        loss.backward()
        assert torch.isfinite(states.grad).all()
        assert states.grad[0].count_nonzero() == 0


def test_decay4_config_rejection_and_signed_launcher_transfer(tmp_path):
    """验证 decay4 拒绝与 events 微调辅助混用、支持完整签名预训练/快照继承/无标签推理与 v2 编译。"""
    # 反例：decay4 的 5 维动态头与微调 events/both 辅助头不兼容，必须配置层拒绝。
    for aux_obj in ("events", "both"):
        bad = _decay4_recipe(history_aux=0.1, aux_objective=aux_obj)
        with pytest.raises(ConfigError, match="03 §5"):
            parse_recipe(bad, path=None, tasks=("drop_50",))

    # 正例：预训练一步梯度有限，HistoryTotals 权重汇总与 step.loss 一致且包含 decay4 独立分母。
    from model.next_steps import HistoryTotals
    good = _decay4_recipe(history_aux=0.0)
    flow, model, raw = net(good)
    raw = raw._replace(present=raw.present.clone())
    raw.present[-1] = 1
    model.train()
    step = flow.spec.pretrain_step(model, Batch.features(raw), flow.context(Stage.PRETRAIN))
    assert "decay4" in step.terms and step.terms["decay4"][1] > 0
    step.loss.backward()
    totals = HistoryTotals()
    totals.add(step.terms)
    summary = totals.summary()
    assert summary["loss"] == pytest.approx(float(step.loss.detach()), abs=1e-5)
    assert not flow.signals([summary])["missing"]
    assert model.pretext.dynamics.forecast.weight.grad is not None
    assert model.pretext.dynamics.forecast.weight.grad.abs().sum() > 0
    assert torch.isfinite(model.pretext.dynamics.forecast.weight.grad).all()
    model.eval()

    # 签名启动器：decay4 + contrast 读出完整预训练导出快照 → 接收方复用快照 → 无标签独立推理。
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
            role="train", panels=[view / "train"], task="drop_50", seed=17,
            key=key, registry=registry, out=out, recipe=rpath, init=init, extra_args=["--quiet"],
        ))
        return out, log

    parent = _decay4_recipe(pretrain_objective="decay4", readout="contrast", micro_batch=4)
    parent["checkpoint"] = dict(export=True, source_task="", recipient="", source_sha256="")
    p_out, p_log = run_launch("parent_decay4", parent)
    assert p_log["exit_code"] == 0
    parent_sha = schema.file_hash(p_out / "access_log.json")

    child = deepcopy(parent)
    child["pretrain"] = {"enabled": False}
    child["finetune"].update(initialization="checkpoint")
    child["checkpoint"] = dict(export=False, source_sha256=parent_sha,
                               source_task="drop_50", recipient="drop_50")
    c_out, c_log = run_launch("child_decay4", child, init=p_out)
    assert c_log["exit_code"] == 0

    pred_out = tmp_path / "pred_decay4"
    plog = core.launch(core.LaunchRequest(
        role="predict", panels=[view / "inference"], task="drop_50",
        key=key, registry=registry, out=pred_out, model=c_out,
        extra_args=["--quiet", "--batch-size", "8"],
    ))
    assert plog["exit_code"] == 0 and (pred_out / "result_0.csv").is_file()

    # v2 编译器展开 pretrain.objective=["decay4", "events"] 单因素对照（2 预训练、3 训练、3 推理）。
    base_study = deepcopy(schema.read(ROOT / "recipes/next_transfer.json")["study"])
    base_study["level"] = "L2"
    base_study["seeds"] = [144]
    base_study["factor"] = "pretrain.objective"
    base_study["recipe"]["pretrain"]["objective"] = "decay4"
    base_study["ablation"] = {"pretrain": {"objective": "events"}}
    base_study["search"] = {"pretrain.objective": ["decay4", "events"]}
    base_study["question"] = dict(
        hypothesis="在固定四轮微调与相同骨干下，去偏多尺度衰减目标 decay4 相对 events 能否提升主任务 AUC？",
        direction="increase",
        counterexample="decay4 对 events 的配对 AUC 差为负或 AP 下降。",
        stop="固定四轮末轮判定；单种子仅初筛，正向信号需多种子与同输入强树复验。",
    )
    reg = research.register(base_study, cards=3)
    spath = tmp_path / "decay4_study.json"
    schema.save(spath, reg)
    preview = research.preview(ROOT, spath)
    assert preview["pretraining_runs"] == 2
    assert preview["network_trainings"] == 3
    assert preview["predictions"] == 3
