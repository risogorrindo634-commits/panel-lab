"""01 §6、§8、03 §1、§3、§5、04 §2、§4。NEXT 全列去偏四周趋势预训练（pretrain.objective=decay4_all）正反例测试。"""
from __future__ import annotations

from copy import deepcopy
import json
import os

import pytest
import torch

from adapters import transfer_export
from launcher import core
from model.algorithm import Batch, Stage
from model.config import ConfigError, parse_recipe
from model.next_history import Trend4Head
from rsi import inquiry, research, schema
from test_next_boundaries import net
from test_research_learning import ROOT, current
from test_yambda_transfer import candidate, example


@pytest.fixture(scope="module", autouse=True)
def _single_thread():
    former = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(former)


def _decay4_all_recipe(objective="decay4_all", *, tokenizer="plr", trajectory="causal_delta",
                       absence_state="continuous", readout="pma4",
                       micro_batch=0, freeze_epochs=1, epochs=2,
                       history_aux=0.0, aux_objective="both"):
    row = deepcopy(current()["recipe"])
    row["model"].update(
        width=256, backbone="block4", group_size=32, event_token=True,
        tokenizer=tokenizer, trajectory=trajectory, absence_state=absence_state,
        micro_batch=micro_batch, column_chunks=1,
    )
    row["pretrain"].update(objective=objective, epochs=1, dropout=0.0, batch_size=8)
    row["finetune"].update(
        epochs=epochs, freeze_epochs=freeze_epochs, dropout=0.0, batch_size=8,
        history_aux=history_aux, aux_objective=aux_objective, aux_init="inherit",
        scheduler="layerwise_cosine", readout=readout, objective="bce_aucm",
        ema_samples=0, drop_path=0.0,
    )
    return row


def test_trend4_head_enrollment_exclusion_pad_zero_const_col_and_continuous():
    """01 §8、04 §2：排除末四周入组偏置窗、隔离常数列/补位行/无前缀行，并正确区分 continuous 缺席演化。"""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(13)
        head = Trend4Head(fields=5, dim=16)
        states = torch.randn(4, 12, 16)
        valid = torch.ones(4, 12, dtype=torch.bool)
        # 样本 1：第 4、6 周缺席（t=4 与 t=6 正好落在预测点 3..6 内）。
        valid[1, 4] = False
        valid[1, 6] = False
        # 样本 2：整行补位（coverage=False）。
        coverage = torch.ones(4, 12, dtype=torch.bool)
        coverage[2, :] = False
        valid[2, :] = False
        # 样本 3：前 8 周均未入组（t=3..6 均无历史前缀）。
        valid[3, :8] = False

        bins = torch.tensor([8, 8, 8, 8, 1], dtype=torch.long)
        u = torch.rand(4, 12, 5) * bins.float()

        loss_base, n_base = head(states, valid, coverage, u, bins, continuous=False)
        assert n_base.item() == 2 * 4 * 4  # 2 个有效用户 × 4 个去偏窗(t=3..6) × 4 个非常数列

        # 篡改第 11 周（仅落入已排除的末四周入组偏置窗 [8..11]）：损失与计数必须逐比特不变。
        u_last = u.clone()
        u_last[:, 11, :] = bins.float() - u_last[:, 11, :]
        loss_last, n_last = head(states, valid, coverage, u_last, bins, continuous=False)
        torch.testing.assert_close(loss_last, loss_base, atol=0.0, rtol=0.0)
        assert n_last.item() == n_base.item()

        # 篡改常数列、补位行与无前缀行：损失与计数必须逐比特不变。
        u_irrel = u.clone()
        u_irrel[:, :, 4] = 999.0
        u_irrel[2, :, :] = 999.0
        u_irrel[3, :, :] = 999.0
        loss_irrel, n_irrel = head(states, valid, coverage, u_irrel, bins, continuous=False)
        torch.testing.assert_close(loss_irrel, loss_base, atol=0.0, rtol=0.0)
        assert n_irrel.item() == n_base.item()

        # 篡改第 10 周（落入去偏窗 [7..10]）：损失必须发生响应。
        u_mid = u.clone()
        u_mid[0, 10, 0] = bins[0].float() - u_mid[0, 10, 0]
        loss_mid, _ = head(states, valid, coverage, u_mid, bins, continuous=False)
        assert not torch.allclose(loss_mid, loss_base)

        # 区分 continuous=False 与 continuous=True：篡改样本 1 缺席周 t=4 的隐藏状态。
        states_alt = states.clone()
        states_alt[1, 4, :] += 5.0
        loss_off_a, _ = head(states, valid, coverage, u, bins, continuous=False)
        loss_off_b, _ = head(states_alt, valid, coverage, u, bins, continuous=False)
        torch.testing.assert_close(loss_off_a, loss_off_b, atol=0.0, rtol=0.0)

        loss_on_a, _ = head(states, valid, coverage, u, bins, continuous=True)
        loss_on_b, _ = head(states_alt, valid, coverage, u, bins, continuous=True)
        assert not torch.allclose(loss_on_a, loss_on_b)

        # 短于 8 期的窗口返回零损失、零计数且梯度有限。
        short = states[:, :7, :].detach().requires_grad_(True)
        z_loss, z_n = head(short, valid[:, :7], coverage[:, :7], u[:, :7], bins, continuous=True)
        assert z_loss.item() == 0.0 and z_n.item() == 0
        z_loss.backward()
        assert torch.isfinite(short.grad).all()


def test_decay4_all_micro_batch_reproducibility_transfer_and_freeze():
    """03 §3、04 §4：micro_batch 与同种子复现一致，旧目标不挂载 trend4，迁移忽略且微调全程冻结 trend4。"""
    _, md_old, _ = net(_decay4_all_recipe("decay4"))
    assert not hasattr(md_old.pretext, "trend4")

    def run_pretrain(micro_batch):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(53)
            fl, md, rw = net(_decay4_all_recipe("decay4_all", micro_batch=micro_batch))
            assert hasattr(md.pretext, "trend4") and hasattr(md.pretext, "dynamics")
            bt = Batch.features(rw)
            op = fl.start(md, Stage.PRETRAIN)
            ctx = fl.epoch(md, op, Stage.PRETRAIN, 1)
            step = fl.spec.pretrain_step(md, bt, ctx)
            op.zero_grad(set_to_none=True)
            fl.update(op, step, ctx)
            return (
                step.loss.detach().clone(),
                step.terms["trend4"][0].detach().clone(),
                step.terms["trend4"][1].item(),
                md.pretext.trend4.output.weight.detach().clone(),
            )

    la, ta, na, wa = run_pretrain(0)
    lb, tb, nb, wb = run_pretrain(0)
    lm, tm, nm, wm = run_pretrain(2)
    assert na > 0 and na == nb == nm
    torch.testing.assert_close(la, lb, atol=0.0, rtol=0.0)
    torch.testing.assert_close(ta, tb, atol=0.0, rtol=0.0)
    torch.testing.assert_close(wa, wb, atol=0.0, rtol=0.0)
    torch.testing.assert_close(la, lm, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(ta, tm, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(wa, wm, atol=1e-5, rtol=1e-5)

    fl, md, _ = net(_decay4_all_recipe("decay4_all", freeze_epochs=1, epochs=2))
    _, report = fl.transition(md)
    assert "pretext.trend4" in report["ignored"]
    op = fl.start(md, Stage.FINETUNE)
    for ep in (1, 2):
        fl.epoch(md, op, Stage.FINETUNE, ep)
        assert not any(p.requires_grad for p in md.pretext.trend4.parameters())
        assert not md.pretext.trend4.training


def test_decay4_all_schema_guards_and_legacy_invariance():
    """03 §5：与微调事件辅助头冲突时拒绝；旧配方与非 12 周数据的邻域不混入 decay4_all。"""
    bad = _decay4_all_recipe("decay4_all", history_aux=0.1, aux_objective="events")
    bad["finetune"]["aux_init"] = "reinit"
    with pytest.raises(ConfigError, match="不兼容"):
        parse_recipe(bad, path=None, tasks=("drop_50",))

    bad_both = _decay4_all_recipe("decay4_all", history_aux=0.1, aux_objective="both")
    bad_both["finetune"]["aux_init"] = "reinit"
    with pytest.raises(ConfigError, match="不兼容"):
        parse_recipe(bad_both, path=None, tasks=("drop_50",))

    legacy = deepcopy(schema.read(ROOT / "recipes/next_transfer.json")["study"])
    legacy["data"]["history"] = 8
    axes = dict(inquiry.discover(ROOT, legacy, set()))
    assert "decay4_all" not in axes.get("pretrain.objective", [])


def test_launcher_full_wave2_peak_capacity_stack_and_v2_compile(tmp_path):
    """经签名启动器端到端验收 Wave 1 + Wave 2 全套峰值能力栈及 v2 研究编译。"""
    export_dir = tmp_path / "data"
    ids, base, detail = example()
    # 给前 12 周引入轻度逐周变化，使分位箱数 > 1，验证 trend4 实打实监督非恒定列。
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
            role="train", panels=[view / "train"], task="drop_50", seed=47,
            key=key, registry=registry, out=out, recipe=rpath, init=init, extra_args=["--quiet"],
        ))
        return out, log

    parent = _decay4_all_recipe("decay4_all", micro_batch=4)
    parent["finetune"].update(ema_samples=8, drop_path=0.1)
    parent["checkpoint"] = dict(export=True, source_task="", recipient="", source_sha256="")
    p_out, p_log = run_launch("parent_wave2", parent)
    assert p_log["exit_code"] == 0
    report = json.loads((p_out / "train_report.json").read_text(encoding="utf-8"))
    pre_ep = report["pretraining"]["epochs"][0]
    assert pre_ep["counts"]["trend4"] > 0 and pre_ep["counts"]["decay4"] > 0
    assert pre_ep["losses"]["trend4"] >= 0.0 and pre_ep["losses"]["decay4"] >= 0.0

    parent_sha = schema.file_hash(p_out / "access_log.json")
    child = deepcopy(parent)
    child["pretrain"] = {"enabled": False}
    child["finetune"].update(initialization="checkpoint")
    child["checkpoint"] = dict(export=False, source_sha256=parent_sha,
                               source_task="drop_50", recipient="drop_50")
    c_out, c_log = run_launch("child_wave2", child, init=p_out)
    assert c_log["exit_code"] == 0

    pred_out = tmp_path / "pred_wave2"
    plog = core.launch(core.LaunchRequest(
        role="predict", panels=[view / "inference"], task="drop_50",
        key=key, registry=registry, out=pred_out, model=c_out,
        extra_args=["--quiet", "--batch-size", "8"],
    ))
    assert plog["exit_code"] == 0 and (pred_out / "result_0.csv").is_file()

    # v2 单因素研究编译（pretrain.objective: decay4_all vs decay4）。
    base_study = deepcopy(schema.read(ROOT / "recipes/next_transfer.json")["study"])
    base_study["level"] = "L2"
    base_study["seeds"] = [156]
    base_study["factor"] = "pretrain.objective"
    base_study["recipe"]["model"].update(tokenizer="plr", trajectory="causal_delta", absence_state="continuous")
    base_study["recipe"]["pretrain"]["objective"] = "decay4_all"
    base_study["recipe"]["finetune"]["readout"] = "pma4"
    base_study["ablation"] = {"pretrain": {"objective": "decay4"}}
    base_study["search"] = {"pretrain.objective": ["decay4_all", "decay4"]}
    base_study["question"] = dict(
        hypothesis="全列去偏四周行为趋势预训练（decay4_all）能否超越单列 decay4，将全栈能力推向 G2/G3？",
        direction="increase",
        counterexample="decay4_all 相对 decay4 的配对 AUC 差为负或 AP 下降。",
        stop="固定末轮判定；单种子仅初筛，正向信号需多种子复验并与同输入强树配对。",
    )
    reg = research.register(base_study, cards=3)
    study_path = tmp_path / "decay4_all_study.json"
    schema.save(study_path, reg)
    preview = research.preview(ROOT, study_path)
    assert preview["pretraining_runs"] == 2
    assert preview["network_trainings"] == 3
    assert preview["predictions"] == 3
