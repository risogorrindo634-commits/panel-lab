"""01 §8–9、03 §1–5、04 §2–4。P1-1 完整参考方案与反向消融、P1-2 微调事件辅助、P1-3 充分监督强对照测试与反例。"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import json
import os
from pathlib import Path

import pytest
import torch

from adapters import transfer_export
from experiments.algorithms.next_alignment import compile_set, designs, full_reference_recipe, preflight_reference
from experiments.pwm.bridge_probe import _batch
from launcher import core
from launcher.research_plan import check_capabilities
from model.algorithm import Batch, Stage
from model.config import ConfigError, parse_recipe
from model.errors import TrainError
from model.net import load_weights, save_model
from model.next_steps import HistoryTotals, freeze, historical_forward
from rsi import experience, inquiry, research, schema, strategies, strong_control
from test_next_boundaries import net
from test_research_learning import ROOT, current, observed
from test_yambda_transfer import candidate, example


@pytest.fixture(scope="module", autouse=True)
def _single_thread():
    former = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(former)


def _aligned_p12(aux_objective="both", aux_init="inherit", *, history_aux=0.1,
                 pretrain_objective="events", micro_batch=0):
    row = current()["recipe"]
    row["model"].update(width=256, backbone="block", group_size=4, event_token=True, micro_batch=micro_batch)
    row["pretrain"].update(objective=pretrain_objective, epochs=1, dropout=0.)
    row["finetune"].update(
        epochs=2, freeze_epochs=1, dropout=0., history_aux=history_aux,
        aux_objective=aux_objective, aux_init=aux_init,
    )
    return row


# ---------------------------------------------------------------- P1-2 测试与反例


def test_four_arm_finetune_aux_matrix_gradients_and_single_forward():
    """验证微调四臂（A 关闭、B 仅数值、C 仅事件、D 数值+事件）冻结解冻、单次前向、独立分母与骨干梯度影响。"""
    base_batch = None
    body_grads = {}
    for arm, mode in (("A", "none"), ("B", "distribution"), ("C", "events"), ("D", "both")):
        recipe = _aligned_p12(aux_objective=mode, aux_init="inherit", history_aux=0.1)
        flow, model, raw = net(recipe)
        # 补一行连续在场与一行混合缺席，确保 V1、V2 与 events 均有独立有效样本。
        raw = raw._replace(present=raw.present.clone())
        raw.present[0] = 1
        raw.present[1, ::2] = 1
        raw.present[1, 1::2] = 0
        raw.present[2, :4] = 1
        raw.present[2, 4:] = 0
        batch = Batch.features(raw)._replace(label=torch.tensor([1., 0., 1., 0.]))
        if base_batch is None:
            base_batch = batch
        opt = flow.start(model, Stage.FINETUNE)

        # 第 1 轮（冻结期）：骨干、数值头、事件头与遮蔽重建头均应冻结。
        flow.epoch(model, opt, Stage.FINETUNE, 1)
        assert not any(p.requires_grad for p in model.body.parameters())
        assert not any(p.requires_grad for p in model.pretext.value.parameters())
        assert not any(p.requires_grad for p in model.pretext.dynamics.parameters())
        assert not any(p.requires_grad for p in model.pretext.cell.parameters())
        assert all(p.requires_grad for p in model.head.parameters())

        # 第 2 轮（解冻期）：按四臂配置精准控制 value / dynamics 冻结状态，且复用同一次因果骨干前向。
        ctx = flow.epoch(model, opt, Stage.FINETUNE, 2)
        assert all(p.requires_grad for p in model.body.parameters())
        assert not any(p.requires_grad for p in model.pretext.cell.parameters())
        assert all(p.requires_grad == (mode in ("distribution", "both")) for p in model.pretext.value.parameters())
        assert all(p.requires_grad == (mode in ("events", "both")) for p in model.pretext.dynamics.parameters())

        calls = []
        hook = model.body.register_forward_hook(lambda *a: calls.append(1))
        step = flow.step(model, base_batch, 2)
        hook.remove()
        assert calls == [1], f"臂 {arm} 重复执行了骨干前向"

        opt.zero_grad(set_to_none=True)
        flow.update(opt, step, ctx)

        val_grad = model.pretext.value.output.weight.grad
        dyn_grad = model.pretext.dynamics.forecast.weight.grad
        cell_grad = model.pretext.cell.outputs[0].weight.grad
        body_grad = model.body.layers[-1].down.weight.grad.detach().clone()
        body_grads[arm] = body_grad
        assert cell_grad is None

        if arm == "A":
            assert step.terms is None
            assert val_grad is None and dyn_grad is None
        elif arm == "B":
            assert set(step.terms) == {"V1", "V2", "C"}
            assert step.terms["V1"][1] > 0 and step.terms["C"][1] == 0
            assert val_grad is not None and val_grad.abs().sum() > 0
            assert dyn_grad is None
        elif arm == "C":
            assert set(step.terms) == {"events"}
            assert step.terms["events"][1] > 0
            assert val_grad is None
            assert dyn_grad is not None and dyn_grad.abs().sum() > 0
            totals = HistoryTotals()
            totals.add(step.terms)
            summary = totals.summary()
            assert list(summary["counts"]) == ["events"] and summary["counts"]["events"] > 0
        else:
            assert set(step.terms) == {"V1", "V2", "C", "events"}
            assert step.terms["V1"][1] > 0 and step.terms["events"][1] > 0 and step.terms["C"][1] == 0
            # 各损失分母独立统计（events 按用户-期对计，V1 按用户-期-列计）。
            assert step.terms["events"][1] != step.terms["V1"][1]
            assert val_grad is not None and val_grad.abs().sum() > 0
            assert dyn_grad is not None and dyn_grad.abs().sum() > 0

    # 重点验证：开启事件辅助（C）后，解冻阶段的事件预测损失确实改变了共享骨干的梯度。
    assert not torch.allclose(body_grads["C"], body_grads["A"])
    assert not torch.allclose(body_grads["D"], body_grads["B"])


@pytest.mark.parametrize("mode", ["events", "both"])
def test_finetune_event_aux_micro_batch_parity(mode):
    """事件辅助与双辅助在微批切片与整批前向间保持精确分母与梯度一致。"""
    recipe = _aligned_p12(aux_objective=mode, aux_init="inherit", micro_batch=0)
    flow, model, _ = net(recipe)
    batch = Batch.features(_batch(7, model.plan))
    batch.present[-2] = 1
    batch.pad_mask[-1] = 0
    batch = batch._replace(label=torch.tensor([float("nan"), 1., 0., 1., 0., 1., 0.]))
    outputs = []
    for size in (0, 3):
        arm = deepcopy(model)
        flow.settings = replace(flow.settings, model=replace(flow.settings.model, micro_batch=size))
        opt = flow.start(arm, Stage.FINETUNE)
        ctx = flow.epoch(arm, opt, Stage.FINETUNE, 2)
        step = flow.step(arm, batch, 2)
        flow.update(opt, step, ctx)
        outputs.append((step, {k: p.grad for k, p in arm.named_parameters() if p.grad is not None}))
    (a, left), (b, right) = outputs
    assert a.count == b.count and left.keys() == right.keys()
    assert "pretext.dynamics.forecast.weight" in left
    torch.testing.assert_close(a.loss, b.loss)
    for k in a.terms:
        assert a.terms[k][1] == b.terms[k][1]
    for k in left:
        torch.testing.assert_close(left[k], right[k], rtol=1e-3, atol=3e-6)


def test_aux_init_inherit_vs_reinit_direct_transfer():
    """验证直接预训练过渡时 aux_init=inherit 保留预训练辅助头、reinit 恢复同种子初值。"""
    for policy in ("inherit", "reinit"):
        recipe = _aligned_p12(aux_objective="both", aux_init=policy)
        flow, model, _ = net(recipe)
        val_init = model.pretext.value.output.weight.detach().clone()
        dyn_init = model.pretext.dynamics.forecast.weight.detach().clone()
        with torch.no_grad():
            model.pretext.value.output.weight.add_(0.5)
            model.pretext.dynamics.forecast.weight.add_(0.5)
        val_pre = model.pretext.value.output.weight.detach().clone()
        dyn_pre = model.pretext.dynamics.forecast.weight.detach().clone()
        _, info = flow.transition(model)
        if policy == "inherit":
            torch.testing.assert_close(model.pretext.value.output.weight, val_pre)
            torch.testing.assert_close(model.pretext.dynamics.forecast.weight, dyn_pre)
            assert "pretext.value" in info["inherited"] and "pretext.dynamics" in info["inherited"]
        else:
            torch.testing.assert_close(model.pretext.value.output.weight, val_init)
            torch.testing.assert_close(model.pretext.dynamics.forecast.weight, dyn_init)
            assert "pretext.value" in info["reinitialized"] and "pretext.dynamics" in info["reinitialized"]


def test_shared_checkpoint_aux_inherit_reinit_and_counterexamples(tmp_path):
    """经签名启动器验证共享快照的 aux_init 继承/重初始化、任务兼容、来源核对与非法反例拒绝。"""
    from safetensors.torch import load_file
    export_dir = tmp_path / "data"
    transfer_export.project([example()], dict(candidate(15), dataset="yambda_5b"),
                            dict(name="item_context", max_period=11, sha256="1" * 64), export_dir)
    view_p = export_dir / "views/W11/drop_50"
    view_q = export_dir / "views/W11/drop_75"
    key = tmp_path / "key"
    key.write_bytes(os.urandom(32))
    key.chmod(0o600)
    registry = tmp_path / "registry"

    def run_launch(name, task, view, recipe, *, init=None):
        rpath = tmp_path / f"{name}.json"
        schema.save(rpath, recipe)
        out = tmp_path / name
        log = core.launch(core.LaunchRequest(
            role="train", panels=[view / "train"], task=task, seed=17,
            key=key, registry=registry, out=out, recipe=rpath, init=init, extra_args=["--quiet"],
        ))
        return out, log

    # 1. 上游 events 预训练并导出共享快照（包含 mix, body, pretext.value, pretext.dynamics）。
    parent_recipe = _aligned_p12(aux_objective="both", aux_init="inherit", micro_batch=4)
    parent_recipe["model"].update(group_size=32, backbone="block4")
    parent_recipe["pretrain"].update(batch_size=8, epochs=1)
    parent_recipe["finetune"].update(batch_size=8, epochs=2, freeze_epochs=1)
    parent_recipe["checkpoint"] = dict(export=True, source_task="", recipient="", source_sha256="")
    parent_out, parent_log = run_launch("parent_events", "drop_50", view_p, parent_recipe)
    assert parent_log["exit_code"] == 0
    parent_sha = schema.file_hash(parent_out / "access_log.json")
    shared = load_file(parent_out / "backbone.safetensors")
    assert any(k.startswith("pretext.dynamics.") for k in shared)
    assert any(k.startswith("pretext.value.") for k in shared)

    # 2. 跨任务接收方（drop_75）：分别测试 inherit（继承事件头）与 reinit（重初始化事件头）。
    for policy in ("inherit", "reinit"):
        child_recipe = deepcopy(parent_recipe)
        child_recipe["pretrain"] = {"enabled": False}
        child_recipe["finetune"].update(initialization="checkpoint", aux_objective="events", aux_init=policy)
        child_recipe["checkpoint"] = dict(export=False, source_sha256=parent_sha,
                                          source_task="drop_50", recipient="drop_75")
        out, log = run_launch(f"child_{policy}", "drop_75", view_q, child_recipe, init=parent_out)
        assert log["exit_code"] == 0
        rep = schema.read(out / "train_report.json")
        assert rep["pipeline"]["transfer"]["upstream"]["aux_init"] == policy
        assert rep["epochs"][0]["next_stage"]["frozen"] is True
        assert rep["epochs"][1]["next_stage"]["auxiliary"]["counts"]["events"] > 0
        # 验证独立无标签推理与权重重载一致。
        pred_out = tmp_path / f"pred_{policy}"
        plog = core.launch(core.LaunchRequest(
            role="predict", panels=[view_q / "inference"], task="drop_75",
            key=key, registry=registry, out=pred_out, model=out, extra_args=["--quiet", "--batch-size", "8"],
        ))
        assert plog["exit_code"] == 0 and (pred_out / "result_0.csv").is_file()

    # 3. 反例：上游仅 distribution 预训练（无 dynamics 头），接收方要求 inherit+events 必须失败封闭！
    dist_parent = deepcopy(parent_recipe)
    dist_parent["pretrain"]["objective"] = "distribution"
    dist_parent["finetune"].update(aux_objective="distribution", aux_init="inherit")
    dist_out, dist_log = run_launch("parent_dist", "drop_50", view_p, dist_parent)
    assert dist_log["exit_code"] == 0
    bad_child = deepcopy(parent_recipe)
    bad_child["pretrain"] = {"enabled": False}
    bad_child["finetune"].update(initialization="checkpoint", aux_objective="events", aux_init="inherit")
    bad_child["checkpoint"] = dict(export=False, source_sha256=schema.file_hash(dist_out / "access_log.json"),
                                   source_task="drop_50", recipient="drop_75")
    _, bad_log = run_launch("child_bad_inherit", "drop_75", view_q, bad_child, init=dist_out)
    assert bad_log["exit_code"] != 0


def test_p12_counterexamples_invalid_configs_and_cutoff_causality(tmp_path):
    """反例测试：随机初始化继承、不兼容动态头、非迁移视图开事件辅助、关闭辅助调用历史前向、未来扰动因果性。"""
    # 反例 1：随机初始化请求 aux_init=inherit
    bad_rand = _aligned_p12(aux_objective="events", aux_init="inherit")
    bad_rand["pretrain"] = {"enabled": False}
    bad_rand["finetune"]["initialization"] = "random"
    with pytest.raises(ConfigError, match="随机初始化"):
        parse_recipe(bad_rand, path=None, tasks=("drop_50",))

    # 反例 2：预训练为 distribution 却直接要求 aux_init=inherit + events
    bad_pre = _aligned_p12(aux_objective="events", aux_init="inherit", pretrain_objective="distribution")
    with pytest.raises(ConfigError, match="events"):
        parse_recipe(bad_pre, path=None, tasks=("drop_50",))

    # 反例 3：预训练为 shift4 却要求微调 events 辅助
    bad_dyn = _aligned_p12(aux_objective="events", aux_init="reinit", pretrain_objective="shift4")
    with pytest.raises(ConfigError, match="不兼容"):
        parse_recipe(bad_dyn, path=None, tasks=("drop_50",))

    # 反例 4：aux_objective 非法枚举
    bad_enum = _aligned_p12(aux_objective="invalid")
    with pytest.raises(ConfigError):
        parse_recipe(bad_enum, path=None, tasks=("drop_50",))

    # 反例 5：关闭辅助目标调用 historical_forward
    flow, model, raw = net(_aligned_p12(aux_objective="both"))
    model.train()
    with pytest.raises(TrainError, match="关闭辅助"):
        historical_forward(model, Batch.features(raw), pretrain=False, objective="none")

    # 反例 6：因果性与合法历史截止期——修改未来期不改变早期隐藏态，且末期 T-1 不得产生事件辅助梯度。
    batch = Batch.features(raw)
    batch.present[0] = 1
    model.eval()
    h1 = model.body(model.mix(batch), batch.present[..., 0].bool())
    perturbed = deepcopy(batch)
    perturbed.numeric[:, 6:] += 50.0
    h2 = model.body(model.mix(perturbed), perturbed.present[..., 0].bool())
    torch.testing.assert_close(h1[:, :6], h2[:, :6], rtol=0, atol=1e-6)

    # 权重重载与训练/推理一致性（推理路径绝不调用 pretext）。
    save_model(model, tmp_path / "m")
    reloaded = flow.build(model.plan, "test", inference=True).eval()
    load_weights(reloaded, tmp_path / "m")
    pretext_calls = []
    reloaded.pretext.register_forward_hook(lambda *a: pretext_calls.append(1))
    with torch.no_grad():
        torch.testing.assert_close(flow.predict(reloaded, batch), model(batch), rtol=0, atol=1e-5)
    assert pretext_calls == []

    # 反例 7：非迁移完整覆盖视图尝试开启微调事件辅助 -> 拒绝（01 §8）
    import train
    from panel_io.synth import SynthConfig, make_panel
    from panel_io.views import export_view
    make_panel(SynthConfig(n_users=64, n_numeric=5, n_enum=0, n_hist=0, n_static_numeric=0,
                           n_static_enum=0, tasks=("primary",), seed=13, test_share=.25)).write(tmp_path / "src")
    export_view(tmp_path / "src", tmp_path / "plain_train", training=True)
    non_transfer_recipe = _aligned_p12(aux_objective="events", aux_init="reinit", pretrain_objective="distribution")
    non_transfer_recipe["model"]["event_token"] = False
    schema.save(tmp_path / "nt.json", non_transfer_recipe)
    with pytest.raises(TrainError, match="迁移训练视图"):
        train.main(["--panel", str(tmp_path / "plain_train"), "--task", "primary", "--seed", "17",
                    "--recipe", str(tmp_path / "nt.json"), "--out", str(tmp_path / "nt_out"), "--quiet"])


# ---------------------------------------------------------------- P1-1 测试与反例


def test_full_reference_design_reverse_ablations_and_preflight(tmp_path):
    """验证完整参考方案逐项参数、全部反向消融、events_no_reconstruction 与资源预检。"""
    doc = schema.read(ROOT / "recipes/research_next_group_size_lr3e-4.json")["study"]
    cases = dict(designs(doc, doc["seeds"]))

    # 核对完整参考方案全部 17 项参数与用户表逐一对应。
    ref = cases["full-reference"]["recipe"]
    assert ref["model"]["width"] == 512
    assert ref["model"]["backbone"] == "block8"  # 8 层、8 头、联合块因果注意力
    assert ref["model"]["group_size"] == 8
    assert ref["model"]["event_token"] is True
    assert ref["pretrain"]["objective"] == "events"  # V1 + 0.5V2 + E1 + 0.5MCM
    assert ref["pretrain"]["mask_ratio"] == 0.15
    assert ref["pretrain"]["epochs"] == 10
    assert ref["pretrain"]["lr"] == 1e-4
    assert ref["pretrain"]["batch_size"] == 2048
    assert ref["pretrain"]["scheduler"] == "warmup_hold_decay"
    assert ref["finetune"]["epochs"] == 10
    assert ref["finetune"]["lr"] == 3e-5
    assert ref["finetune"]["batch_size"] == 1024
    assert ref["finetune"]["freeze_epochs"] == 1
    assert ref["finetune"]["history_aux"] == 0.1
    assert ref["finetune"]["scheduler"] == "warmup_hold_decay"
    assert ref["finetune"]["aux_objective"] == "both"
    assert ref["finetune"]["aux_init"] == "inherit"

    # 核对全部反向消融、P1-2 四臂辅助与 P1-3 强对照均通过编译与隔离能力预检。
    required_cases = [
        "full-reference",
        "reverse-width", "reverse-depth", "reverse-group-semantic", "reverse-group-16",
        "reverse-event-token", "reverse-event-prediction", "reverse-mcm",
        "aux-b-value", "aux-c-events", "aux-d-both", "aux-d-vs-b", "aux-d-vs-c",
        "aux-init-both", "aux-init-events", "aux-init-value",
        "strong-b-256-block-g0", "strong-b-256-block-g8", "strong-b-full-reference",
    ]
    for name in required_cases:
        assert name in cases
        pair, nodes = research.design(cases[name])
        check_capabilities([(node["task"], research.placeholder(pair[k])) for k, node in nodes.items()],
                           cases[name]["search"])

    # 验证 events_no_reconstruction 只移除 MCM，保留 V1 + 0.5V2 + E1。
    no_mcm = _aligned_p12(pretrain_objective="events_no_reconstruction", aux_objective="both")
    flow, model, batch = net(no_mcm)
    batch.present[-1] = 1
    model.train()
    step = flow.spec.pretrain_step(model, batch, flow.context(Stage.PRETRAIN))
    totals = HistoryTotals()
    totals.add(step.terms)
    summary = totals.summary()
    assert summary["counts"]["C"] == 0 and summary["counts"]["events"] > 0 and summary["counts"]["V1"] > 0
    assert "C" not in flow.signals([summary])["required"] and "events" in flow.signals([summary])["required"]

    # 资源预检：512×8 每 8 列完整方案在 micro_batch=4 下满足 32GiB/64GiB 单卡 90% 显存预估。
    pre = preflight_reference(full_reference_recipe(doc, micro=4))
    assert pre["fits_90pct"]["32GiB"] and pre["fits_90pct"]["64GiB"]
    assert pre["pretrain"]["logical_batch"] == 2048 and pre["finetune"]["logical_batch"] == 1024

    # 编译子集到外部目录并核验 index.json 含独立路径、预检与六臂映射。
    out = tmp_path / "compiled"
    compile_set(ROOT, doc, out, doc["seeds"], 4, selected=["full-reference", "reverse-mcm", "aux-c-events", "strong-b-full-reference"])
    idx = schema.read(out / "index.json")
    assert "full-reference" in idx["independent_tracks"]
    assert idx["tracked_contrasts"] == ["D-C", "E-D", "E-B", "E-A", "E-F"]
    assert idx["preflight"]["fits_90pct"]["32GiB"] is True


def test_full_reference_independent_path_protected_from_local_failures():
    """验证局部 256 维单因素实验失败（pivot）不会自动淘汰完整参考方案，且 RSI 可在其上优化与重组。"""
    doc = schema.read(ROOT / "recipes/research_next_group_size_lr3e-4.json")["study"]
    cases = dict(designs(doc, doc["seeds"]))
    local_fail_1 = observed(cases["group-256-block-8"], False)
    local_fail_2 = observed(cases["token"], False)
    local_fail_3 = observed(cases["events"], False)
    assert all(r["primary"]["action"] == "pivot" for r in (local_fail_1, local_fail_2, local_fail_3))

    full_study = cases["full-reference"]
    space = inquiry.extend(ROOT, full_study, [], history=[local_fail_1, local_fail_2, local_fail_3])
    assert "finetune.aux_objective" in space["search"] or "finetune.aux_init" in space["search"] or len(space["search"]) > 1
    proposals = strategies.propose(ROOT, space, [local_fail_1, local_fail_2, local_fail_3],
                                   parent=full_study, limit=8)
    assert proposals, "完整参考路径因无关局部实验失败而被错误清空"
    # RSI 在参考路径上仍可保留 history_aux=0.1 并生成参数优化、反向消融及多因素重组。
    assert any(p["recipe"]["model"]["width"] == 512 and p["recipe"]["finetune"]["history_aux"] == 0.1
               for p in proposals)


# ---------------------------------------------------------------- P1-3 测试与反例


def test_strong_control_b_search_disjoint_verification_and_six_arm_contrasts():
    """验证 B 臂起点、搜索空间、独立种子复验防挑优、双预算对比、五项差值与防夸大护栏。"""
    doc = schema.read(ROOT / "recipes/research_next_group_size_lr3e-4.json")["study"]
    full_ref = full_reference_recipe(doc, micro=4)
    arch = strong_control.architecture_identity(full_ref["model"])

    starter = strong_control.starter_recipe(full_ref)
    assert starter["pretrain"] == {"enabled": False}
    assert starter["finetune"]["epochs"] == 10
    assert starter["finetune"]["lr"] == 0.002
    assert starter["finetune"]["freeze_epochs"] == 0
    assert starter["finetune"]["history_aux"] == 0.0
    assert starter["finetune"]["initialization"] == "random"
    parse_recipe(starter, path=None, tasks=("drop_50",))

    cands = strong_control.search_candidates(full_ref)
    lrs = {c["recipe"]["finetune"]["lr"] for c in cands}
    assert {0.002, 0.001, 0.0003, 0.0001, 0.00003} <= lrs
    assert any(c["budget_tag"] == "equal_supervision" for c in cands)
    assert any(c["budget_tag"] == "equal_total_compute" for c in cands)
    for c in cands:
        parse_recipe(c["recipe"], path=None, tasks=("drop_50",))

    # 独立选参种子 vs 互不重叠的复验种子。
    names = [c["name"] for c in cands[:3]]
    sel_scores = {
        names[0]: {101: 0.72, 102: 0.73, 103: 0.725},
        names[1]: {101: 0.74, 102: 0.745, 103: 0.742},
        names[2]: {101: 0.71, 102: 0.715, 103: 0.712},
    }
    picked = strong_control.select_candidate(sel_scores, candidates=names, selection_seeds=[101, 102, 103])
    assert picked["selected"] == names[1]
    chosen_sha = cands[1]["recipe_sha256"]
    verify_rows = {
        s: dict(val_auc=0.738 + 0.001 * i, val_ap=0.39 + 0.001 * i,
                architecture_sha256=arch["sha256"], recipe_sha256=chosen_sha,
                supervised_steps=100, seconds=12.0)
        for i, s in enumerate((201, 202, 203))
    }
    verified = strong_control.verify_selection(
        picked, verify_rows, verification_seeds=[201, 202, 203],
        expected_arch_sha256=arch["sha256"], expected_recipe_sha256=chosen_sha,
    )
    assert verified["verified"] is True

    # 反例 1：选参与复验种子重叠 -> 拒绝（防事后选优）
    with pytest.raises(schema.Blocked, match="重叠"):
        strong_control.verify_selection(
            picked, {**verify_rows, 103: verify_rows[201]}, verification_seeds=[103, 201, 202],
            expected_arch_sha256=arch["sha256"], expected_recipe_sha256=chosen_sha,
        )
    # 反例 2：不同架构借用 B 臂 -> 拒绝
    with pytest.raises(schema.Blocked, match="架构"):
        strong_control.verify_selection(
            picked, verify_rows, verification_seeds=[201, 202, 203],
            expected_arch_sha256="0" * 64, expected_recipe_sha256=chosen_sha,
        )
    # 反例 3：复验时偷换配方 -> 拒绝
    with pytest.raises(schema.Blocked, match="配方"):
        strong_control.verify_selection(
            picked, verify_rows, verification_seeds=[201, 202, 203],
            expected_arch_sha256=arch["sha256"], expected_recipe_sha256="f" * 64,
        )

    # 六臂对照汇总 + 双预算 + 防仅凭全冻结 C 臂宣称突破护栏。
    seeds = [201, 202, 203]
    def mk(auc, ap, pre=0, sup=100):
        return {s: dict(val_auc=auc + 0.001 * i, val_ap=ap + 0.001 * i,
                        pretrain_steps=pre, supervised_steps=sup,
                        architecture_sha256=arch["sha256"]) for i, s in enumerate(seeds)}

    # 场景 1：仅赢全冻结 C 臂（D-C = +0.03, E-C = +0.035），但未赢强监督 B 臂（E-B = -0.005） -> 禁止宣称突破！
    report_overstated = strong_control.six_arm_report(
        task="drop_50", seeds=seeds, architecture=arch,
        arms=dict(A=mk(0.740, 0.39), B=mk(0.745, 0.40, 0, 100), C=mk(0.705, 0.35, 0, 20),
                  D=mk(0.735, 0.38, 100, 100), E=mk(0.740, 0.395, 100, 100), F=mk(0.750, 0.41)),
        arm_b_total=mk(0.748, 0.405, 0, 200), b_verified=True,
        arm_c_meta=dict(epochs=2, freeze_epochs=2),
    )
    assert set(report_overstated["contrasts"]) == {"D-C", "E-D", "E-B", "E-A", "E-F"}
    assert report_overstated["contrasts"]["D-C"]["val_auc"]["mean"] == pytest.approx(0.03)
    assert report_overstated["contrasts"]["E-D"]["val_auc"]["mean"] == pytest.approx(0.005)
    assert report_overstated["contrasts"]["E-B"]["val_auc"]["mean"] == pytest.approx(-0.005)
    assert report_overstated["budget_comparisons"]["equal_total_compute"]["contrast"]["val_auc"]["mean"] == pytest.approx(-0.008)
    assert report_overstated["guard"]["pretraining_breakthrough_claimable"] is False
    assert report_overstated["guard"]["c_frozen"] is True

    # 场景 2：同时稳定超过等监督 B 与等总计算预算 B_total 且独立复验通过 -> 允许标记突破线索。
    report_real = strong_control.six_arm_report(
        task="drop_50", seeds=seeds, architecture=arch,
        arms=dict(A=mk(0.740, 0.39), B=mk(0.745, 0.40, 0, 100), C=mk(0.730, 0.38, 0, 100),
                  D=mk(0.748, 0.402, 100, 100), E=mk(0.755, 0.410, 100, 100), F=mk(0.750, 0.405)),
        arm_b_total=mk(0.749, 0.403, 0, 200), b_verified=True,
        arm_c_meta=dict(epochs=10, freeze_epochs=1),
    )
    assert report_real["guard"]["pretraining_breakthrough_claimable"] is True
    assert report_real["contrasts"]["E-F"]["val_auc"]["mean"] == pytest.approx(0.005)


def test_real_execution_six_arms_and_b_arm_on_synthetic_panel(tmp_path):
    """端到端实跑六臂（A 主力、B 充分监督强对照、C 匹配随机、D 纯预训练、E 预训练+事件双辅助、F 同输入强树）。"""
    pytest.importorskip("lightgbm")
    import predict
    import train

    export_dir = tmp_path / "data"
    transfer_export.project([example()], dict(candidate(15), dataset="yambda_5b"),
                            dict(name="item_context", max_period=11, sha256="1" * 64), export_dir)
    view = export_dir / "views/W11/drop_50"

    base_e = _aligned_p12(aux_objective="both", aux_init="inherit", micro_batch=4)
    base_e["model"].update(group_size=32, backbone="block4")
    base_e["pretrain"].update(epochs=1, batch_size=8, lr=1e-4, scheduler="warmup_hold_decay")
    base_e["finetune"].update(epochs=2, batch_size=8, lr=3e-5, freeze_epochs=1,
                              history_aux=0.1, scheduler="warmup_hold_decay")
    arch = strong_control.architecture_identity(base_e["model"])

    # B 臂：真实执行的充分监督随机初始化（起点 lr=0.002、无冻结、无辅助），含等总预算 4 轮对照。
    arm_b_sup = strong_control.starter_recipe(base_e, epochs=2, lr=0.002, batch_size=8)
    arm_b_tot = strong_control.starter_recipe(base_e, epochs=3, lr=0.002, batch_size=8)
    arm_c = deepcopy(base_e)
    arm_c["pretrain"] = {"enabled": False}
    arm_c["finetune"].update(initialization="random", history_aux=0.0, aux_objective="none", aux_init="reinit")
    arm_d = deepcopy(base_e)
    arm_d["finetune"].update(history_aux=0.0, aux_objective="none", aux_init="reinit")
    arm_a = schema.read(ROOT / "recipes/joint_E.json")
    arm_a["train"].update(joint=False, epochs=2, batch_size=8)
    arm_f = schema.read(ROOT / "recipes/baseline/gbdt/tree_qualified.json")
    arm_f["joint"] = False

    recipes = dict(A=arm_a, B=arm_b_sup, B_total=arm_b_tot, C=arm_c, D=arm_d, E=base_e, F=arm_f)
    results = {}
    for arm_name, rec in recipes.items():
        rpath = tmp_path / f"rec_{arm_name}.json"
        out = tmp_path / f"out_{arm_name}"
        schema.save(rpath, rec)
        assert train.main(["--panel", str(view / "train"), "--task", "drop_50", "--seed", "17",
                           "--recipe", str(rpath), "--out", str(out), "--quiet"]) == 0
        rep = schema.read(out / "train_report.json")
        if arm_name != "F":
            assert predict.main(["--panel", str(view / "inference"), "--task", "drop_50", "--batch-size", "8",
                                 "--model", str(out), "--out", str(tmp_path / f"pred_{arm_name}"), "--quiet"]) == 0
        pre_steps = sum(e["updates"] for e in rep["pretraining"]["epochs"]) if "pretraining" in rep else 0
        sup_steps = (sum(e.get("observed_steps", 1) for e in rep["epochs"])
                     if "epochs" in rep else None)
        row = dict(
            val_auc=rep["metrics"]["val_auc"],
            val_ap=rep["metrics"]["val_ap"],
            pretrain_steps=pre_steps,
            supervised_steps=sup_steps,
            seconds=rep["timing"]["total_seconds"],
        )
        if arm_name in ("B", "B_total", "C", "D", "E"):
            row["architecture_sha256"] = arch["sha256"]
        results[arm_name] = {17: row}
        if arm_name == "E":
            assert rep["epochs"][1]["next_stage"]["auxiliary"]["counts"]["events"] > 0
            assert rep["epochs"][1]["next_stage"]["auxiliary"]["counts"]["V1"] > 0

    summary = strong_control.six_arm_report(
        task="drop_50", seeds=[17], architecture=arch,
        arms={k: results[k] for k in ("A", "B", "C", "D", "E", "F")},
        arm_b_total=results["B_total"], b_verified=False,
        arm_c_meta=dict(epochs=2, freeze_epochs=1),
    )
    assert summary["present_arms"] == ["A", "B", "C", "D", "E", "F"]
    assert all(summary["contrasts"][k] is not None for k in ("D-C", "E-D", "E-B", "E-A", "E-F"))
    assert summary["budget_comparisons"]["equal_supervision"]["contrast"] is not None
    assert summary["budget_comparisons"]["equal_total_compute"]["contrast"] is not None
    assert summary["guard"]["pretraining_breakthrough_claimable"] is False  # 未独立复验
