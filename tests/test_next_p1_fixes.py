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

    # 编译子集到外部目录并核验 index.json 含动态解析的多任务 B/B_total 映射（三任务下 B_total 须指向 random9，绝非 random3）。
    out = tmp_path / "compiled"
    compile_set(ROOT, doc, out, doc["seeds"], 4, selected=["full-reference", "reverse-mcm", "aux-c-events", "strong-b-full-reference"])
    idx = schema.read(out / "index.json")
    assert "full-reference" in idx["independent_tracks"]
    assert idx["tracked_contrasts"] == ["D-C", "E-D", "E-B", "E-A", "E-F"]
    assert idx["preflight"]["fits_90pct"]["32GiB"] is True
    assert idx["stages"]["B"] == "strong-b-full-reference/random0-drop_50"
    assert idx["stages"]["B_total"] == "strong-b-full-reference/random9-drop_50"
    assert idx["stages_by_task"]["drop_75"]["B"] == "strong-b-full-reference/random1-drop_75"
    assert idx["stages_by_task"]["drop_75"]["B_total"] == "strong-b-full-reference/random10-drop_75"
    assert idx["stages_by_task"]["drop_days_50"]["B"] == "strong-b-full-reference/random2-drop_days_50"
    assert idx["stages_by_task"]["drop_days_50"]["B_total"] == "strong-b-full-reference/random11-drop_days_50"
    # 核对动态映射到的配方确实分别是 10 轮与 20 轮，而不是 random3（10 轮 lr=3e-4）。
    sb_pair, _ = research.design(cases["strong-b-full-reference"])
    assert sb_pair["random3-drop_50"]["finetune"]["epochs"] == 10
    assert sb_pair["random9-drop_50"]["finetune"]["epochs"] == 20
    assert schema.digest(sb_pair["random9-drop_50"]) == idx["stages"]["B_total_recipe_sha256"]


def test_p1_1_dynamic_b_arm_matching_reordered_tasks_variants_and_counterexamples():
    """P1-1：验证任务数/顺序/候选顺序变化时动态匹配准确，缺失、歧义或错配架构一律拒绝。"""
    doc = schema.read(ROOT / "recipes/research_next_group_size_lr3e-4.json")["study"]
    full_ref = full_reference_recipe(doc, micro=4)
    sup_rec = strong_control.starter_recipe(full_ref, epochs=10, lr=0.002)
    tot_rec = strong_control.starter_recipe(full_ref, epochs=20, lr=0.002)

    # 1. 重排任务顺序、减少为双任务，并把 variants 倒序排列（20 轮变体排到最前）-> 仍准确按配方摘要匹配。
    reordered = deepcopy(doc)
    reordered["data"] = dict(doc["data"], tasks=["drop_days_50", "drop_50"])
    reordered["feedback"] = dict(doc["feedback"], rule=dict(doc["feedback"]["rule"], tasks=["drop_days_50", "drop_50"]))
    reordered = research.register(reordered)
    cases_2t = dict(designs(reordered, reordered["seeds"]))
    sb_2t = deepcopy(cases_2t["strong-b-full-reference"])
    sb_2t["variants"] = list(reversed(sb_2t["variants"]))
    sb_2t = research.register(sb_2t, sb_2t["variants"])
    resolved = strong_control.resolve_study_b_arms(
        sb_2t, base_recipe=full_ref, equal_supervision_recipe=sup_rec,
        equal_total_recipe=tot_rec, study_name="strong-b-2t",
    )
    pair_2t, _ = research.design(sb_2t)
    for t in ("drop_days_50", "drop_50"):
        sup_arm = resolved["by_task"][t]["equal_supervision"]["arm"]
        tot_arm = resolved["by_task"][t]["equal_total_compute"]["arm"]
        assert pair_2t[sup_arm]["finetune"]["epochs"] == 10
        assert pair_2t[tot_arm]["finetune"]["epochs"] == 20
        assert schema.digest(pair_2t[sup_arm]) == schema.digest(sup_rec)
        assert schema.digest(pair_2t[tot_arm]) == schema.digest(tot_rec)

    # 2. 单任务 + 额外候选 -> 仍精确匹配，不依赖硬编码编号。
    single = deepcopy(doc)
    single["data"] = dict(doc["data"], tasks=["drop_50"])
    single["feedback"] = dict(doc["feedback"], rule=dict(doc["feedback"]["rule"], tasks=["drop_50"]))
    single = research.register(single, cards=12)
    sb_1t = dict(designs(single, single["seeds"]))["strong-b-full-reference"]
    extra_patch = dict(sb_1t["variants"][0]["finetune"], lr=0.001, epochs=15)
    sb_1t = research.register(sb_1t, [dict(task="drop_50", finetune=extra_patch), *sb_1t["variants"]])
    res_1t = strong_control.resolve_study_b_arms(
        sb_1t, base_recipe=full_ref, equal_supervision_recipe=sup_rec, equal_total_recipe=tot_rec,
    )
    assert res_1t["by_task"]["drop_50"]["equal_supervision"]["arm"] == "random1-drop_50"
    assert res_1t["by_task"]["drop_50"]["equal_total_compute"]["arm"] == "random4-drop_50"

    # 反例 1：缺失对应预算候选（删除 20 轮变体）-> 拒绝生成比较。
    sb_missing = deepcopy(cases_2t["strong-b-full-reference"])
    sb_missing["variants"] = [v for v in sb_missing["variants"] if v["finetune"]["epochs"] != 20]
    sb_missing = research.register(sb_missing, sb_missing["variants"])
    with pytest.raises(schema.Blocked, match="缺失"):
        strong_control.resolve_study_b_arms(
            sb_missing, base_recipe=full_ref, equal_supervision_recipe=sup_rec, equal_total_recipe=tot_rec,
        )

    # 反例 2：两个预算传同一配方（歧义）-> 拒绝。
    with pytest.raises(schema.Blocked, match="歧义"):
        strong_control.resolve_study_b_arms(
            sb_2t, base_recipe=full_ref, equal_supervision_recipe=sup_rec, equal_total_recipe=sup_rec,
        )

    # 反例 3：pair 中存在同任务同配方的重复随机臂（歧义）-> resolve_arm 拒绝。
    dup_pair = dict(pair_2t)
    dup_nodes = dict(research.design(sb_2t)[1])
    sup_arm_name = resolved["by_task"]["drop_50"]["equal_supervision"]["arm"]
    dup_pair["random99-drop_50"] = deepcopy(dup_pair[sup_arm_name])
    dup_nodes["random99-drop_50"] = dict(task="drop_50", arm="random99", parent=None)
    with pytest.raises(schema.Blocked, match="歧义"):
        strong_control.resolve_arm(
            dup_pair, dup_nodes, task="drop_50",
            architecture_sha256=strong_control.architecture_identity(full_ref["model"])["sha256"],
            recipe_sha256=schema.digest(sup_rec), budget_tag="equal_supervision",
        )

    # 反例 4：错配架构 -> 拒绝。
    wrong_arch_rec = deepcopy(sup_rec)
    wrong_arch_rec["model"]["width"] = 256
    with pytest.raises(schema.Blocked, match="架构"):
        strong_control.resolve_study_b_arms(
            sb_2t, base_recipe=full_ref, equal_supervision_recipe=wrong_arch_rec, equal_total_recipe=tot_rec,
        )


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


# ---------------------------------------------------------------- P1-2 / P1-3 强对照、预算核验与证据链测试


def _mk_receipt_row(seed, *, val_auc, val_ap, arch_sha, recipe,
                    task="drop_50", anchor=15, scope="1" * 64,
                    device="npu:910b", origin_device="npu:910b", phase="random",
                    users=4096, pre_steps=0, chain_updates=None,
                    card_hours=0.20, chain_hours=None, pretrain_card_hours=None,
                    pretrain_job=None, shared_pretrain_tasks=0,
                    source="a" * 64, inputs="b" * 64, env="ascend-ext", evidence="c" * 64,
                    tag="row"):
    ft, recipe_sha = recipe["finetune"], schema.digest(recipe)
    sup_steps = strong_control.expected_updates(users, ft["batch_size"], ft["epochs"])
    return dict(
        seed=seed, task=task, anchor=anchor, scope=scope,
        val_auc=val_auc, val_ap=val_ap, users=users,
        training=schema.digest(["train", anchor, seed]),
        population=schema.digest(["pop", anchor, seed]),
        validation=schema.digest(["val", anchor, seed]),
        device=device, origin_device=origin_device, phase=phase,
        pretrain_job=pretrain_job, shared_pretrain_tasks=shared_pretrain_tasks,
        pretrain_updates=pre_steps, finetune_updates=sup_steps, supervised_steps=sup_steps,
        finetune_epochs=ft["epochs"], finetune_batch=ft["batch_size"],
        chain_updates=chain_updates if chain_updates is not None else (pre_steps + sup_steps),
        card_hours=card_hours, chain_hours=chain_hours, pretrain_card_hours=pretrain_card_hours,
        seconds=card_hours * 3600.0,
        receipt=schema.digest(["receipt", tag, task, anchor, seed, recipe_sha, val_auc]),
        job=schema.digest(["job", tag, task, anchor, seed, recipe_sha, val_auc]),
        source=source, inputs=inputs, evidence=evidence, env=env,
        architecture_sha256=arch_sha, recipe_sha256=recipe_sha,
    )


def _build_verified_b(full_ref, *, budget_tag, sel_seeds, ver_seeds, ver_aucs, ver_aps,
                      card_hours=0.20, device="npu:910b", anchor=15,
                      scope="1" * 64, task="drop_50"):
    arch = strong_control.architecture_identity(full_ref["model"])
    cands = [c for c in strong_control.search_candidates(full_ref) if c["budget_tag"] == budget_tag][:3]
    names = [c["name"] for c in cands]
    cand_recipes = {c["name"]: c["recipe"] for c in cands}
    cand_rows = {}
    for idx, c in enumerate(cands):
        base_auc = 0.745 if idx == 1 else (0.72 if idx == 0 else 0.71)
        cand_rows[c["name"]] = {
            s: _mk_receipt_row(
                s, val_auc=base_auc + 0.001 * i, val_ap=0.39 + 0.001 * i,
                arch_sha=arch["sha256"], recipe=c["recipe"],
                task=task, anchor=anchor, scope=scope, device=device,
                card_hours=card_hours, tag=f"sel_{budget_tag}_{c['name']}",
            )
            for i, s in enumerate(sel_seeds)
        }
    selection = strong_control.select_candidate(
        cand_rows, candidate_recipes=cand_recipes, candidates=names,
        selection_seeds=sel_seeds, budget_tag=budget_tag, expected_architecture=arch,
    )
    ver_rows = {
        s: _mk_receipt_row(
            s, val_auc=ver_aucs[i], val_ap=ver_aps[i],
            arch_sha=arch["sha256"], recipe=selection["selected_recipe"],
            task=task, anchor=anchor, scope=scope, device=device,
            card_hours=card_hours, tag=f"ver_{budget_tag}",
        )
        for i, s in enumerate(ver_seeds)
    }
    verification = strong_control.verify_selection(selection, ver_rows, verification_seeds=ver_seeds)
    return selection, verification, ver_rows


def test_p1_2_real_budget_verification_and_counterexamples():
    """P1-2：复用 levels.match 核验等监督与等总计算预算（含共享预训练口径、跨设备、缺失与不匹配反例）。"""
    doc = schema.read(ROOT / "recipes/research_next_group_size_lr3e-4.json")["study"]
    full_ref = full_reference_recipe(doc, micro=4)
    arch = strong_control.architecture_identity(full_ref["model"])
    seeds = [201, 202, 203]

    _, b_sup_ver, b_sup_rows = _build_verified_b(
        full_ref, budget_tag="equal_supervision", sel_seeds=[101, 102, 103], ver_seeds=seeds,
        ver_aucs=[0.740, 0.741, 0.742], ver_aps=[0.390, 0.391, 0.392],
        card_hours=0.20,
    )
    _, b_tot_ver, b_tot_rows = _build_verified_b(
        full_ref, budget_tag="equal_total_compute", sel_seeds=[101, 102, 103], ver_seeds=seeds,
        ver_aucs=[0.744, 0.745, 0.746], ver_aps=[0.395, 0.396, 0.397],
        card_hours=0.40,
    )

    # 1. 正常通过：joint 全链成本（E: 100 预训练 + 40 微调, 0.40 卡时）匹配 B_sup (同为 10 轮样本遍数) 与 B_total (0.40 卡时)。
    e_joint = {
        s: _mk_receipt_row(
            s, val_auc=0.755 + 0.001 * i, val_ap=0.410 + 0.001 * i,
            arch_sha=arch["sha256"], recipe=full_ref, phase="joint",
            pre_steps=100, card_hours=0.40, chain_hours=0.40, tag="E_joint",
        )
        for i, s in enumerate(seeds)
    }
    rep_ok = strong_control.six_arm_report(
        task="drop_50", seeds=seeds, architecture=arch,
        arms=dict(E=e_joint), b_verification=b_sup_ver, b_total_verification=b_tot_ver,
    )
    sup_blk = rep_ok["budget_comparisons"]["equal_supervision"]
    assert sup_blk["matched"] is True and sup_blk["tolerance"]["axis"] == "supervised_samples"
    # E 沿用 1024 批量，B 用 32。样本遍数相同即可配对，更新次数如实分列。
    check = sup_blk["per_seed_checks"][201]
    assert check["e_value"] == check["b_value"] == 4096 * 10
    assert (check["e_updates"], check["b_updates"]) == (40, 1280)
    assert rep_ok["budget_comparisons"]["equal_total_compute"]["matched"] is True
    assert rep_ok["contrasts"]["E-B"]["val_auc"]["mean"] == pytest.approx(0.015)
    assert rep_ok["budget_comparisons"]["equal_total_compute"]["contrast"]["val_auc"]["mean"] == pytest.approx(0.011)
    assert rep_ok["guard"]["pretraining_breakthrough_claimable"] is True

    # 2. 正常通过：reuse 共享预训练完整依赖链（full_chain: 0.20 微调 + 0.20 独立预训练 = 0.40 卡时）。
    e_reuse = {
        s: _mk_receipt_row(
            s, val_auc=0.755 + 0.001 * i, val_ap=0.410 + 0.001 * i,
            arch_sha=arch["sha256"], recipe=full_ref, phase="reuse",
            pretrain_job=schema.digest(["pre", s]), shared_pretrain_tasks=3,
            pre_steps=0, chain_updates=200,
            card_hours=0.20, chain_hours=0.40, pretrain_card_hours=0.20, tag="E_reuse",
        )
        for i, s in enumerate(seeds)
    }
    rep_reuse = strong_control.six_arm_report(
        task="drop_50", seeds=seeds, architecture=arch,
        arms=dict(E=e_reuse), b_verification=b_sup_ver, b_total_verification=b_tot_ver,
    )
    assert rep_reuse["budget_comparisons"]["equal_total_compute"]["matched"] is True
    assert rep_reuse["budget_comparisons"]["equal_total_compute"]["cost_accounting"][201]["pretrain_included"] is True
    assert rep_reuse["guard"]["pretraining_breakthrough_claimable"] is True

    # 3. 预登记共享预训练摊销口径（amortized: 3 任务均摊 0.60 预训练 -> 0.20 + 0.20 = 0.40 卡时）。
    e_amort = deepcopy(e_reuse)
    for s in seeds:
        e_amort[s].update(pretrain_card_hours=0.60, chain_hours=0.80, shared_pretrain_tasks=3)
    amort_policy = strong_control.budget_policy(shared_pretrain_mode="amortized")
    rep_amort = strong_control.six_arm_report(
        task="drop_50", seeds=seeds, architecture=arch,
        arms=dict(E=e_amort), b_verification=b_sup_ver, b_total_verification=b_tot_ver,
        policy=amort_policy,
    )
    assert rep_amort["budget_comparisons"]["equal_total_compute"]["matched"] is True
    assert rep_amort["budget_comparisons"]["equal_total_compute"]["cost_accounting"][201]["mode"] == "amortized"

    # 反例 1：等总计算卡时不匹配（E=0.60 vs B_total=0.40，超出 10% 容差）-> 保留 raw_metrics，禁止收益结论与突破标志。
    e_heavy = deepcopy(e_joint)
    for s in seeds:
        e_heavy[s].update(card_hours=0.60, chain_hours=0.60)
    rep_heavy = strong_control.six_arm_report(
        task="drop_50", seeds=seeds, architecture=arch,
        arms=dict(E=e_heavy), b_verification=b_sup_ver, b_total_verification=b_tot_ver,
    )
    tot_blk = rep_heavy["budget_comparisons"]["equal_total_compute"]
    assert tot_blk["matched"] is False and tot_blk["status"] == "budget_mismatch"
    assert tot_blk["raw_metrics"]["val_auc"]["mean"] == pytest.approx(0.011)
    assert tot_blk["contrast"] is None
    assert rep_heavy["guard"]["pretraining_breakthrough_claimable"] is False

    # 反例 2：等监督样本遍数不匹配（E=15 轮 vs B_sup=10 轮）-> 保留 raw_metrics，禁止 E-B 结论与突破标志。
    e_more_steps = deepcopy(e_joint)
    for s in seeds:
        e_more_steps[s].update(finetune_updates=60, supervised_steps=60, finetune_epochs=15)
    rep_steps = strong_control.six_arm_report(
        task="drop_50", seeds=seeds, architecture=arch,
        arms=dict(E=e_more_steps), b_verification=b_sup_ver, b_total_verification=b_tot_ver,
    )
    assert rep_steps["budget_comparisons"]["equal_supervision"]["matched"] is False
    assert rep_steps["budget_comparisons"]["equal_supervision"]["raw_metrics"] is not None
    assert rep_steps["budget_comparisons"]["equal_supervision"]["status"] == "budget_mismatch"
    assert rep_steps["contrasts"]["E-B"] is None
    assert rep_steps["guard"]["pretraining_breakthrough_claimable"] is False

    # 反例 2b：回执更新次数与登记的轮数、批量不符 -> 样本遍数无法核验，不能凭登记轮数放行。
    e_forged = deepcopy(e_joint)
    for s in seeds:
        e_forged[s].update(finetune_updates=20, supervised_steps=20)
    rep_forged = strong_control.six_arm_report(
        task="drop_50", seeds=seeds, architecture=arch,
        arms=dict(E=e_forged), b_verification=b_sup_ver, b_total_verification=b_tot_ver,
    )
    assert rep_forged["budget_comparisons"]["equal_supervision"]["status"] == "insufficient_evidence"
    assert rep_forged["contrasts"]["E-B"] is None

    # 反例 3：共享预训练遗漏依赖链成本（reuse 但 chain_hours == card_hours，未计预训练卡时）-> 拒绝等总算力结论。
    e_omitted = deepcopy(e_reuse)
    for s in seeds:
        e_omitted[s].update(pretrain_card_hours=None, chain_hours=0.20)
    rep_omitted = strong_control.six_arm_report(
        task="drop_50", seeds=seeds, architecture=arch,
        arms=dict(E=e_omitted), b_verification=b_sup_ver, b_total_verification=b_tot_ver,
    )
    assert rep_omitted["budget_comparisons"]["equal_total_compute"]["matched"] is False
    assert rep_omitted["budget_comparisons"]["equal_total_compute"]["contrast"] is None
    assert rep_omitted["guard"]["pretraining_breakthrough_claimable"] is False

    # 反例 4：重复计量预训练成本（joint 阶段 chain_hours > card_hours）-> 拒绝。
    e_double = deepcopy(e_joint)
    for s in seeds:
        e_double[s].update(chain_hours=0.80)
    rep_double = strong_control.six_arm_report(
        task="drop_50", seeds=seeds, architecture=arch,
        arms=dict(E=e_double), b_verification=b_sup_ver, b_total_verification=b_tot_ver,
    )
    assert rep_double["budget_comparisons"]["equal_total_compute"]["matched"] is False
    assert rep_double["guard"]["pretraining_breakthrough_claimable"] is False

    # 反例 5：跨设备对照（E 在 npu:910a，B 在 npu:910b）-> 保留原始指标但拒绝等预算结论与突破标志。
    e_xdev = deepcopy(e_joint)
    for s in seeds:
        e_xdev[s].update(device="npu:910a", origin_device="npu:910a")
    rep_xdev = strong_control.six_arm_report(
        task="drop_50", seeds=seeds, architecture=arch,
        arms=dict(E=e_xdev), b_verification=b_sup_ver, b_total_verification=b_tot_ver,
    )
    assert rep_xdev["budget_comparisons"]["equal_supervision"]["matched"] is False
    assert rep_xdev["budget_comparisons"]["equal_total_compute"]["matched"] is False
    assert rep_xdev["budget_comparisons"]["equal_supervision"]["raw_metrics"] is not None
    assert rep_xdev["contrasts"]["E-B"] is None
    assert rep_xdev["guard"]["pretraining_breakthrough_claimable"] is False

    # 反例 6：缺失实际卡时回执 -> 证据不足，保留原始指标但禁止结论与突破。
    e_missing_ch = deepcopy(e_joint)
    for s in seeds:
        e_missing_ch[s]["card_hours"] = None
    rep_miss = strong_control.six_arm_report(
        task="drop_50", seeds=seeds, architecture=arch,
        arms=dict(E=e_missing_ch), b_verification=b_sup_ver, b_total_verification=b_tot_ver,
    )
    assert rep_miss["budget_comparisons"]["equal_supervision"]["status"] == "insufficient_evidence"
    assert rep_miss["contrasts"]["E-B"] is None
    assert rep_miss["guard"]["pretraining_breakthrough_claimable"] is False

    # 反例 7：预登记容差超过契约上限 0.1 -> levels.match 直接拒绝。
    with pytest.raises(schema.Blocked, match="容差"):
        strong_control.budget_policy(equal_total_tolerance=0.25)


def test_strong_b_needs_enough_updates():
    """04 §4：完整参考方案的 1024 批量只给监督训练约 40 次更新，不能充当充分训练的 B 臂。"""
    doc = schema.read(ROOT / "recipes/research_next_group_size_lr3e-4.json")["study"]
    full_ref = full_reference_recipe(doc, micro=4)
    assert full_ref["finetune"]["batch_size"] == 1024
    users = 3264  # 第 61 批 W15 每轮监督用户上限
    cases = dict(designs(doc, doc["seeds"]))

    def updates(name):
        pair, _ = research.design(cases[name])
        return [strong_control.expected_updates(users, r["finetune"]["batch_size"], r["finetune"]["epochs"])
                for arm, r in pair.items() if arm.startswith("random") and not arm.startswith("random-")]

    assert set(updates("strong-b-full-reference")) == {1020, 2040}
    # 256 宽结构原本就是 32，不额外登记批量，研究摘要不变。
    assert set(updates("strong-b-256-block-g0")) == {1020, 1530}
    assert all("batch_size" not in v["finetune"] for v in cases["strong-b-256-block-g0"]["variants"])
    grid = {c["recipe"]["finetune"]["batch_size"] for c in strong_control.search_candidates(full_ref)}
    assert grid == {32, 128, 1024}

    arch = strong_control.architecture_identity(full_ref["model"])
    seeds = [101, 102, 103]

    def select(*sizes):
        # 批量越大分数越高，检查门槛只看是否搜索过充分训练，不替选参作决定。
        recipes = {f"b{n}": strong_control.starter_recipe(full_ref, batch_size=n) for n in sizes}
        rows = {name: {s: _mk_receipt_row(s, val_auc=.7 + rec["finetune"]["batch_size"] / 1e5, val_ap=.4,
                                          arch_sha=arch["sha256"], recipe=rec, users=users, tag=name)
                       for s in seeds} for name, rec in recipes.items()}
        return strong_control.select_candidate(rows, candidate_recipes=recipes, candidates=list(recipes),
                                               selection_seeds=seeds), rows, recipes

    with pytest.raises(schema.Blocked, match="最多只有 40 次更新"):
        select(1024)
    selection, rows, recipes = select(32, 1024)
    assert selection["selected"] == "b1024" and selection["candidate_updates"] == {"b32": 1020, "b1024": 40}
    # 反例：把充分训练的候选从已冻结记录里抹掉，重算摘要后仍被拒绝。
    forged = {k: v for k, v in deepcopy(selection).items() if k != "selection_sha256"}
    forged["candidate_updates"]["b32"] = 40
    forged["selection_sha256"] = schema.digest(forged)
    with pytest.raises(schema.Blocked, match="训练充分"):
        strong_control.verify_selection(forged, {}, verification_seeds=[201])
    # 反例：回执自报的批量与冻结配方不符。
    for row in rows["b32"].values():
        row.update(finetune_batch=64, finetune_updates=510, supervised_steps=510)
    with pytest.raises(schema.Blocked, match="轮数或批量"):
        strong_control.select_candidate(rows, candidate_recipes=recipes, candidates=list(recipes),
                                        selection_seeds=seeds)


def test_p1_3_tamper_evident_verification_counterexamples_and_rsi_integration():
    """P1-3：禁止布尔值声明复验、强绑定全要素反例测试，以及 RSI 自动分析与决策接入验证。"""
    doc = schema.read(ROOT / "recipes/research_next_group_size_lr3e-4.json")["study"]
    full_ref = full_reference_recipe(doc, micro=4)
    arch = strong_control.architecture_identity(full_ref["model"])
    seeds = [201, 202, 203]

    selection, b_sup_ver, b_sup_rows = _build_verified_b(
        full_ref, budget_tag="equal_supervision", sel_seeds=[101, 102, 103], ver_seeds=seeds,
        ver_aucs=[0.740, 0.741, 0.742], ver_aps=[0.390, 0.391, 0.392],
        card_hours=0.20,
    )
    e_joint = {
        s: _mk_receipt_row(
            s, val_auc=0.755 + 0.001 * i, val_ap=0.410 + 0.001 * i,
            arch_sha=arch["sha256"], recipe=full_ref, phase="joint",
            pre_steps=100, card_hours=0.40, chain_hours=0.40, tag="E_joint",
        )
        for i, s in enumerate(seeds)
    }

    # 反例 1：调用方试图传入 b_verified=True -> 接口已移除布尔开关，直接 TypeError。
    with pytest.raises(TypeError):
        strong_control.six_arm_report(
            task="drop_50", seeds=seeds, architecture=arch, arms=dict(E=e_joint), b_verified=True,
        )

    # 反例 2：传入布尔值 True 作为 b_verification -> 拒绝。
    with pytest.raises(schema.Blocked, match="布尔值"):
        strong_control.six_arm_report(
            task="drop_50", seeds=seeds, architecture=arch, arms=dict(E=e_joint), b_verification=True,
        )

    # 反例 3：伪造 {"verified": True} 假证据字典 -> 拒绝。
    with pytest.raises(schema.Blocked, match="伪造|无效"):
        strong_control.six_arm_report(
            task="drop_50", seeds=seeds, architecture=arch, arms=dict(E=e_joint),
            b_verification={"verified": True, "verification_seeds": seeds},
        )

    # 反例 4：篡改复验证据（偷换选中配方或修改读数）-> 摘要重核拒绝。
    tampered = deepcopy(b_sup_ver)
    tampered["selected_recipe_sha256"] = "f" * 64
    with pytest.raises(schema.Blocked, match="篡改"):
        strong_control.six_arm_report(
            task="drop_50", seeds=seeds, architecture=arch, arms=dict(E=e_joint),
            b_verification=tampered,
        )

    # 反例 5：复验阶段替换选中配方 -> verify_selection 直接拒绝。
    swapped_rows = deepcopy(b_sup_rows)
    swapped_rows[201]["recipe_sha256"] = "e" * 64
    with pytest.raises(schema.Blocked, match="替换配方|不一致"):
        strong_control.verify_selection(selection, swapped_rows, verification_seeds=seeds)

    # 反例 6：选参种子与复验种子重叠 -> verify_selection 拒绝。
    overlap_rows = {**b_sup_rows, 103: deepcopy(b_sup_rows[201])}
    with pytest.raises(schema.Blocked, match="重叠"):
        strong_control.verify_selection(selection, overlap_rows, verification_seeds=[103, 201, 202])

    # 反例 7：架构缺失或不匹配 -> 拒绝。
    with pytest.raises(schema.Blocked, match="架构"):
        strong_control.six_arm_report(
            task="drop_50", seeds=seeds, architecture={"label": "missing"}, arms=dict(E=e_joint),
        )
    wrong_arch = strong_control.architecture_identity(dict(full_ref["model"], width=256))
    with pytest.raises(schema.Blocked, match="架构"):
        strong_control.six_arm_report(
            task="drop_50", seeds=seeds, architecture=wrong_arch,
            arms=dict(E={s: dict(r, architecture_sha256=wrong_arch["sha256"]) for s, r in e_joint.items()}),
            b_verification=b_sup_ver,
        )

    # 反例 8：跨窗口借用 B 臂结果（B 臂在 anchor=11，E 臂在 anchor=15）-> 拒绝。
    _, b_w11_ver, _ = _build_verified_b(
        full_ref, budget_tag="equal_supervision", sel_seeds=[101, 102, 103], ver_seeds=seeds,
        ver_aucs=[0.740, 0.741, 0.742], ver_aps=[0.390, 0.391, 0.392],
        card_hours=0.20, anchor=11, scope="9" * 64,
    )
    with pytest.raises(schema.Blocked, match="跨窗口|窗口"):
        strong_control.six_arm_report(
            task="drop_50", seeds=seeds, architecture=arch, arms=dict(E=e_joint),
            b_verification=b_w11_ver,
        )

    # 反例 9：缺少等总计算 B 臂复验证据 -> 标记证据不足，禁止输出 pretraining_breakthrough_claimable=True。
    rep_missing_tot = strong_control.six_arm_report(
        task="drop_50", seeds=seeds, architecture=arch, arms=dict(E=e_joint),
        b_verification=b_sup_ver, b_total_verification=None,
    )
    assert rep_missing_tot["budget_comparisons"]["equal_total_compute"]["status"] == "insufficient_evidence"
    assert "E-B-total" in rep_missing_tot["missing_evidence"]
    assert rep_missing_tot["guard"]["pretraining_breakthrough_claimable"] is False

    # 接入验证：rsi.experience.analyze 与 tools.research_agent.context 自动生成六臂追踪与强对照决策门控。
    cases = dict(designs(doc, doc["seeds"]))
    obs = observed(cases["full-reference"], True)
    assert "six_arm" in obs and "strong_control_decision" in obs
    assert obs["six_arm"]["tracked_contrasts"] == ["D-C", "E-D", "E-B", "E-A", "E-F"]
    assert obs["six_arm"]["tasks"]["drop_50"]["contrasts"]["D-C"] is not None
    assert obs["six_arm"]["tasks"]["drop_50"]["contrasts"]["E-D"] is not None
    assert obs["six_arm"]["tasks"]["drop_50"]["contrasts"]["E-B"] is None
    assert obs["strong_control_decision"]["pretraining_breakthrough_claimable"] is False
    assert obs["strong_control_decision"]["verdict"] == "insufficient_evidence"

    from tools import research_agent
    ctx = research_agent.context(ROOT, cases["full-reference"], [obs])
    assert ctx["six_arm"]["tracked_contrasts"] == ["D-C", "E-D", "E-B", "E-A", "E-F"]
    assert ctx["six_arm"]["pretraining_breakthrough_claimable"] is False
    assert ctx["six_arm"]["decision"]["verdict"] == "insufficient_evidence"


def test_p1_3_end_to_end_automatic_b_closed_loop_through_rsi(tmp_path, monkeypatch):
    """P1-3 完整正向集成测试：真实格式候选回传 → 自动选参冻结 → 安排独立复验 → 独立复验回传 → RSI 自动产出有效 E−B 与决策（全程零手工注入）。"""
    import argparse
    from math import fsum
    from rsi import cycle, experience, handoff
    from tools import research_agent
    from test_research_replication import observation

    doc = schema.read(ROOT / "recipes/research_next_group_size_lr3e-4.json")["study"]
    # 单任务单窗全量参考研究与对应 B 臂候选研究，确保三批真实独立回传共享同窗、同来源、同设备与同逐种子人群。
    single = deepcopy(doc)
    single["data"] = dict(doc["data"], tasks=["drop_50"])
    single["feedback"] = dict(doc["feedback"], rule=dict(doc["feedback"]["rule"], tasks=["drop_50"]))
    single = research.register(single, cards=12)

    sel_seeds = [101, 102, 103]
    ver_seeds = [201, 202, 203]
    cases_sel = dict(designs(single, sel_seeds))
    cases_ver = dict(designs(single, ver_seeds))
    sel_study = research.register(cases_sel["strong-b-full-reference"], cases_sel["strong-b-full-reference"]["variants"], cards=12)
    target_study = research.register(cases_ver["full-reference"], cases_ver["full-reference"]["variants"], cards=12)

    def make_real_delivery(study, *, metrics_fn, hours_fn, tag):
        """构造符合 experience.analyze 全部签名/步数/卡时/人群校验的真实格式独立回传。"""
        event = observation(study, raw_event=True)
        body, summary = event["packet"], event["summary"]
        pair, _ = research.design(study)
        for row in body["rows"]:
            if row["role"] != "train":
                continue
            s = row["seed"]
            arm = row["arm"]
            ft = pair[arm]["finetune"]
            users = 1024
            expected_steps = ((users + ft["batch_size"] - 1) // ft["batch_size"]) * ft["epochs"]
            auc, ap = metrics_fn(arm, pair[arm], s)
            hrs = hours_fn(arm, pair[arm], s)
            row.update(
                device="npu:910b",
                users=users,
                training=schema.digest(["train", study["data"]["anchors"][0], s]),
                population=schema.digest(["pop", study["data"]["anchors"][0], s]),
                validation=schema.digest(["val", study["data"]["anchors"][0], s]),
                supervised_steps=expected_steps,
                val_auc=auc,
                val_ap=ap,
                hours=hrs,
                seconds=hrs * 3600.0,
                finetune_seconds=max(1.0, hrs * 1800.0),
                pretrain_seconds=max(0.0, hrs * 1800.0) if pair[arm]["pretrain"]["enabled"] else 0.0,
            )
            # 不同批次独立生成作业与回执哈希，避免跨批误撞。
            new_job = schema.digest([tag, study["data"]["anchors"][0], s, arm, schema.digest(pair[arm])])
            old_job = row["job"]
            row["job"] = new_job
            row["receipt"] = schema.digest(["receipt", new_job])
            row["_old_job"] = old_job
        job_map = {r["_old_job"]: r["job"] for r in body["rows"] if r["role"] == "train"}
        for row in body["rows"]:
            row.pop("_old_job", None)
            if row["parent"] in job_map:
                row["parent"] = job_map[row["parent"]]
            if row["role"] == "predict":
                row["hours"] = 0.01
                row["job"] = schema.digest(["pred_job", tag, row["parent"]])
                row["receipt"] = schema.digest(["pred_rcpt", row["job"]])
        total_h = fsum(r["hours"] for r in body["rows"])
        body["card_hours"] = summary["own_hours"] = total_h
        summary["feedback"] = schema.digest(body)
        return event

    # 1. 候选训练回传（选参种子 101/102/103）：lr=0.0003（10 轮）在等监督池胜出，lr=0.002（20 轮）在等总算力池胜出。
    def sel_metrics(arm, recipe, seed):
        off = 0.001 * sel_seeds.index(seed)
        ft = recipe["finetune"]
        if recipe["pretrain"]["enabled"] is False and ft["initialization"] == "random" and ft["freeze_epochs"] == 0:
            if ft["epochs"] == 10 and ft["lr"] == 0.0003:
                return 0.746 + off, 0.396 + off
            if ft["epochs"] == 10 and ft["lr"] == 0.002:
                return 0.735 + off, 0.388 + off
            if ft["epochs"] == 10 and ft["lr"] == 0.0001:
                return 0.730 + off, 0.385 + off
            if ft["epochs"] == 20 and ft["lr"] == 0.002:
                return 0.749 + off, 0.399 + off
        return 0.720 + off, 0.370 + off

    def b_hours(arm, recipe, _seed):
        if recipe["pretrain"]["enabled"]:
            return 0.40  # joint 预训练 10 轮 + 微调 10 轮共 0.40 卡时
        return 0.40 if recipe["finetune"]["epochs"] == 20 else 0.20

    sel_event = make_real_delivery(sel_study, metrics_fn=sel_metrics, hours_fn=b_hours, tag="batch_sel")
    sel_obs = experience.analyze(sel_event)

    # 2. 目标 full-reference 研究回传（独立复验种子 201/202/203）：E=0.760 明显高于 D=0.752 与 C=0.730。
    def target_metrics(arm, _recipe, seed):
        off = 0.001 * ver_seeds.index(seed)
        if arm.startswith("candidate-"):
            return 0.760 + off, 0.415 + off
        if arm.startswith("ablation-"):
            return 0.752 + off, 0.405 + off
        return 0.730 + off, 0.380 + off

    target_event = make_real_delivery(target_study, metrics_fn=target_metrics, hours_fn=b_hours, tag="batch_target")

    # 2a. 独立复验尚未到达前：自动完成候选识别、选参冻结并生成待执行复验计划，但保持拒绝判定逻辑。
    obs_before = experience.analyze(target_event, history=[sel_obs])
    rep_before = obs_before["six_arm"]["tasks"]["drop_50"]
    assert rep_before["b_pipeline"]["equal_supervision"]["status"] == "pending_verification"
    assert rep_before["b_pipeline"]["equal_total_compute"]["status"] == "pending_verification"
    assert rep_before["contrasts"]["E-B"] is None
    assert rep_before["budget_comparisons"]["equal_supervision"]["contrast"] is None
    assert rep_before["budget_comparisons"]["equal_total_compute"]["contrast"] is None
    assert obs_before["strong_control_decision"]["pretraining_breakthrough_claimable"] is False
    assert obs_before["strong_control_decision"]["verdict"] == "insufficient_evidence"
    pending_plans = obs_before["six_arm"]["pending_b_verifications"]
    assert len(pending_plans) == 2
    assert {p["budget_tag"] for p in pending_plans} == {"equal_supervision", "equal_total_compute"}
    sup_plan = next(p for p in pending_plans if p["budget_tag"] == "equal_supervision")
    tot_plan = next(p for p in pending_plans if p["budget_tag"] == "equal_total_compute")
    # 确认自动选参确实冻结了选参池里得分最高的 lr=0.0003（10 轮）和 lr=0.002（20 轮）。
    assert sup_plan["selected_recipe"]["finetune"]["lr"] == 0.0003
    assert sup_plan["selected_recipe"]["finetune"]["epochs"] == 10
    assert tot_plan["selected_recipe"]["finetune"]["lr"] == 0.002
    assert tot_plan["selected_recipe"]["finetune"]["epochs"] == 20
    assert sup_plan["verification_seeds"] == ver_seeds

    # 3. 按自动生成的 pending_b_verifications 安排并执行独立种子复验研究（零手工注入最终复验对象）。
    ver_study = strong_control.build_verification_study(target_study, pending_plans, cards=12)

    def ver_metrics(arm, recipe, seed):
        off = 0.001 * ver_seeds.index(seed)
        rsha = schema.digest(recipe)
        if rsha == sup_plan["selected_recipe_sha256"]:
            return 0.745 + off, 0.398 + off  # E-B_sup = +0.015, ΔAP = +0.017
        if rsha == tot_plan["selected_recipe_sha256"]:
            return 0.749 + off, 0.402 + off  # E-B_tot = +0.011, ΔAP = +0.013
        return 0.720 + off, 0.370 + off

    ver_event = make_real_delivery(ver_study, metrics_fn=ver_metrics, hours_fn=b_hours, tag="batch_ver")
    ver_obs = experience.analyze(ver_event)

    # 4a. 通过 experience.analyze(target_event, history=[sel_obs, ver_obs]) 自动产生完整六臂汇总与决策。
    obs_after = experience.analyze(target_event, history=[sel_obs, ver_obs])
    rep_after = obs_after["six_arm"]["tasks"]["drop_50"]
    assert obs_after["six_arm"]["pending_b_verifications"] == []
    assert rep_after["b_pipeline"]["equal_supervision"]["status"] == "verified"
    assert rep_after["b_pipeline"]["equal_total_compute"]["status"] == "verified"
    assert rep_after["budget_comparisons"]["equal_supervision"]["matched"] is True
    assert rep_after["budget_comparisons"]["equal_total_compute"]["matched"] is True
    pair_checks = rep_after["budget_comparisons"]["equal_supervision"]["per_seed_checks"][201]
    assert (pair_checks["e_updates"], pair_checks["b_updates"]) == (10, 320)
    assert rep_after["contrasts"]["D-C"]["val_auc"]["mean"] == pytest.approx(0.022)
    assert rep_after["contrasts"]["E-D"]["val_auc"]["mean"] == pytest.approx(0.008)
    assert rep_after["contrasts"]["E-B"]["val_auc"]["mean"] == pytest.approx(0.015)
    assert rep_after["budget_comparisons"]["equal_total_compute"]["contrast"]["val_auc"]["mean"] == pytest.approx(0.011)
    assert rep_after["guard"]["pretraining_breakthrough_claimable"] is True
    assert obs_after["strong_control_decision"]["pretraining_breakthrough_claimable"] is True
    assert obs_after["strong_control_decision"]["verdict"] == "strong_control_exceeded"

    # 4b. 通过 tools.research_agent.context 与 recommend 自动消费三批独立回传，无需任何手工注入。
    ctx = research_agent.context(ROOT, target_study, [sel_obs, ver_obs, obs_after])
    assert ctx["six_arm"]["pretraining_breakthrough_claimable"] is True
    assert ctx["six_arm"]["pending_b_verifications"] == []
    assert ctx["six_arm"]["decision"]["verdict"] == "strong_control_exceeded"
    assert ctx["six_arm"]["decision"]["tracked_contrasts"]["drop_50"]["E-B"]["mean_d_auc"] == pytest.approx(0.015)

    args = argparse.Namespace(
        memory=tmp_path / "mem", drive=False, choose=None, limit=4, reference=None,
        strategy="adaptive", discover=True, scale_by=None, tolerance=0.,
        knowledge_sha256=research_agent.knowledge_hash(ROOT / "doc/research"),
    )
    rec_out, _ = research_agent.recommend(args, ROOT, target_study, [sel_obs, ver_obs, obs_after],
                                          [], ROOT / "doc/research", None)
    assert rec_out["strong_control_decision"]["pretraining_breakthrough_claimable"] is True
    assert rec_out["strong_control_decision"]["verdict"] == "strong_control_exceeded"
    assert rec_out["strong_control_decision"]["tracked_contrasts"]["drop_50"]["E-B"]["mean_d_auc"] == pytest.approx(0.015)

    # 4c. 通过 rsi.cycle.restore 从独立归档目录恢复三批独立回传，同样自动闭合 B 臂证据链。
    archive = tmp_path / "archive"
    archive.mkdir()
    for name, ev in (("01_sel", sel_event), ("02_ver", ver_event), ("03_target", target_event)):
        box = archive / name
        box.mkdir()
        schema.save(box / "round-1.json", ev)
    monkeypatch.setattr(handoff, "_immutable", lambda _p: None)
    _, restored = cycle.restore(None, archive, [], None)
    restored_target = next(r for r in restored if schema.digest(r["study"]) == schema.digest(target_study))
    assert restored_target["strong_control_decision"]["pretraining_breakthrough_claimable"] is True
    assert restored_target["six_arm"]["tasks"]["drop_50"]["contrasts"]["E-B"]["val_auc"]["mean"] == pytest.approx(0.015)

    # 5. 负例闭环校验：若复验批次运行的不是冻结选定配方（例如只跑了未被选中的 lr=0.0001），自动拒绝绑定并维持突破不可宣称。
    wrong_variant = dict(task="drop_50", finetune=dict(sup_plan["variant"]["finetune"], lr=0.0001))
    wrong_study = deepcopy(ver_study)
    wrong_study = research.register(wrong_study, [wrong_variant], cards=12)
    wrong_ver_obs = experience.analyze(make_real_delivery(wrong_study, metrics_fn=ver_metrics, hours_fn=b_hours, tag="batch_wrong"))
    obs_wrong = experience.analyze(target_event, history=[sel_obs, wrong_ver_obs])
    assert obs_wrong["six_arm"]["tasks"]["drop_50"]["contrasts"]["E-B"] is None
    assert obs_wrong["strong_control_decision"]["pretraining_breakthrough_claimable"] is False
    assert len(obs_wrong["six_arm"]["pending_b_verifications"]) == 2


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

    # B 臂：真实执行的充分监督随机初始化（起点 lr=0.002、无冻结、无辅助），含等总预算 3 轮对照。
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
            pretrain_updates=pre_steps,
            finetune_updates=sup_steps,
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
        arm_b_total=results["B_total"],
        arm_c_meta=dict(epochs=2, freeze_epochs=1),
    )
    assert summary["present_arms"] == ["A", "B", "C", "D", "E", "F"]
    assert all(summary["raw_contrasts"][k] is not None for k in ("D-C", "E-D", "E-B", "E-B-total", "E-A", "E-F"))
    # 未经独立种子复验与真实卡时预算核验：保留 raw_metrics，禁止生成等预算结论与突破标志。
    assert summary["contrasts"]["E-B"] is None
    assert summary["budget_comparisons"]["equal_supervision"]["raw_metrics"] is not None
    assert summary["budget_comparisons"]["equal_supervision"]["contrast"] is None
    assert summary["budget_comparisons"]["equal_total_compute"]["raw_metrics"] is not None
    assert summary["budget_comparisons"]["equal_total_compute"]["contrast"] is None
    assert summary["guard"]["pretraining_breakthrough_claimable"] is False

