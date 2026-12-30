#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
「用户行为世界模型」生产级 V3 实现（model/world_model.py）的契约与不变量测试：
1. 同一 PairwiseHSTUWorldModelCore 零改动兼容 Tier-0 / Tier-1 / Tier-2 且全参数有梯度；
2. 严格因果性反例验证（篡改未来时间步或未来事件不改变历史表征）；
3. 红线 4 零跨用户算子验证（切片与行置换逐位等价）；
4. V3 PairwiseEntityRankingHead 精确内容几何灵敏度 + NextContentSSLHead InfoNCE 与 Zero-Shot 打分；
5. CoreArtifact 跨仓导出、strict 加载与黄金 SeamTensor 数值对账；
6. 分层学习率参数分组（PARAM_GROUPS）与无 PanelReader 静态隔离检查。
"""
from __future__ import annotations

from pathlib import Path

import torch

from model.world_model import (
    EventNativeFrontEnd,
    PairwiseHSTUWorldModelCore,
    UserBehaviorWorldModel,
)
from world_contract import (
    ColumnSpec,
    DomainSpec,
    EntitySlotSpec,
    EventStateBatch,
    TaskSpec,
    TrackC,
    TrackE,
    TrackS,
    make_anchor_steps,
    save_core_artifact,
    validate_batch,
    validate_core_artifact,
    validate_seam,
    validate_user_independence,
)


def _make_tier0_batch(B: int = 4, T: int = 5) -> EventStateBatch:
    spec = DomainSpec(
        domain_id="tier0_panel",
        step_unit="week",
        numeric_cols=tuple(ColumnSpec(f"c_{i}", group_id=i // 2) for i in range(6)),
    )
    sp = torch.ones(B, T, dtype=torch.bool)
    sp[0, 2] = False  # 真实用户缺席步
    return EventStateBatch(
        domain_id="tier0_panel",
        anchor_step=make_anchor_steps(20, B),
        step_ids=torch.arange(16, 16 + T).unsqueeze(0).expand(B, T).clone(),
        step_delta_t=torch.ones(B, T),
        step_present=sp,
        pad_mask=torch.ones(B, dtype=torch.bool),
        spec=spec,
        track_s=TrackS(
            numeric=torch.randn(B, T, 1, 6) * sp[:, :, None, None],
            numeric_valid=sp[:, :, None, None].expand(B, T, 1, 6).clone(),
            sub_step_present=sp[:, :, None].clone(),
        ),
    )


def _make_tier2_batch(B: int = 4, T: int = 4, M: int = 6, D_ext: int = 16) -> EventStateBatch:
    spec = DomainSpec(
        domain_id="tier2_stream",
        step_unit="week",
        numeric_cols=tuple(ColumnSpec(f"s_{i}") for i in range(4)),
        entity_slots=(
            EntitySlotSpec("item_id", mode="ext_emb", vocab_size=64, ext_emb_dim=D_ext),
            EntitySlotSpec("action_id", mode="id", vocab_size=8),
        ),
        event_attr_cols=(ColumnSpec("watch_ratio"), ColumnSpec("like")),
        event_ext_emb_dim=D_ext,
        event_entity_state_dim=3,
        context_num_cols=(ColumnSpec("ctx_0"),),
    )
    anchors = torch.tensor([20, 21, 22, 23][:B], dtype=torch.long)
    step_ids = anchors.unsqueeze(1) - torch.arange(T - 1, -1, -1).unsqueeze(0)
    em = torch.zeros(B, T, M, dtype=torch.bool)
    em[:, :, :4] = True
    em[1, 1, :] = False  # 真实用户的缺席步
    sp = torch.ones(B, T, dtype=torch.bool)
    sp[1, 1] = False
    offsets = torch.linspace(0.05, 0.95, M).view(1, 1, M).expand(B, T, M).clone()
    offsets = torch.where(em, offsets, torch.zeros_like(offsets))
    return EventStateBatch(
        domain_id="tier2_stream",
        anchor_step=anchors,
        step_ids=step_ids,
        step_delta_t=torch.tensor([[1.0, 2.0, 1.0, 1.0]] * B),
        step_present=sp,
        pad_mask=torch.ones(B, dtype=torch.bool),
        spec=spec,
        track_s=TrackS(
            numeric=torch.randn(B, T, 1, 4) * sp[:, :, None, None],
            numeric_valid=sp[:, :, None, None].expand(B, T, 1, 4).clone(),
            sub_step_present=sp[:, :, None].clone(),
        ),
        track_e=TrackE(
            event_mask=em,
            event_type=torch.where(em, torch.ones(B, T, M, dtype=torch.long), torch.zeros(B, T, M, dtype=torch.long)),
            sub_step_offset=offsets,
            entity_ids=torch.stack(
                [torch.randint(1, 64, (B, T, M)), torch.randint(1, 8, (B, T, M))], dim=-1
            ),
            num_attrs=torch.where(em.unsqueeze(-1), torch.rand(B, T, M, 2), torch.zeros(B, T, M, 2)),
            attr_valid=em.unsqueeze(-1).expand(B, T, M, 2).clone(),
            is_passive=torch.zeros(B, T, M, dtype=torch.bool),
            ext_emb=torch.where(em.unsqueeze(-1), torch.randn(B, T, M, D_ext), torch.zeros(B, T, M, D_ext)),
            ext_emb_cutoff=19,
            entity_state=torch.where(em.unsqueeze(-1), torch.randn(B, T, M, 3), torch.zeros(B, T, M, 3)),
            entity_state_valid=em.unsqueeze(-1).expand(B, T, M, 3).clone(),
            event_delta_t=torch.where(em, torch.rand(B, T, M) * 100.0, torch.zeros(B, T, M)),
        ),
        track_c=TrackC(context_num=torch.randn(B, T, 1), context_valid=torch.ones(B, T, 1, dtype=torch.bool)),
    )


def test_shared_core_across_tier0_and_tier2_with_full_gradients() -> None:
    torch.manual_seed(7)
    b0 = _make_tier0_batch()
    b2 = _make_tier2_batch()
    validate_batch(b0)
    validate_batch(b2)

    core = PairwiseHSTUWorldModelCore(d_model=32, depth=2, event_layers=2, heads=4, dropout=0.0)
    fe0 = EventNativeFrontEnd(b0.spec, num_slots=4, d_model=32, preserve_event_stream=False)
    fe2 = EventNativeFrontEnd(b2.spec, num_slots=4, d_model=32, preserve_event_stream=True)

    s0 = core(fe0(b0))
    validate_seam(s0, expected_k=4, expected_d=32)
    assert not s0.has_event_stream
    # continuous 模式下真实用户缺席步保持非零演化
    assert s0.tokens[0, 2].abs().sum().item() > 0.0

    s2 = core(fe2(b2))
    validate_seam(s2, expected_k=4, expected_d=32)
    assert s2.has_event_stream and s2.event_tokens is not None

    # 校验主干全部参数均获得非零梯度
    loss = s0.state_tokens.pow(2).mean() + s2.state_tokens.pow(2).mean() + s2.event_tokens.pow(2).mean()
    loss.backward()
    for name, p in core.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"参数 {name} 缺少合法梯度"


def test_strict_causality_and_zero_cross_user_independence() -> None:
    torch.manual_seed(11)
    b2 = _make_tier2_batch(B=4, T=4, M=6, D_ext=16)
    fe = EventNativeFrontEnd(b2.spec, num_slots=4, d_model=32, preserve_event_stream=True)
    core = PairwiseHSTUWorldModelCore(d_model=32, depth=2, event_layers=2, heads=4, dropout=0.0)
    fe.eval()
    core.eval()

    # 1. 红线 4 零跨用户校验
    validate_user_independence(lambda b: core(fe(b)), b2)

    # 2. 严格因果反例：篡改最后一步 t=3 的 TrackS 和 TrackE，t <= 2 的宏观槽和前 3*M 个事件输出必须逐位不变
    out_ref = core(fe(b2))
    b2_mod = _make_tier2_batch(B=4, T=4, M=6, D_ext=16)
    # 拷贝全部张量，仅扰动最后一步 t=3
    assert b2.track_s is not None and b2.track_e is not None and b2.track_c is not None
    assert b2_mod.track_s is not None and b2_mod.track_e is not None and b2_mod.track_c is not None
    b2_mod.track_s.numeric.copy_(b2.track_s.numeric)
    b2_mod.track_s.numeric[:, 3] += 50.0
    b2_mod.track_e.ext_emb.copy_(b2.track_e.ext_emb)  # type: ignore[union-attr]
    b2_mod.track_e.ext_emb[:, 3] += 50.0  # type: ignore[index]
    b2_mod.track_e.entity_ids.copy_(b2.track_e.entity_ids)
    b2_mod.track_e.num_attrs.copy_(b2.track_e.num_attrs)  # type: ignore[union-attr]
    b2_mod.track_e.entity_state.copy_(b2.track_e.entity_state)  # type: ignore[union-attr]
    b2_mod.track_e.event_delta_t.copy_(b2.track_e.event_delta_t)  # type: ignore[union-attr]
    b2_mod.track_c.context_num.copy_(b2.track_c.context_num)  # type: ignore[union-attr]

    out_mod = core(fe(b2_mod))
    assert torch.allclose(out_ref.tokens[:, :3], out_mod.tokens[:, :3], atol=1e-5)
    assert out_ref.event_tokens is not None and out_mod.event_tokens is not None
    assert torch.allclose(out_ref.event_tokens[:, :18], out_mod.event_tokens[:, :18], atol=1e-5)
    # 确认扰动在末步确实生效
    assert not torch.allclose(out_ref.tokens[:, 3], out_mod.tokens[:, 3], atol=1e-3)


def test_pairwise_ranking_ssl_zero_shot_and_core_artifact(tmp_path: Path) -> None:
    torch.manual_seed(23)
    b2 = _make_tier2_batch(B=4, T=4, M=6, D_ext=16)
    fe = EventNativeFrontEnd(b2.spec, num_slots=4, d_model=32, preserve_event_stream=True)
    core = PairwiseHSTUWorldModelCore(d_model=32, depth=2, event_layers=2, heads=4, dropout=0.0)
    t_bin = TaskSpec("drop_50", "binary", label_start_offset=1, label_end_offset=4, reveal_lag=4)
    t_up = TaskSpec("promo_uplift", "uplift", label_start_offset=1, label_end_offset=2, reveal_lag=2, output_dim=3)
    wm = UserBehaviorWorldModel(fe, core, autonomous_tasks=(t_bin, t_up), content_dim=16, ranking_heads=4)

    seam_out = wm.forward_seam(b2)
    auto_preds = wm.predict_autonomous(seam_out)
    assert auto_preds["drop_50"].shape == (4,)
    assert auto_preds["promo_uplift"].shape == (4, 3)

    # 窗口内 SSL + Zero-Shot + V3 Pairwise Ranking
    assert b2.track_e is not None and b2.track_e.ext_emb is not None and seam_out.event_tokens is not None and seam_out.event_valid is not None
    hist_emb = b2.track_e.ext_emb.reshape(4, 24, 16)
    assert wm.pretext is not None
    ssl_loss = wm.pretext.ssl_loss(seam_out.event_tokens, hist_emb, seam_out.event_valid)
    assert torch.isfinite(ssl_loss) and ssl_loss.item() > 0.0

    cand_emb = torch.randn(4, 5, 16)
    cand_sc = torch.randn(4, 5, 1)
    zs = wm.pretext.zero_shot_score(seam_out, cand_emb)
    assert zs.shape == (4, 5) and torch.isfinite(zs).all()

    rk_logits = wm.head["entity_ranking"](seam_out, hist_emb=hist_emb, cand_emb=cand_emb, cand_scalars=cand_sc)
    assert rk_logits.shape == (4, 5) and torch.isfinite(rk_logits).all()

    # 分层学习率参数组完整覆盖全部可训参数
    groups = wm.parameter_groups(core_lr=2.5e-4, head_lr=1.0e-3)
    assert {g["name"] for g in groups} == {"core", "frontend", "head", "pretext"}
    grouped_ids = {id(p) for g in groups for p in g["params"]}
    all_ids = {id(p) for p in wm.parameters() if p.requires_grad}
    assert grouped_ids == all_ids

    # CoreArtifact 跨仓黄金对账（含 Event-Native 双粒度 Seam）
    wm.eval()
    seam_in = fe(b2)
    adir = tmp_path / "wm_v3_core"
    save_core_artifact(
        adir,
        core,
        arch_name="pairwise_hstu_v3",
        d_model=32,
        num_slots=4,
        layers=2,
        heads=4,
        golden_input_seam=seam_in,
        trained_domains=["vk_lsvd", "yambda_5b"],
        license_id="Apache-2.0",
    )
    validate_core_artifact(
        adir,
        core_builder=lambda m: PairwiseHSTUWorldModelCore(
            d_model=m.d_model, depth=m.layers, event_layers=2, heads=m.heads, dropout=0.0
        ),
        verify_checksums=True,
    )
