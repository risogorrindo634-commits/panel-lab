#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
WM-Contract v1 一键独立自检脚本（零外部仓依赖）。

将 world_contract 目录复制到任意新项目后，运行即可验证全套契约与合流能力：
    python -m world_contract.self_check
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import torch
import torch.nn as nn

from .artifact import save_core_artifact, validate_core_artifact
from .bundle import (
    KCoreAudit,
    load_entity_table,
    validate_bundle_manifest,
    write_bundle_split,
    write_entity_state_table,
    write_entity_table,
)
from .schema import (
    BackfillRecord,
    ColumnSpec,
    DomainSpec,
    EntitySlotSpec,
    EventChannelPolicy,
    EventStateBatch,
    PretextMaskPlan,
    RawEvent,
    SupervisionBundle,
    TaskSpec,
    TaskTarget,
    TrackC,
    TrackE,
    TrackS,
    make_anchor_steps,
    pack_events_with_priority,
)
from .seam import ReferenceFrontEnd, ReferenceTaskHead, ReferenceWorldModelCore
from .validator import (
    ContractViolation,
    validate_batch,
    validate_seam,
    validate_supervision,
    validate_user_independence,
)


def run_self_check() -> None:
    torch.manual_seed(42)

    # 1. 多 Tier 共享同一个 WorldModelCore（Tier-0 宽表 + Tier-1 多锚点日序列 + Tier-2 事件-状态）
    spec_t0 = DomainSpec(
        domain_id="demo_wide",
        step_unit="month",
        numeric_cols=tuple(ColumnSpec(f"f_{i}", group_id=i // 2) for i in range(4)),
    )
    b_t0 = EventStateBatch(
        domain_id="demo_wide",
        anchor_step=make_anchor_steps(12, 4),
        step_ids=torch.arange(9, 13).unsqueeze(0).expand(4, 4).clone(),
        step_delta_t=torch.ones(4, 4),
        step_present=torch.ones(4, 4, dtype=torch.bool),
        pad_mask=torch.ones(4, dtype=torch.bool),
        spec=spec_t0,
        track_s=TrackS(
            numeric=torch.randn(4, 4, 1, 4),
            numeric_valid=torch.ones(4, 4, 1, 4, dtype=torch.bool),
            sub_step_present=torch.ones(4, 4, 1, dtype=torch.bool),
        ),
    )

    spec_t2 = DomainSpec(
        domain_id="demo_stream",
        step_unit="week",
        numeric_cols=tuple(ColumnSpec(f"d_{i}", group_id=i % 2) for i in range(4)),
        entity_slots=(
            EntitySlotSpec("item_id", mode="hash_rq", vocab_size=64, num_hashes=2),
            EntitySlotSpec("action_id", mode="id", vocab_size=8),
        ),
        event_attr_cols=(ColumnSpec("duration"),),
        event_channel_policies=(
            EventChannelPolicy(1, priority=0, is_passive=False),
            EventChannelPolicy(2, priority=1, max_quota=2, is_passive=True, dedup_passive=True),
        ),
        context_num_cols=(ColumnSpec("ctx_0"),),
        backfilled=(BackfillRecord(source_index=0, action="lagged", lag_steps=4),),
        exposure_observability="passive_logged",
    )
    # 逐样本多锚点混批
    anchors = torch.tensor([20, 22, 25, 28], dtype=torch.long)
    step_ids = anchors.unsqueeze(1) - torch.arange(3, -1, -1).unsqueeze(0)
    ev_mask = torch.zeros(4, 4, 4, dtype=torch.bool)
    ev_mask[:, :, :3] = True
    ev_type = torch.zeros(4, 4, 4, dtype=torch.long)
    ev_type[:, :, :2] = 1
    ev_type[:, :, 2] = 2
    ev_passive = torch.zeros(4, 4, 4, dtype=torch.bool)
    ev_passive[:, :, 2] = True
    b_t2 = EventStateBatch(
        domain_id="demo_stream",
        anchor_step=anchors,
        step_ids=step_ids,
        step_delta_t=torch.ones(4, 4),
        step_present=torch.ones(4, 4, dtype=torch.bool),
        pad_mask=torch.ones(4, dtype=torch.bool),
        spec=spec_t2,
        track_s=TrackS(
            numeric=torch.randn(4, 4, 7, 4),
            numeric_valid=torch.ones(4, 4, 7, 4, dtype=torch.bool),
            sub_step_present=torch.ones(4, 4, 7, dtype=torch.bool),
        ),
        track_e=TrackE(
            event_mask=ev_mask,
            event_type=ev_type,
            sub_step_offset=torch.tensor([0.1, 0.4, 0.8, 0.0]).view(1, 1, 4).expand(4, 4, 4).clone(),
            entity_ids=torch.stack(
                [torch.randint(1, 10000, (4, 4, 4)), torch.randint(1, 8, (4, 4, 4))], dim=-1
            ),
            num_attrs=torch.rand(4, 4, 4, 1),
            attr_valid=ev_mask.unsqueeze(-1),
            is_passive=ev_passive,
            passive_observed=torch.ones(4, 4, dtype=torch.bool),
        ),
        track_c=TrackC(context_num=torch.randn(4, 4, 1), context_valid=torch.ones(4, 4, 1, dtype=torch.bool)),
    )

    shared_core = ReferenceWorldModelCore(d_model=32, depth=2, heads=4)
    fe_t0 = ReferenceFrontEnd(spec_t0, num_slots=4, d_model=32)
    fe_t2 = ReferenceFrontEnd(spec_t2, num_slots=4, d_model=32)
    for b, fe in ((b_t0, fe_t0), (b_t2, fe_t2)):
        validate_batch(b)
        seam = shared_core(fe(b))
        validate_seam(seam, expected_k=4, expected_d=32)
    assert PretextMaskPlan.from_batch(b_t2).future_entity is True

    # 2. 零跨用户算子校验
    fe_t2.eval()
    shared_core.eval()
    validate_user_independence(lambda x: shared_core(fe_t2(x)), b_t2)

    # 3. 通道配额裁剪
    packed = pack_events_with_priority(
        [RawEvent(2, 0.1 * i, (i, 1), is_passive=True) for i in range(6)] + [RawEvent(1, 0.5, (99, 1), is_passive=False)],
        max_events=4,
        policies=spec_t2.event_channel_policies,
    )
    assert sum(not e.is_passive for e in packed) == 1 and sum(e.is_passive for e in packed) == 2

    # 4. 相对视野多任务 + 任务头校验
    t_bin = TaskSpec(
        "buy_4w", "binary", label_start_offset=1, label_end_offset=4, reveal_lag=4,
        decision_mode="autonomous", label_origin="native",
        task_factors=(("domain", "retail"), ("action", "buy"), ("horizon", "4w")),
    )
    t_rk = TaskSpec(
        "rec_click", "entity_ranking", label_start_offset=1, label_end_offset=1, reveal_lag=1,
        decision_mode="conditioned", label_origin="native",
    )
    cand = torch.stack([torch.randint(1, 10000, (4, 5)), torch.randint(1, 8, (4, 5))], dim=-1)
    sup = SupervisionBundle(
        anchor_step=anchors.clone(),
        tasks=(
            TaskTarget(t_bin, torch.tensor([1.0, 0.0, 1.0, 0.0]), torch.ones(4, dtype=torch.bool)),
            TaskTarget(t_rk, torch.tensor([[1, 0, 0, 0, 0]] * 4, dtype=torch.float32), torch.ones(4, 5, dtype=torch.bool), candidate_entity_ids=cand),
        ),
    )
    validate_supervision(b_t2, sup)
    head = ReferenceTaskHead((t_bin, t_rk), d_model=32, entity_encoder=fe_t2.entity_encoder)
    preds = head(shared_core(fe_t2(b_t2)), candidate_entity_ids={"rec_click": cand})
    assert preds["buy_4w"].shape == (4,) and preds["rec_click"].shape == (4, 5)

    # 5. 第 0 层成品包 + 共享实体向量表 + CoreArtifact 跨项目黄金对账
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        bdir = root / "bundle"
        write_bundle_split(
            bdir,
            spec=spec_t2,
            anchor_step=anchors,
            user_ids=["u0", "u1", "u2", "u3"],
            step_ids=b_t2.step_ids,
            step_delta_t=b_t2.step_delta_t,
            step_present=b_t2.step_present,
            track_s=b_t2.track_s,
            track_e=b_t2.track_e,
            track_c=b_t2.track_c,
            supervision=sup,
            split="train",
            shard_size=2,
            license_id="CC-BY-4.0",
            k_core_audit=KCoreAudit(is_k_core_filtered=False),
        )
        write_entity_table(bdir, slot_id="item_id", embeddings=torch.randn(16, 8), ext_emb_cutoff=19)
        _, bm = validate_bundle_manifest(bdir, verify_checksums=True)
        assert bm.get_entity_table("item_id") is not None

        # 导出 CoreArtifact 并用全新实例 strict 加载 + 黄金向量对账
        seam_golden = fe_t2(b_t2)
        adir = root / "core_artifact"
        save_core_artifact(
            adir,
            shared_core,
            arch_name="reference_factored_causal",
            d_model=32,
            num_slots=4,
            layers=2,
            heads=4,
            golden_input_seam=seam_golden,
            trained_domains=["demo_wide", "demo_stream"],
            license_id="Apache-2.0",
        )
        validate_core_artifact(
            adir,
            core_builder=lambda m: ReferenceWorldModelCore(d_model=m.d_model, depth=m.layers, heads=m.heads),
            verify_checksums=True,
        )

    # 6. 双粒度 Event-Native Seam + 连续缺席演化 + 共享实体向量在线查表 + 因果实体群体状态
    spec_en = DomainSpec(
        domain_id="demo_event_native",
        step_unit="week",
        numeric_cols=tuple(ColumnSpec(f"s_{i}") for i in range(4)),
        entity_slots=(
            EntitySlotSpec("item_id", mode="ext_emb", vocab_size=16, ext_emb_dim=8),
            EntitySlotSpec("action_id", mode="id", vocab_size=8),
        ),
        event_attr_cols=(ColumnSpec("duration"),),
        event_ext_emb_dim=8,
        event_entity_state_dim=3,
        forbidden_source_cols=("global_train_rank",),
    )
    sp_en = torch.ones(4, 4, dtype=torch.bool)
    sp_en[0, 1] = False  # 真实用户的缺席步，测试 continuous 缺席演化
    em_en = torch.zeros(4, 4, 4, dtype=torch.bool)
    em_en[:, :, :3] = True
    em_en[0, 1, :] = False
    b_en = EventStateBatch(
        domain_id="demo_event_native",
        anchor_step=anchors,
        step_ids=step_ids,
        step_delta_t=torch.tensor([[1.0, 2.5, 1.0, 1.0]] * 4),
        step_present=sp_en,
        pad_mask=torch.ones(4, dtype=torch.bool),
        spec=spec_en,
        track_s=TrackS(
            numeric=torch.randn(4, 4, 1, 4) * sp_en[:, :, None, None],
            numeric_valid=sp_en[:, :, None, None].expand(4, 4, 1, 4).clone(),
            sub_step_present=sp_en[:, :, None].clone(),
        ),
        track_e=TrackE(
            event_mask=em_en,
            event_type=torch.where(em_en, torch.ones(4, 4, 4, dtype=torch.long), torch.zeros(4, 4, 4, dtype=torch.long)),
            sub_step_offset=torch.tensor([0.1, 0.4, 0.8, 0.0]).view(1, 1, 4).expand(4, 4, 4).clone(),
            entity_ids=torch.stack(
                [torch.randint(1, 16, (4, 4, 4)), torch.randint(1, 8, (4, 4, 4))], dim=-1
            ),
            num_attrs=torch.where(em_en.unsqueeze(-1), torch.rand(4, 4, 4, 1), torch.zeros(4, 4, 4, 1)),
            attr_valid=em_en.unsqueeze(-1),
            is_passive=torch.zeros(4, 4, 4, dtype=torch.bool),
            ext_emb=None,
            ext_emb_cutoff=19,
            entity_state=torch.where(em_en.unsqueeze(-1), torch.randn(4, 4, 4, 3), torch.zeros(4, 4, 4, 3)),
            entity_state_valid=em_en.unsqueeze(-1).expand(4, 4, 4, 3).clone(),
            event_delta_t=torch.where(em_en, torch.rand(4, 4, 4) * 3600.0, torch.zeros(4, 4, 4)),
        ),
    )
    validate_batch(b_en)
    pt_en = PretextMaskPlan.from_batch(b_en)
    assert pt_en.neural_tpp and pt_en.next_content_emb and pt_en.in_window_ratio
    with tempfile.TemporaryDirectory() as tmp2:
        bdir2 = Path(tmp2) / "bundle_en"
        write_bundle_split(
            bdir2,
            spec=spec_en,
            anchor_step=anchors,
            user_ids=["u0", "u1", "u2", "u3"],
            step_ids=b_en.step_ids,
            step_delta_t=b_en.step_delta_t,
            step_present=b_en.step_present,
            track_s=b_en.track_s,
            track_e=b_en.track_e,
            split="train",
            shard_size=4,
            license_id="CC-BY-4.0",
            k_core_audit=KCoreAudit(is_k_core_filtered=False),
            forbidden_source_cols_audit=("global_train_rank",),
        )
        write_entity_table(
            bdir2, slot_id="item_id", embeddings=torch.randn(16, 8), ext_emb_cutoff=19, provenance="pure_content"
        )
        write_entity_state_table(
            bdir2, slot_id="item_id", states=torch.randn(16, 4, 3), max_step_cutoff=19
        )
        _, bm2 = validate_bundle_manifest(bdir2, verify_checksums=True)
        assert bm2.get_entity_state_table("item_id") is not None
        ext_tbl, _ = load_entity_table(bdir2, "item_id")
        fe_en = ReferenceFrontEnd(
            spec_en,
            num_slots=4,
            d_model=32,
            external_tables={"item_id": ext_tbl},
            absence_mode="continuous",
            preserve_event_stream=True,
        )
        core_en = ReferenceWorldModelCore(d_model=32, depth=2, event_layers=2, heads=4)
        fe_en.eval()
        core_en.eval()
        seam_en = fe_en(b_en)
        validate_seam(seam_en, expected_k=4, expected_d=32)
        assert seam_en.has_event_stream and seam_en.absence_mode == "continuous"
        assert seam_en.tokens[0, 1].abs().sum().item() > 0.0
        out_en = core_en(seam_en)
        validate_seam(out_en, expected_k=4, expected_d=32)
        validate_user_independence(lambda x: core_en(fe_en(x)), b_en)
        head_en = ReferenceTaskHead((t_rk,), d_model=32, entity_encoder=fe_en.entity_encoder, heads=4)
        cand_en = torch.stack([torch.randint(1, 16, (4, 5)), torch.randint(1, 8, (4, 5))], dim=-1)
        assert head_en(out_en, candidate_entity_ids={"rec_click": cand_en})["rec_click"].shape == (4, 5)

    # 7. 红线反例快速核验（BatchNorm 违规拦截）
    class _BadBN(nn.Module):
        def __init__(self):
            super().__init__()
            self.bn = nn.BatchNorm1d(32)

        def forward(self, x: EventStateBatch) -> torch.Tensor:
            t = fe_t0(x).tokens
            B, T, K, d = t.shape
            return self.bn(t.reshape(B * T * K, d)).reshape(B, T, K, d)

    caught = False
    try:
        bad = _BadBN()
        bad.train()
        validate_user_independence(bad, b_t0)
    except ContractViolation:
        caught = True
    assert caught, "BatchNorm 未被零跨用户算子校验拦截"

    print("[WM-Contract v1] self_check PASSED (all 7 contract & convergence gates verified).")


if __name__ == "__main__":
    run_self_check()
