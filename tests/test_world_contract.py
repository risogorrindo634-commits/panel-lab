#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
WM-Contract v1 全量契约与合流单测：
- 正例：Tier-0/1/2 多域共享主干、多锚点滑窗混批、环境可见度表达、22->220 相对视野 TaskSpec、
  第 0 层 safetensors 只读成品包 + entity_tables 共享查表、CoreArtifact 跨项目权重与黄金对账、
  独立目录一键自检与纯净性门禁（零内部代号、零外部仓库绝对导入）；
- 反例：6 条红线、多锚点泄漏、曝光可见度矛盾、条件决策冲突、k-core 流失禁令、
  成品包文件篡改、CoreArtifact 权重篡改/黄金输出漂移拦截。
"""
import dataclasses
import re
from pathlib import Path

import pytest

torch = pytest.importorskip("torch", reason="契约张量要 torch（03 §2 白名单内）")
pytest.importorskip("safetensors", reason="成品包用 safetensors 读写（03 §2 白名单内）")

import torch.nn as nn

from world_contract import (
    CONTRACT_VERSION,
    PARAM_GROUPS,
    BackfillRecord,
    ColumnSpec,
    ContractViolation,
    DomainSpec,
    EntitySlotSpec,
    EventChannelPolicy,
    EventStateBatch,
    KCoreAudit,
    PretextMaskPlan,
    RawEvent,
    ReferenceFrontEnd,
    ReferenceTaskHead,
    ReferenceWorldModelCore,
    SupervisionBundle,
    TaskSpec,
    TaskTarget,
    TrackC,
    TrackE,
    TrackS,
    make_anchor_steps,
    pack_events_with_priority,
    save_core_artifact,
    validate_batch,
    validate_bundle_manifest,
    validate_core_artifact,
    validate_seam,
    validate_supervision,
    validate_user_independence,
    write_bundle_split,
    write_entity_table,
)
from world_contract.self_check import run_self_check


def _make_tier0_wide_batch(domain_id: str = "wide_panel_domain", B: int = 4, T: int = 6) -> EventStateBatch:
    spec = DomainSpec(
        domain_id=domain_id,
        step_unit="week",
        numeric_cols=tuple(ColumnSpec(f"c_{i:03d}", kind="numeric", group_id=i // 3, transform="log1p") for i in range(6)),
        categorical_cols=(ColumnSpec("e_000", kind="enum", n_values=5),),
        hist_label_cols=(ColumnSpec("h_000", kind="hist_label", window=2, reveal_lag=2, negatives="explicit"),),
        context_num_cols=(ColumnSpec("s_000", kind="numeric", available_at=10),),
        backfilled=(BackfillRecord(source_index=7, action="lagged", lag_steps=4),),
        exposure_observability="none",
    )
    anchor_step = make_anchor_steps(15, B)
    step_ids = torch.arange(10, 10 + T, dtype=torch.long).unsqueeze(0).expand(B, T).clone()
    step_delta_t = torch.ones(B, T, dtype=torch.float32)
    pad_mask = torch.tensor([True, True, True, False][:B], dtype=torch.bool)
    step_present = torch.ones(B, T, dtype=torch.bool)
    step_present[~pad_mask] = False
    step_present[0, 0] = False

    numeric = torch.randn(B, T, 1, 6)
    sub_present = step_present.unsqueeze(-1).clone()
    numeric_valid = sub_present.unsqueeze(-1).expand_as(numeric).clone()
    numeric_valid[1, 2, 0, 3] = False
    numeric = numeric.masked_fill(~numeric_valid, 0.0)

    categorical = torch.randint(0, 5, (B, T, 1, 1), dtype=torch.long)
    categorical = categorical.masked_fill(~sub_present.unsqueeze(-1), 5)

    hist_labels = torch.randint(0, 2, (B, T, 1)).float()
    hist_valid = ((step_ids + 2) <= anchor_step.unsqueeze(1)).unsqueeze(-1) & pad_mask.view(B, 1, 1)
    hist_labels = hist_labels.masked_fill(~hist_valid, 0.0)

    ctx_num = torch.randn(B, 1, 1)
    ctx_valid = pad_mask.view(B, 1, 1)
    ctx_num = ctx_num.masked_fill(~ctx_valid, 0.0)

    return EventStateBatch(
        domain_id=domain_id,
        anchor_step=anchor_step,
        step_ids=step_ids,
        step_delta_t=step_delta_t,
        step_present=step_present,
        pad_mask=pad_mask,
        spec=spec,
        track_s=TrackS(
            numeric=numeric,
            numeric_valid=numeric_valid,
            sub_step_present=sub_present,
            categorical=categorical,
            hist_labels=hist_labels,
            hist_label_valid=hist_valid,
        ),
        track_e=None,
        track_c=TrackC(context_num=ctx_num, context_valid=ctx_valid),
    )


def _make_tier1_intraweek_batch(B: int = 4, T: int = 5) -> EventStateBatch:
    spec = DomainSpec(
        domain_id="yambda_intraweek",
        step_unit="week",
        numeric_cols=tuple(ColumnSpec(f"d_{i:02d}", kind="numeric", group_id=i % 2, transform="log1p") for i in range(4)),
    )
    anchor_step = torch.tensor([20 + i * 3 for i in range(B)], dtype=torch.long)
    step_ids = anchor_step.unsqueeze(1) - torch.arange(T - 1, -1, -1, dtype=torch.long).unsqueeze(0)
    step_delta_t = torch.ones(B, T, dtype=torch.float32)
    pad_mask = torch.ones(B, dtype=torch.bool)
    step_present = torch.ones(B, T, dtype=torch.bool)
    sub_present = torch.ones(B, T, 7, dtype=torch.bool)
    sub_present[0, 1, 5:] = False
    numeric = torch.randn(B, T, 7, 4)
    numeric_valid = sub_present.unsqueeze(-1).expand_as(numeric).clone()
    numeric = numeric.masked_fill(~numeric_valid, 0.0)

    return EventStateBatch(
        domain_id="yambda_intraweek",
        anchor_step=anchor_step,
        step_ids=step_ids,
        step_delta_t=step_delta_t,
        step_present=step_present,
        pad_mask=pad_mask,
        spec=spec,
        track_s=TrackS(numeric=numeric, numeric_valid=numeric_valid, sub_step_present=sub_present),
    )


def _make_tier2_full_batch(B: int = 4, T: int = 4, M: int = 8) -> EventStateBatch:
    policies = (
        EventChannelPolicy(event_type_id=1, priority=0, max_quota=None, is_passive=False),
        EventChannelPolicy(event_type_id=2, priority=0, max_quota=None, is_passive=False),
        EventChannelPolicy(event_type_id=3, priority=1, max_quota=3, is_passive=True, dedup_passive=True),
    )
    spec = DomainSpec(
        domain_id="commerce_multitrack",
        step_unit="week",
        numeric_cols=tuple(ColumnSpec(f"s_{i:02d}", kind="numeric", group_id=i // 2) for i in range(6)),
        entity_slots=(
            EntitySlotSpec("sku_id", mode="id", vocab_size=256),
            EntitySlotSpec("channel_id", mode="id", vocab_size=32),
            EntitySlotSpec("segment_id", mode="id", vocab_size=16),
        ),
        event_attr_cols=(
            ColumnSpec("amt", kind="numeric", transform="log1p"),
            ColumnSpec("qty", kind="numeric", transform="none"),
        ),
        event_channel_policies=policies,
        context_num_cols=(ColumnSpec("m1_spend", kind="numeric", available_at=26),),
        context_cat_cols=(ColumnSpec("region_id", kind="enum", n_values=128, available_at=26),),
        backfilled=(BackfillRecord(source_index=0, action="lagged", lag_steps=4),),
        exposure_observability="passive_logged",
    )
    anchor_step = make_anchor_steps(30, B)
    step_ids = torch.arange(30 - T + 1, 31, dtype=torch.long).unsqueeze(0).expand(B, T).clone()
    step_delta_t = torch.ones(B, T, dtype=torch.float32)
    pad_mask = torch.tensor([True, True, True, False][:B], dtype=torch.bool)
    step_present = torch.ones(B, T, dtype=torch.bool)
    step_present[~pad_mask] = False

    sub_present = step_present.unsqueeze(-1).expand(B, T, 7).clone()
    numeric = torch.randn(B, T, 7, 6)
    numeric_valid = sub_present.unsqueeze(-1).expand_as(numeric).clone()
    numeric = numeric.masked_fill(~numeric_valid, 0.0)

    event_mask = torch.zeros(B, T, M, dtype=torch.bool)
    event_type = torch.zeros(B, T, M, dtype=torch.long)
    sub_offset = torch.zeros(B, T, M, dtype=torch.float32)
    entity_ids = torch.zeros(B, T, M, 3, dtype=torch.long)
    num_attrs = torch.zeros(B, T, M, 2, dtype=torch.float32)
    attr_valid = torch.zeros(B, T, M, 2, dtype=torch.bool)
    is_passive = torch.zeros(B, T, M, dtype=torch.bool)
    passive_observed = step_present.clone()

    for b in range(B):
        if not pad_mask[b]:
            continue
        for t in range(T):
            event_mask[b, t, :4] = True
            event_type[b, t, :4] = torch.tensor([1, 2, 3, 3])
            sub_offset[b, t, :4] = torch.tensor([0.0, 2.0 / 6.0, 4.0 / 6.0, 6.0 / 6.0])
            entity_ids[b, t, :4, 0] = torch.tensor([12, 12, 45, 88])
            entity_ids[b, t, :4, 1] = torch.tensor([3, 1, 10, 12])
            entity_ids[b, t, :4, 2] = torch.tensor([2, 2, 5, 5])
            num_attrs[b, t, :4] = torch.rand(4, 2)
            attr_valid[b, t, :4] = True
            is_passive[b, t, 2:4] = True

    ctx_num = torch.randn(B, T, 1).masked_fill(~step_present.unsqueeze(-1), 0.0)
    ctx_valid = step_present.unsqueeze(-1).clone()
    ctx_cat = torch.randint(0, 128, (B, T, 1), dtype=torch.long).masked_fill(~step_present.unsqueeze(-1), 128)

    return EventStateBatch(
        domain_id="commerce_multitrack",
        anchor_step=anchor_step,
        step_ids=step_ids,
        step_delta_t=step_delta_t,
        step_present=step_present,
        pad_mask=pad_mask,
        spec=spec,
        track_s=TrackS(numeric=numeric, numeric_valid=numeric_valid, sub_step_present=sub_present),
        track_e=TrackE(
            event_mask=event_mask,
            event_type=event_type,
            sub_step_offset=sub_offset,
            entity_ids=entity_ids,
            num_attrs=num_attrs,
            attr_valid=attr_valid,
            is_passive=is_passive,
            passive_observed=passive_observed,
        ),
        track_c=TrackC(context_num=ctx_num, context_valid=ctx_valid, context_cat=ctx_cat),
    )


def _make_tier2_event_only_batch(B: int = 4, T: int = 5, M: int = 6) -> EventStateBatch:
    spec = DomainSpec(
        domain_id="vk_lsvd_stream",
        step_unit="week",
        entity_slots=(
            EntitySlotSpec("item_id", mode="hash_rq", vocab_size=1024, num_hashes=2),
            EntitySlotSpec("action_type", mode="id", vocab_size=8),
        ),
        event_attr_cols=(ColumnSpec("played_ratio", kind="numeric"),),
        event_ext_emb_dim=16,
        exposure_observability="randomized",
    )
    anchor_step = torch.tensor([25 + i for i in range(B)], dtype=torch.long)
    step_ids = anchor_step.unsqueeze(1) - torch.arange(T - 1, -1, -1, dtype=torch.long).unsqueeze(0)
    step_delta_t = torch.ones(B, T, dtype=torch.float32)
    pad_mask = torch.ones(B, dtype=torch.bool)
    step_present = torch.ones(B, T, dtype=torch.bool)

    event_mask = torch.ones(B, T, M, dtype=torch.bool)
    event_type = torch.ones(B, T, M, dtype=torch.long)
    sub_offset = torch.linspace(0.0, 1.0, M).view(1, 1, M).expand(B, T, M).clone()
    entity_ids = torch.stack(
        [
            torch.randint(0, 19_000_000, (B, T, M), dtype=torch.long),
            torch.randint(0, 8, (B, T, M), dtype=torch.long),
        ],
        dim=-1,
    )
    num_attrs = torch.rand(B, T, M, 1)
    attr_valid = torch.ones(B, T, M, 1, dtype=torch.bool)
    is_passive = torch.zeros(B, T, M, dtype=torch.bool)
    ext_emb = torch.randn(B, T, M, 16)

    return EventStateBatch(
        domain_id="vk_lsvd_stream",
        anchor_step=anchor_step,
        step_ids=step_ids,
        step_delta_t=step_delta_t,
        step_present=step_present,
        pad_mask=pad_mask,
        spec=spec,
        track_s=None,
        track_e=TrackE(
            event_mask=event_mask,
            event_type=event_type,
            sub_step_offset=sub_offset,
            entity_ids=entity_ids,
            num_attrs=num_attrs,
            attr_valid=attr_valid,
            is_passive=is_passive,
            passive_observed=step_present.clone(),
            ext_emb=ext_emb,
            ext_emb_cutoff=anchor_step.clone(),
        ),
    )


def test_world_contract_directory_is_self_contained_and_clean():
    """外拷纯净性门禁：world_contract/ 目录内严禁残留内部代号或绝对导入自身。"""
    pkg_dir = Path(__file__).resolve().parents[1] / "world_contract"
    forbidden = re.compile(
        r"(?:\bLUM|panel-lab)",
        re.IGNORECASE,
    )
    abs_import = re.compile(r"^\s*(?:from|import)\s+(?:experiments|world_contract)\b", re.MULTILINE)
    for path in sorted(pkg_dir.iterdir()):
        if not path.is_file() or path.suffix not in (".py", ".md"):
            continue
        text = path.read_text(encoding="utf-8")
        m_bad = forbidden.search(text)
        assert m_bad is None, f"{path.name} 残留内部关键词: {m_bad.group(0)!r}"
        if path.suffix == ".py":
            m_abs = abs_import.search(text)
            assert m_abs is None, f"{path.name} 存在非相对导入: {m_abs.group(0)!r}"


def test_self_check_entrypoint_passes():
    run_self_check()


def test_single_shared_world_model_core_across_all_tiers_and_domains():
    torch.manual_seed(7)
    K, d_model = 4, 32
    shared_core = ReferenceWorldModelCore(d_model=d_model, depth=2, heads=4)

    batches = [
        (_make_tier0_wide_batch(), 0),
        (_make_tier1_intraweek_batch(), 1),
        (_make_tier2_full_batch(), 2),
        (_make_tier2_event_only_batch(), 2),
    ]
    core_params_before = [p.detach().clone() for p in shared_core.parameters()]
    opt = torch.optim.AdamW(shared_core.parameters(), lr=1e-2)

    for batch, expected_tier in batches:
        validate_batch(batch, require_tier=expected_tier)
        assert batch.tier == expected_tier
        frontend = ReferenceFrontEnd(batch.spec, num_slots=K, d_model=d_model)
        seam_in = frontend(batch)
        validate_seam(seam_in, expected_k=K, expected_d=d_model)
        assert seam_in.state_slot_index == K - 1

        seam_out = shared_core(seam_in)
        validate_seam(seam_out, expected_k=K, expected_d=d_model)

        loss = seam_out.state_tokens.pow(2).mean()
        opt.zero_grad()
        loss.backward()
        for name, param in shared_core.named_parameters():
            assert param.grad is not None, f"参数 {name} 缺少梯度"
        opt.step()

    changed = sum(not torch.equal(a, b) for a, b in zip(core_params_before, shared_core.parameters()))
    assert changed == len(core_params_before)
    assert PARAM_GROUPS == ("frontend", "core", "pretext", "readout", "head")
    assert CONTRACT_VERSION == "1.0"


def test_pretext_plan_auto_switches_by_active_tracks():
    assert PretextMaskPlan.from_batch(_make_tier0_wide_batch()) == PretextMaskPlan(
        state_dist=True, future_entity=False, latent_jepa=True, cross_track_recon=True
    )
    assert PretextMaskPlan.from_batch(_make_tier2_full_batch()) == PretextMaskPlan(
        state_dist=True, future_entity=True, latent_jepa=True, cross_track_recon=True
    )
    assert PretextMaskPlan.from_batch(_make_tier2_event_only_batch()) == PretextMaskPlan(
        state_dist=False, future_entity=True, latent_jepa=True, cross_track_recon=False
    )


def test_unified_task_heads_and_relative_supervision_validation():
    torch.manual_seed(11)
    batch = _make_tier2_full_batch(B=4, T=4, M=8)
    frontend = ReferenceFrontEnd(batch.spec, num_slots=4, d_model=32)
    core = ReferenceWorldModelCore(d_model=32, depth=2, heads=4)
    seam = core(frontend(batch))

    tasks = (
        TaskSpec(
            "spend_drop", "binary", label_start_offset=1, label_end_offset=4, reveal_lag=4,
            decision_mode="autonomous", label_origin="native",
            task_factors=(("domain", "retail"), ("target", "spend"), ("action", "drop"), ("horizon", "4w")),
        ),
        TaskSpec(
            "tier_grade", "multiclass", label_start_offset=1, label_end_offset=4, reveal_lag=4,
            num_classes=6, decision_mode="autonomous", label_origin="derived",
        ),
        TaskSpec(
            "future_spend", "continuous_dist", label_start_offset=1, label_end_offset=4, reveal_lag=4,
            horizon=4, output_dim=2,
        ),
        TaskSpec(
            "sku_rec", "entity_ranking", label_start_offset=1, label_end_offset=1, reveal_lag=1,
            decision_mode="conditioned", label_origin="native",
        ),
    )
    cand_ids = torch.zeros(4, 5, 3, dtype=torch.long)
    cand_ids[..., 0] = torch.randint(1, 200, (4, 5))
    bundle = SupervisionBundle(
        anchor_step=batch.anchor_step.clone(),
        tasks=(
            TaskTarget(
                tasks[0],
                torch.tensor([1.0, 0.0, 1.0, 0.0]),
                batch.pad_mask.clone(),
                label_start=batch.anchor_step + 1,
                label_end=batch.anchor_step + 4,
                available_at=batch.anchor_step + 4,
            ),
            TaskTarget(tasks[1], torch.tensor([0, 3, 5, 0], dtype=torch.long), batch.pad_mask.clone()),
            TaskTarget(tasks[2], torch.randn(4, 4, 2), batch.pad_mask.view(4, 1, 1).expand(4, 4, 2).clone()),
            TaskTarget(
                tasks[3],
                torch.tensor([[1, 0, 0, 0, 0], [0, 1, 0, 0, 0], [0, 0, 1, 0, 0], [0, 0, 0, 0, 0]], dtype=torch.float32),
                batch.pad_mask.view(4, 1).expand(4, 5).clone(),
                candidate_entity_ids=cand_ids,
            ),
        ),
    )
    validate_supervision(batch, bundle)
    assert tasks[0].factor_dict()["horizon"] == "4w"

    head = ReferenceTaskHead(tasks, d_model=32, entity_encoder=frontend.entity_encoder)
    preds = head(seam, candidate_entity_ids={"sku_rec": cand_ids})
    assert preds["spend_drop"].shape == (4,)
    assert preds["tier_grade"].shape == (4, 6)
    assert preds["future_spend"].shape == (4, 4, 2)
    assert preds["sku_rec"].shape == (4, 5)


def test_pack_events_with_priority_protects_active_events_from_passive_flood():
    policies = (
        EventChannelPolicy(event_type_id=1, priority=0, max_quota=None, is_passive=False),
        EventChannelPolicy(event_type_id=2, priority=0, max_quota=None, is_passive=False),
        EventChannelPolicy(event_type_id=3, priority=1, max_quota=3, is_passive=True, dedup_passive=True),
    )
    raw = [
        *[RawEvent(3, sub_step_offset=0.1 * (i % 5), entity_ids=(100 + (i % 5), 9, 1), is_passive=True) for i in range(10)],
        RawEvent(1, sub_step_offset=0.05, entity_ids=(7, 1, 1), is_passive=False),
        RawEvent(2, sub_step_offset=0.50, entity_ids=(7, 2, 1), is_passive=False),
        RawEvent(1, sub_step_offset=0.95, entity_ids=(8, 1, 1), is_passive=False),
    ]
    packed = pack_events_with_priority(raw, max_events=8, policies=policies)
    assert len([e for e in packed if not e.is_passive]) == 3
    assert len([e for e in packed if e.is_passive]) == 3
    assert [e.sub_step_offset for e in packed] == sorted(e.sub_step_offset for e in packed)


def test_user_independence_passes_for_reference_and_catches_batchnorm():
    torch.manual_seed(3)
    batch = _make_tier2_full_batch(B=4, T=4, M=8)
    frontend = ReferenceFrontEnd(batch.spec, num_slots=4, d_model=32)
    core = ReferenceWorldModelCore(d_model=32, depth=2, heads=4)
    frontend.eval()
    core.eval()

    validate_user_independence(lambda b: core(frontend(b)), batch)

    class _LeakyBatchNormCore(nn.Module):
        def __init__(self, d: int):
            super().__init__()
            self.bn = nn.BatchNorm1d(d)

        def forward(self, b: EventStateBatch) -> torch.Tensor:
            seam = frontend(b)
            B, T, K, d = seam.tokens.shape
            return self.bn(seam.tokens.reshape(B * T * K, d)).reshape(B, T, K, d)

    leaky = _LeakyBatchNormCore(32)
    leaky.train()
    with pytest.raises(ContractViolation, match="跨用户"):
        validate_user_independence(leaky, batch)


def test_schema_fingerprint_invariant_to_domain_rename_but_sensitive_to_order_and_observability():
    b1 = _make_tier0_wide_batch(domain_id="site_alpha")
    b2 = _make_tier0_wide_batch(domain_id="site_beta")
    assert b1.spec.schema_fingerprint() == b2.spec.schema_fingerprint()

    reordered_spec = dataclasses.replace(b1.spec, numeric_cols=tuple(reversed(b1.spec.numeric_cols)))
    assert reordered_spec.schema_fingerprint() != b1.spec.schema_fingerprint()

    obs_spec = dataclasses.replace(b1.spec, exposure_observability="passive_logged")
    assert obs_spec.schema_fingerprint() != b1.spec.schema_fingerprint()


def test_layer0_safetensors_bundle_entity_tables_sha256_and_kcore_governance(tmp_path: Path):
    batch = _make_tier2_full_batch(B=4, T=4, M=8).slice_users(0, 3)
    t_buy = TaskSpec(
        "buy_next_week", "binary", label_start_offset=1, label_end_offset=1, reveal_lag=1,
        label_origin="native", task_factors=(("domain", "retail"), ("action", "buy")),
    )
    sup = SupervisionBundle(
        anchor_step=batch.anchor_step.clone(),
        tasks=(TaskTarget(t_buy, torch.tensor([1.0, 0.0, 1.0]), torch.ones(3, dtype=torch.bool)),),
    )

    root = tmp_path / "clean_bundle"
    write_bundle_split(
        root,
        spec=batch.spec,
        anchor_step=batch.anchor_step,
        user_ids=["u0", "u1", "u2"],
        step_ids=batch.step_ids,
        step_delta_t=batch.step_delta_t,
        step_present=batch.step_present,
        track_s=batch.track_s,
        track_e=batch.track_e,
        track_c=batch.track_c,
        supervision=sup,
        split="train",
        shard_size=2,
        license_id="CC-BY-4.0",
        k_core_audit=KCoreAudit(is_k_core_filtered=True, k_min=5, forbid_churn_tasks=True),
    )
    # 登记共享外部实体向量表
    write_entity_table(root, slot_id="sku_id", embeddings=torch.randn(32, 16), ext_emb_cutoff=30)
    spec_loaded, manifest = validate_bundle_manifest(root, verify_checksums=True)
    assert spec_loaded.schema_fingerprint() == batch.spec.schema_fingerprint()
    assert manifest.storage_format == "safetensors_v1"
    assert manifest.get_entity_table("sku_id") is not None

    # 反例：未声明实体槽写查表必须拦截
    with pytest.raises(ContractViolation, match="未在 DomainSpec 中声明"):
        write_entity_table(root, slot_id="unknown_slot", embeddings=torch.randn(8, 4), ext_emb_cutoff=30)

    # 反例：篡改特征分片后必须被 SHA256 门禁拦截
    shard_file = root / "features" / "train" / "shard_00000.safetensors"
    shard_file.write_bytes(shard_file.read_bytes() + b"corrupted")
    with pytest.raises(ContractViolation, match="SHA256"):
        validate_bundle_manifest(root, verify_checksums=True)

    # 反例：k-core 过滤数据禁止构造流失任务
    churn_task = TaskSpec(
        "user_churn_30d", "binary", label_start_offset=1, label_end_offset=4, reveal_lag=4,
        label_origin="derived", task_factors=(("action", "churn"),),
    )
    sup_churn = SupervisionBundle(
        anchor_step=batch.anchor_step.clone(),
        tasks=(TaskTarget(churn_task, torch.tensor([0.0, 1.0, 0.0]), torch.ones(3, dtype=torch.bool)),),
    )
    with pytest.raises(ContractViolation, match="k-core"):
        write_bundle_split(
            tmp_path / "kcore_churn_bundle",
            spec=batch.spec,
            anchor_step=batch.anchor_step,
            user_ids=["u0", "u1", "u2"],
            step_ids=batch.step_ids,
            step_delta_t=batch.step_delta_t,
            step_present=batch.step_present,
            track_s=batch.track_s,
            track_e=batch.track_e,
            track_c=batch.track_c,
            supervision=sup_churn,
            split="train",
            license_id="CC-BY-4.0",
            k_core_audit=KCoreAudit(is_k_core_filtered=True, k_min=5, forbid_churn_tasks=True),
        )


def test_core_artifact_cross_project_convergence_and_tamper_detection(tmp_path: Path):
    """跨项目主干合流协议正反例：strict 加载 + 黄金 Seam 数值对账 + 篡改/漂移拦截。"""
    torch.manual_seed(21)
    batch = _make_tier2_full_batch(B=4, T=4, M=8)
    fe = ReferenceFrontEnd(batch.spec, num_slots=4, d_model=32)
    core = ReferenceWorldModelCore(d_model=32, depth=2, heads=4)
    fe.eval()
    core.eval()
    seam_in = fe(batch)

    adir = tmp_path / "core_pkg"
    manifest = save_core_artifact(
        adir,
        core,
        arch_name="factored_causal_v1",
        d_model=32,
        num_slots=4,
        layers=2,
        heads=4,
        extra_config={"attention": "factored"},
        golden_input_seam=seam_in,
        trained_domains=["yambda", "vk_lsvd"],
        license_id="Apache-2.0",
    )
    assert manifest.state_slot_index == 3

    # 正例：跨项目全新实例 strict 加载 + 黄金向量对账通过
    loaded_m = validate_core_artifact(
        adir,
        core_builder=lambda m: ReferenceWorldModelCore(d_model=m.d_model, depth=m.layers, heads=m.heads),
        verify_checksums=True,
    )
    assert loaded_m.core_fingerprint == manifest.core_fingerprint

    # 反例 A：权重文件被篡改必须被 SHA256 拦截
    w_file = adir / "core.safetensors"
    orig_bytes = w_file.read_bytes()
    w_file.write_bytes(orig_bytes + b"tamper")
    with pytest.raises(ContractViolation, match="SHA256"):
        validate_core_artifact(adir, verify_checksums=True)
    w_file.write_bytes(orig_bytes)

    # 反例 B：另一项目主干实现数值漂移必须被黄金对账拦截
    class _DriftedCore(ReferenceWorldModelCore):
        def forward(self, seam):
            out = super().forward(seam)
            return out.with_tokens(out.tokens + 0.1 * out.step_valid.unsqueeze(-1).unsqueeze(-1).float())

    with pytest.raises(ContractViolation, match="黄金对账失败"):
        validate_core_artifact(
            adir,
            core_builder=lambda m: _DriftedCore(d_model=m.d_model, depth=m.layers, heads=m.heads),
            verify_checksums=True,
        )


def test_contract_rejects_all_leakage_and_corruption_anti_examples():
    b_hist_leak = _make_tier0_wide_batch()
    assert b_hist_leak.track_s is not None and b_hist_leak.track_s.hist_label_valid is not None
    b_hist_leak.track_s.hist_label_valid[0, -1, 0] = True
    with pytest.raises(ContractViolation, match="未遮蔽"):
        validate_batch(b_hist_leak)

    b_multi = _make_tier1_intraweek_batch()
    b_multi.step_ids[2, -1] = b_multi.anchor_step[2] + 1
    with pytest.raises(ContractViolation, match="有效输入步 > anchor_step"):
        validate_batch(b_multi)

    b_ctx_leak = _make_tier2_full_batch()
    bad_ctx_spec = dataclasses.replace(
        b_ctx_leak.spec,
        context_num_cols=(ColumnSpec("m1_spend", kind="numeric", available_at=31),),
    )
    with pytest.raises(ContractViolation, match="available_at"):
        validate_batch(dataclasses.replace(b_ctx_leak, spec=bad_ctx_spec))

    b_ext_leak = _make_tier2_event_only_batch()
    assert b_ext_leak.track_e is not None and isinstance(b_ext_leak.track_e.ext_emb_cutoff, torch.Tensor)
    b_ext_leak.track_e.ext_emb_cutoff[1] = b_ext_leak.anchor_step[1] + 1
    with pytest.raises(ContractViolation, match="ext_emb_cutoff"):
        validate_batch(b_ext_leak)

    b_label_attach = _make_tier0_wide_batch()
    setattr(b_label_attach, "label", torch.zeros(b_label_attach.batch_size))
    with pytest.raises(ContractViolation, match="红线 2"):
        validate_batch(b_label_attach)

    b_ok = _make_tier0_wide_batch()
    bad_task = TaskSpec("churn", "binary", label_start_offset=0, label_end_offset=3, reveal_lag=3)
    with pytest.raises(ContractViolation, match="label_start_offset"):
        validate_supervision(
            b_ok,
            SupervisionBundle(
                anchor_step=b_ok.anchor_step.clone(),
                tasks=(TaskTarget(bad_task, torch.zeros(b_ok.batch_size), b_ok.pad_mask.clone()),),
            ),
        )

    ok_task = TaskSpec("churn", "binary", label_start_offset=1, label_end_offset=3, reveal_lag=3)
    with pytest.raises(ContractViolation, match="label_start <= anchor_step"):
        validate_supervision(
            b_ok,
            SupervisionBundle(
                anchor_step=b_ok.anchor_step.clone(),
                tasks=(TaskTarget(ok_task, torch.zeros(b_ok.batch_size), b_ok.pad_mask.clone(), label_start=b_ok.anchor_step.clone()),),
            ),
        )

    b_env = _make_tier2_full_batch()
    assert b_env.track_e is not None and b_env.track_e.passive_observed is not None
    b_env.track_e.passive_observed[0, 0] = False
    with pytest.raises(ContractViolation, match="环境可见度冲突"):
        validate_batch(b_env)

    bad_cond = TaskSpec(
        "click_resp", "binary", label_start_offset=1, label_end_offset=1, reveal_lag=1, decision_mode="conditioned"
    )
    with pytest.raises(ContractViolation, match="决策模式冲突"):
        validate_supervision(
            b_ok,
            SupervisionBundle(
                anchor_step=b_ok.anchor_step.clone(),
                tasks=(TaskTarget(bad_cond, torch.zeros(b_ok.batch_size), b_ok.pad_mask.clone()),),
            ),
        )

    b_dirty_zero = _make_tier0_wide_batch()
    assert b_dirty_zero.track_s is not None
    b_dirty_zero.track_s.numeric[1, 2, 0, 3] = 9.9
    with pytest.raises(ContractViolation, match="必须置为 0.0"):
        validate_batch(b_dirty_zero)

    b_nan = _make_tier1_intraweek_batch()
    assert b_nan.track_s is not None
    b_nan.track_s.numeric[0, 0, 0, 0] = float("nan")
    with pytest.raises(ContractViolation, match="NaN 或 Inf"):
        validate_batch(b_nan)

    b_quota = _make_tier2_full_batch()
    assert b_quota.track_e is not None
    b_quota.track_e.event_mask[0, 0, :6] = True
    b_quota.track_e.event_type[0, 0, 2:6] = 3
    with pytest.raises(ContractViolation, match="max_quota"):
        validate_batch(b_quota)
