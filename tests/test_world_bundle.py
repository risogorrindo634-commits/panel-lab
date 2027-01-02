#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""WM-Contract v1 safetensors_v1 成品包读取器、事件通道打包器与红线反例测试。"""
from __future__ import annotations

from pathlib import Path

import pytest
import torch

from model.world_bundle import (
    RawEventRecord,
    WorldBundleReader,
    iter_world_minibatches,
    pack_step_events,
)
from model.world_model import (
    EventNativeFrontEnd,
    PairwiseHSTUWorldModelCore,
    UserBehaviorWorldModel,
)
from world_contract import (
    ColumnSpec,
    ContractViolation,
    DomainSpec,
    EntitySlotSpec,
    EventChannelPolicy,
    SupervisionBundle,
    TaskSpec,
    TaskTarget,
    TrackC,
    TrackE,
    TrackS,
    make_anchor_steps,
    validate_batch,
    validate_supervision,
    validate_user_independence,
    write_bundle_split,
    write_entity_state_table,
    write_entity_table,
)


def test_pack_step_events_priority_quota_and_passive_dedup() -> None:
    """验证通道优先级、被动曝光去重与配额上限裁剪：被动曝光绝不挤占高意图主动事件。"""
    policies = (
        EventChannelPolicy(event_type_id=1, priority=0, max_quota=None, is_passive=False, dedup_passive=False),
        EventChannelPolicy(event_type_id=2, priority=5, max_quota=2, is_passive=True, dedup_passive=True),
    )
    raw = [
        RawEventRecord(event_type=2, sub_step_offset=0.10, entity_ids=(10,), is_passive=True),
        RawEventRecord(event_type=2, sub_step_offset=0.15, entity_ids=(10,), is_passive=True),  # 重复曝光 -> 去重
        RawEventRecord(event_type=2, sub_step_offset=0.20, entity_ids=(11,), is_passive=True),
        RawEventRecord(event_type=2, sub_step_offset=0.30, entity_ids=(12,), is_passive=True),  # 超配额 2 -> 保留最近 11, 12
        RawEventRecord(event_type=1, sub_step_offset=0.25, entity_ids=(99,), is_passive=False),
        RawEventRecord(event_type=1, sub_step_offset=0.80, entity_ids=(98,), is_passive=False),
    ]
    packed = pack_step_events(raw, max_events=3, policies=policies)
    assert len(packed) == 3
    # 2 条高优主动事件必须全部保留，剩余 1 槽留给最新被动曝光（entity 12），且最终按时间升序
    assert [e.entity_ids[0] for e in packed] == [99, 12, 98]
    offsets = [e.sub_step_offset for e in packed]
    assert offsets == sorted(offsets)


def test_world_bundle_reader_end_to_end_and_test_label_guard(tmp_path: Path) -> None:
    """端到端闭环：落盘 safetensors_v1 -> 只读校验加载 -> 静态微批补齐 -> V3 世界模型前向 + 01§8 规则 2 反例。"""
    torch.manual_seed(41)
    B, T, M, D_ext = 6, 4, 5, 16
    spec = DomainSpec(
        domain_id="vk_world_e2e_demo",
        step_unit="week",
        numeric_cols=(ColumnSpec("num_0", group_id=0), ColumnSpec("num_1", group_id=1)),
        categorical_cols=(ColumnSpec("cat_0", kind="enum", n_values=4),),
        entity_slots=(
            EntitySlotSpec("item_id", mode="ext_emb", ext_emb_dim=D_ext, provenance="pure_content"),
            EntitySlotSpec("author_id", mode="hash_rq", vocab_size=32, num_hashes=2),
        ),
        event_attr_cols=(ColumnSpec("played_ratio"),),
        event_ext_emb_dim=D_ext,
        event_entity_state_dim=3,
        context_num_cols=(ColumnSpec("ctx_0"),),
        forbidden_source_cols=("train_interactions_rank",),
        exposure_observability="passive_logged",
    )

    step_ids = torch.arange(17, 17 + T, dtype=torch.long).unsqueeze(0).expand(B, T).clone()
    step_dt = torch.ones(B, T)
    step_present = torch.ones(B, T, dtype=torch.bool)
    ts = TrackS(
        numeric=torch.randn(B, T, 1, 2),
        numeric_valid=torch.ones(B, T, 1, 2, dtype=torch.bool),
        sub_step_present=torch.ones(B, T, 1, dtype=torch.bool),
        categorical=torch.randint(0, 4, (B, T, 1, 1)),
    )
    ev_mask = torch.zeros(B, T, M, dtype=torch.bool)
    ev_mask[:, :, :3] = True
    te = TrackE(
        event_mask=ev_mask,
        event_type=torch.where(ev_mask, torch.ones(B, T, M, dtype=torch.long), torch.zeros(B, T, M, dtype=torch.long)),
        sub_step_offset=torch.rand(B, T, M) * ev_mask.float(),
        entity_ids=torch.stack([torch.randint(0, 24, (B, T, M)), torch.randint(0, 32, (B, T, M))], dim=-1) * ev_mask.unsqueeze(-1).long(),
        num_attrs=torch.rand(B, T, M, 1) * ev_mask.unsqueeze(-1).float(),
        attr_valid=ev_mask.unsqueeze(-1).clone(),
        is_passive=torch.zeros(B, T, M, dtype=torch.bool),
        passive_observed=torch.ones(B, T, dtype=torch.bool),
        ext_emb=None,  # 走共享 entity_tables 在线查表
        ext_emb_cutoff=20,
        entity_state=torch.randn(B, T, M, 3) * ev_mask.unsqueeze(-1).float(),
        entity_state_valid=ev_mask.unsqueeze(-1).expand(B, T, M, 3).clone(),
        event_delta_t=torch.rand(B, T, M) * 10.0 * ev_mask.float(),
    )
    tc = TrackC(
        context_num=torch.randn(B, 1, 1),
        context_valid=torch.ones(B, 1, 1, dtype=torch.bool),
    )

    t_bin = TaskSpec("drop_50", "binary", label_start_offset=1, label_end_offset=4, reveal_lag=4)
    t_rk = TaskSpec("next_video", "entity_ranking", label_start_offset=1, label_end_offset=4, reveal_lag=4)
    t_up = TaskSpec("promo_resp", "uplift", label_start_offset=1, label_end_offset=2, reveal_lag=2, output_dim=2)
    sup = SupervisionBundle(
        anchor_step=make_anchor_steps(20, B),
        tasks=(
            TaskTarget(spec=t_bin, values=torch.randint(0, 2, (B,)).float(), valid_mask=torch.ones(B, dtype=torch.bool)),
            TaskTarget(
                spec=t_rk,
                values=torch.randint(0, 2, (B, 4)).float(),
                valid_mask=torch.ones(B, 4, dtype=torch.bool),
                candidate_ext_emb=torch.randn(B, 4, D_ext),
            ),
            TaskTarget(
                spec=t_up,
                values=torch.randn(B),
                valid_mask=torch.ones(B, dtype=torch.bool),
                treatment_arm=torch.randint(0, 2, (B,)),
            ),
        ),
    )

    bdir = tmp_path / "vk_bundle"
    for split_name in ("train", "test"):
        write_bundle_split(
            bdir,
            spec=spec,
            anchor_step=20,
            user_ids=[f"{split_name}_u{i}" for i in range(B)],
            step_ids=step_ids,
            step_delta_t=step_dt,
            step_present=step_present,
            track_s=ts,
            track_e=te,
            track_c=tc,
            supervision=sup,
            split=split_name,
            shard_size=4,
            license_id="Apache-2.0",
        )
    emb_table = torch.randn(24, D_ext)
    write_entity_table(bdir, slot_id="item_id", embeddings=emb_table, ext_emb_cutoff=20, provenance="pure_content")
    write_entity_state_table(bdir, slot_id="author_id", states=torch.randn(32, 21, 3), max_step_cutoff=20)

    reader = WorldBundleReader(bdir, verify_checksums=True)
    tables = reader.load_entity_tables()
    st_tables = reader.load_entity_state_tables()
    assert tables["item_id"].shape == (24, D_ext)
    assert st_tables["author_id"].shape == (32, 21, 3)

    # 1. 红线 2（01 §8 规则 2）反例：默认严禁读取 test 标签分片
    with pytest.raises(ContractViolation, match="01 §8 规则 2"):
        reader.load_supervision_shard("test", 0)

    # test 特征分片可正常用于离线推理（不触碰 label_vault）
    test_feat, test_ids = reader.load_feature_shard("test", 0)
    assert len(test_ids) == 4 and test_feat.batch_size == 4

    # 2. 训练集分片加载 + 尾批静态补齐（4 -> 4；尾片 2 -> 补齐至 4）+ V3 世界模型前向
    fe = EventNativeFrontEnd(spec, num_slots=4, d_model=32, external_tables=tables, preserve_event_stream=True)
    core = PairwiseHSTUWorldModelCore(d_model=32, depth=2, event_layers=2, heads=4, dropout=0.0)
    wm = UserBehaviorWorldModel(fe, core, autonomous_tasks=(t_bin, t_up), content_dim=D_ext, ranking_heads=4)
    wm.eval()

    total_real = 0
    for shard_idx in range(len(reader.split_manifest("train").feature_shards)):
        fb, _ = reader.load_feature_shard("train", shard_idx)
        sb = reader.load_supervision_shard("train", shard_idx, feature_batch=fb)
        for mb_feat, mb_sup in iter_world_minibatches(fb, batch_size=4, supervision=sb, pad_last=True):
            assert mb_feat.batch_size == 4
            assert mb_sup is not None
            validate_batch(mb_feat)
            validate_supervision(mb_feat, mb_sup)
            total_real += int(mb_feat.pad_mask.sum().item())

            seam_out = wm.forward_seam(mb_feat)
            preds = wm.predict_autonomous(seam_out)
            assert preds["drop_50"].shape == (4,)
            assert preds["promo_resp"].shape == (4, 2)

            # 在线查表取出零 dropout 历史内容向量，喂给 V3 Pairwise 排序头
            assert mb_feat.track_e is not None
            hist_emb = tables["item_id"][mb_feat.track_e.entity_ids[:, :, :, 0]].reshape(4, T * M, D_ext)
            hist_emb = hist_emb * mb_feat.track_e.event_mask.reshape(4, T * M, 1).float()
            rk_tgt = [t for t in mb_sup.tasks if t.spec.name == "next_video"][0]
            assert rk_tgt.candidate_ext_emb is not None
            scores = wm.head["entity_ranking"](
                seam_out,
                hist_emb=hist_emb,
                cand_emb=rk_tgt.candidate_ext_emb,
                cand_scalars=torch.zeros(4, 4, 1),
            )
            assert scores.shape == (4, 4) and torch.isfinite(scores).all()
            validate_user_independence(lambda b: wm.forward_seam(b), mb_feat)

    assert total_real == B


def test_load_entity_state_tables_rejects_shape_mismatch(tmp_path: Path) -> None:
    """反例：entity_state_table 实际张量形状与 manifest 声明不符时须立即拒绝。"""
    import json
    from safetensors.torch import save_file as save_safetensors

    spec = DomainSpec(
        domain_id="state_shape_check",
        step_unit="week",
        numeric_cols=(ColumnSpec("num_0"),),
        entity_slots=(EntitySlotSpec("author_id", mode="id", vocab_size=10),),
    )
    B, T = 2, 3
    bdir = tmp_path / "bad_state_bundle"
    write_bundle_split(
        bdir,
        spec=spec,
        anchor_step=10,
        user_ids=["u0", "u1"],
        step_ids=torch.arange(8, 11).unsqueeze(0).expand(B, T).clone(),
        step_delta_t=torch.ones(B, T),
        step_present=torch.ones(B, T, dtype=torch.bool),
        track_s=TrackS(
            numeric=torch.randn(B, T, 1, 1),
            numeric_valid=torch.ones(B, T, 1, 1, dtype=torch.bool),
            sub_step_present=torch.ones(B, T, 1, dtype=torch.bool),
        ),
        split="train",
        shard_size=2,
        license_id="Apache-2.0",
    )
    write_entity_state_table(bdir, slot_id="author_id", states=torch.randn(10, 11, 3), max_step_cutoff=10)
    # 篡改张量形状并更新 manifest checksum，仅保留错误的 shape 元数据以单独验证形状核对
    st_path = bdir / "entity_state_tables" / "author_id.safetensors"
    save_safetensors({"states": torch.randn(10, 11, 4)}, str(st_path))
    mpath = bdir / "bundle_manifest.json"
    manifest_data = json.loads(mpath.read_text(encoding="utf-8"))
    from world_contract.bundle import compute_file_sha256

    sha, sz = compute_file_sha256(st_path)
    manifest_data["entity_state_tables"][0]["file"]["sha256"] = sha
    manifest_data["entity_state_tables"][0]["file"]["size_bytes"] = sz
    mpath.write_text(json.dumps(manifest_data, ensure_ascii=False, indent=2), encoding="utf-8")

    reader = WorldBundleReader(bdir, verify_checksums=True)
    with pytest.raises(ContractViolation, match="形状"):
        reader.load_entity_state_tables()
