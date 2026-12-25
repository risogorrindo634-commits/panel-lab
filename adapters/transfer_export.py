"""01§8–10。负责人指定的隔离开发。仅从已核验的训练周表派生各任务隔离视图。"""
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from adapters import first_round as first, panels, training_export as tx
from panel_io import taste as layout
from panel_io.hashing import keep_fraction
from panel_io.views import manifest, verify_view, view_digest


def _selection(plan):
    """01 §8。只剥离已登记的人群比例，原计划的任务、窗口和来源仍逐项对账。"""
    selected = dict(plan)
    percent = selected.pop("transfer_percent", 1)
    first.require(type(percent) is int and percent in layout.TRANSFER_SIZES, "未知迁移采样比例")
    supervised = selected.pop("supervised_percent", percent)
    first.require(type(supervised) is int and supervised in (1, percent), "未登记的监督比例")
    sparse = selected.pop("include_sparse", False)
    first.require(type(sparse) is bool and (not sparse or supervised == 1), "低活跃历史须固定 1% 监督")
    return selected, percent, supervised, sparse


def project(stream, selected, fitted, out):
    """训练用户先按历史入组和固定哈希抽样。后四周只进独立标签函数。"""
    selected, percent, supervised, sparse = _selection(selected)
    dataset = selected["dataset"]
    domain, tasks = layout.TRANSFER_PROFILES[dataset]
    music = dataset == first.DATASET
    ends = selected.get("train_ends")
    first.require(type(ends) is list and len(ends) == 1 and type(ends[0]) is int
                  and selected["available_at"] == {str(ends[0]): ends[0]+4},
                  "01 §8：迁移需要完整且已揭晓的单窗")
    end = ends[0]
    stop = end + 5
    expanded = sparse or supervised != percent
    mode = (layout.SPARSE_SIZES if sparse else layout.HISTORY_SIZES if expanded else layout.TRANSFER_SIZES)[percent]
    if not music:
        mode = mode.replace("next-yambda-", "next-weekly-")
    first.require(layout.accepts(dataset, mode, end), "01§8：迁移档位与时点不符")
    anchor = layout.transfer_anchor(mode, end)
    users, values, present, labels = [], [], [], []
    for ids, base, detail in stream:
        q = base[:, :stop, 2].astype(np.int64)
        first.require((detail is not None) == music, "01§8：来源与周表布局不符")
        days = detail[:, :stop, 7:14] if music else None
        first.require(q.shape == (len(ids), stop) and np.array_equal(q, base[:, :stop, 2])
                      and (q >= 0).all() and (not music or ((days >= 0).all() and np.array_equal(days.sum(2), q)))
                      and all(panels.split_of(u, domain) == "train" for u in ids), "01§8：训练分片或合格播放日计数错误")
        keep = np.array([keep_fraction(u, percent / 100, "ladder") for u in ids])
        qualified = q[:, end-3:end+1].sum(1) >= 20
        # 04 §4。仅凭可见的历史事件入组，排除整个观测窗内从未出现的用户。
        keep &= (base[:, end-11:end+1, 0] > 0).any(1) if sparse else qualified
        # 01 §8。外圈留出用户完全不落盘。外圈训练用户只有前十二周的特征。
        labeled = keep & qualified & np.array([keep_fraction(u, supervised / 100, "ladder") for u in ids])
        if expanded:
            keep &= labeled | np.array([not keep_fraction(u, .25, "val_split") for u in ids])
        if not keep.any():
            continue
        # 01 §8。只为整月形状补零，回填金丝雀也不接收锚点之后的行为。
        history = base[keep, :end+1]
        if (end + 1) % 4:
            history = np.pad(history, ((0, 0), (0, (-end-1) % 4), (0, 0)))
        x, p = tx._features(history, detail[keep, :end+1] if music else None, end)
        values.append(x)
        present.append(p)
        users.extend(np.asarray(ids)[keep])
        if labeled.any():
            counts = q[labeled]
            row = dict(user_id=np.asarray(ids)[labeled], drop_50=panels.target(counts, end))
            if music:
                aux = panels.auxiliary_targets(counts, days[labeled], end)
                row.update(drop_75=aux["drop_75"], drop_days_50=aux["drop_days_50"])
            else:
                # 01§8。周表没有逐日证据，只派生同一合格人群的重度衰退。
                row["drop_75"] = pd.array(4 * counts[:, end+1:stop].sum(1)
                                          < counts[:, end-3:end+1].sum(1), dtype="Int8")
            labels.append(pd.DataFrame(row))
    first.require(users and users == sorted(set(users)), "01§8：迁移训练用户为空、重复或乱序")
    first.require(labels, "01§8：缺少监督用户")
    y = pd.concat(labels, ignore_index=True)
    x, p = np.concatenate(values), np.concatenate(present)
    val = np.array([keep_fraction(u, .25, "val_split") for u in users])
    held = np.array([keep_fraction(u, .25, "val_split") for u in y.user_id])
    first.require(all(set(y.loc[m, t]) == {0, 1} for t in tasks for m in (held, ~held))
                  and not y.isna().any().any(), "01§8：任务未揭晓或训练、留出缺类")
    columns = first.first_columns() if music else tx._vk_columns()
    meta = dict(contract_version="1.9", schema_version="panel-2", period_unit="week", n_periods=12,
                dataset=dataset, anchor=anchor, feature_start=end-11, feature_end=end,
                columns=columns, static=[], fitted=[fitted])
    hashes = []
    for task in tasks:
        for role in ("train", "inference"):
            path = out / "views" / f"W{end}" / task / role
            (path / "features").mkdir(parents=True)
            take = val if role == "inference" else np.ones(len(users), dtype=bool)
            tx._write_part(path, 0, [c["name"] for c in columns], np.asarray(users)[take], x[take], p[take])
            if role == "train":
                pd.DataFrame({"user_id": y.user_id, "split": "train", task: y[task]}).to_parquet(
                    path / "labels.parquet", index=False)
            else:
                (path / "eval_users").mkdir()
                pd.DataFrame({"user_id": np.asarray(users)[val]}).to_parquet(
                    path / "eval_users" / (task + ".parquet"), index=False)
            spec = dict(name=task, label_start=end+1, label_end=end+4, available_at=end+4)
            tx.save(path / "meta.json", dict(meta, tasks=[spec]))
            panel = dataset + "/" + anchor
            tx.save(path / "receipt.json", dict(validated=panel, role=role, files=manifest(path)))
            first.require(verify_view(path, panel, role), "01§10：迁移投影回执错误")
            hashes.append(view_digest(path))
    evidence = dict(selected, transfer=mode)
    tx.save(out / "coverage.json", evidence)
    row = dict(anchor=f"W{end}", role="train", feature_end=end, eval_users_sha256=None, view_sha256=tx._digest(hashes))
    tx.save(out / "catalog.json", dict(evidence_sha256=tx._digest(evidence), views=[row]))


def prepare(*, trust, inputs, source, plan, output, workers=1):
    """00§5.3。独立准备身份只认登记过的训练输入，绝不消费研究端暂存的标签。"""
    # 01§10。并行仅覆盖只读摘要和各自独占暂存文件的周聚合，按原周序合并。
    first.require(type(workers) is int and workers > 0, "迁移准备并行度必须为正整数")
    release = first._authority(trust)
    roots = (trust, inputs, source, plan, output)
    first.require(all(isinstance(p, Path) and p == p.resolve() for p in roots)
                  and len(set(roots)) == len(roots) and all(a not in b.parents for a in roots for b in roots)
                  and not os.path.lexists(output)
                  and all(not os.access(p, os.W_OK) for p in (source, source.parent, plan, plan.parent)),
                  "01§4：准备目录重合、登记可写或目标已存在")
    recorded, selected = tx.document(source), tx.document(plan)
    ends = tx._check_plan(recorded, _selection(selected)[0])
    first.require(len(ends) == 1
                  and selected["available_at"] == {str(ends[0]): ends[0]+4}, "01§8：需要已登记的完整单窗")
    files = tx._files(inputs, recorded)
    initial = tx._seal(files, workers)
    first.require(tx._digest(initial) == recorded["source_sha256"], "01§10：来源摘要不符")
    with TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / "export"
        stream, fitted = tx.training_stream(recorded, files, tmp, workers)
        project(tx._bound(stream, recorded["population_sha256"]), selected, fitted, staged)
        first.require(initial == tx._seal(files, workers) and first._authority(trust) == release
                      and recorded == tx.document(source) and selected == tx.document(plan),
                      "01§10：生成期间来源或版本变化")
        staged.rename(output)
