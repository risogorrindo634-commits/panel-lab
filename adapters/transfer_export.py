"""01§8–10。负责人指定的隔离开发。仅从已核验的训练周表派生三路隔离视图。"""
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from adapters import first_round as first, panels, taste, training_export as tx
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
    return selected, percent, supervised


def project(stream, selected, fitted, out):
    """训练用户先按历史入组和固定哈希抽样。后四周只进独立标签函数。"""
    selected, percent, supervised = _selection(selected)
    expanded = supervised != percent
    anchor = layout.HISTORY_TRANSFER if expanded else layout.TRANSFER
    users, values, present, labels = [], [], [], []
    for ids, base, detail in stream:
        q = base[:, :16, 2].astype(np.int64)
        days = detail[:, :16, 7:14]
        first.require(q.shape == (len(ids), 16) and np.array_equal(q, base[:, :16, 2])
                      and (q >= 0).all() and (days >= 0).all() and np.array_equal(days.sum(2), q)
                      and all(panels.split_of(u) == "train" for u in ids), "01§8：训练分片或合格播放日计数错误")
        keep = np.array([keep_fraction(u, percent / 100, "ladder") for u in ids]) & (q[:, 8:12].sum(1) >= 20)
        # 01 §8。外圈留出用户完全不落盘。外圈训练用户只有前十二周的特征。
        labeled = keep & np.array([keep_fraction(u, supervised / 100, "ladder") for u in ids])
        if expanded:
            keep &= labeled | np.array([not keep_fraction(u, .25, "val_split") for u in ids])
        if not keep.any():
            continue
        x, p = first.feature_block(base[keep, :12], detail[keep, :12], 11, training=True)
        values.append(x)
        present.append(p)
        users.extend(np.asarray(ids)[keep])
        if labeled.any():
            aux = panels.auxiliary_targets(q[labeled], days[labeled], 11)
            labels.append(pd.DataFrame(dict(user_id=np.asarray(ids)[labeled],
                                            drop_50=panels.target(q[labeled], 11),
                                            drop_75=aux["drop_75"], drop_days_50=aux["drop_days_50"])))
    first.require(users and users == sorted(set(users)), "01§8：迁移训练用户为空、重复或乱序")
    first.require(labels, "01§8：缺少监督用户")
    y = pd.concat(labels, ignore_index=True)
    x, p = np.concatenate(values), np.concatenate(present)
    val = np.array([keep_fraction(u, .25, "val_split") for u in users])
    held = np.array([keep_fraction(u, .25, "val_split") for u in y.user_id])
    first.require(all(set(y.loc[m, t]) == {0, 1} for t in layout.TRANSFER_TASKS for m in (held, ~held))
                  and not y.isna().any().any(), "01§8：任务未揭晓或训练、留出缺类")
    columns = first.first_columns()
    meta = dict(contract_version="1.9", schema_version="panel-2", period_unit="week", n_periods=12,
                dataset=first.DATASET, anchor=anchor, feature_start=0, feature_end=11,
                columns=columns, static=[], fitted=[fitted])
    hashes = []
    for task in layout.TRANSFER_TASKS:
        for role in ("train", "inference"):
            path = out / "views" / "W11" / task / role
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
            spec = dict(name=task, label_start=12, label_end=15, available_at=15)
            tx.save(path / "meta.json", dict(meta, tasks=[spec]))
            panel = first.DATASET + "/" + anchor
            tx.save(path / "receipt.json", dict(validated=panel, role=role, files=manifest(path)))
            first.require(verify_view(path, panel, role), "01§10：迁移投影回执错误")
            hashes.append(view_digest(path))
    evidence = dict(selected, transfer=(layout.HISTORY_SIZES if expanded else layout.TRANSFER_SIZES)[percent])
    tx.save(out / "coverage.json", evidence)
    row = dict(anchor="W11", role="train", feature_end=11, eval_users_sha256=None, view_sha256=tx._digest(hashes))
    tx.save(out / "catalog.json", dict(evidence_sha256=tx._digest(evidence), views=[row]))


def prepare(*, trust, inputs, source, plan, output):
    """00§5.3。独立准备身份只认登记过的训练输入，绝不消费研究端暂存的标签。"""
    release = first._authority(trust)
    roots = (trust, inputs, source, plan, output)
    first.require(all(isinstance(p, Path) and p == p.resolve() for p in roots)
                  and len(set(roots)) == len(roots) and all(a not in b.parents for a in roots for b in roots)
                  and not os.path.lexists(output)
                  and all(not os.access(p, os.W_OK) for p in (source, source.parent, plan, plan.parent)),
                  "01§4：准备目录重合、登记可写或目标已存在")
    recorded, selected = tx.document(source), tx.document(plan)
    first.require(tx._check_plan(recorded, _selection(selected)[0]) == [11] and recorded["dataset"] == first.DATASET
                  and selected["available_at"] == {"11": 15}, "01§8：需要已登记的完整首窗")
    files = tx._files(inputs, recorded)
    initial = tx._seal(files, 1)
    first.require(tx._digest(initial) == recorded["source_sha256"], "01§10：来源摘要不符")
    fitted, _ = taste.read_record(files["weekly"])
    with TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / "export"
        stream = tx._music(files["weekly"], recorded["training_cutoff"])
        project(tx._bound(stream, recorded["population_sha256"]), selected, fitted, staged)
        first.require(initial == tx._seal(files, 1) and first._authority(trust) == release
                      and recorded == tx.document(source) and selected == tx.document(plan),
                      "01§10：生成期间来源或版本变化")
        staged.rename(output)
