"""00§5.3、01§8–10：独立准备端按已登记的训练清单生成投影，不挂评测材料。

负责人指派的适配分支。复用原任务、切分、回填金丝雀和主指标口径。只有安装的外网档
能执行准备入口。每批只投递自己的纯训练目录，不扫描相邻的测试、备用或锁定目录。
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import fcntl
import os
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from adapters import first_round as first, panels, taste, vk, vk_complete
from adapters.first_round import canonical, checked_file, checked_hash, document, require, save
from panel_io import integrity
from panel_io.bridge import VK_CLUSTERS, VK_CLUSTER_GROUP
from panel_io.views import manifest, verify_view, view_digest


def _digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def _check_plan(source, selected):
    """01§2.1：独立重算日期约束。搜索端只能从已登记且负例可见的训练窗中选择。"""
    fields = {"dataset", "task", "data_version", "source_sha256", "population_sha256", "history_weeks",
              "complete_weeks", "training_cutoff", "available_at", "negatives_observable", "qualified_column"}
    require(set(source) == fields and source["task"] == panels.TASK
            and type(source["history_weeks"]) is int and source["history_weeks"] == first.HISTORY
            and source["qualified_column"] == "c_002" and checked_hash(source["source_sha256"])
            and checked_hash(source["population_sha256"]) and type(source["data_version"]) is str
            and source["data_version"].strip(), "训练来源不完整")
    weeks = source["complete_weeks"]
    require(type(weeks) is list and all(type(w) is int for w in weeks) and weeks == list(range(len(weeks)))
            and len(weeks) >= 16 and type(source["training_cutoff"]) is int
            and weeks[-1] <= source["training_cutoff"], "非完整训练周或越过监督截止")
    ends = selected.get("train_ends")
    require(type(ends) is list and ends and all(type(e) is int and first.HISTORY - 1 <= e and e+4 <= weeks[-1]
            and source["negatives_observable"].get(str(e)) is True
            and type(source["available_at"].get(str(e))) is int
            and e + 4 <= source["available_at"][str(e)] <= source["training_cutoff"] for e in ends)
            and ends == sorted(set(ends)), "所选锚点有缺周、未登记、负例未知或监督未到期")
    require(max(source["available_at"][str(e)] for e in ends) == source["available_at"][str(ends[-1])],
            "历史监督不能晚于末窗训练时点")
    expected = dict(source, schema_version="m9-public-training-v1", train_ends=ends, negatives_observable=True,
                    available_at={str(e): source["available_at"][str(e)] for e in ends})
    require(canonical(selected) == canonical(expected), "准备端与提案的数据、切分、任务或时间不一致")
    if source["dataset"] == first.DATASET:
        require(source["training_cutoff"] <= min(first.INFERENCE_ENDS.values()), "越过原问题首个判定时点")
    else:
        require(source["dataset"] == "vk_lsvd", "当前准备器未实现此输入格式")
    return ends


def _vk_columns():
    groups = ["活跃", "活跃", "有效次数"] + ["反馈"]*6 + ["时长"]*5 + [VK_CLUSTER_GROUP]*4
    require(len(groups) == len(vk.FIELDS), "视频字段布局发生变化")
    return [dict(name=f"c_{i:03}", kind="numeric", group=g,
                 transform="log1p" if i < len(groups) else "none") for i, g in enumerate(groups * 4)]


def _features(base, details, end):
    if details is not None:
        return first.feature_block(base, details, end, training=True)
    # 月末金丝雀随周表合成。包括月中锚点在内，先剔除再产生任何派生列。
    weeks = np.arange(end - 11, end + 1)
    stop = (end // 4 + 1) * 4
    require(base.shape[1] >= stop and base.shape[2] == len(vk.FIELDS), "视频周表不足")
    sums = base[:, :stop, 0].reshape(len(base), -1, 4).sum(2)
    contaminated = np.concatenate([base[:, weeks], sums[:, weeks // 4, None]], axis=2)
    clean = np.delete(contaminated, len(vk.FIELDS), axis=2)
    require(np.array_equal(clean, base[:, weeks]), "回填金丝雀未剔除")
    return panels.features(clean)


def _write_part(folder, part, columns, ids, values, present):
    frame = pd.DataFrame(values.reshape(len(ids) * first.HISTORY, -1), columns=columns)
    frame.insert(0, "present", present.ravel().astype("int8"))
    frame.insert(0, "period", np.tile(np.arange(first.HISTORY, dtype="int16"), len(ids)))
    frame.insert(0, "user_id", np.repeat(ids, first.HISTORY))
    frame.to_parquet(folder / "features" / f"part-{part:05}.parquet", index=False)


def project(blocks, source, selected, fitted, out):
    """整人分片，先验切分、历史可见性和训练资格，再在训练侧构造目标。"""
    ends = _check_plan(source, selected)
    music = source["dataset"] == first.DATASET
    columns = first.first_columns() if music else _vk_columns()
    names = [c["name"] for c in columns]
    require(fitted["max_period"] == 11 and checked_hash(fitted["sha256"])
            and fitted["name"] == ("item_context" if music else VK_CLUSTERS), "拟合来源或截止期不符")
    paths = {e: out/"views"/f"W{e}" for e in ends}
    for path in paths.values():
        (path/"features").mkdir(parents=True, exist_ok=False)
    writers, seen = {}, {e: set() for e in ends}
    last = ""
    try:
        for part, (ids, base, details) in enumerate(blocks):
            require(len(ids) > 0 and len(ids) == len(base) and ids[0] > last
                    and all(a < b for a, b in zip(ids, ids[1:]))
                    and all(panels.split_of(u, "yambda" if music else "vk") == "train" for u in ids),
                    "用户不唯一、乱序或训练来源包含非训练用户")
            last = ids[-1]
            require(base.ndim == 3 and base.shape[1] >= ends[-1]+5
                    and np.isfinite(base).all() and (base >= 0).all() and (details is not None) == music
                    and (base[:, :, 2] == np.floor(base[:, :, 2])).all()
                    and (base[:, :, 2] <= base[:, :, 0]).all(), "周次、计数或字段布局错误")
            for e in ends:
                # 此处只筛历史中出现过的训练用户，保留无资格者的空标签，避免改动既有标准化人群。
                keep = (base[:, :e+1, 0] > 0).any(1)
                if not keep.any():
                    continue
                used = np.asarray(ids)[keep]
                x, present = _features(base[keep], details[keep] if music else None, e)
                require(x.shape == (len(used), first.HISTORY, len(columns)) and np.isfinite(x).all()
                        and not x[~present].any(), "训练投影存在非有限值或缺席期非零")
                _write_part(paths[e], part, names, used, x, present)
                labels = panels.target(base[keep, :, 2].astype(np.int64), e)
                seen[e].update(labels.dropna().tolist())
                table = pa.table(dict(user_id=pa.array(used.tolist(), type=pa.string()),
                                      split=pa.array(["train"] * len(used)), drop_50=pa.array(labels, type=pa.int8())))
                if e not in writers:
                    writers[e] = pq.ParquetWriter(paths[e]/"labels.parquet", table.schema)
                writers[e].write_table(table)
    finally:
        for writer in writers.values():
            writer.close()
    rows = []
    for e in ends:
        require(seen[e] == {0, 1}, "训练标签缺少正例或负例")
        folder = paths[e]
        task = dict(name=panels.TASK, label_start=e+1, label_end=e+4,
                    available_at=selected["available_at"][str(e)])
        meta = dict(contract_version="1.6", schema_version="panel-2", period_unit="week", n_periods=first.HISTORY,
                    dataset=source["dataset"], anchor=folder.name, feature_start=e-11, feature_end=e,
                    columns=columns, static=[], tasks=[task], fitted=[fitted])
        save(folder/"meta.json", meta)
        name = source["dataset"]+"/"+folder.name
        save(folder/"receipt.json", dict(role="train", validated=name, files=manifest(folder)))
        require(verify_view(folder, name, "train"), "训练投影回执错误")
        rows.append(dict(anchor=folder.name, feature_end=e, role="train", eval_users_sha256=None,
                         view_sha256=view_digest(folder)))
    catalog = dict(evidence_sha256=_digest(selected), views=rows)
    save(out/"coverage.json", selected)
    save(out/"catalog.json", catalog)
    return catalog


def _music(weekly, cutoff):
    """复用可信的周表。对人群和标签的任何处理前先截断到训练期。"""
    for raw in panels.users_per_part(weekly):
        frame = raw[raw.week <= cutoff]
        if frame.empty:
            continue
        ids, split, base, details = first.inspect_part(frame)
        take = split == "train"
        if take.any():
            yield ids[take], base[take], details[take]


def _files(inputs, source):
    """只有指定的原始训练文件或已冻结的训练周表能参与构建。"""
    if source["dataset"] == first.DATASET:
        return {"weekly": inputs/"weekly.parquet"}
    files = {"items": inputs/"metadata"/"items_metadata.parquet",
             "users": inputs/"metadata"/"users_metadata.parquet"}
    for w in source["complete_weeks"]:
        files[str(w)] = inputs/"interactions"/"train"/f"week_{w:02}.parquet"
    return files


def _seal(files, workers):
    def one(pair):
        key, path = pair
        checked_file(path)
        require(path == path.resolve() and not os.access(path, os.W_OK)
                and not os.access(path.parent, os.W_OK), "准备端只接受不可写的冻结来源")
        return key, integrity.sha256_file(path)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return dict(pool.map(one, files.items()))


def _population(identifiers):
    """摘要只用于比对人群，训练标签和人数均不进入覆盖清单。"""
    state = hashlib.sha256()
    for user in identifiers:
        state.update(user.encode("ascii")+b"\n")
    return state.hexdigest()


def describe(inputs, declaration, workers):
    """根据来源方的覆盖登记和实际训练文件计算候选。不能从文件存在推断负例。"""
    require(set(declaration) == {"dataset", "data_version", "complete_weeks", "training_cutoff",
                                 "negatives_observable", "available_at"}
            and declaration["dataset"] in (first.DATASET, "vk_lsvd")
            and type(declaration["complete_weeks"]) is list
            and all(type(w) is int for w in declaration["complete_weeks"])
            and declaration["complete_weeks"] == list(range(len(declaration["complete_weeks"])))
            and type(declaration["training_cutoff"]) is int
            and len(declaration["complete_weeks"]) >= 16
            and declaration["complete_weeks"][-1] <= declaration["training_cutoff"]
            and type(workers) is int and workers > 0, "来源方提供的可见训练范围有误")
    files = _files(inputs, declaration)
    if declaration["dataset"] == first.DATASET:
        require(declaration["training_cutoff"] <= min(first.INFERENCE_ENDS.values()),
                "训练端不能申请判定时点以后的数据")
    initial = _seal(files, workers)
    if declaration["dataset"] == first.DATASET:
        users = (u for block, _, _ in _music(files["weekly"], declaration["training_cutoff"]) for u in block)
    else:
        ids, _, _ = vk_complete.users(files["users"])
        users = (f"u{int(k):010}" for k in ids)
    return dict(declaration, task=panels.TASK, source_sha256=_digest(initial),
                population_sha256=_population(users), qualified_column="c_002", history_weeks=first.HISTORY)


def _bound(blocks, expected):
    """按实际交付的分片顺序复核，不能只相信清单中的人群摘要。"""
    state = hashlib.sha256()
    for block in blocks:
        for user in block[0]:
            state.update(user.encode("ascii")+b"\n")
        yield block
    require(state.hexdigest() == expected, "训练来源人群或读序改变")


def prepare(*, trust, inputs, source, plan, scratch, output, workers):
    """03§1：来源来自受保护的登记目录，程序选窗结果不能扩大它。失败时不交付部分结果。"""
    release = first._authority(trust)
    require(type(workers) is int and workers > 0 and not os.path.lexists(output)
            and output.parent.is_dir() and scratch.is_dir(), "输出已存在、目录或并行度错误")
    roots = (trust, inputs, source, plan, scratch, output)
    require(all(p == p.resolve() for p in roots)
            and len(set(roots)) == len(roots) and all(a not in b.parents for a in roots for b in roots),
            "输入、登记、暂存、发布目录必须绝对且互不包含")
    require(not os.access(source, os.W_OK) and not os.access(source.parent, os.W_OK), "登记文件须只读")
    recorded, selected = document(source), document(plan)
    _check_plan(recorded, selected)
    files = _files(inputs, recorded)
    initial = _seal(files, workers)
    require(_digest(initial) == recorded["source_sha256"], "文件与登记摘要不符")
    with tempfile.TemporaryDirectory(dir=scratch) as temp, tempfile.TemporaryDirectory(dir=output.parent) as publish:
        if recorded["dataset"] == first.DATASET:
            ref, _ = taste.read_record(files["weekly"])
            stream = _music(files["weekly"], recorded["training_cutoff"])
        else:
            weeks = {w: files[str(w)] for w in recorded["complete_weeks"]}
            ids, arrays, centers = vk_complete.aggregate(weeks, files["items"], files["users"], temp, workers)
            ref = dict(name=VK_CLUSTERS, max_period=11, sha256=_digest(dict(centers=centers.tolist(), max_period=11)))
            stream = ((users, x, None) for users, x in vk_complete.blocks(ids, arrays))
        staged = Path(publish)/"export"
        rows = project(_bound(stream, recorded["population_sha256"]), recorded, selected, ref, staged)
        require(initial == _seal(files, workers) and document(plan) == selected and document(source) == recorded
                and first._authority(trust) == release, "构建中来源、计划或安装变化")
        first._freeze(staged)
        # 同一准备账号互斥发布。跨目录移动要求对源目录有写权限，交付后立即改回只读。
        fd = os.open(output.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            require(not os.path.lexists(output), "拒绝覆盖旧投影")
            staged.chmod(0o700)
            staged.rename(output)
            output.chmod(0o500)
            os.fsync(fd)
        finally:
            os.close(fd)
    return _digest(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    sub = parser.add_subparsers(dest="operation", required=True)
    for operation, keys in (("describe", ("coverage",)), ("prepare", ("source", "plan", "scratch", "output"))):
        cmd = sub.add_parser(operation, allow_abbrev=False)
        for key in ("trust", "inputs", *keys):
            cmd.add_argument("--"+key, type=Path, required=True)
        cmd.add_argument("--workers", type=int, default=1)
    args = vars(parser.parse_args(argv))
    if args.pop("operation") == "describe":
        first._authority(args["trust"])
        path = args["coverage"]
        require(path == path.resolve() and not os.access(path, os.W_OK)
                and not os.access(path.parent, os.W_OK), "训练覆盖登记必须只读")
        print(canonical(describe(args["inputs"], document(path), args["workers"])).decode())
        return
    receipt = prepare(**args)
    print(canonical(dict(catalog_sha256=receipt, training_authorized=False)).decode())


if __name__ == "__main__":
    main()
