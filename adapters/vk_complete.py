"""01§3、§8、§9：全量 VK 训练周的有界内存聚合。由负责人要求的独立适配分支起草。

只接收明确指定的原始训练周，不读验证、测试、排名或推荐结果。整名用户一次分配，
不再抽用户桶。时长簇仍仅在最早十二周、排除留出人群后的训练事件上拟合。
"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from adapters import panels, vk
from adapters.first_round import checked_file, require
from panel_io.hashing import keep_fraction


def users(path):
    """稀疏原始编号一次映射为稠密行。0 表示来源缺失，1 为非训练，不进入任何聚合。"""
    table = pq.read_table(path, columns=["user_id"])
    keys = table.column(0).to_numpy()
    require(len(keys) and keys.dtype.kind in "iu" and not table.column(0).null_count
            and keys.min() >= 0 and keys.max() < 2**32 - 2, "用户元数据编号缺失或越界")
    keys = np.sort(keys)
    require(np.all(keys[1:] > keys[:-1]), "用户元数据编号重复")
    labels = (f"u{int(k):010}" for k in keys)
    selection = np.fromiter((panels.split_of(u, "vk") == "train" for u in labels), bool, count=len(keys))
    train = keys[selection]
    require(len(train), "训练人群为空")
    mapping = np.zeros(int(keys[-1]) + 1, dtype=np.uint32)
    mapping[keys] = 1
    mapping[train] = np.arange(2, len(train)+2, dtype=np.uint32)
    fit = np.fromiter((not keep_fraction(f"u{int(k):010}", 0.25, "val_split") for k in train), bool)
    return train, mapping, fit


def _batches(file, mapping, durations, *, fit=None, size=1 << 20):
    columns = ["user_id", "item_id"]
    if fit is None:
        columns += ["timespent", *vk.FLAGS]
    reader = pq.ParquetFile(file)
    require(reader.metadata.num_rows > 0, "声明为完整的训练周为空")
    for batch in reader.iter_batches(columns=columns, batch_size=size, use_threads=False):
        require(batch.schema.names == columns and not any(c.null_count for c in batch.columns),
                "交互列缺失或次序不符")
        u, item = (batch.column(i).to_numpy() for i in range(2))
        require(u.dtype.kind in "iu" and item.dtype.kind in "iu" and u.min() >= 0 and item.min() >= 0
                and u.max() < len(mapping) and item.max() < len(durations), "用户或物品编号越界")
        code = mapping[u]
        require(code.min() > 0, "用户未登记")
        include = code >= 2
        rows = code[include] - 2
        if fit is not None:
            include[include] = fit[rows]
        duration = durations[item[include]]
        require(np.all(duration > 0), "缺少物品时长")
        if fit is not None:
            yield duration
        else:
            spent, *flags = [c.to_numpy(zero_copy_only=False)[include] for c in batch.columns[2:]]
            require(spent.dtype.kind in "iu" and np.all(spent >= 0)
                    and all(v.dtype.kind == "b" for v in flags), "时长或反馈字段不合法")
            if len(rows):
                yield rows, duration, spent, flags


def histogram(file, mapping, durations, fit):
    hist = np.zeros(256, dtype=np.int64)
    for values in _batches(file, mapping, durations, fit=fit):
        require(values.dtype == np.uint8, "全量源时长模式变化，须重新核对统计范围")
        hist += np.bincount(values, minlength=len(hist))
    return hist


def summarize(file, mapping, durations, centers, out, *, size=1 << 20):
    """按块累计充分统计量。同一用户跨行组时只在最后计算比例和标准差。"""
    require(out.shape[1] == len(vk.FIELDS), "周特征布局不符")
    sums = np.zeros(out.shape, dtype=np.float64)
    boundaries = (centers[:-1] + centers[1:]) / 2
    for rows, d, t, flags in _batches(file, mapping, durations, size=size):
        indexes, inv = np.unique(rows, return_inverse=True)
        r = np.minimum(t.astype(np.float64) / d, 1.)
        cluster = np.searchsorted(boundaries, d)
        seconds = t.astype(np.int64)
        # 字段顺序与 vk.summarize 一致，均值、完成率二阶矩、时长和簇计数稍后一次换算。
        sums[indexes, 0] += np.bincount(inv)
        for i, values in enumerate((t > 10, seconds >= d // 2 + d % 2, *flags,
                                    seconds, seconds, r, r*r, d, *(cluster == k for k in range(4))), 1):
            sums[indexes, i] += np.bincount(inv, weights=values)
    require(sums[:, 0].max() <= 2**24, "单人单周次数超出精确表示范围")
    denom = np.maximum(sums[:, 0:1], 1.)
    sums[:, 10:] /= denom
    sums[:, 12] = np.sqrt(np.maximum(0., sums[:, 12] - sums[:, 11]**2))
    out[:] = sums


def aggregate(files, item_path, user_path, scratch, workers):
    """分周并行。每周有独立的暂存文件，不把全量事件一次性载入内存。"""
    require(type(workers) is int and workers > 0 and list(files) == list(range(len(files)))
            and len(files) >= 16, "线程数或完整训练周不合法")
    for p in [*files.values(), item_path, user_path]:
        checked_file(p)
    ids, mapping, fit = users(user_path)
    durations = vk.durations(item_path)
    require(durations.dtype == np.uint8, "源时长单位或数据类型改变")
    paths = [Path(scratch) / f"weekly-{i}.bin" for i in files]
    shape = (len(ids), len(vk.FIELDS))

    def week(index):
        require(not paths[index].exists(), "拒绝覆盖周暂存")
        data = np.memmap(paths[index], dtype=np.float32, mode="w+", shape=shape)
        summarize(files[index], mapping, durations, centers, data)
        data.flush()

    with ThreadPoolExecutor(max_workers=min(workers, len(files))) as pool:
        hist = pool.map(lambda i: histogram(files[i], mapping, durations, fit), range(12))
        centers = vk.centers(dict(enumerate(hist)))
        list(pool.map(week, files))
    weeks = [np.memmap(p, dtype=np.float32, mode="r", shape=shape) for p in paths]
    return ids, weeks, centers


def blocks(ids, weeks, rows=4096):
    """按整人分片转置。各窗口使用同一份周表和同一份训练分配。"""
    for i in range(0, len(ids), rows):
        users = [f"u{int(k):010}" for k in ids[i:i+rows]]
        yield users, np.stack([values[i:i+rows] for values in weeks], axis=1)
