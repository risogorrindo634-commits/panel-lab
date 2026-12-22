"""03 §3–4.1。用合成分片比较多窗统计拟合或单批预取，核对各自结果。无设备训练或业务数据。"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import replace
import json
from pathlib import Path
from statistics import median
import tempfile
import time
from types import SimpleNamespace

import torch

from ledger.usage import UsageLedger
from model.loop import _fit_groups, _fit_windows, fit_normalizer
from model.norm import PerPositionNormalizer
from panel_io.reader import UserFilter
from data_tools.synth import SynthConfig, make_panel
from train import _stage_training


def _probe_prefetch(readers, repeat):
    """03 §3–4.1。复用训练暂存读序和真实批转换，计算列变换与和，不训练、不估计卡速。"""
    from contextlib import nullcontext

    from model.joint import AnchorBatches
    from model.loop import _ahead, _prefetchable, iter_tensor_batches

    reader = AnchorBatches(readers, 17)
    cpu = torch.device("cpu")
    order = reader.order_fingerprint()

    def clock(ahead):
        t0, c0 = time.perf_counter(), time.process_time()
        checks, wait = [], 0.0
        stream = (_ahead(reader, cpu) if ahead else nullcontext(iter_tensor_batches(reader, cpu)))
        with stream as batches:
            while True:
                started = time.perf_counter()
                batch = next(batches, None)
                wait += time.perf_counter()-started
                if batch is None:
                    break
                # 固定执行真实张量运算，不用休眠模拟设备速度。
                value = torch.nan_to_num(batch.numeric).tanh().sum().item()
                checks.append((value, batch.present.sum().item(), batch.pad_mask.sum().item(),
                               torch.nan_to_num(batch.label).sum().item()))
        return checks, (time.perf_counter()-t0, time.process_time()-c0, wait)

    expected, _ = clock(False)
    timings = {"serial": [], "ahead": []}
    for trial in range(repeat+1):
        for ahead in (bool(trial % 2), not bool(trial % 2)):
            actual, elapsed = clock(ahead)
            if expected != actual or order != reader.order_fingerprint() or len(actual) != len(reader.order):
                raise ValueError("03 §3：合成暂存的批次指纹、批数或校验值有差异")
            if trial:
                timings["ahead" if ahead else "serial"].append(elapsed)
    return dict(eligible=_prefetchable(reader), batches=len(expected), same_checks=True,
                seconds=["wall", "cpu", "next"], timings=timings,
                speedup=median(x[0] for x in timings["serial"])/median(x[0] for x in timings["ahead"]))


def measure(out, *, windows=9, users=4096, columns=96, batch=256, bins=8, repeat=3, prefetch=False):
    """窗口仅复用相同的合成源，逐个登记独立读取器。速度仅说明本机这一种工作量。"""
    if windows < 2 or min(users, columns, batch, repeat) <= 0 or bins < 0:
        raise ValueError("03 §4.1：至少两窗，各项规模和重复次数须为正，分箱数不能为负")
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as temp, ExitStack() as stack:
        root = Path(temp)
        panel = make_panel(SynthConfig(dataset="yambda_5b", n_users=users, n_numeric=columns,
                                       n_enum=0, n_hist=0, n_static_numeric=0, n_static_enum=0,
                                       tasks=("primary",), seed=17))
        panel.write(root / "source")
        del panel
        group = UserFilter(fraction=0.25, purpose="val_split")
        readers, stats = [], []
        for i in range(windows):
            ledger = UsageLedger()
            meta = ledger.register(root / "source")
            reader = ledger.open_labels(meta, "primary", "finetune", "train", stream_order="shard", shuffle=True,
                                        seed=17+i, batch_size=batch, user_filter=replace(group, complement=True))
            readers.append(reader)
            stats.append(ledger.open_features(meta, "norm_stats", shuffle=False, batch_size=batch,
                                              user_filter=UserFilter(eligible=reader.selected_users)))
        validation = ledger.open_labels(meta, "primary", "finetune", "train", batch_size=batch, user_filter=group)
        started = time.perf_counter()
        _stage_training(stack, root, readers, stats, validation, npu=True)
        stage = time.perf_counter()-started

        if prefetch:
            return dict(synthetic=True, training=False, windows=windows, users=users, columns=columns, batch=batch,
                        staging_seconds=stage, **_probe_prefetch(readers, repeat))

        def clock(parallel):
            norm = PerPositionNormalizer(columns, 12, n_bins=bins)
            model = SimpleNamespace(norm=norm, numeric_columns=lambda x: x)
            groups = _fit_groups(norm, stats, probe=True)
            if not groups:
                raise ValueError("03 §4.1：此样例超出有界并行条件")
            start = time.perf_counter()
            report = (_fit_windows(model, groups) if parallel else
                      fit_normalizer(model, stats, torch.device("cpu")))
            elapsed = time.perf_counter()-start
            state = dict(norm.state_dict(), histogram=norm.bins.counts)
            return report, state, elapsed, list(map(len, groups))

        expected, state, _, sizes = clock(False)
        results = {"serial": [], "parallel": []}
        for trial in range(repeat+1):
            # 预热一组后交换先后次序，降低文件缓存和初始化次序的影响。
            for parallel in (bool(trial % 2), not bool(trial % 2)):
                report, actual, elapsed, _ = clock(parallel)
                if (report != expected or actual.keys() != state.keys()
                        or any(not torch.equal(actual[k], v) for k, v in state.items())):
                    raise ValueError("03 §3：批次、直方图或拟合状态发生变化")
                if trial:
                    results["parallel" if parallel else "serial"].append(elapsed)
        production = _fit_groups(PerPositionNormalizer(columns, 12, n_bins=bins), stats)
        return dict(synthetic=True, training=False, groups=sizes, users=users, columns=columns, batch=batch, bins=bins,
                    production_groups=list(map(len, production)),
                    steps=expected, staging_seconds=stage, timings=results,
                    speedup=median(results["serial"])/median(results["parallel"]), same_tensors=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--out", required=True, type=Path)
    for k, default in (("windows", 9), ("users", 4096), ("columns", 96),
                       ("batch", 256), ("bins", 8), ("repeat", 3)):
        parser.add_argument("--" + k, type=int, default=default)
    parser.add_argument("--prefetch", action="store_true", help="比较训练暂存读取与单批预取，跳过统计拟合")
    torch.set_num_threads(1)
    print(json.dumps(measure(**vars(parser.parse_args())), ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
