"""01 §8、§9、03 §3、§4.1。多条已登记读序共用分片解码时仍逐批对账。"""
from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("pyarrow")
from ledger.usage import UsageLedger  # noqa: E402
from panel_io.reader import UserFilter  # noqa: E402
from panel_io.tables import ParquetSource  # noqa: E402
from test_mixed_parts import _parts  # noqa: E402
from test_shuffle import _split  # noqa: E402


def _readers(path, *, mode="global", numeric=False):
    ledger = UsageLedger()
    meta = ledger.register(path)
    task, aux = ("primary", "aux") if numeric else ("a", "b")
    group = UserFilter(fraction=0.25, purpose="val_split")
    train = ledger.open_labels(
        meta, task, "finetune", "train", user_filter=replace(group, complement=True),
        stream_order=mode, shuffle=True, seed=29, batch_size=9, auxiliary=(aux,),
    )
    stats = ledger.open_features(
        meta, "norm_stats", user_filter=UserFilter(eligible=train.selected_users),
        shuffle=False, batch_size=7,
    )
    validation = ledger.open_labels(
        meta, task, "finetune", "train", user_filter=group, batch_size=5, pad_last=False,
    )
    return ledger, train, stats, validation


@pytest.mark.parametrize("mode", ["shard", "global"])
@pytest.mark.parametrize("numeric", [False, True])
def test_split_probe_matches_staged_bytes(tmp_path, mode, numeric):
    """03 §4.1。在合成面板上和未修改的真实暂存器逐字节比较，特征以外不进探针。"""
    from io import BytesIO
    from experiments.pwm.split_probe import _scatter

    if numeric:
        path = tmp_path / "numeric"
        _split(path)
    else:
        _, path = _parts(tmp_path)
    ledger, train, stats, val = _readers(path, mode=mode, numeric=numeric)
    recorded = ledger.stamp()
    files = [BytesIO(), BytesIO()]
    positions = {u: (i, k) for i, r in enumerate((train, val)) for k, u in enumerate(r._order)}
    for part, users in train._index:
        block = np.ascontiguousarray(train._read_part(part))
        rows = [(*positions.pop(u), j) for j, u in enumerate(users) if u in positions]
        _scatter(block, rows, files, 64)
    assert not positions
    with train.stage_training(tmp_path, stats=stats, validation=val):
        assert stats._staged is train._staged and train._staged is not val._staged
        for reader, file in zip((train, val), files, strict=True):
            reader._staged.seek(0)
            assert reader._staged.read() == file.getvalue()
    assert ledger.stamp() == recorded


def _identical(before, after):
    for a, b in zip(before, after, strict=True):
        for x, y in zip(a, b, strict=True):
            if x is None:
                assert y is None
            else:
                assert x.dtype == y.dtype and x.shape == y.shape
                np.testing.assert_array_equal(x, y)


@pytest.mark.parametrize("mode", ["global", "shard"])
@pytest.mark.parametrize("numeric", [True, False])
@pytest.mark.parametrize("held", [True, False])
def test_single_decode(tmp_path, monkeypatch, mode, numeric, held):
    if numeric:
        path = tmp_path / "numeric"
        _split(path)
    else:
        _, path = _parts(tmp_path)
    ledger, train, stats, val = _readers(path, mode=mode, numeric=numeric)
    order = [r.order_fingerprint() for r in (train, stats, val)]
    assert train.selected_users.isdisjoint(val.selected_users) and val.n_users > 0
    stamp = ledger.stamp()
    with train.stage_features(tmp_path):
        expected_train = list(train)
    expected_stats, expected_val = list(stats), list(val)
    assert all(b.label is None for b in expected_stats)
    assert not np.array_equal(expected_stats[0].user_id[:5], expected_train[0].user_id[:5])
    decoded = []
    read_part = train._read_part

    def once(part):
        assert part not in decoded
        decoded.append(part)
        return read_part(part)

    def forbidden(*args, **kwargs):
        pytest.fail("01 §8：复用时不应重新打开标签或重复解码")

    monkeypatch.setattr(train, "_read_part", once)
    for reader in (stats, val):
        monkeypatch.setattr(reader, "_read_part", forbidden)
    for method in ("training_labels", "labels"):
        monkeypatch.setattr(ParquetSource, method, forbidden)
    with train.stage_training(tmp_path, stats=stats, validation=val if held else None):
        primary = train._staged
        assert primary is stats._staged and val._staged is not primary
        validation = val._staged
        if held:
            _identical(expected_val, val)
        else:
            assert validation is None
        # 两条读序可交错访问。统计量的第二遍直方图也要与第一遍逐值一致。
        next(iter(stats))
        _identical(expected_train, train)
        _identical(expected_stats, stats)
        _identical(expected_train, train)
        _identical(expected_stats, stats)
        chosen = train.selected_users | (val.selected_users if held else frozenset())
        assert decoded == [p for p, users in train._index if chosen.intersection(users)]
    assert primary.closed and (validation is None or validation.closed)
    assert all(r._staged is None and r._staged_order is None for r in (train, stats, val))
    assert order == [r.order_fingerprint() for r in (train, stats, val)]
    assert stamp == ledger.stamp()


@pytest.mark.parametrize("fault", [
    "other_stats", "labels", "subset", "shuffle", "other_validation", "fraction",
    "train_as_validation", "auxiliary", "no_filter", "wrong_task", "overlap",
])
def test_separation(tmp_path, fault):
    _, path = _parts(tmp_path)
    ledger, train, stats, val = _readers(path)
    if fault == "other_stats":
        stats = _readers(path)[2]
    elif fault == "labels":
        stats = val
    elif fault in ("subset", "shuffle"):
        users = train.selected_users if fault == "shuffle" else frozenset(list(train.selected_users)[:3])
        stats = ledger.open_features(
            train.meta, "norm_stats", user_filter=UserFilter(eligible=users), shuffle=fault == "shuffle",
        )
    elif fault == "other_validation":
        val = _readers(path)[3]
    elif fault == "fraction":
        val = ledger.open_labels(
            train.meta, "a", "finetune", "train", user_filter=replace(val.user_filter, fraction=.1),
        )
    elif fault == "train_as_validation":
        val = train
    elif fault == "auxiliary":
        val = ledger.open_labels(
            train.meta, "a", "finetune", "train", user_filter=val.user_filter, auxiliary=("b",),
        )
    elif fault == "wrong_task":
        val = ledger.open_labels(train.meta, "b", "finetune", "train", user_filter=val.user_filter)
    elif fault == "overlap":
        val._order[0] = train._order[0]
    else:
        train.user_filter = None
    with pytest.raises(ValueError, match="01 §"), train.stage_training(tmp_path, stats=stats, validation=val):
        pass
    assert all(r._staged is None for r in (train, stats, val))


def test_cleanup_and_recovery(tmp_path):
    _, path = _parts(tmp_path)
    _, train, stats, val = _readers(path)
    with pytest.raises(OSError, match="03 §4.1"), train.stage_training(tmp_path, stats=stats, validation=val):
        primary = train._staged
        external = val._staged
        with pytest.raises(ValueError, match="01 §8"), train.stage_training(tmp_path, stats=stats):
            pass
        primary.truncate(0)
        list(stats)
    assert primary.closed and external.closed
    assert all(r._staged is None and r._staged_order is None for r in (train, stats, val))
    with train.stage_training(tmp_path, stats=stats, validation=val):
        assert sum(b.n_real for b in stats) == train.n_users


@pytest.mark.parametrize("mode", ["global", "shard"])
@pytest.mark.parametrize("numeric", [True, False])
def test_parallel_staging_matches_all_registered_batches(tmp_path, monkeypatch, mode, numeric):
    """03 §3：用同一批已登记读者先串行后并行，比较每窗标签、统计、验证与重复读序。"""
    from contextlib import ExitStack
    from threading import Barrier
    from train import _stage_training

    paths = [tmp_path / str(i) for i in range(5)]
    windows = []
    for p in paths:
        p.mkdir()
        if numeric:
            base = p / "numeric"
            _split(base)
        else:
            _, base = _parts(p)
        windows.append(_readers(base, mode=mode, numeric=numeric))
    ledgers, readers, stats, held = zip(*windows, strict=True)
    stamps = [v.stamp() for v in ledgers]
    ordered = [*readers, *stats, held[-1]]
    before = [r.order_fingerprint() for r in ordered]
    with ExitStack() as stack:
        _stage_training(stack, tmp_path, readers, stats, held[-1], npu=False)
        expect = [list(reader) for reader in ordered]
    gate = Barrier(len(windows), timeout=20)

    def overlap(delegate):
        first = True

        def read(part):
            nonlocal first
            if first:
                first = False
                gate.wait()
            return delegate(part)
        return read

    def forbidden(*args, **kwargs):
        pytest.fail("01 §8、§9：暂存过程重新访问了标签")

    for method in ("training_labels", "labels"):
        monkeypatch.setattr(ParquetSource, method, forbidden)
    for reader in readers:
        monkeypatch.setattr(reader, "_read_part", overlap(reader._read_part))
    with ExitStack() as stack:
        _stage_training(stack, tmp_path, readers, stats, held[-1], npu=True)
        assert len({r._staged for r in readers}) == 5
        assert all(r._staged is None for r in held[:-1])
        assert all(r._staged is f._staged for r, f in zip(readers, stats, strict=True))
        assert held[-1]._staged and held[-1]._staged not in {r._staged for r in readers}
        for _ in range(2):
            for reader, expected in zip(ordered, expect, strict=True):
                _identical(expected, reader)
    assert [r.order_fingerprint() for r in ordered] == before
    assert [v.stamp() for v in ledgers] == stamps
    assert all(r._staged is None and r._staged_order is None for r in ordered)


def test_failed_window_waits_for_others_before_cleanup(tmp_path, monkeypatch):
    """03 §1：第一窗失败，较慢的后续窗也要关闭，不能遗留一份暂存或进入训练。"""
    from contextlib import ExitStack, contextmanager
    from threading import Barrier, Event
    from train import _stage_training

    base = tmp_path / "numeric"
    _split(base)
    windows = [_readers(base, numeric=True) for _ in range(3)]
    _, readers, stats, held = zip(*windows, strict=True)
    gate, failure = Barrier(3, timeout=20), Event()
    files = []

    def watch(reader, fail):
        start = reader.stage_training

        @contextmanager
        def observe(*args, **kwargs):
            gate.wait()
            if fail:
                failure.set()
                raise OSError("03 §1：模拟暂存失败")
            assert failure.wait(10)
            with start(*args, **kwargs):
                files.append(reader._staged)
                yield
        return observe

    for i, reader in enumerate(readers):
        monkeypatch.setattr(reader, "stage_training", watch(reader, i == 0))
    with pytest.raises(OSError, match="模拟暂存失败"), ExitStack() as stack:
        _stage_training(stack, tmp_path, readers, stats, held[-1], npu=True)
        pytest.fail("03 §3：失败后不应进入训练")
    assert len(files) == 2 and all(f.closed for f in files)
    assert all(r._staged is None and r._staged_order is None for r in (*readers, *stats, *held))


@pytest.mark.parametrize("npu, count", [(True, 1), (False, 3)])
def test_single_or_cpu_staging_uses_original_thread(tmp_path, npu, count, monkeypatch):
    """03 §3：单窗或处理器路径保留原串行行为。"""
    from contextlib import ExitStack, contextmanager
    from threading import current_thread
    from train import _stage_training

    base = tmp_path / "numeric"
    _split(base)
    _, readers, stats, held = zip(*[_readers(base, numeric=True) for _ in range(count)], strict=True)
    # 03 §3。观察每个暂存上下文实际进入和退出的线程。全局替换线程池会误伤
    # Parquet 库写入夹具时的内部工作，也无法识别绕开线程池的并发。
    origin, entered, left = current_thread(), [], []

    def watch(index, stage):
        @contextmanager
        def record(*args, **kwargs):
            entered.append((index, current_thread()))
            with stage(*args, **kwargs) as value:
                yield value
            left.append((index, current_thread()))
        return record

    for i, reader in enumerate(readers):
        monkeypatch.setattr(reader, "stage_training", watch(i, reader.stage_training))
    expected = [(i, origin) for i in range(count)]
    with ExitStack() as stack:
        _stage_training(stack, tmp_path, readers, stats, held[-1], npu=npu)
        assert entered == expected and not left
        assert all(reader._staged is not None for reader in (*readers, *stats, held[-1]))
    assert left == expected[::-1]
    assert all(reader._staged is None for reader in (*readers, *stats, held[-1]))


@pytest.mark.parametrize("mode,parallel_fit,starts", [
    ("global", False, range(0, 10, 2)), ("shard", True, range(0, 10, 2)), ("shard", True, range(9)),
])
def test_window_staging_does_not_change_training(tmp_path, monkeypatch, mode, parallel_fit, starts):
    """03 §3：同种子跑两次人工五窗或九窗。验证分组、统计并行及单批预取不改变任何权重。"""
    import json

    torch = pytest.importorskip("torch")
    weights = pytest.importorskip("safetensors.torch")
    import train
    from panel_io.synth import SynthConfig, make_panel
    from panel_io.views import export_view

    args = []
    for start in starts:
        anchor = f"T{start}"
        panel = make_panel(SynthConfig(
            dataset="yambda_5b", n_users=112, n_numeric=7, n_enum=0, n_static_numeric=0,
            n_static_enum=0, n_hist=0, tasks=("drop_50",), feature_start=start, anchor=anchor,
            seed=73 + start))
        panel.meta_json["fitted"] = []
        raw = tmp_path / ("source-" + anchor)
        panel.write(raw)
        export_view(raw, tmp_path/anchor, training=True)
        args.extend(["--panel", str(tmp_path/anchor)])
    path = tmp_path/"matched.json"
    path.write_text(json.dumps(dict(
        model=dict(input_layer="columns", tasks=["drop_50"], pwm="factored", pwm_state=False,
                   d_model=16, d_col=4, n_heads=2, n_layers=1, n_bins=8, use_shortcut=False),
        train=dict(joint=True, epochs=2, batch_size=32, stream_order=mode),
    )))
    args.extend(["--recipe", str(path), "--task", "drop_50", "--seed", "29", "--quiet"])
    from model import loop
    from types import SimpleNamespace

    # 人工训练在处理器执行。让统计拟合和单批预取选择昇腾上会用的并行路径，不代替单卡验收。
    # 小样本只验证九窗分组等价性。单独测试生产阈值，避免用微型测例决定真实策略。
    monkeypatch.setattr(loop, "_DENSE_MIN_CELLS", 0)
    monkeypatch.setattr(loop, "_PREFETCH_MIN_CELLS", 1)
    original_stream, original_ahead = loop._epoch_stream, loop._ahead
    calls = []

    def on_host(reader, device):
        assert device.type == "npu"
        calls.append(reader.order_fingerprint())
        return original_ahead(reader, torch.device("cpu"))

    monkeypatch.setattr(loop, "_ahead", on_host)
    serial_fit = loop.fit_normalizer
    monkeypatch.setattr(train, 'resolve_device', lambda devices: torch.device('cpu'))
    original = train._stage_training
    results = []
    for parallel in (False, True):
        dest = tmp_path / ("parallel" if parallel else "serial")

        def staging(*inputs, npu):
            assert all(r.stream_order == mode for r in inputs[2])
            original(*inputs, npu=parallel)

        def fit(model, readers, device):
            assert loop._fit_in_parallel(model.norm, readers)
            target = SimpleNamespace(type="npu") if parallel_fit and parallel else device
            return serial_fit(model, readers, target)

        def epoch(reader, device):
            return original_stream(reader, SimpleNamespace(type="npu") if parallel else device)

        monkeypatch.setattr(loop, "_epoch_stream", epoch)
        monkeypatch.setattr(loop, "fit_normalizer", fit)
        monkeypatch.setattr(train, "_stage_training", staging)
        train.main([*args, "--out", str(dest)])
        results.append((json.loads((dest/"train_report.json").read_text()),
                        weights.load_file(dest/"model.safetensors")))
    assert len(calls) == 2 and calls[0] == calls[1]
    (a, w), (b, v) = results
    assert all(d.get("split") != "test" for d in a["data_usage"])
    for key in ("order_fingerprint", "data_usage", "training_population", "anchors", "metrics"):
        assert a[key] == b[key]
    assert w.keys() == v.keys() and all(torch.equal(w[name], v[name]) for name in w)
    for report in (a, b):
        timing = report["timing"]
        phases = [timing[k+"_seconds"] for k in ("input_setup", "staging", "normalization",
                                                "device_setup", "train_loop")]
        assert min(phases) >= 0 and sum(phases) <= timing["total_seconds"] + 0.001
        cpu = timing["cpu_seconds"]
        assert set(cpu) == {"input_setup", "staging", "normalization", "device_setup", "train_loop"}
        assert min(cpu.values()) >= 0 and cpu["train_loop"] > 0


@pytest.mark.parametrize("bins", [0, 8])
def test_independent_statistics_match_per_batch_sums(tmp_path, monkeypatch, bins):
    """03 §3：异步完成不改变浮点累加顺序，第一遍和直方图都按窗口隔离。"""
    torch = pytest.importorskip("torch")
    from threading import Barrier
    from types import SimpleNamespace
    from model import loop
    from model.norm import PerPositionNormalizer

    path = tmp_path / "features"
    _split(path)
    windows = [_readers(path, mode="shard", numeric=True) for _ in range(3)]
    readers = [w[2] for w in windows]
    model = SimpleNamespace(norm=PerPositionNormalizer(7, 12, n_bins=bins),
                            numeric_columns=lambda x: x.flip(-1))
    cpu = torch.device("cpu")
    accelerator = SimpleNamespace(type="npu")
    serial = loop.fit_normalizer(model, readers, cpu)
    original = {k: v.clone() for k, v in model.norm.state_dict().items()}
    counts = model.norm.bins.counts.clone()
    assert loop._fit_in_parallel(model.norm, readers)
    assert not loop._fit_in_parallel(model.norm, readers[:1])
    assert not loop._fit_in_parallel(model.norm, [readers[0], readers[0]])
    assert not loop._fit_in_parallel(model.norm, [readers[0], windows[1][1]])
    assert not loop._fit_in_parallel(model.norm, [readers[0], windows[1][3]])
    gate = Barrier(len(windows), timeout=20)
    iterator = loop.iter_tensor_batches

    def simultaneous(reader, device):
        gate.wait()
        yield from iterator(reader, device)

    monkeypatch.setattr(loop, "iter_tensor_batches", simultaneous)
    model.norm = PerPositionNormalizer(7, 12, n_bins=bins)
    assert loop.fit_normalizer(model, readers, accelerator) == serial
    assert serial["norm_stats"] == sum(map(len, readers))
    assert serial["bins"] == (serial["norm_stats"] if bins else 0)
    assert torch.equal(model.norm.bins.counts, counts)
    assert all(torch.equal(original[k], v) for k, v in model.norm.state_dict().items())
    for reader in readers:
        monkeypatch.setattr(reader, "batch_size", 2**27)
    assert not loop._fit_in_parallel(model.norm, readers)


@pytest.mark.parametrize("failure", ["label", "short", "second"])
def test_partial_fit_never_reaches_final_bins(tmp_path, monkeypatch, failure):
    """01 §9：不得接收带标签批。任一窗口少批或第二遍异常都要终止。"""
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace
    from model import loop
    from model.norm import PerPositionNormalizer

    path = tmp_path / "broken"
    _split(path)
    readers = [_readers(path, numeric=True)[2] for _ in range(2)]
    model = SimpleNamespace(norm=PerPositionNormalizer(7, 12, n_bins=8), numeric_columns=lambda x: x)
    iterator = loop.iter_tensor_batches

    def invalid(reader, device):
        for batch in iterator(reader, device):
            if reader is readers[1]:
                if failure == "short":
                    return
                if failure == "label":
                    batch = batch._replace(label=torch.zeros(batch.batch_size))
                elif model.norm.is_fitted:
                    raise OSError("01 §9：模拟第二遍读取中断")
            yield batch

    monkeypatch.setattr(loop, "iter_tensor_batches", invalid)
    with pytest.raises(OSError if failure == "second" else loop.TrainError, match="01 §9"):
        loop.fit_normalizer(model, readers, SimpleNamespace(type="npu"))
    assert not model.norm.bins.is_fitted


def test_dense_windows_keep_five_worker_budget_and_order(tmp_path, monkeypatch):
    """03 §3–4。并发只看同时存活的组。九窗的约束适用于整个处理链而非前五窗。"""
    from model import loop
    from model.norm import PerPositionNormalizer

    path = tmp_path / "many"
    _split(path)
    readers = [_readers(path, numeric=True)[2] for _ in range(10)]
    for r in readers:
        monkeypatch.setattr(r, "batch_size", 512)
    small = PerPositionNormalizer(72, 12, n_bins=8)
    assert not loop._fit_groups(small, readers)
    assert list(map(len, loop._fit_groups(small, readers[:5]))) == [5]
    norm = PerPositionNormalizer(346, 12, n_bins=8)
    # 模拟每窗批数，分箱容量仍取真实定义。超限时应保留流式实现。
    batches = 650
    monkeypatch.setattr(type(readers[0]), "__len__", lambda self: batches)
    groups = loop._fit_groups(norm, readers)
    assert list(map(len, groups)) == [5, 5]
    assert [r for g in groups for r in g] == readers
    assert list(map(len, loop._fit_groups(norm, readers[:-1]))) == [5, 4]
    assert not loop._fit_groups(norm, [*readers, readers[0]])
    batches = 1200
    assert list(map(len, loop._fit_groups(norm, readers))) == [3, 3, 3, 1]
    batches = 8193
    assert not loop._fit_groups(norm, readers)
    batches = 650
    monkeypatch.setattr(readers[-1], "batch_size", 2**27)
    assert not loop._fit_groups(norm, readers)


@pytest.mark.parametrize("phase", ["first", "second"])
def test_dense_window_failure_in_second_group_is_not_ignored(tmp_path, monkeypatch, phase):
    """01 §9、03 §3。末组失败不可发布半成品或从中断处继续。"""
    from threading import Lock
    from types import SimpleNamespace

    from model import loop
    from model.norm import PerPositionNormalizer

    path = tmp_path / "many"
    _split(path)
    readers = [_readers(path, numeric=True)[2] for _ in range(9)]
    monkeypatch.setattr(loop, "_DENSE_MIN_CELLS", 0)
    model = SimpleNamespace(norm=PerPositionNormalizer(7, 12, n_bins=8), numeric_columns=lambda x: x)
    original = loop.iter_tensor_batches
    seen, lock = set(), Lock()

    def faulty(reader, device):
        index = readers.index(reader)
        stage = "second" if model.norm.is_fitted else "first"
        with lock:
            if index >= 5:
                assert all((stage, i) in seen for i in range(5))
        if index == 8 and stage == phase:
            raise OSError("03 §3：模拟后续窗口失败")
        yield from original(reader, device)
        with lock:
            seen.add((stage, index))

    monkeypatch.setattr(loop, "iter_tensor_batches", faulty)
    with pytest.raises(OSError, match="模拟后续窗口失败"):
        loop.fit_normalizer(model, readers, SimpleNamespace(type="npu"))
    assert not model.norm.bins.is_fitted


def test_probe_preserves_bins_and_warns_for_small_inputs(tmp_path):
    """03 §3。小样本强制测两种拟合，只比较结果正确性，不设机器相关的速度断言。"""
    from tools.window_fit_probe import measure

    result = measure(tmp_path, windows=9, users=112, columns=9, batch=32, bins=8, repeat=1)
    assert result["groups"] == [5, 4] and result["production_groups"] == []
    assert result["same_tensors"] and result["synthetic"] and not result["training"]
    assert result["speedup"] > 0 and result["steps"]["bins"] == result["steps"]["norm_stats"] > 0
    assert not list(tmp_path.iterdir())
    with pytest.raises(ValueError, match="03 §4.1"):
        measure(tmp_path, windows=1)

@pytest.mark.parametrize("mode", ["shard", "global"])
@pytest.mark.parametrize("numeric", [True, False])
def test_one_batch_ahead_preserves_every_field_and_ledger(tmp_path, monkeypatch, mode, numeric):
    torch = pytest.importorskip("torch")
    from contextlib import ExitStack
    import threading

    from model import loop
    from model.joint import AnchorBatches

    if numeric:
        path = tmp_path / "numeric"
        _split(path)
    else:
        _, path = _parts(tmp_path)
    with ExitStack() as stack:
        streams = []
        for _ in range(4):
            ledger, train, stats, val = _readers(path, mode=mode, numeric=numeric)
            assert not loop._prefetchable(stats) and not loop._prefetchable(val)
            stack.enter_context(train.stage_training(tmp_path, stats=stats, validation=val))
            streams.append((train, ledger, ledger.stamp()))
        reader = AnchorBatches([s[0] for s in streams], 29)
        assert not loop._prefetchable(reader)
        monkeypatch.setattr(loop, "_PREFETCH_MIN_CELLS", 1)
        assert loop._prefetchable(reader)
        assert not loop._prefetchable(AnchorBatches([train, train], 29))
        assert not loop._prefetchable(AnchorBatches([train, val], 29))
        order = reader.order_fingerprint()
        cpu = torch.device("cpu")
        expected = list(loop.iter_tensor_batches(reader, cpu))
        original = loop.to_tensors

        def check_thread(*args, **kwargs):
            assert threading.current_thread() is threading.main_thread()
            return original(*args, **kwargs)

        monkeypatch.setattr(loop, "to_tensors", check_thread)
        before = torch.random.get_rng_state()
        for _ in range(2):
            with loop._ahead(reader, cpu) as source:
                _identical(expected, list(source))
            assert reader.order_fingerprint() == order
            assert torch.equal(before, torch.random.get_rng_state())
            assert all(ledger.stamp() == stamp for _, ledger, stamp in streams)
        monkeypatch.setattr(train, "batch_size", 2**30)
        assert not loop._prefetchable(reader)


def test_prefetch_never_runs_two_batches_ahead_and_joins_on_error(monkeypatch):
    pytest.importorskip("torch")
    import threading
    from model import loop

    ready = threading.Event()
    touched = []

    def source():
        for i in range(5):
            touched.append((i, threading.current_thread()))
            if i == 1:
                ready.set()
            yield i

    monkeypatch.setattr(loop, "to_tensors", lambda x, device: x)
    with pytest.raises(RuntimeError, match="模拟训练故障"):
        with loop._ahead(source(), None) as batches:
            assert next(batches) == 0
            assert ready.wait(3)
            raise RuntimeError("模拟训练故障")
    assert [row[0] for row in touched] == [0, 1]
    worker = touched[0][1]
    assert worker is touched[1][1] and not worker.is_alive()


def test_prefetch_propagates_read_failure_before_next_update(monkeypatch):
    pytest.importorskip("torch")
    from model import loop

    def source():
        yield 1
        raise OSError("模拟暂存文件截断")

    monkeypatch.setattr(loop, "to_tensors", lambda x, device: x)
    with loop._ahead(source(), None) as batches:
        assert next(batches) == 1
        with pytest.raises(OSError, match="模拟暂存文件截断"):
            next(batches)
    with loop._ahead([], None) as batches:
        assert list(batches) == []

def test_batch_probe_verifies_real_read_order(tmp_path):
    pytest.importorskip("torch")
    from tools.window_fit_probe import measure

    result = measure(tmp_path, windows=3, users=128, columns=5, batch=32, repeat=1, prefetch=True)
    assert result["synthetic"] and result["same_checks"] and not result["training"]
    assert not result["eligible"] and result["batches"] > 0
    assert result["seconds"] == ["wall", "cpu", "next"]
    for key in ("serial", "ahead"):
        (row,) = result["timings"][key]
        assert 0 < row[2] <= row[0] and row[1] >= 0
    assert result["speedup"] > 0
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("n,npu,expected", [
    (0, True, []), (1, True, []), (4, True, [4]), (5, True, [5]),
    (6, True, [5]), (9, True, [5]), (18, True, [5]), (9, False, []),
])
def test_staging_keeps_all_windows_but_limits_workers(tmp_path, monkeypatch, n, npu, expected):
    """03 §4.1。并发按实际需要暂存的窗口计数。超过五窗也要全部完成，不能截断输入。"""
    import concurrent.futures as futures
    from contextlib import ExitStack, contextmanager
    from types import SimpleNamespace
    from train import _stage_training

    workers, seen, closed = [], [], []
    executor = futures.ThreadPoolExecutor

    def capture(*, max_workers):
        workers.append(max_workers)
        return executor(max_workers=max_workers)

    held = SimpleNamespace(n_users=10)

    @contextmanager
    def stage(out, *, stats, validation):
        assert out == tmp_path
        assert validation is (held if stats == n-1 else None)
        seen.append(stats)
        try:
            yield
        finally:
            closed.append(stats)

    monkeypatch.setattr(futures, "ThreadPoolExecutor", capture)
    # 整窗读取不占暂存线程。读者不提供分片索引，调度不得再翻查其内部布局。
    readers = [SimpleNamespace(stream_order="default")]
    readers.extend(SimpleNamespace(stream_order="shard", stage_training=stage) for _ in range(n))
    with ExitStack() as stack:
        _stage_training(stack, tmp_path, readers, [None, *range(n)], held, npu=npu)
        assert workers == expected and sorted(seen) == list(range(n)) and not closed
    assert sorted(closed) == list(range(n))


def test_stage_probe_replays_order_and_removes_files(tmp_path):
    """03 §1、§3：人工测量没有面板入口，统一按窗顺序校验暂存字节。"""
    from experiments.pwm.stage_probe import measure

    def run(workers, seed=17, width=96):
        return measure(tmp_path, windows=9, rows=40, width=width, workers=workers, seed=seed)

    a, b = run(5), run(9)
    assert a["workers"] == 5 and b["workers"] == 9
    assert a["digest"] == b["digest"] != run(5, 18)["digest"]
    assert a["wall"] >= 0 and a["cpu"] >= 0 and not list(tmp_path.iterdir())
    with pytest.raises(ValueError, match="03 §4.1"):
        run(10)
    with pytest.raises(ValueError, match="03 §4.1"):
        run(5, width=0)


@pytest.mark.parametrize("rows,width", [(1, 16), (65, 45), (137, 1024), (4096, 16)])
def test_synthetic_block_writes_match_original_bytes(tmp_path, rows, width):
    """03 §3。部分尾块、单行、最大行数均需复原乱序参考，且并发不改读序。"""
    from experiments.pwm.stage_probe import measure

    def run(n, workers=2):
        return measure(tmp_path, windows=3, rows=rows, width=width, workers=workers, block_rows=n)

    base = run(1, 1)
    assert base["writes"] == rows*3
    for n in (2, 3, 17, 64):
        result = run(n)
        assert result["writes"] == 3*((rows+n-1)//n)
        assert result["block_rows"] == n and result["digest"] == base["digest"]
    for n in (0, -1, True, 2.5, 65):
        with pytest.raises(ValueError, match="03 §4.1"):
            run(n)
    assert not list(tmp_path.iterdir())


def test_synthetic_block_cli_rejects_unpaired_or_mixed_workers(tmp_path, monkeypatch, capsys):
    import json
    import sys
    from experiments.pwm import stage_probe

    base = ["stage_probe", "--out", str(tmp_path), "--windows", "2", "--rows", "17", "--width", "16"]
    for workers, blocks in [(["1"], ["2"]), (["1", "2"], ["1", "2"]), (["1"], ["1"] * 13),
                            (["1"], ["1", "65"]), (["1"], ["1", "0"])]:
        monkeypatch.setattr(sys, "argv", base + ["--workers", *workers, "--block-rows", *blocks])
        with pytest.raises(SystemExit):
            stage_probe.main()
    monkeypatch.setattr(sys, "argv", base + ["--workers", "2", "--block-rows", "1", "8", "8", "1"])
    stage_probe.main()
    rows = json.loads(capsys.readouterr().out)["results"]
    assert [r["writes"] for r in rows] == [34, 6, 6, 34]
    assert len({r["digest"] for r in rows}) == 1
    assert not list(tmp_path.iterdir())


def test_synthetic_probe_keeps_original_format_and_rejects_mismatch(tmp_path, monkeypatch):
    import sys
    from experiments.pwm import stage_probe

    actual = stage_probe.measure
    result = actual(tmp_path, windows=1, rows=1, width=16, workers=1)
    assert set(result) == {"workers", "wall", "cpu", "digest"}

    def damaged(*args, **kwargs):
        data = actual(*args, **kwargs)
        if kwargs["block_rows"] > 1:
            data["digest"] = "0"*64
        return data

    monkeypatch.setattr(stage_probe, "measure", damaged)
    monkeypatch.setattr(sys, "argv", ["stage_probe", "--out", str(tmp_path), "--windows", "1",
                                     "--rows", "2", "--width", "24", "--workers", "1", "--block-rows", "1", "2"])
    with pytest.raises(ValueError, match="03 §3"):
        stage_probe.main()
    assert not list(tmp_path.iterdir())
