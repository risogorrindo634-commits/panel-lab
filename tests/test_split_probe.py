"""01 §8、03 §4.1。人工暂存必须保留每个用户的原始字节、目标文件和行序。"""

from io import BytesIO
import sys

import numpy as np
import pytest

from experiments.pwm import split_probe as probe


@pytest.mark.parametrize("run", [1, 7, 83])
def test_separate_streams_and_holes(tmp_path, run):
    spec = dict(rows=83, shards=5, seed=17, run=run, width=49)
    base, grouped = (probe.measure(tmp_path, size=i, **spec) for i in (1, 64))
    assert len(set(base["digests"])) == 2 and base["digests"] == grouped["digests"]
    n = sum(base["users"])
    assert 0 < n < 415 and base["writes"] == n
    assert grouped["writes"] < n and grouped["max_write_bytes"] <= 64 * 49
    assert not list(tmp_path.iterdir())


def test_scatter_keeps_alignment_and_skips_gaps():
    dtype = np.dtype([("valid", "i1"), ("enum", "<i8"), ("features", "<f4", (2,))], align=True)
    block = np.arange(8 * dtype.itemsize, dtype=np.uint8).view(dtype)
    before = block.tobytes()
    files = [BytesIO(b"." * (4 * dtype.itemsize)), BytesIO()]
    # 缺口仍留给其他片。两份清单中同一目标位置不能合写。
    count, peak = probe._scatter(block, [(1, 1, 1), (0, 3, 2), (0, 1, 3), (1, 0, 5), (0, 0, 6)], files, 64)
    assert count == 3 and peak == 2 * dtype.itemsize
    assert files[0].getvalue() == (block[6].tobytes() + block[3].tobytes()
                                   + b"." * dtype.itemsize + block[2].tobytes())
    assert files[1].getvalue() == block[5].tobytes() + block[1].tobytes()
    assert block.tobytes() == before


def test_largest_chunk_and_remainder():
    block = np.zeros((65, 65536), dtype=np.uint8)
    count, peak = probe._scatter(block, [(0, 64 - j, j) for j in range(65)], [BytesIO()], 64)
    assert (count, peak) == (2, 4 * 2**20)
    with pytest.raises(ValueError, match="03 §4.1"):
        probe._scatter(block, [], [BytesIO()], 65)
    with pytest.raises(ValueError, match="03 §4.1"):
        probe._scatter(block[:, ::2], [], [BytesIO()], 1)


@pytest.mark.parametrize("issue", ["short", "repeat", "missing", "huge"])
def test_invalid_or_incomplete_is_rejected(tmp_path, issue, monkeypatch):
    opts = dict(rows=29, shards=2, seed=17, run=4, width=32, size=7)
    if issue == "short":
        class Partial(BytesIO):
            def write(self, buf):
                return super().write(buf) - 1

        stream = Partial()
        create = probe.tempfile.TemporaryFile
        monkeypatch.setattr(probe.tempfile, "TemporaryFile", lambda **kw: next(out))
        out = iter([create(dir=tmp_path), stream])
    if issue in {"repeat", "missing"}:
        monkeypatch.setattr(probe, "_orders", lambda *a: [[1, 2], [1 if issue == "repeat" else 59]])
    if issue == "huge":
        opts.update(shards=16, rows=4096, width=65536)
    with pytest.raises((OSError, ValueError), match="(03 §4.1|01 §6)"):
        probe.measure(tmp_path, **opts)
    if issue == "short":
        assert stream.closed
    assert not list(tmp_path.iterdir())


def test_probe_checks_second_stream_too(tmp_path, monkeypatch):
    original = probe.measure

    def changed(*args, **kwargs):
        result = original(*args, **kwargs)
        if kwargs["size"] > 1:
            result["digests"][1] = "0" * 64
        return result

    monkeypatch.setattr(probe, "measure", changed)
    monkeypatch.setattr(sys, "argv", ["probe", "--out", str(tmp_path), "--rows", "32", "--width", "16"])
    with pytest.raises(ValueError, match="03 §3"):
        probe.main()
