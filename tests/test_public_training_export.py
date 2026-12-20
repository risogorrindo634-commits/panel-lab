"""01§2、§3.1、§8：全量训练投影的整人切分、因果性和冻结范围反例。"""

import itertools
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from adapters import first_round as first, panels, training_export as export, vk, vk_complete
from launcher import core, freeze, pwm_training, training_scope
from panel_io.meta import MetaError
from rsi import schema, window_search
from test_m9_public_windows import ROOT, coverage


def raw_files(root):
    """含所有哈希桶。每周每人跨多个行组，并包含未入训练的用户。"""
    user = np.arange(160, dtype=np.uint32)
    pq.write_table(pa.table(dict(user_id=user)), root/"users.parquet")
    item = np.arange(4, dtype=np.uint32)
    durations = np.array([8, 25, 60, 150], np.uint8)
    pq.write_table(pa.table(dict(item_id=item, duration=durations)), root/"items.parquet")
    files = {}
    for week in range(17):
        users = np.repeat(user, 8)
        items = np.tile(np.tile(item, 2), len(user))
        spent = np.where((week > 11) & (users % 2 == 0), 0, durations[items])
        values = dict(user_id=users, item_id=items, timespent=spent.astype(np.uint8))
        values.update({k: (users+i+week) % 3 == 0 for i, k in enumerate(vk.FLAGS)})
        files[week] = root/f"week_{week:02}.parquet"
        pq.write_table(pa.table(values), files[week], row_group_size=37)
    return files


def test_aggregate_does_not_resample_and_matches_original_week(tmp_path):
    files = raw_files(tmp_path)
    ids, mapping, fit = vk_complete.users(tmp_path/"users.parquet")
    assert all(vk.fit_user(int(k)) == v for k, v in zip(ids, fit, strict=True))
    assert all(mapping[i] == 1 for i in range(160) if panels.split_of(f"u{i:010}", "vk") != "train")
    assert len(ids) + np.count_nonzero(mapping == 1) == 160
    assert set(ids) - set(ids[vk.cohort(ids)])
    lut = vk.durations(tmp_path/"items.parquet")
    assert vk_complete.histogram(files[11], mapping, lut, fit).sum() == 8*fit.sum()
    c = np.array([8, 25, 60, 150], np.float64)
    values = np.zeros((len(ids), len(vk.FIELDS)), dtype=np.float32)
    vk_complete.summarize(files[12], mapping, lut, c, values, size=73)
    raw = pd.read_parquet(files[12]).rename(columns={"user_id": "uid", "timespent": "seconds"})
    raw["duration"] = lut[raw.item_id.to_numpy()]
    path = tmp_path/"reference.parquet"
    raw[raw.uid.isin(ids)].to_parquet(path, index=False)
    expected = vk.summarize(path, 12, c)
    np.testing.assert_array_equal(expected.uid, ids)
    np.testing.assert_allclose(values, expected[list(vk.FIELDS)], atol=1e-6)
    with pytest.raises(MetaError):
        vk_complete.aggregate({k: v for k, v in files.items() if k != 10}, tmp_path/"items.parquet",
                              tmp_path/"users.parquet", tmp_path, 1)


def test_late_label_cannot_enter_an_earlier_holdout():
    """01§9：第 19 周不可用，第 18 周是实际末窗。较早锚点的标签可能更晚才可见。"""
    source = coverage(23, "vk_lsvd")
    source["negatives_observable"]["19"] = False
    source["available_at"]["15"] = 23
    choices = window_search.schedules(source)
    assert choices["holdout_week"] == 18 and "末窗" in choices["rejected"]["15"]
    for layout in choices["choices"].values():
        assert 15 not in layout["train_ends"] and layout["train_ends"][-1] == 18
        export._check_plan(source, layout)
        training_scope.from_evidence(layout)
    dense = choices["choices"]["dense"]
    wrong = dict(dense, train_ends=sorted([*dense["train_ends"], 15]),
                 available_at={**dense["available_at"], "15": 23})
    with pytest.raises(MetaError, match="末窗"):
        export._check_plan(source, wrong)
    with pytest.raises(core.LaunchError, match="末窗"):
        training_scope.from_evidence(wrong)


def test_vk_real_adapter_to_training_graph(tmp_path):
    files = raw_files(tmp_path)
    ids, weeks, c = vk_complete.aggregate(files, tmp_path/"items.parquet", tmp_path/"users.parquet", tmp_path, 2)
    blocks = ((users, block, None) for users, block in vk_complete.blocks(ids, weeks, rows=23))
    source = coverage(16, "vk_lsvd")
    plan = window_search.schedules(source)["choices"]["dense"]
    ref = dict(name="duration_clusters", max_period=11, sha256=schema.digest(c.tolist()))
    root = tmp_path/"export"
    catalog = export.project(blocks, source, plan, ref, root)
    assert [r["feature_end"] for r in catalog["views"]] == [11, 12]
    for row in catalog["views"]:
        folder = root/"views"/row["anchor"]
        assert set(x.name for x in folder.iterdir()) == {"receipt.json", "features", "meta.json", "labels.parquet"}
        label = pd.read_parquet(folder/"labels.parquet")
        assert set(label.split) == {"train"} and set(label.drop_50) == {0, 1}
        assert list(label.user_id) == [f"u{int(u):010}" for u in ids]
        assert len(schema.read(folder/"meta.json")["columns"]) == 72
    source_dirs = dict(export=str(root), truth=str(tmp_path/"truth"), vault=str(tmp_path/"vault"))
    result = freeze.freeze(source_dirs, tmp_path/"frozen", ["W11", "W12"],
                           dict(code=ROOT, round_id="complete", max_card_hours=42), training_only=True)
    assert result["truth_sha256"] == {}
    scope = training_scope.for_catalog(plan, catalog)
    assert pwm_training.proposal(ROOT, scope=scope)["goal"]["dataset"] == "vk_lsvd"


@pytest.mark.parametrize("music", [True, False])
def test_features_cannot_look_at_future(music):
    width = 14 if music else len(vk.FIELDS)
    base = np.ones((3, 24, width), np.float32)
    base[:, 5] = 0
    details = np.zeros((3, 24, len(first.DETAILS)), np.float32) if music else None
    prior, mask = export._features(base, details, 12)
    assert prior.shape == (3, 12, 346 if music else 72)
    assert not prior[~mask].any()
    base[:, 13:] = 33
    if music:
        details[:, 13:] = 234
    altered, seen = export._features(base, details, 12)
    np.testing.assert_array_equal(prior, altered)
    np.testing.assert_array_equal(seen, mask)


def test_dense_yambda_preserves_exact_features_and_first_deadline(tmp_path):
    raw = np.ones((160, 32, 14), dtype=np.float32)
    raw[:, :, 0:3] = 10.
    raw[::2, 12:, 2] = 0.
    raw[1::2, 16:, 2] = 0.
    # 每周另有持续活跃训练用户，保证末期两类标签。
    raw[::3, :, 2] = 10.
    raw[2::7, :20, 2] = 10.
    raw[2::7, 20:, 2] = 0.
    aux = np.zeros((160, 28, len(first.DETAILS)), np.float32)
    ids = [f"u{k:010}" for k in range(160) if panels.split_of(f"u{k:010}") == "train"]
    source = coverage(23, "yambda_5b")
    selected = window_search.schedules(source)["choices"]["dense"]
    for e in (11, 13, 15, 17, 19):
        original, present = first.feature_block(raw, aux, e)
        revised, mask = export._features(raw, aux, e)
        np.testing.assert_array_equal(original, revised)
        np.testing.assert_array_equal(present, mask)
    with pytest.raises(MetaError):
        export._features(raw, aux, 20)
    with pytest.raises(MetaError):
        export._check_plan(coverage(24, "yambda_5b"), window_search.schedules(
            coverage(24, "yambda_5b"))["choices"]["dense"])
    assert export._check_plan(source, selected) == list(range(11, 20))
    # 每周有不同的行为转折，确保九窗分别有两类监督。
    for i, week in enumerate(itertools.cycle(range(12, 21))):
        if i >= 60:
            break
        raw[i, :week, 2] = 10.
        raw[i, week:, 2] = 0.
    folder = tmp_path/"dense"
    ref = dict(name="item_context", max_period=11, sha256="a"*64)
    catalog = export.project([(ids, raw[:len(ids)], aux[:len(ids)])], source, selected, ref, folder)
    assert len(catalog["views"]) == 9
    graph = pwm_training.build(code=ROOT, round_id="dense", max_card_hours=42, evidence=selected,
                               views=folder/"views", catalog=catalog)
    assert all(len(job["view_sha256"]) == 9 for job in graph["jobs"])


def test_refuse_mismatched_source_and_test_users(tmp_path):
    source = coverage(17, "vk_lsvd")
    plan = window_search.schedules(source)["choices"]["dense"]
    for changed in [dict(plan, data_version="changed"), dict(plan, train_ends=[11, 13, 12]),
                    dict(plan, qualified_column="c_000"), dict(plan, test=True)]:
        with pytest.raises(MetaError):
            export._check_plan(source, changed)
    ref = dict(name="duration_clusters", max_period=11, sha256="b"*64)
    user = next(f"u{i:010}" for i in range(100) if panels.split_of(f"u{i:010}", "vk") == "test")
    with pytest.raises(MetaError, match="训练来源"):
        export.project([([user], np.ones((1, 18, 18), np.float32), None)], source, plan, ref, tmp_path/"bad")
    paths = export._files(Path("registered"), source)
    assert all(p.parent.name == "train" for k, p in paths.items() if k.isdigit())


def test_population_identity_and_rejected_version(tmp_path):
    from panel_io.meta import PanelMeta

    ids = ["u0000000001", "u0000000002"]
    rows = [(ids, None, None)]
    assert list(export._bound(rows, export._population(ids))) == rows
    with pytest.raises(MetaError, match="人群"):
        list(export._bound(rows, export._population(ids[::-1])))
    source = coverage(16, "vk_lsvd")
    declaration = {k: source[k] for k in ("dataset", "data_version", "complete_weeks",
                                           "training_cutoff", "negatives_observable", "available_at")}
    for bad in [dict(declaration, complete_weeks=[0, 1, 2]), dict(declaration, dataset="other"),
                dict(declaration, training_cutoff=15)]:
        with pytest.raises(MetaError):
            export.describe(tmp_path, bad, 2)
    metadata = dict(dataset="new_public", anchor="W11", contract_version="1.6", schema_version="panel-2",
                    period_unit="week", n_periods=12, feature_start=0, feature_end=11, static=[],
                    columns=export._vk_columns(), tasks=[dict(name="drop_50", label_start=12,
                                                               label_end=15, available_at=15)])
    schema.save(tmp_path/"meta.json", metadata)
    for role in ("inference", "train"):
        schema.save(tmp_path/"receipt.json", dict(validated="other/W11", role=role, files={}), replace=True)
        with pytest.raises(MetaError):
            PanelMeta.load(tmp_path, allow_view=True)
    with pytest.raises(MetaError):
        PanelMeta.load(tmp_path)
