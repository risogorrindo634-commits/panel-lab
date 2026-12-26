"""07§5.4。数据集目录与页面副本一致，新增数据集只改目录。"""
from copy import deepcopy
import json
from pathlib import Path
import sys

import pytest

SOURCE = Path(__file__).resolve().parents[1]/"doc"/"research"
sys.path.insert(0, str(SOURCE))
import catalogs  # noqa: E402

DATA = json.loads((SOURCE/"datasets.json").read_text(encoding="utf-8"))


def test_page_copy_is_current():
    catalogs.main(["--check"])


def test_catalog_covers_every_benchmark_dataset():
    names = json.loads((SOURCE/"benchmark.json").read_text(encoding="utf-8"))["datasets"]
    assert names.items() <= {d["key"]: d["name"] for d in DATA["datasets"]}.items()


def test_new_dataset_needs_only_a_catalog_entry():
    data = deepcopy(DATA)
    data["datasets"].append(dict(data["datasets"][0], key="third_set", name="第三个", caveat=None))
    page = catalogs.render((SOURCE/"viewer.js").read_text(encoding="utf-8"), catalogs.validate(data), [])
    assert "third_set" in page


@pytest.mark.parametrize("change", (
    lambda d: d.update(main="none"), lambda d: d["datasets"].append(d["datasets"][0]),
    lambda d: d["datasets"][0].update(task="other"), lambda d: d["datasets"][0].update(rule="AUC 0.736"),
    lambda d: d["datasets"][0].pop("caveat"), lambda d: d["datasets"][1]["caveat"].update(link="http://a")))
def test_incomplete_or_scored_entries_are_refused(change):
    data = deepcopy(DATA)
    change(data)
    with pytest.raises(ValueError):
        catalogs.validate(data)
