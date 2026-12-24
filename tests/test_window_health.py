"""04 §4、07 §5.4。只能连接相同训练范围，不能补造历史或输出准备端信息。"""
import json
from pathlib import Path

import pytest

from rsi.schema import digest
from tools import research_pages as pages, system_monitor, window_health as health, window_recall

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "doc" / "research"


def _example(ends=(11, 12, 13)):
    scope = dict(route="pwm-public-v1", dataset="fixture", task="drop_50", train_ends=list(ends),
                 inputs_sha256="1" * 64, evidence_sha256="2" * 64)
    catalogue = dict(preparations=[["fixture", "dense", scope["train_ends"]]], studies=[])
    for key, design in (("one", "rhythm"), ("two", "projection")):
        plan = window_recall._proposal(ROOT, scope, design)
        catalogue["studies"].append(dict(key=key, study=digest(key), version="1.6", task="drop_50",
                                         design=design, primary=plan["goal"]["primary"], prep=0,
                                         release="a" * 40, proposal=digest(plan)))
    return scope, catalogue


def _material(monkeypatch):
    scope, catalog = _example()
    records = {k: health.bind(ROOT, catalog, k, scope) for k in ("one", "two")}
    raw = json.dumps(records).encode()
    read = pages.read
    monkeypatch.setattr(pages, "read", lambda p: raw if p.name == "window-health.json" else read(p))
    monkeypatch.setattr(health, "INDEX", pages.digest(raw))
    return scope, catalog, records


def test_window_health_compatible_and_private(monkeypatch):
    scope, catalog, bindings = _material(monkeypatch)
    identity = health.checked(SOURCE, catalog)
    left, right = (identity[k] for k in ("one", "two"))
    assert left["group"] == right["group"] and bindings["one"][1] != bindings["two"][1]
    for arm in ("joint_E", "joint_J", "pwm_volume_total"):
        assert left["configs"][arm] == right["configs"][arm]
    assert left["direction"] != right["direction"]
    encoded = json.dumps([bindings, identity])
    for k in ("inputs_sha256", "evidence_sha256"):
        assert k not in encoded and scope[k] not in encoded
    assert "receipt" not in encoded and "val_auc" not in encoded


@pytest.mark.parametrize("key", ["inputs_sha256", "evidence_sha256", "train_ends", "dataset", "credentials"])
def test_bound_scope_cannot_be_extended_or_substituted(key):
    scope, catalog = _example()
    with pytest.raises(ValueError):
        health.bind(ROOT, catalog, "one", dict(scope, **{key: [11, 13] if key == "train_ends" else "f"*64}))
    with pytest.raises(ValueError):
        health.bind(ROOT, catalog, "unregistered", scope)


@pytest.mark.parametrize("field", ["release", "proposal", "study", "version", "primary", "design"])
def test_mutated_experiment_breaks_group(monkeypatch, field):
    _, catalog, _ = _material(monkeypatch)
    catalog["studies"][0][field] = "projection" if field == "design" else "f"*64
    with pytest.raises(ValueError):
        health.checked(SOURCE, catalog)


def test_a_single_week_is_distinct_and_duplicates_rejected(monkeypatch):
    _, _, records = _material(monkeypatch)
    scope, catalog = _example((13,))
    assert health.bind(ROOT, catalog, "one", scope)[0] != records["one"][0]
    monkeypatch.setattr(health, "INDEX", "f"*64)
    with pytest.raises(ValueError, match="索引摘要"):
        health.checked(SOURCE, catalog)
    raw = b'{"one": [], "one": []}'
    monkeypatch.setattr(pages, "read", lambda _: raw)
    monkeypatch.setattr(health, "INDEX", pages.digest(raw))
    with pytest.raises(ValueError):
        health.checked(SOURCE, catalog)


def test_public_registration_keeps_separate_populations():
    catalog = system_monitor.catalog(SOURCE)
    observed = health.checked(SOURCE, catalog)
    keys = ["y9", "y9r", "y9c", "y9z", "y9p"]
    assert len({observed[k]["group"] for k in keys}) == 1
    assert len({observed[k]["group"] for k in ["y3", "y4", "y9"]}) == 3
    assert "vc" not in observed
    for i, spec in enumerate(catalog["studies"]):
        if system_monitor._capacity(catalog, i):
            with pytest.raises(ValueError, match="容量"):
                health._context(catalog, i)
        elif spec["key"] in observed:
            assert spec["primary"] in observed[spec["key"]]["configs"]


def test_original_version_is_bound_and_never_retrofitted(monkeypatch):
    scope, catalog, old = _material(monkeypatch)
    assert catalog["studies"][0]["version"] == "1.6"
    catalog["studies"][0]["version"] = "1.7"
    new = health.bind(ROOT, catalog, "one", scope)
    assert old["one"][0] != new[0] and old["one"][1] != new[1]
    with pytest.raises(ValueError, match="绑定"):
        health.checked(SOURCE, catalog)
    catalog["studies"][0]["version"] = "1.8"
    current = health.bind(ROOT, catalog, "one", scope)
    assert len({old["one"][0], new[0], current[0]}) == 3
    assert len({old["one"][1], new[1], current[1]}) == 3
    catalog["studies"][0]["version"] = "1.9"
    latest = health.bind(ROOT, catalog, "one", scope)
    for index in (0, 1):
        assert len({entry[index] for entry in (old["one"], new, current, latest)}) == 4
    with pytest.raises(ValueError, match="绑定"):
        health.checked(SOURCE, catalog)
    catalog["studies"][0]["version"] = "99.0"
    with pytest.raises(ValueError, match="版本"):
        health.bind(ROOT, catalog, "one", scope)

@pytest.mark.parametrize("version", ["1.7", "1.8", "1.9", "1.10"])
def test_staged_protocol_is_not_the_same_as_supervised_even_with_matched_references(monkeypatch, version):
    scope, catalog = _example((19,))
    catalog["preparations"][0][1] = "single"
    for spec, name in zip(catalog["studies"], ("next_supervised", "next_full")):
        plan = window_recall._proposal(ROOT, scope, name)
        spec.update(design=name, primary=plan["goal"]["primary"], proposal=digest(plan), version=version)
    records = {k: health.bind(ROOT, catalog, k, scope) for k in ("one", "two")}
    assert records["one"][0] != records["two"][0]
    raw = json.dumps(records).encode()
    read = pages.read
    monkeypatch.setattr(pages, "read", lambda p: raw if p.name == "window-health.json" else read(p))
    monkeypatch.setattr(health, "INDEX", pages.digest(raw))
    mapped = health.checked(SOURCE, catalog)
    assert mapped["one"]["configs"]["joint_E"] == mapped["two"]["configs"]["joint_E"]
    assert mapped["two"]["direction"] == "target"
    assert len(set(mapped["two"]["configs"].values())) == 6
    assert scope["inputs_sha256"] not in json.dumps(mapped)


@pytest.mark.parametrize("bad", ["scope", "version", "epochs", "same_lr", "aux", "no_control", "contrast"])
def test_staged_protocol_must_be_a_complete_registered_design(bad):
    scope, catalog = _example((19,))
    version = "1.7"
    plan = window_recall._proposal(ROOT, scope, "next_full")
    if bad == "scope":
        plan["goal"]["train_ends"] = [18, 19]
    elif bad == "version":
        version = "1.6"
    elif bad == "epochs":
        plan["pair"]["pwm_next_full"]["train"]["pretrain_epochs"] = 0
    elif bad == "same_lr":
        plan["pair"]["pwm_next_random"]["train"]["lr"] = .002
    elif bad == "aux":
        plan["pair"]["pwm_next_initialized"]["train"]["history_aux"] = .1
    elif bad == "no_control":
        del plan["pair"]["pwm_next_random"]
    else:
        plan["classes"]["contrasts"]["initialization"].reverse()
    with pytest.raises(ValueError, match="历史学习"):
        window_recall.training_protocol(ROOT, plan, version)
