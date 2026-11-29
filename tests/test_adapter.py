"""Proves that changes to the memory model need only small edits (adapter / one function / config)."""
import json
import re
import shutil
import sys
import warnings
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from prediction_block import config
from prediction_block import retrieval
from prediction_block import schema_adapter as A
from prediction_block import scoring
from prediction_block import snapshot_utils as su
from fakes import FakeDrafter, FakeLabeler
from prediction_block.memory_loader import JsonMemoryStore, read_json
from prediction_block.predict import predict


def snap(name="snapshot_busy"):
    return read_json(ROOT / "data" / "snapshots" / f"{name}.json")


class DictStore:
    """Any object with these 3 methods is a valid memory store."""
    def __init__(self, rel=None, values=(), episodes=()):
        self.rel, self.values, self.episodes = rel, list(values), list(episodes)
    def get_relationship(self, user_id, person_id): return self.rel
    def get_values(self, user_id): return list(self.values)
    def search_episodes(self, user_id, context, k): return self.episodes[:k]


def persona_a():
    s = JsonMemoryStore(str(ROOT / "data" / "persona_A"))
    return s.relationships[0], s.values[0], [(e, 1.0) for e in s.episodes]   # store contract: (episode, similarity) pairs


# ---------- field renames are an adapter-only change
def test_renamed_field_is_one_line_in_adapter(monkeypatch, tmp_path):
    original = predict(snap(), JsonMemoryStore(str(ROOT / "data" / "persona_A")), FakeLabeler())
    for f in (ROOT / "data" / "persona_A").glob("*.json"):
        text = f.read_text(encoding="utf-8")
        if f.name.startswith("VAL_"):
            text = text.replace('"priority_weight"', '"weight"')
        (tmp_path / f.name).write_text(text, encoding="utf-8")
    monkeypatch.setitem(A.PATHS["value"], "priority", ["weight"])        # the ONLY change
    renamed = predict(snap(), JsonMemoryStore(str(tmp_path)), FakeLabeler())
    assert renamed.debug["scores"] == original.debug["scores"]


def test_old_and_new_field_name_can_coexist(monkeypatch):
    monkeypatch.setitem(A.PATHS["value"], "priority", ["priority_v2", "priority_weight"])
    assert A.num("value", {"priority_weight": 0.5}, "priority") == 0.5
    assert A.num("value", {"priority_v2": 0.9, "priority_weight": 0.5}, "priority") == 0.9


def test_every_field_name_used_in_code_exists_in_adapter():
    """Catches typos: every A.get/A.num/A.snap_id/_g name used anywhere must be defined."""
    problems = []
    for py in ROOT.glob("*.py"):
        text = py.read_text(encoding="utf-8")
        for ent, name in re.findall(r'A\.(?:get|num)\(\s*"(\w+)"\s*,[^,\n]+,\s*"(\w+)"', text):
            if name not in A.PATHS.get(ent, {}):
                problems.append(f"{py.name}: {ent}.{name}")
        for name in re.findall(r'(?:A\.snap_id|_g|_low)\((?:\w+,\s*)?"(\w+)"', text):
            if name not in A.PATHS["snapshot"]:
                problems.append(f"{py.name}: snapshot.{name}")
    assert problems == []
    for n in config.KEY_FIELDS:
        assert n in A.PATHS["snapshot"]


# ---------- new value-model features are one small function
def test_new_condition_is_one_function(monkeypatch):
    rel, val, eps = persona_a()
    monkeypatch.setitem(A.PATHS["value"], "min_importance", ["conditions.min_importance"])

    def check_min_importance(v, ctx):
        need = A.num("value", v, "min_importance")
        if need is None:
            return True
        have = A.num("relationship", ctx.relationship, "importance") if ctx.relationship else None
        return have is not None and have >= need

    monkeypatch.setattr(retrieval, "CONDITION_CHECKS", retrieval.CONDITION_CHECKS + [check_min_importance])
    strict = json.loads(json.dumps(val)); strict["conditions"]["min_importance"] = 0.99
    lenient = json.loads(json.dumps(val)); lenient["conditions"]["min_importance"] = 0.5
    assert retrieval.build_bundle(snap(), DictStore(rel, [strict], eps)).values == []
    assert len(retrieval.build_bundle(snap(), DictStore(rel, [lenient], eps)).values) == 1


def test_new_trigger_is_one_dict_entry(monkeypatch):
    rel, val, eps = persona_a()
    v = json.loads(json.dumps(val)); v["conditions"]["trigger"] = "friday_morning"
    assert retrieval.build_bundle(snap(), DictStore(rel, [v], eps)).values == []
    monkeypatch.setitem(su.TRIGGER_RULES, "friday_morning", lambda s: True)
    assert len(retrieval.build_bundle(snap(), DictStore(rel, [v], eps)).values) == 1


def test_new_hard_rule_without_mapping_does_not_crash(tmp_path):
    for f in (ROOT / "data" / "persona_A").glob("*.json"):
        text = f.read_text(encoding="utf-8")
        if f.name.startswith("VAL_"):
            d = json.loads(text); d["hard_rules"]["rules"].append({"rule_id": "HR_999", "rule": "new rule"})
            text = json.dumps(d)
        (tmp_path / f.name).write_text(text, encoding="utf-8")
    out = predict(snap(), JsonMemoryStore(str(tmp_path)), FakeLabeler())
    assert "HR_999" in out.debug["rules_unmapped"] and out.recommendations


def test_custom_store_works_without_touching_predictor():
    rel, val, eps = persona_a()
    out = predict(snap(), DictStore(rel, [val], eps), FakeLabeler())
    assert out.recommendations and out.situation_id == "SIT_002"


# ---------- robustness
def test_windows_bom_json_is_readable(tmp_path):
    (tmp_path / "VAL_X.json").write_bytes(b"\xef\xbb\xbf" + json.dumps({"_id": "VAL_X", "active": True}).encode())
    assert [A.doc_id(v) for v in JsonMemoryStore(str(tmp_path)).values] == ["VAL_X"]


def test_missing_memory_folder_is_a_clear_error():
    with pytest.raises(FileNotFoundError):
        JsonMemoryStore(str(ROOT / "no_such_folder"))


def test_broken_json_file_is_skipped_not_fatal(tmp_path):
    (tmp_path / "bad.json").write_text("{not json", encoding="utf-8")
    (tmp_path / "VAL_X.json").write_text(json.dumps({"_id": "VAL_X"}), encoding="utf-8")
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        store = JsonMemoryStore(str(tmp_path))
    assert len(store.values) == 1 and store.load_errors and store.load_errors[0].startswith("bad.json")


def test_invalid_snapshot_is_refused_not_crashed():
    for bad in ({}, {"situation_id": "S"}, None, []):
        out = predict(bad, DictStore(), FakeLabeler())
        assert out.status == "refused" and out.refusal.reasons[0].startswith("invalid_snapshot")


def test_labeler_garbage_never_crashes():
    class Garbage:
        def __init__(self, value): self.value = value
        def label(self, *a, **k): return self.value
    store = JsonMemoryStore(str(ROOT / "data" / "persona_A"))
    for value in ([], "text", None, {"evidence": "nope"}, {"evidence": [1, None, "x"]}):
        out = predict(snap(), store, Garbage(value))
        assert out.recommendations and out.debug["label_errors"]


def test_duplicate_labels_counted_once():
    class Dup:
        def label(self, flat, bundle, actions, banned, previous_errors=None):
            item = {"id": "VAL_003", "action": "send_message", "direction": "supports", "strength": "high", "why": "x"}
            return {"evidence": [item, dict(item), dict(item)]}
    out = predict(snap(), JsonMemoryStore(str(ROOT / "data" / "persona_A")), Dup())
    assert len(out.debug["contributions"]) == 1


def test_output_always_has_schema_version_and_normalised_scores():
    for name in ("snapshot_sparse", "snapshot_busy"):
        out = predict(snap(name), JsonMemoryStore(str(ROOT / "data" / "persona_A")), FakeLabeler())
        assert out.schema_version == "1.1"
        assert abs(sum(r.preference_score for r in out.recommendations) - 1.0) < 0.01


def test_softmax_rejects_bad_temperature():
    with pytest.raises(ValueError):
        scoring.softmax({"a": 1.0}, temperature=0)