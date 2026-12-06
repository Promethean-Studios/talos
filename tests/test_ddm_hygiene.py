"""Tests for :mod:`ddm.hygiene` — torch-free, CPU-fast.

Covers: stable content-hash IDs, deterministic iteration, reuse of the Talos
``data.dedup`` / ``data.contamination`` filters, per-stage accounting, manifest
determinism, and resume-vs-uninterrupted equivalence.
"""
from __future__ import annotations

import json
from typing import Any, Dict, List

import pytest

from data.contamination import ContaminationFilter
from data.dedup import ExactDedupFilter, MinHashNearDupFilter
from ddm.hygiene import (
    HygieneConfig,
    HygienePipeline,
    iter_documents,
    stable_doc_id,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _write_jsonl(path, docs: List[Dict[str, Any]]) -> str:
    with open(path, "w", encoding="utf-8") as fh:
        for doc in docs:
            fh.write(json.dumps(doc))
            fh.write("\n")
    return str(path)


def _long_doc(seed_word: str, n_words: int = 300) -> str:
    """A long, mostly-unique document (long enough for stable char shingles)."""
    words = [f"{seed_word}{i:04d}" for i in range(n_words)]
    return " ".join(words) + "."


def _corpus(tmp_path, n_unique: int = 6) -> List[Dict[str, Any]]:
    docs = [{"text": _long_doc(f"doc{i}")} for i in range(n_unique)]
    docs.append({"text": docs[0]["text"]})                      # exact duplicate
    docs.append({"text": "  " + docs[1]["text"].upper() + " "})  # whitespace/case variant
    docs.append({"text": "short"})                              # too short
    return docs


# ---------------------------------------------------------------------------
# Stable IDs
# ---------------------------------------------------------------------------
def test_stable_doc_id_is_content_addressed_and_stable():
    text = "The quick brown fox jumps over the lazy dog."
    a = stable_doc_id(text)
    b = stable_doc_id(text)
    assert a == b
    assert len(a) == 32 and all(c in "0123456789abcdef" for c in a)
    assert stable_doc_id(text + "!") != a
    # Position/stream independence: same text, called anywhere -> same id.
    assert stable_doc_id(text) == stable_doc_id(text)


def test_stable_doc_id_source_disambiguation():
    text = "identical text in two sources"
    assert stable_doc_id(text) != stable_doc_id(text, source="a.jsonl")
    assert stable_doc_id(text, source="a.jsonl") == stable_doc_id(text, source="a.jsonl")


def test_stable_doc_id_rejects_non_str():
    with pytest.raises(TypeError):
        stable_doc_id(b"bytes not allowed")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Deterministic iteration
# ---------------------------------------------------------------------------
def test_iter_documents_is_deterministic_and_sorted(tmp_path):
    _write_jsonl(tmp_path / "b.jsonl", [{"text": "doc b0"}, {"text": "doc b1"}])
    _write_jsonl(tmp_path / "a.jsonl", [{"text": "doc a0"}])
    first = [d["text"] for d in iter_documents([str(tmp_path)])]
    second = [d["text"] for d in iter_documents([str(tmp_path)])]
    assert first == second == ["doc a0", "doc b0", "doc b1"]
    records = list(iter_documents([str(tmp_path)]))
    assert [r["doc_index"] for r in records] == [0, 0, 1]
    assert all(r["doc_id"] == stable_doc_id(r["text"]) for r in records)


def test_iter_documents_limit_and_missing_path(tmp_path):
    _write_jsonl(tmp_path / "a.jsonl", [{"text": f"d{i}"} for i in range(10)])
    assert len(list(iter_documents([str(tmp_path)], limit=3))) == 3
    with pytest.raises(FileNotFoundError):
        list(iter_documents([str(tmp_path / "nope.jsonl")]))


# ---------------------------------------------------------------------------
# Filter wiring
# ---------------------------------------------------------------------------
def test_pipeline_reuses_talos_filters(tmp_path):
    pipe = HygienePipeline(HygieneConfig())
    assert isinstance(pipe.exact, ExactDedupFilter)
    assert isinstance(pipe.near, MinHashNearDupFilter)
    assert pipe.stage_names == ["length", "exact_dedup", "minhash_near_dedup"]


def test_exact_dedup_drops_duplicate_and_whitespace_variant(tmp_path):
    docs = _corpus(tmp_path)
    path = _write_jsonl(tmp_path / "in.jsonl", docs)
    pipe = HygienePipeline(HygieneConfig(near_dedup=False, min_chars=10))
    kept = list(pipe.run(iter_documents([path])))
    texts = [r["text"] for r in kept]
    # 6 unique + 1 exact dup + 1 case/whitespace variant + 1 too-short -> 6 kept
    assert len(kept) == 6
    assert "short" not in texts
    manifest = pipe.manifest()
    assert manifest["stages"]["length"]["dropped"] == 1
    assert manifest["stages"]["exact_dedup"]["dropped"] == 2
    assert manifest["totals"]["docs_in"] == 9
    assert manifest["totals"]["docs_out"] == 6


def test_near_dedup_drops_one_word_edit(tmp_path):
    base = _long_doc("near")
    edited = base.replace("near0007", "CHANGED")
    path = _write_jsonl(tmp_path / "in.jsonl", [{"text": base}, {"text": edited}])
    pipe = HygienePipeline(HygieneConfig(exact_dedup=False))
    kept = list(pipe.run(iter_documents([path])))
    assert len(kept) == 1
    assert pipe.manifest()["stages"]["minhash_near_dedup"]["dropped"] == 1


def test_near_dedup_keeps_distinct_documents(tmp_path):
    docs = [{"text": _long_doc(f"u{i}")} for i in range(5)]
    path = _write_jsonl(tmp_path / "in.jsonl", docs)
    pipe = HygienePipeline(HygieneConfig(exact_dedup=False))
    assert len(list(pipe.run(iter_documents([path])))) == 5


# ---------------------------------------------------------------------------
# Contamination
# ---------------------------------------------------------------------------
def test_contamination_drops_reference_overlap(tmp_path):
    reference = "the standard evaluation sentence used for contamination checks"
    docs = [
        {"text": "A benign document about gardening and the weather."},
        {"text": f"Some preamble. {reference}. And a trailing remark."},
    ]
    path = _write_jsonl(tmp_path / "in.jsonl", docs)
    cfg = HygieneConfig(contamination_texts=(reference,), exact_dedup=False, near_dedup=False)
    pipe = HygienePipeline(cfg)
    assert isinstance(pipe.contamination, ContaminationFilter)
    kept = list(pipe.run(iter_documents([path])))
    assert [r["text"] for r in kept] == [docs[0]["text"]]
    assert pipe.manifest()["stages"]["contamination:drop"]["dropped"] == 1


def test_contamination_fuzzy_ngram_catches_single_word_edit(tmp_path):
    reference = "alpha beta gamma delta epsilon zeta eta theta"
    doc = "alpha beta gamma CHANGED epsilon zeta eta theta"
    path = _write_jsonl(tmp_path / "in.jsonl", [{"text": doc}])
    strict = HygienePipeline(
        HygieneConfig(contamination_texts=(reference,), exact_dedup=False, near_dedup=False)
    )
    assert len(list(strict.run(iter_documents([path])))) == 1  # exact substring misses it
    fuzzy = HygienePipeline(
        HygieneConfig(
            contamination_texts=(reference,),
            contamination_fuzzy_ngram=4,
            exact_dedup=False,
            near_dedup=False,
        )
    )
    assert list(fuzzy.run(iter_documents([path]))) == []


def test_contamination_by_doc_id(tmp_path):
    path = _write_jsonl(tmp_path / "in.jsonl", [{"text": "some text"}])
    doc_id = stable_doc_id("some text")
    pipe = HygienePipeline(
        HygieneConfig(
            contamination_ids=(doc_id,), exact_dedup=False, near_dedup=False
        )
    )
    assert list(pipe.run(iter_documents([path]))) == []


# ---------------------------------------------------------------------------
# Manifest determinism and accounting
# ---------------------------------------------------------------------------
def test_manifest_is_deterministic(tmp_path):
    docs = _corpus(tmp_path)
    path = _write_jsonl(tmp_path / "in.jsonl", docs)
    manifests = []
    for _ in range(2):
        pipe = HygienePipeline(HygieneConfig(seed=7))
        list(pipe.run(iter_documents([path])))
        manifests.append(json.dumps(pipe.manifest(), sort_keys=True))
    assert manifests[0] == manifests[1]


def test_manifest_accounting_and_token_counter(tmp_path):
    docs = _corpus(tmp_path)
    path = _write_jsonl(tmp_path / "in.jsonl", docs)
    plain = HygienePipeline(HygieneConfig())
    list(plain.run(iter_documents([path])))
    m = plain.manifest()
    assert m["totals"]["tokens_in"] is None and m["token_counts_available"] is False
    assert m["totals"]["bytes_in"] == sum(len(d["text"].encode()) for d in docs)
    assert m["totals"]["drop_rate"] == pytest.approx(3 / 9, abs=1e-6)
    assert m["output"]["docs_kept"] == m["totals"]["docs_out"] == 6
    assert m["config"]["seed"] == 0

    counted = HygienePipeline(HygieneConfig(), token_counter=lambda t: len(t.split()))
    list(counted.run(iter_documents([path])))
    m2 = counted.manifest()
    assert m2["token_counts_available"] is True
    assert m2["totals"]["tokens_in"] > 0 and m2["totals"]["tokens_out"] <= m2["totals"]["tokens_in"]


# ---------------------------------------------------------------------------
# Resumability
# ---------------------------------------------------------------------------
def test_resume_equals_uninterrupted_run(tmp_path):
    docs = [{"text": _long_doc(f"r{i}")} for i in range(12)]
    docs.append({"text": docs[3]["text"]})  # duplicate placed mid-stream
    path = _write_jsonl(tmp_path / "in.jsonl", docs)
    cfg = HygieneConfig(seed=3)

    full = HygienePipeline(cfg)
    full_kept = [r["doc_id"] for r in full.run(iter_documents([path]))]
    full_manifest = full.manifest()

    state = tmp_path / "state.json"
    first = HygienePipeline(cfg)
    first_kept = [r["doc_id"] for r in first.run_resumable(
        [path], state_path=str(state), save_every=4
    )]
    assert len(first_kept) == len(full_kept)
    # Simulate a crash: throw away the process, resume from the saved state.
    resumed = HygienePipeline(cfg)
    resumed_kept = [r["doc_id"] for r in resumed.run_resumable([path], state_path=str(state))]
    assert resumed_kept == []
    assert resumed.docs_processed == len(docs)
    assert resumed.manifest() == full_manifest


def test_resume_mid_stream_matches_tail(tmp_path):
    docs = [{"text": _long_doc(f"m{i}")} for i in range(10)]
    docs.append({"text": docs[2]["text"]})
    path = _write_jsonl(tmp_path / "in.jsonl", docs)
    cfg = HygieneConfig(seed=1)

    full = [r["doc_id"] for r in HygienePipeline(cfg).run(iter_documents([path]))]

    state = tmp_path / "state.json"
    head_pipe = HygienePipeline(cfg)
    head = []
    for record in head_pipe.run_resumable([path], state_path=str(state), save_every=100):
        head.append(record["doc_id"])
        if len(head) == 4:
            break
    head_pipe.save_state(str(state))
    tail_pipe = HygienePipeline(cfg)
    tail = [r["doc_id"] for r in tail_pipe.run_resumable([path], state_path=str(state))]
    assert head + tail == full


def test_resume_refuses_config_mismatch(tmp_path):
    path = _write_jsonl(tmp_path / "in.jsonl", [{"text": _long_doc("c0")}])
    state = tmp_path / "state.json"
    list(HygienePipeline(HygieneConfig(seed=1)).run_resumable([path], state_path=str(state)))
    with pytest.raises(ValueError, match="config mismatch"):
        list(HygienePipeline(HygieneConfig(seed=2)).run_resumable([path], state_path=str(state)))


def test_state_file_is_valid_json_and_sorted(tmp_path):
    path = _write_jsonl(tmp_path / "in.jsonl", [{"text": _long_doc("s0")}])
    state = tmp_path / "state.json"
    pipe = HygienePipeline(HygieneConfig())
    list(pipe.run_resumable([path], state_path=str(state)))
    payload = json.loads(state.read_text())
    assert payload["schema_version"] == 1
    assert payload["docs_processed"] == 1
    assert len(payload["exact"]["seen"]) == 1
    assert state.read_text() == json.dumps(payload, sort_keys=True) + "\n"
