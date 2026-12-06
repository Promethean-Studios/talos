"""Tests for :mod:`ddm.sample_stream` — torch-free; the live test skips offline.

The bounding logic is tested with an injected loader (no network). One live test
takes a 2-document sample from HuggingFace and skips whenever the network or the
``datasets`` package is unavailable.
"""
from __future__ import annotations

import json
from typing import Any, Dict, Iterable, List, Optional

import pytest

from ddm.hygiene import stable_doc_id
from ddm.sample_stream import (
    NetworkUnavailable,
    SampleConfig,
    main,
    network_available,
    read_jsonl,
    stream_sample,
    write_jsonl,
)


class _FakeStream:
    """Deterministic in-memory stand-in for a streaming HF dataset."""

    def __init__(self, docs: List[Dict[str, Any]]) -> None:
        self.docs = docs
        self.iterations = 0

    def __iter__(self) -> Iterable[Dict[str, Any]]:
        self.iterations += 1
        for doc in self.docs:
            yield dict(doc)


def _fake_docs(n: int, chars: int) -> List[Dict[str, Any]]:
    return [{"text": f"doc{i:03d}-".ljust(chars, "x"), "url": f"http://e/{i}"} for i in range(n)]


def test_stream_sample_respects_doc_limit():
    stream = _FakeStream(_fake_docs(100, 100))
    docs = stream_sample(
        SampleConfig(limit_docs=5, max_chars=10_000_000),
        loader=lambda d, c, s: stream,
    )
    assert len(docs) == 5
    assert stream.iterations == 1
    assert [d["doc_index"] for d in docs] == [0, 1, 2, 3, 4]
    assert all(len(d["text"]) == 100 for d in docs)


def test_stream_sample_respects_char_budget_and_truncates_last():
    stream = _FakeStream(_fake_docs(100, 100))
    docs = stream_sample(
        SampleConfig(limit_docs=1000, max_chars=250),
        loader=lambda d, c, s: stream,
    )
    assert len(docs) == 3
    assert sum(len(d["text"]) for d in docs) == 250
    assert len(docs[-1]["text"]) == 50  # last doc truncated to the budget


def test_stream_sample_assigns_stable_ids_and_skips_empty_text():
    stream = _FakeStream([{"text": ""}, {"text": "real document text"}, {"text": None}])
    docs = stream_sample(
        SampleConfig(limit_docs=10, max_chars=10_000), loader=lambda d, c, s: stream
    )
    assert len(docs) == 1
    assert docs[0]["doc_id"] == stable_doc_id("real document text", source=docs[0]["source"])
    assert docs[0]["source"].startswith("hf:")


def test_stream_sample_rejects_bad_bounds():
    with pytest.raises(ValueError):
        stream_sample(SampleConfig(limit_docs=0), loader=lambda d, c, s: [])
    with pytest.raises(ValueError):
        stream_sample(SampleConfig(max_chars=0), loader=lambda d, c, s: [])


def test_stream_sample_propagates_network_failure():
    def failing_loader(d, c, s):
        raise NetworkUnavailable("no network")

    with pytest.raises(NetworkUnavailable):
        stream_sample(SampleConfig(limit_docs=1, max_chars=10), loader=failing_loader)


def test_stream_sample_keeps_partial_results_on_mid_stream_failure():
    def broken_loader(d, c, s):
        yield {"text": "first document body"}
        raise RuntimeError("connection reset")

    docs = stream_sample(
        SampleConfig(limit_docs=10, max_chars=10_000), loader=broken_loader
    )
    assert [d["text"] for d in docs] == ["first document body"]


def test_write_and_read_jsonl_roundtrip(tmp_path):
    docs = [
        {"doc_id": "a" * 32, "source": "hf:c4", "url": "http://e/0", "text": "hello"},
        {"doc_id": "b" * 32, "source": "hf:c4", "url": None, "text": "world"},
    ]
    path = str(tmp_path / "nested" / "sample.jsonl")
    write_jsonl(docs, path)
    back = read_jsonl(path)
    assert back == docs
    # Atomic write: no stray temp file left behind.
    assert not (tmp_path / "nested" / "sample.jsonl.tmp").exists()


def test_cli_offline_reuses_existing_file(tmp_path):
    path = str(tmp_path / "sample.jsonl")
    write_jsonl(
        [{"doc_id": "c" * 32, "source": "hf:c4", "url": None, "text": "cached"}], path
    )
    assert main(["--offline", "--out", path]) == 0
    assert main(["--offline", "--out", str(tmp_path / "missing.jsonl")]) == 2


def test_network_available_returns_bool():
    assert isinstance(network_available(timeout=1.0), bool)


@pytest.mark.skipif(not network_available(), reason="huggingface.co unreachable")
def test_live_sample_is_bounded_and_well_formed():
    """One tiny real sample; skipped whenever the network is down."""
    config = SampleConfig(limit_docs=2, max_chars=2000)
    try:
        docs = stream_sample(config)
    except NetworkUnavailable as exc:  # network up but dataset unreachable
        pytest.skip(f"HF sample stream unavailable: {exc}")
    assert 0 < len(docs) <= 2
    assert sum(len(d["text"]) for d in docs) <= 2000
    for doc in docs:
        assert doc["text"]
        assert doc["doc_id"] == stable_doc_id(doc["text"], source=doc["source"])
