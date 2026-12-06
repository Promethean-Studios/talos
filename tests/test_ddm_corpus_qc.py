"""Tests for :mod:`ddm.corpus_qc` — torch-free, CPU-fast.

The real 421 MB corpus is never touched here: every test builds a tiny synthetic
packed corpus (``uint16`` ``(rows, seq)`` ``.npy`` shards + manifest +
run_metadata) in ``tmp_path``. The real-corpus run is a CLI run, not a unit test.
"""
from __future__ import annotations

import json
from typing import Any, Dict, List, Sequence

import numpy as np
import pytest

from ddm.corpus_qc import (
    QcConfig,
    jaccard_from_signatures,
    list_shards,
    minhash_signature,
    render_markdown,
    row_digest,
    scan_corpus,
    shingle_hashes,
    token_stats,
    treatment_arm_verdict,
)

SEQ = 8
PAD_ID = 0
EOS_ID = 1
VOCAB = 16


def _row(*values: int) -> np.ndarray:
    row = np.zeros(SEQ, dtype=np.uint16)
    row[: len(values)] = values
    return row


#: Distinct token patterns, all values < VOCAB so they fit the uint16 layout.
A = _row(3, 4, 5, 6, 7, 8, 9, 10)
B = _row(11, 12, 13, 14, 15, 2, 3, 4)
C = _row(5, 5, 5, 6, 6, 6, 7, 7)
D = _row(2, 3, 4, 5, 6, 7, 8, 9)
E = _row(9, 8, 7, 6, 5, 4, 3, 2)
F = _row(10, 10, 11, 11, 12, 12, 13, 13)


def _build_corpus(
    root,
    train: Sequence[Sequence[np.ndarray]],
    val: Sequence[Sequence[np.ndarray]],
    *,
    bad_metadata: bool = False,
) -> str:
    root.mkdir(parents=True, exist_ok=True)
    shards: List[Dict[str, Any]] = []
    for phase, groups in (("train", train), ("val", val)):
        for index, rows in enumerate(groups):
            name = f"shard-{phase}-{index:04d}.npy"
            np.save(root / name, np.stack(rows))
            shards.append(
                {"shard": name, "phase": phase, "index": index,
                 "rows": len(rows), "tokens_incl_padding": len(rows) * SEQ}
            )
    all_rows = [r for g in train for r in g] + [r for g in val for r in g]
    pad = int(sum(int(np.count_nonzero(r == PAD_ID)) for r in all_rows))
    counts = {
        "total_rows": len(all_rows),
        "train_rows": sum(len(g) for g in train),
        "val_rows": sum(len(g) for g in val),
        "total_tokens": len(all_rows) * SEQ,
        "val_pad_tokens": pad,
        "train_pad_tokens": 0,
    }
    if bad_metadata:
        counts["total_rows"] += 5
    metadata = {
        "schema": "talos-corpus-run-metadata-v1",
        "dataset": {"dataset": "synthetic", "config": None, "split": "train"},
        "tokenizer": {"sha256": "0" * 64, "vocab_size": VOCAB},
        "packing": {"seq": SEQ, "eos_id": EOS_ID, "pad_id": PAD_ID, "dtype": "uint16"},
        "counts": counts,
    }
    manifest = {
        "format": "talos-packed-npy-v1",
        "dtype": "uint16",
        "seq_len": SEQ,
        "eos_id": EOS_ID,
        "pad_id": PAD_ID,
        "num_shards": len(shards),
        "shards": shards,
        "metadata": metadata,
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2))
    (root / "run_metadata.json").write_text(json.dumps(metadata, indent=2))
    return str(root)


def _fixture(root, *, bad_metadata: bool = False) -> str:
    # train: [A, B, C, A] + [D, E]  (A duplicated)  ; val: [A, F] (A contaminates)
    return _build_corpus(
        root,
        train=[[A, B, C, A], [D, E]],
        val=[[A, F]],
        bad_metadata=bad_metadata,
    )


# ---------------------------------------------------------------------------
# Primitives
# ---------------------------------------------------------------------------
def test_row_digest_is_stable_and_content_sensitive():
    assert row_digest(A) == row_digest(A.copy())
    assert row_digest(A) != row_digest(B)
    assert len(row_digest(A)) == 16


def test_shingle_hashes_are_deterministic_and_sized():
    shingles = shingle_hashes(A, 5)
    assert np.array_equal(shingles, shingle_hashes(A.copy(), 5))
    assert shingles.size == SEQ - 5 + 1
    assert not np.array_equal(shingles, shingle_hashes(B, 5))
    assert shingle_hashes(np.arange(3, dtype=np.uint16), 5).size == 0


def test_minhash_jaccard_bounds():
    same = jaccard_from_signatures(
        minhash_signature(shingle_hashes(A, 5), 32, 0),
        minhash_signature(shingle_hashes(A, 5), 32, 0),
    )
    different = jaccard_from_signatures(
        minhash_signature(shingle_hashes(A, 5), 32, 0),
        minhash_signature(shingle_hashes(B, 5), 32, 0),
    )
    assert same == 1.0
    assert different == 0.0


def test_token_stats_exact_counts():
    counts = np.zeros(8, dtype=np.int64)
    counts[2] = 6
    counts[5] = 3
    counts[7] = 1
    stats = token_stats(counts, top_k=2, zipf_ranks=3, special_ids=[0, 2])
    assert stats["total_tokens"] == 10
    assert stats["distinct_token_ids"] == 3
    assert stats["top_k"][0]["token_id"] == 2
    assert stats["top_k"][0]["count"] == 6
    assert len(stats["top_k"]) == 2
    assert stats["special_token_counts"] == {"0": 0, "2": 6}
    assert stats["entropy_bits_per_token"] > 0


def test_treatment_arm_verdict_arithmetic():
    verdict = treatment_arm_verdict(
        total_tokens_incl_padding=1000,
        pad_tokens=40,
        duplicate_rows=2,
        seq_len=10,
        target_tokens=500,
        max_passes=2.0,
    )
    # 1000 - 40 - 2*10 = 940 unique; 500/940 = 0.532 passes -> feasible
    assert verdict["arithmetic"]["unique_tokens_estimate"] == 940
    assert verdict["passes_needed"] == pytest.approx(0.5319, abs=1e-4)
    assert verdict["feasible_at_max_passes"] is True
    tight = treatment_arm_verdict(1000, 40, 2, 10, 4000, 2.0)
    assert tight["feasible_at_max_passes"] is False
    assert tight["passes_needed"] == pytest.approx(4000 / 940, abs=1e-3)
    with pytest.raises(ValueError):
        treatment_arm_verdict(10, 0, 0, 0, 10, 1.0)


# ---------------------------------------------------------------------------
# Shard discovery
# ---------------------------------------------------------------------------
def test_list_shards_reads_manifest_and_sorts(tmp_path):
    corpus = _fixture(tmp_path / "c")
    shards = list_shards(corpus)
    assert [s.name for s in shards] == [
        "shard-train-0000.npy",
        "shard-train-0001.npy",
        "shard-val-0000.npy",
    ]
    assert [s.phase for s in shards] == ["train", "train", "val"]


def test_list_shards_without_manifest_globs(tmp_path):
    corpus = _fixture(tmp_path / "c")
    (tmp_path / "c" / "manifest.json").unlink()
    shards = list_shards(corpus)
    assert len(shards) == 3
    with pytest.raises(FileNotFoundError):
        list_shards(str(tmp_path / "does-not-exist"))


# ---------------------------------------------------------------------------
# Full scan on the synthetic corpus
# ---------------------------------------------------------------------------
def test_scan_corpus_measures_duplicates_and_contamination(tmp_path):
    corpus = _fixture(tmp_path / "c")
    results = scan_corpus(QcConfig(corpus_dir=corpus, sample_rows=100))

    assert results["corpus"]["rows"] == 8
    assert results["corpus"]["num_shards"] == 3
    assert results["corpus"]["seq_len"] == SEQ
    assert results["corpus"]["tokens_incl_padding"] == 8 * SEQ
    assert results["corpus"]["rows_by_phase"] == {"train": 6, "val": 2}

    dup = results["duplicates"]
    assert dup["duplicate_rows_total"] == 1          # the second A in train
    assert dup["duplicate_rows_within_phase"]["train"] == 1
    assert dup["duplicate_rows_within_phase"]["val"] == 0
    assert dup["duplicate_tokens_incl_padding"] == SEQ
    assert dup["train_val_row_level_overlap"] == 1   # A appears in both phases
    assert results["contamination"]["row_level"]["overlapping_rows"] == 1
    assert results["contamination"]["row_level"]["rate_of_val_rows"] == 0.5

    totals = results["totals_vs_run_metadata"]
    assert totals["all_matched"] is True
    assert totals["mismatched_metrics"] == []

    assert results["tokens"]["total_tokens"] == 8 * SEQ
    assert results["tokens"]["special_token_counts"][str(PAD_ID)] == results["corpus"]["pad_tokens"]

    near = results["near_duplicates"]["by_phase"]["train"]
    assert near["sampled_rows"] == 6
    assert near["pairs_at_or_above_threshold"] >= 1   # A vs A
    assert near["max_estimated_jaccard"] == 1.0

    assert results["treatment_arm_verdict"]["arithmetic"]["unique_tokens_estimate"] == (
        8 * SEQ - results["corpus"]["pad_tokens"] - SEQ
    )


def test_scan_corpus_detects_metadata_mismatch(tmp_path):
    corpus = _fixture(tmp_path / "c", bad_metadata=True)
    results = scan_corpus(QcConfig(corpus_dir=corpus, sample_rows=50))
    totals = results["totals_vs_run_metadata"]
    assert totals["all_matched"] is False
    assert "rows" in totals["mismatched_metrics"]


def test_scan_corpus_is_deterministic(tmp_path):
    corpus = _fixture(tmp_path / "c")
    first = scan_corpus(QcConfig(corpus_dir=corpus, sample_rows=50, seed=5))
    second = scan_corpus(QcConfig(corpus_dir=corpus, sample_rows=50, seed=5))
    for key in ("corpus", "duplicates", "contamination", "tokens", "near_duplicates"):
        assert first[key] == second[key]
    assert first["treatment_arm_verdict"] == second["treatment_arm_verdict"]


def test_scan_corpus_rejects_seq_mismatch(tmp_path):
    corpus = _fixture(tmp_path / "c")
    metadata_path = tmp_path / "c" / "run_metadata.json"
    metadata = json.loads(metadata_path.read_text())
    metadata["packing"]["seq"] = SEQ + 1
    metadata_path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="seq"):
        scan_corpus(QcConfig(corpus_dir=corpus, sample_rows=10))


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------
def test_render_markdown_contains_measured_numbers(tmp_path):
    corpus = _fixture(tmp_path / "c")
    results = scan_corpus(QcConfig(corpus_dir=corpus, sample_rows=50))
    md = render_markdown(results)
    assert "# DDM corpus QC" in md
    assert "duplicate rows" in md
    assert "Treatment-arm feasibility" in md
    assert "What this measurement does NOT cover" in md
    assert f"{8 * SEQ:,}" in md
    assert results["treatment_arm_verdict"]["verdict"] in md


def test_cli_writes_json_and_markdown(tmp_path):
    from ddm.corpus_qc import main

    corpus = _fixture(tmp_path / "c")
    out = tmp_path / "out" / "qc.json"
    assert main(["--corpus", corpus, "--out", str(out), "--sample-rows", "50"]) == 0
    payload = json.loads(out.read_text())
    assert payload["schema_version"] == 1
    assert payload["parameters"]["sample_rows"] == 50
    assert payload["corpus"]["rows"] == 8
    assert (tmp_path / "out" / "qc.md").exists()
