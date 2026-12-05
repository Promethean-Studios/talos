"""Packed-corpus QC analyzer for Talos's ``(rows, seq_len)`` ``uint16`` shards.

Reads a corpus written by ``scripts/prepare_corpus.py`` (read-only — the frozen
data path is never modified) and measures, with bounded memory:

* **totals vs provenance** — rows / tokens-incl-padding / real tokens compared
  against ``run_metadata.json`` (a mismatch means the directory changed after
  it was packed);
* **exact duplicate rows** — every row is hashed (BLAKE2b-128 over its raw
  bytes) and deduplicated; this is exact, not an estimate;
* **near-duplicate estimate** — a deterministic, stride-sampled set of rows per
  phase, MinHash signatures over token n-gram shingles, and pairwise Jaccard
  estimates (no document-level text is available in a packed corpus, so this is
  the only honest near-dup measure: rows, not documents);
* **train-vs-val contamination** — row-level (exact hash intersection) and
  shingle-level (fraction of sampled train rows sharing a token n-gram with the
  sampled val rows, with a train-vs-train control so the number is
  interpretable);
* **token frequency summary** — exact counts over the whole corpus (top-k,
  entropy in bits, distinct ids, log-log Zipf slope).

All statistics come from the data on disk; nothing is estimated from metadata
alone, and every parameter is recorded in the output artifact.
"""
from __future__ import annotations

import glob
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

SCHEMA_VERSION = 1
ARTIFACT_NAME = "talos-ddm-corpus-qc"
_PHASES = ("train", "val")


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class QcConfig:
    """Everything that can change the numbers in the artifact."""

    corpus_dir: str
    sample_rows: int = 2000
    shingle: int = 5
    minhash_perms: int = 32
    near_dup_threshold: float = 0.8
    seed: int = 0
    top_k: int = 20
    zipf_ranks: int = 1000
    row_chunk: int = 4096
    target_stage_a_tokens: int = 500_000_000
    max_passes: float = 2.0

    def as_dict(self) -> Dict[str, Any]:
        return {
            "corpus_dir": self.corpus_dir,
            "sample_rows": self.sample_rows,
            "shingle": self.shingle,
            "minhash_perms": self.minhash_perms,
            "near_dup_threshold": self.near_dup_threshold,
            "seed": self.seed,
            "top_k": self.top_k,
            "zipf_ranks": self.zipf_ranks,
            "row_chunk": self.row_chunk,
            "target_stage_a_tokens": self.target_stage_a_tokens,
            "max_passes": self.max_passes,
        }


# ---------------------------------------------------------------------------
# Corpus discovery
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Shard:
    path: str
    name: str
    phase: str
    index: int


def list_shards(corpus_dir: str) -> List[Shard]:
    """Discover shards from ``manifest.json`` when present, else by glob.

    Returns shards sorted by ``(phase, index)`` so iteration is deterministic.
    """
    manifest_path = os.path.join(corpus_dir, "manifest.json")
    shards: List[Shard] = []
    if os.path.exists(manifest_path):
        with open(manifest_path, "r", encoding="utf-8") as fh:
            manifest = json.load(fh)
        for entry in manifest.get("shards", []):
            name = str(entry.get("shard"))
            shards.append(
                Shard(
                    path=os.path.join(corpus_dir, name),
                    name=name,
                    phase=str(entry.get("phase")),
                    index=int(entry.get("index", 0)),
                )
            )
    if not shards:
        for phase in _PHASES:
            for path in sorted(glob.glob(os.path.join(corpus_dir, f"shard-{phase}-*.npy"))):
                name = os.path.basename(path)
                idx = int(name.rsplit("-", 1)[1].split(".")[0])
                shards.append(Shard(path=path, name=name, phase=phase, index=idx))
    missing = [s.path for s in shards if not os.path.exists(s.path)]
    if missing:
        raise FileNotFoundError(f"{len(missing)} shard(s) listed but missing, e.g. {missing[0]}")
    if not shards:
        raise FileNotFoundError(f"no shards found under {corpus_dir}")
    return sorted(shards, key=lambda s: (s.phase, s.index))


def load_run_metadata(corpus_dir: str) -> Dict[str, Any]:
    path = os.path.join(corpus_dir, "run_metadata.json")
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


# ---------------------------------------------------------------------------
# Hashing primitives
# ---------------------------------------------------------------------------
def row_digest(row: np.ndarray) -> bytes:
    """Stable 128-bit digest of one packed row's raw token bytes."""
    return hashlib.blake2b(np.ascontiguousarray(row).tobytes(), digest_size=16).digest()


def shingle_hashes(row: np.ndarray, n: int) -> np.ndarray:
    """Unique, sorted 64-bit hashes of every ``n``-token window in ``row``.

    Uses polynomial folding over ``uint64`` (wrapping arithmetic is well defined
    for unsigned numpy integers), so the same row always yields the same
    shingle set on any machine.
    """
    if n <= 0:
        raise ValueError("shingle length must be positive")
    row = np.asarray(row, dtype=np.uint64).ravel()
    if row.size < n:
        return np.empty(0, dtype=np.uint64)
    acc = np.zeros(row.size - n + 1, dtype=np.uint64)
    for offset in range(n):
        acc = acc * np.uint64(1099511628211) + row[offset : offset + acc.size]
    return np.unique(acc)


def minhash_signature(shingles: np.ndarray, perms: int, seed: int) -> np.ndarray:
    """MinHash signature of a shingle-hash set (``perms`` seeded permutations)."""
    if shingles.size == 0:
        return np.zeros(perms, dtype=np.uint64)
    prime = np.uint64((1 << 61) - 1)
    rng = np.random.default_rng(seed)
    a = rng.integers(1, (1 << 61) - 1, size=perms, dtype=np.int64).astype(np.uint64)
    b = rng.integers(0, (1 << 61) - 1, size=perms, dtype=np.int64).astype(np.uint64)
    # (a*h + b) mod p, computed per permutation to keep the product in range.
    sig = np.empty(perms, dtype=np.uint64)
    for i in range(perms):
        sig[i] = np.min((a[i] * shingles + b[i]) % prime)
    return sig


def jaccard_from_signatures(sig_a: np.ndarray, sig_b: np.ndarray) -> float:
    """MinHash estimate of the Jaccard similarity between two rows."""
    if sig_a.shape != sig_b.shape or sig_a.size == 0:
        raise ValueError("signatures must be non-empty and the same length")
    return float(np.mean(sig_a == sig_b))


def _pairwise_near_dup(
    sigs: np.ndarray, threshold: float, chunk: int = 256
) -> Dict[str, Any]:
    """Pairwise MinHash comparison of sampled rows (bounded memory)."""
    n = sigs.shape[0]
    if n < 2:
        return {
            "sampled_rows": n,
            "sampled_pairs": 0,
            "pairs_at_or_above_threshold": 0,
            "near_dup_pair_rate": None,
            "rows_with_near_dup_partner": 0,
            "max_estimated_jaccard": None,
            "percentiles_estimated_jaccard": None,
        }
    pairs = 0
    hits = 0
    has_partner = np.zeros(n, dtype=bool)
    max_j = 0.0
    # Histogram of estimates for percentiles (100 bins over [0, 1]).
    hist = np.zeros(100, dtype=np.int64)
    for start in range(0, n, chunk):
        block = sigs[start : start + chunk]
        eq = block[:, None, :] == sigs[None, :, :]  # (b, n, perms)
        est = eq.mean(axis=2)
        rows = np.arange(block.shape[0])
        # Upper triangle only (each unordered pair once).
        mask = np.arange(n)[None, :] > (start + rows)[:, None]
        est_masked = np.where(mask, est, -1.0)
        hits += int(np.count_nonzero(est_masked >= threshold))
        pairs += int(mask.sum())
        block_hit = (est_masked >= threshold).any(axis=1)
        has_partner[start : start + block.shape[0]] |= block_hit
        block_max = float(est_masked.max()) if mask.any() else 0.0
        max_j = max(max_j, block_max)
        values = est[mask]
        if values.size:
            bins = np.minimum((values * 100).astype(np.int64), 99)
            hist += np.bincount(bins, minlength=100)
    total = int(hist.sum())
    pct = {}
    for q in (50, 90, 99, 99.9):
        target = q / 100.0 * max(total - 1, 0)
        cum = np.cumsum(hist)
        idx = int(np.searchsorted(cum, target)) if total else 0
        pct[f"p{q:g}"] = round(idx / 100.0, 4)
    return {
        "sampled_rows": n,
        "sampled_pairs": pairs,
        "pairs_at_or_above_threshold": hits,
        "near_dup_pair_rate": round(hits / pairs, 8) if pairs else None,
        "rows_with_near_dup_partner": int(has_partner.sum()),
        "rows_with_near_dup_partner_rate": round(float(has_partner.mean()), 8),
        "max_estimated_jaccard": round(max_j, 6),
        "percentiles_estimated_jaccard": pct,
    }


def _shingle_overlap_stats(
    query_shingles: Sequence[np.ndarray], reference: np.ndarray
) -> Dict[str, Any]:
    """For each query row, the fraction of its shingles present in ``reference``."""
    if reference.size == 0 or not query_shingles:
        return {
            "query_rows": len(query_shingles),
            "rows_with_any_shared_shingle": 0,
            "rows_with_any_shared_shingle_rate": None,
            "mean_shared_fraction": None,
            "max_shared_fraction": None,
        }
    any_shared = 0
    fractions: List[float] = []
    for shingles in query_shingles:
        if shingles.size == 0:
            fractions.append(0.0)
            continue
        pos = np.searchsorted(reference, shingles)
        pos = np.clip(pos, 0, reference.size - 1)
        shared = int(np.count_nonzero(reference[pos] == shingles))
        if shared:
            any_shared += 1
        fractions.append(shared / shingles.size)
    arr = np.asarray(fractions, dtype=np.float64)
    return {
        "query_rows": len(query_shingles),
        "rows_with_any_shared_shingle": any_shared,
        "rows_with_any_shared_shingle_rate": round(any_shared / arr.size, 8),
        "mean_shared_fraction": round(float(arr.mean()), 8),
        "max_shared_fraction": round(float(arr.max()), 8),
    }


# ---------------------------------------------------------------------------
# Token statistics
# ---------------------------------------------------------------------------
def token_stats(
    counts: np.ndarray, top_k: int, zipf_ranks: int, special_ids: Sequence[int] = ()
) -> Dict[str, Any]:
    """Exact frequency summary from a full-corpus id histogram."""
    total = int(counts.sum())
    nz = np.nonzero(counts)[0]
    if total == 0:
        return {"total_tokens": 0}
    probs = counts[nz].astype(np.float64) / total
    entropy_bits = float(-(probs * np.log2(probs)).sum())
    order = nz[np.argsort(counts[nz])[::-1]]
    k = min(top_k, order.size)
    top = [
        {"token_id": int(t), "count": int(counts[t]), "share": round(float(counts[t]) / total, 8)}
        for t in order[:k]
    ]
    special = {
        str(int(i)): int(counts[i]) for i in special_ids if 0 <= int(i) < counts.size
    }
    # Zipf slope: least-squares fit of log(rank) vs log(count) over the head.
    ranks = np.arange(1, min(zipf_ranks, order.size) + 1, dtype=np.float64)
    head_counts = counts[order[: ranks.size]].astype(np.float64)
    slope: Optional[float] = None
    if ranks.size >= 2 and np.all(head_counts > 0):
        x = np.log(ranks)
        y = np.log(head_counts)
        slope = round(float(np.polyfit(x, y, 1)[0]), 4)
    return {
        "total_tokens": total,
        "distinct_token_ids": int(nz.size),
        "vocab_size_histogram": int(counts.size),
        "entropy_bits_per_token": round(entropy_bits, 6),
        "perplexity_equivalent": round(float(2.0 ** entropy_bits), 3),
        "zipf_loglog_slope_head": slope,
        "zipf_ranks_fitted": int(ranks.size),
        "top_k": top,
        "special_token_counts": special,
    }


# ---------------------------------------------------------------------------
# Verdict arithmetic
# ---------------------------------------------------------------------------
def treatment_arm_verdict(
    total_tokens_incl_padding: int,
    pad_tokens: int,
    duplicate_rows: int,
    seq_len: int,
    target_tokens: int,
    max_passes: float,
) -> Dict[str, Any]:
    """Can this asset back a ``target_tokens`` Stage-A leg at <= ``max_passes``?

    The arithmetic is stated explicitly so the conclusion is auditable:

    ``unique_tokens_est = tokens_incl_padding - pad_tokens - duplicate_rows*seq_len``

    This is an **upper bound** on unique tokens: it removes only exact duplicate
    *rows*, while document-level dedup (impossible on a packed corpus) would also
    remove rows that straddle a duplicate document's boundaries.
    """
    if seq_len <= 0:
        raise ValueError("seq_len must be positive")
    dup_tokens = int(duplicate_rows) * int(seq_len)
    unique_est = int(total_tokens_incl_padding) - int(pad_tokens) - dup_tokens
    unique_est = max(unique_est, 0)
    passes = (target_tokens / unique_est) if unique_est else float("inf")
    feasible = bool(unique_est > 0 and passes <= max_passes)
    return {
        "target_stage_a_tokens": int(target_tokens),
        "max_passes_allowed": float(max_passes),
        "arithmetic": {
            "tokens_incl_padding": int(total_tokens_incl_padding),
            "minus_pad_tokens": -int(pad_tokens),
            "minus_duplicate_row_tokens": -dup_tokens,
            "unique_tokens_estimate": unique_est,
        },
        "passes_needed": round(passes, 4) if math.isfinite(passes) else None,
        "feasible_at_max_passes": feasible,
        "verdict": (
            f"FEASIBLE: {unique_est:,} unique tokens support a {target_tokens:,}-token "
            f"leg at {passes:.2f} passes (<= {max_passes:g})"
            if feasible
            else f"NOT FEASIBLE: {unique_est:,} unique tokens need {passes:.2f} passes "
            f"for {target_tokens:,} tokens (> {max_passes:g})"
        ),
    }


# ---------------------------------------------------------------------------
# The scan
# ---------------------------------------------------------------------------
def scan_corpus(config: QcConfig) -> Dict[str, Any]:
    """Run the full QC scan and return the machine-readable results dict."""
    started = time.time()
    corpus_dir = config.corpus_dir
    shards = list_shards(corpus_dir)
    metadata = load_run_metadata(corpus_dir)
    seq_len_meta = int(metadata.get("packing", {}).get("seq", 0) or 0)
    pad_id = metadata.get("packing", {}).get("pad_id")
    eos_id = metadata.get("packing", {}).get("eos_id")
    vocab_size = int(metadata.get("tokenizer", {}).get("vocab_size", 0) or 0)

    # Pass 1 — headers only (cheap): row counts per shard drive the sampling stride.
    shapes: Dict[str, Tuple[int, int]] = {}
    for shard in shards:
        arr = np.load(shard.path, mmap_mode="r")
        if arr.ndim != 2:
            raise ValueError(f"{shard.name}: expected a 2-D packed array, got shape {arr.shape}")
        shapes[shard.name] = (int(arr.shape[0]), int(arr.shape[1]))
        del arr
    seq_lens = {s[1] for s in shapes.values()}
    if len(seq_lens) != 1:
        raise ValueError(f"shards disagree on seq_len: {sorted(seq_lens)}")
    seq_len = seq_lens.pop()
    if seq_len_meta and seq_len_meta != seq_len:
        raise ValueError(f"manifest seq {seq_len_meta} != on-disk seq {seq_len}")
    rows_per_phase = {p: 0 for p in _PHASES}
    for shard in shards:
        rows_per_phase[shard.phase] = rows_per_phase.get(shard.phase, 0) + shapes[shard.name][0]
    strides = {
        p: max(1, rows_per_phase[p] // config.sample_rows) if rows_per_phase[p] else 1
        for p in rows_per_phase
    }

    # Pass 2 — stream every row: totals, histogram, exact row hashes, samples.
    hist_size = max(vocab_size, int(1 << 16))
    counts = np.zeros(hist_size, dtype=np.int64)
    hashes = {p: set() for p in _PHASES}
    samples: Dict[str, List[np.ndarray]] = {p: [] for p in _PHASES}
    per_shard: List[Dict[str, Any]] = []
    pad_tokens = 0
    eos_tokens = 0
    total_rows = 0
    tokens_incl_padding = 0
    seen_global = {p: 0 for p in _PHASES}
    for shard in shards:
        rows, width = shapes[shard.name]
        arr = np.load(shard.path, mmap_mode="r")
        shard_pad = 0
        shard_eos = 0
        shard_dup = 0
        for start in range(0, rows, config.row_chunk):
            block = np.asarray(arr[start : start + rows])
            flat = block.ravel()
            chunk_counts = np.bincount(flat.astype(np.int64), minlength=hist_size)
            if chunk_counts.size > counts.size:
                # A token id beyond the declared vocab: grow instead of failing.
                grown = np.zeros(chunk_counts.size, dtype=np.int64)
                grown[: counts.size] = counts
                counts = grown
            counts[: chunk_counts.size] += chunk_counts
            if pad_id is not None:
                shard_pad += int(np.count_nonzero(block == np.uint16(pad_id)))
            if eos_id is not None:
                shard_eos += int(np.count_nonzero(block == np.uint16(eos_id)))
            for offset in range(block.shape[0]):
                global_index = seen_global[shard.phase]
                seen_global[shard.phase] += 1
                digest = row_digest(block[offset])
                if digest in hashes[shard.phase]:
                    shard_dup += 1
                else:
                    hashes[shard.phase].add(digest)
                if global_index % strides[shard.phase] == 0 and len(
                    samples[shard.phase]
                ) < config.sample_rows:
                    samples[shard.phase].append(block[offset].copy())
        del arr
        rows_written = rows
        tokens_incl_padding += rows_written * width
        total_rows += rows_written
        pad_tokens += shard_pad
        eos_tokens += shard_eos
        per_shard.append(
            {
                "shard": shard.name,
                "phase": shard.phase,
                "rows": rows_written,
                "seq_len": width,
                "tokens_incl_padding": rows_written * width,
                "pad_tokens": shard_pad,
                "eos_tokens": shard_eos,
                "duplicate_rows_within_phase": shard_dup,
                "bytes_on_disk": int(os.path.getsize(shard.path)),
            }
        )

    # Exact duplicates and train/val row-level contamination.
    dup_within = {p: rows_per_phase[p] - len(hashes[p]) for p in _PHASES}
    cross = len(hashes["train"] & hashes["val"]) if "train" in hashes and "val" in hashes else 0
    duplicate_rows = sum(dup_within.values())
    val_rows = rows_per_phase.get("val", 0)

    # Sampled near-duplicate estimate + shingle-level contamination.
    sigs: Dict[str, np.ndarray] = {}
    shingles: Dict[str, List[np.ndarray]] = {}
    for phase in _PHASES:
        rows = samples.get(phase, [])
        shingles[phase] = [shingle_hashes(r, config.shingle) for r in rows]
        if rows:
            # One permutation family for every row — signatures are only
            # comparable when they share the same seeded permutations.
            sigs[phase] = np.stack(
                [
                    minhash_signature(s, config.minhash_perms, config.seed)
                    for s in shingles[phase]
                ]
            )
    near_dup = {
        p: _pairwise_near_dup(sigs[p], config.near_dup_threshold) if p in sigs else None
        for p in _PHASES
    }

    val_ref = (
        np.unique(np.concatenate(shingles["val"])) if shingles.get("val") else np.empty(0, np.uint64)
    )
    train_shingles = shingles.get("train", [])
    train_vs_val = _shingle_overlap_stats(train_shingles, val_ref)
    # Control: train sample's first half queried against its second half.
    half = len(train_shingles) // 2
    control_ref = (
        np.unique(np.concatenate(train_shingles[half:]))
        if train_shingles[half:]
        else np.empty(0, np.uint64)
    )
    train_vs_train_control = _shingle_overlap_stats(train_shingles[:half], control_ref)

    tokens = token_stats(
        counts,
        top_k=config.top_k,
        zipf_ranks=config.zipf_ranks,
        special_ids=[i for i in (eos_id, pad_id) if i is not None],
    )
    pad_tokens_reported = pad_tokens if pad_id is not None else 0
    verdict = treatment_arm_verdict(
        total_tokens_incl_padding=tokens_incl_padding,
        pad_tokens=pad_tokens_reported,
        duplicate_rows=duplicate_rows,
        seq_len=seq_len,
        target_tokens=config.target_stage_a_tokens,
        max_passes=config.max_passes,
    )

    expected = dict(metadata.get("counts", {}))
    if expected and "pad_tokens" not in expected:
        pad_sum = sum(int(v) for k, v in expected.items() if k.endswith("_pad_tokens"))
        if pad_sum:
            expected["pad_tokens"] = pad_sum
    if expected and "tokens_incl_padding" not in expected:
        packed = sum(
            int(v) for k, v in expected.items() if k.endswith("_tokens_incl_padding")
        )
        if packed:
            expected["tokens_incl_padding"] = packed
    comparison = _compare_totals(
        measured={
            "rows": total_rows,
            "train_rows": rows_per_phase.get("train", 0),
            "val_rows": rows_per_phase.get("val", 0),
            "tokens_incl_padding": tokens_incl_padding,
            "pad_tokens": pad_tokens_reported,
        },
        expected=expected,
        metadata_present=bool(metadata),
    )

    results: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "name": ARTIFACT_NAME,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "provenance": _provenance(corpus_dir, metadata, shards),
        "parameters": config.as_dict(),
        "corpus": {
            "corpus_dir": corpus_dir,
            "num_shards": len(shards),
            "shards_by_phase": {
                p: sum(1 for s in shards if s.phase == p) for p in sorted({s.phase for s in shards})
            },
            "seq_len": seq_len,
            "dtype": str(np.load(shards[0].path, mmap_mode="r").dtype),
            "rows": total_rows,
            "rows_by_phase": rows_per_phase,
            "tokens_incl_padding": tokens_incl_padding,
            "pad_tokens": pad_tokens_reported,
            "eos_tokens": eos_tokens,
            "real_tokens": tokens_incl_padding - pad_tokens_reported,
            "bytes_on_disk": sum(s["bytes_on_disk"] for s in per_shard),
            "per_shard": per_shard,
        },
        "totals_vs_run_metadata": comparison,
        "duplicates": {
            "method": "BLAKE2b-128 over each row's raw token bytes (exact)",
            "total_rows": total_rows,
            "duplicate_rows_within_phase": dup_within,
            "duplicate_rows_total": duplicate_rows,
            "duplicate_row_rate": round(duplicate_rows / total_rows, 8) if total_rows else 0.0,
            "duplicate_tokens_incl_padding": duplicate_rows * seq_len,
            "train_val_row_level_overlap": cross,
            "train_val_row_level_overlap_rate_of_val": (
                round(cross / val_rows, 8) if val_rows else 0.0
            ),
        },
        "near_duplicates": {
            "method": (
                "stride-sampled rows, MinHash over "
                f"{config.shingle}-token shingles, {config.minhash_perms} permutations"
            ),
            "sampling_stride_by_phase": strides,
            "by_phase": near_dup,
        },
        "contamination": {
            "row_level": {
                "method": "exact row-hash intersection between train and val shards",
                "overlapping_rows": cross,
                "rate_of_val_rows": round(cross / val_rows, 8) if val_rows else 0.0,
            },
            "shingle_level": {
                "method": (
                    f"fraction of a sampled train row's {config.shingle}-token shingles "
                    "also present in the sampled val shingles"
                ),
                "train_sample_vs_val": train_vs_val,
                "control_train_half_vs_other_half": train_vs_train_control,
            },
        },
        "tokens": tokens,
        "treatment_arm_verdict": verdict,
        "notes": [
            "The frozen notebook streams c4/en and does not read this asset; the "
            "verdict below concerns a hypothetical Stage-A leg backed by this corpus.",
            "Duplicate detection is exact at ROW granularity; a duplicated document "
            "that straddles row boundaries is not fully counted, so the unique-token "
            "estimate is an upper bound.",
            "Near-duplicate and shingle-level contamination numbers are estimates from "
            "a deterministic sample; exact duplicate rows and token frequencies cover "
            "every row in the corpus.",
        ],
    }
    results["provenance"]["wall_s"] = round(time.time() - started, 3)
    return results


def _compare_totals(
    measured: Dict[str, int], expected: Dict[str, Any], metadata_present: bool
) -> Dict[str, Any]:
    pairs = [
        ("rows", "total_rows"),
        ("train_rows", "train_rows"),
        ("val_rows", "val_rows"),
        ("tokens_incl_padding", "tokens_incl_padding"),
        ("pad_tokens", "pad_tokens"),
    ]
    checks: List[Dict[str, Any]] = []
    for measured_key, expected_key in pairs:
        if not metadata_present or expected_key is None or expected_key not in expected:
            checks.append(
                {
                    "metric": measured_key,
                    "measured": measured[measured_key],
                    "expected": None,
                    "match": None,
                }
            )
            continue
        want = int(expected[expected_key])
        got = int(measured[measured_key])
        checks.append(
            {"metric": measured_key, "measured": got, "expected": want, "match": got == want}
        )
    mismatch = [c["metric"] for c in checks if c["match"] is False]
    return {
        "metadata_present": metadata_present,
        "checks": checks,
        "all_matched": (not mismatch) if metadata_present else None,
        "mismatched_metrics": mismatch,
    }


def _provenance(
    corpus_dir: str, metadata: Dict[str, Any], shards: Sequence[Shard]
) -> Dict[str, Any]:
    return {
        "corpus_dir": os.path.abspath(corpus_dir),
        "manifest_sha256": _file_sha256(os.path.join(corpus_dir, "manifest.json")),
        "run_metadata_sha256": _file_sha256(os.path.join(corpus_dir, "run_metadata.json")),
        "dataset": metadata.get("dataset"),
        "tokenizer": {
            "sha256": metadata.get("tokenizer", {}).get("sha256"),
            "vocab_size": metadata.get("tokenizer", {}).get("vocab_size"),
        },
        "packed_at": metadata.get("timestamp"),
        "git_commit": _git_commit(),
        "host_python": platform.python_version(),
        "numpy": np.__version__,
        "platform": platform.platform(),
        "shard_count": len(shards),
    }


def _file_sha256(path: str) -> Optional[str]:
    if not os.path.exists(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_commit() -> Optional[str]:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=os.path.dirname(os.path.abspath(__file__)),
            capture_output=True,
            text=True,
            timeout=10,
        )
        return out.stdout.strip() or None
    except Exception:  # pragma: no cover - git absent
        return None


# ---------------------------------------------------------------------------
# Markdown rendering
# ---------------------------------------------------------------------------
def render_markdown(results: Dict[str, Any]) -> str:
    corpus = results["corpus"]
    dup = results["duplicates"]
    verdict = results["treatment_arm_verdict"]
    tokens = results["tokens"]
    lines: List[str] = []
    add = lines.append
    add(f"# DDM corpus QC — {corpus['corpus_dir']}")
    add("")
    add(f"Generated {results['timestamp_utc']} by `ddm/corpus_qc.py` "
        f"(schema v{results['schema_version']}, git `{(results['provenance'].get('git_commit') or 'n/a')[:12]}`).")
    add("")
    add("## Corpus")
    add("")
    add(f"- shards: **{corpus['num_shards']}** ({corpus['shards_by_phase']}), seq_len {corpus['seq_len']}, dtype {corpus['dtype']}")
    add(f"- rows: **{corpus['rows']:,}** ({corpus['rows_by_phase']})")
    add(f"- tokens incl. padding: **{corpus['tokens_incl_padding']:,}**")
    add(f"- pad tokens: {corpus['pad_tokens']:,}; real tokens: **{corpus['real_tokens']:,}**")
    add(f"- bytes on disk: {corpus['bytes_on_disk']:,}")
    add("")
    add("## Totals vs `run_metadata.json`")
    add("")
    comp = results["totals_vs_run_metadata"]
    if comp["metadata_present"]:
        add(f"- all matched: **{comp['all_matched']}**"
            + (f" (mismatched: {comp['mismatched_metrics']})" if comp["mismatched_metrics"] else ""))
        for check in comp["checks"]:
            add(f"  - {check['metric']}: measured {check['measured']:,} vs expected "
                f"{'n/a' if check['expected'] is None else format(check['expected'], ',')} "
                f"→ {check['match']}")
    else:
        add("- no `run_metadata.json` found; totals not cross-checked")
    add("")
    add("## Duplicates (exact, row level)")
    add("")
    add(f"- duplicate rows: **{dup['duplicate_rows_total']:,}** of {dup['total_rows']:,} "
        f"= **{dup['duplicate_row_rate'] * 100:.4f}%**")
    add(f"- duplicate rows by phase: {dup['duplicate_rows_within_phase']}")
    add(f"- duplicate tokens incl. padding: {dup['duplicate_tokens_incl_padding']:,}")
    add(f"- train/val row-level overlap: **{dup['train_val_row_level_overlap']:,}** rows "
        f"({dup['train_val_row_level_overlap_rate_of_val'] * 100:.6f}% of val rows)")
    add("")
    add("## Near-duplicates (sampled MinHash estimate)")
    add("")
    add(f"- sampling stride by phase: {results['near_duplicates']['sampling_stride_by_phase']}")
    for phase, stats in results["near_duplicates"]["by_phase"].items():
        if not stats:
            add(f"- {phase}: no sampled rows")
            continue
        add(f"- {phase}: {stats['sampled_rows']} sampled rows, {stats['sampled_pairs']:,} pairs; "
            f"{stats['pairs_at_or_above_threshold']:,} pairs at Jaccard >= "
            f"{results['parameters']['near_dup_threshold']} "
            f"(rate {stats['near_dup_pair_rate']}); max estimate {stats['max_estimated_jaccard']}")
    add("")
    add("## Contamination")
    add("")
    cont = results["contamination"]
    add(f"- row level: {cont['row_level']['overlapping_rows']:,} train rows identical to a val row "
        f"({cont['row_level']['rate_of_val_rows'] * 100:.6f}% of val)")
    sv = cont["shingle_level"]["train_sample_vs_val"]
    ct = cont["shingle_level"]["control_train_half_vs_other_half"]
    add(f"- shingle level (train sample vs val sample): {sv['rows_with_any_shared_shingle']:,} of "
        f"{sv['query_rows']:,} sampled train rows share at least one "
        f"{results['parameters']['shingle']}-token shingle with val "
        f"({_pct(sv['rows_with_any_shared_shingle_rate'])}), mean shared fraction "
        f"{sv['mean_shared_fraction']}")
    add(f"- control (train half vs train half): {_pct(ct['rows_with_any_shared_shingle_rate'])}, "
        f"mean shared fraction {ct['mean_shared_fraction']} — the gap between the two is the "
        "contamination signal")
    add("")
    add("## Tokens")
    add("")
    add(f"- total: {tokens['total_tokens']:,}; distinct ids: {tokens['distinct_token_ids']:,} "
        f"of {tokens['vocab_size_histogram']:,}")
    add(f"- entropy: **{tokens['entropy_bits_per_token']} bits/token** "
        f"(perplexity-equivalent {tokens['perplexity_equivalent']})")
    add(f"- Zipf log-log slope over top {tokens['zipf_ranks_fitted']}: {tokens['zipf_loglog_slope_head']}")
    add(f"- special ids: {tokens['special_token_counts']}")
    add("")
    add("### Top tokens")
    add("")
    add("| rank | token_id | count | share |")
    add("| ---: | ---: | ---: | ---: |")
    for i, row in enumerate(tokens["top_k"], start=1):
        add(f"| {i} | {row['token_id']} | {row['count']:,} | {row['share'] * 100:.3f}% |")
    add("")
    add("## Treatment-arm feasibility")
    add("")
    add(f"**{verdict['verdict']}**")
    add("")
    ar = verdict["arithmetic"]
    add(f"```\n{ar['tokens_incl_padding']:,} tokens incl. padding")
    add(f"- {abs(ar['minus_pad_tokens']):,} pad tokens")
    add(f"- {abs(ar['minus_duplicate_row_tokens']):,} tokens in exact-duplicate rows")
    add(f"= {ar['unique_tokens_estimate']:,} unique tokens (upper bound)")
    add(f"{verdict['target_stage_a_tokens']:,} target / {ar['unique_tokens_estimate']:,} unique "
        f"= {verdict['passes_needed']} passes (limit {verdict['max_passes_allowed']:g})\n```")
    add("")
    add("## What this measurement does NOT cover")
    add("")
    for note in results["notes"]:
        add(f"- {note}")
    add("- Document-level duplicates: a packed corpus has no document boundaries, so "
        "document-level dedup rates are not measurable here.")
    add("- Quality filtering, language ID, or any semantic notion of usefulness.")
    add("- Any GPU/training effect of the duplicate rate (no 1B run has been executed).")
    add("")
    return "\n".join(lines)


def _pct(value: Optional[float]) -> str:
    return "n/a" if value is None else f"{value * 100:.4f}%"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        description="QC a packed Talos corpus (uint16 (rows, seq) shards)."
    )
    parser.add_argument("--corpus", required=True, help="corpus directory")
    parser.add_argument(
        "--out", default=os.path.join("benchmarks", "ddm-corpus-qc.json"), help="JSON output path"
    )
    parser.add_argument("--sample-rows", type=int, default=2000)
    parser.add_argument("--shingle", type=int, default=5)
    parser.add_argument("--minhash-perms", type=int, default=32)
    parser.add_argument("--near-dup-threshold", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--target-stage-a-tokens", type=int, default=500_000_000)
    parser.add_argument("--max-passes", type=float, default=2.0)
    parser.add_argument("--no-md", action="store_true")
    args = parser.parse_args(argv)

    config = QcConfig(
        corpus_dir=args.corpus,
        sample_rows=args.sample_rows,
        shingle=args.shingle,
        minhash_perms=args.minhash_perms,
        near_dup_threshold=args.near_dup_threshold,
        seed=args.seed,
        top_k=args.top_k,
        target_stage_a_tokens=args.target_stage_a_tokens,
        max_passes=args.max_passes,
    )
    results = scan_corpus(config)
    out_path = args.out
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    tmp = out_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
        fh.write("\n")
    os.replace(tmp, out_path)
    md_path = os.path.splitext(out_path)[0] + ".md"
    markdown = render_markdown(results)
    if not args.no_md:
        with open(md_path, "w", encoding="utf-8") as fh:
            fh.write(markdown)
    print(markdown)
    print(f"WROTE {out_path}" + ("" if args.no_md else f" and {md_path}"))
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
