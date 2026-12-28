"""DDM — Dynamic Data Management research tooling for Talos.

The data tools and package import remain **torch-free**; they run with
``numpy`` (and, optionally, ``datasets``/``pyarrow`` for real-text sampling and
parquet input). Nothing in this package is imported by the training path, and
nothing here touches the frozen corpus-preparation path
(``scripts/prepare_corpus.py``).

Modules
-------
``ddm.tallx2``
    Exact prefix sharing and copy-on-write KV sessions (inference requires torch).
``ddm.hygiene``
    Deterministic, resumable text-hygiene pipeline: stable content-hash document
    IDs, exact + near de-duplication (reusing ``data.dedup``), contamination
    checking (reusing ``data.contamination``), and a per-stage manifest.
``ddm.corpus_qc``
    Packed-corpus QC analyzer: memory-bounded shard streaming, totals vs
    ``run_metadata.json``, exact duplicate-row detection, sampled MinHash
    near-duplicate estimate, train-vs-val contamination check, and an exact
    token-frequency summary.
``ddm.sample_stream``
    Bounded real-text sample from HuggingFace (c4/en by default) to exercise the
    hygiene pipeline on real documents. Optional: tests skip when offline.
"""
from __future__ import annotations

from ddm.hygiene import (
    HygieneConfig,
    HygienePipeline,
    iter_documents,
    stable_doc_id,
)

__all__ = [
    "HygieneConfig",
    "HygienePipeline",
    "iter_documents",
    "stable_doc_id",
]

__version__ = "0.1.0"
