"""Deterministic, resumable text-hygiene pipeline (DDM pillar 3 groundwork).

The pipeline is intentionally thin: it *wires together the filters the Talos
data pipeline already ships* (:class:`data.dedup.ExactDedupFilter`,
:class:`data.dedup.MinHashNearDupFilter`, :class:`data.contamination.ContaminationFilter`)
into a reproducible, resumable, fully-accounted workflow:

* **stable document IDs** — a content hash, never a stream position, so the same
  document has the same ID across re-runs, sources and machine rebuilds;
* **deterministic iteration** — paths are expanded and sorted, records are
  yielded in file order, so ``(inputs, seed, params)`` fully determine output;
* **per-stage manifest** — docs in/out, drop counts, byte counts (and token
  counts when a token counter is supplied), the seed and every parameter;
* **resumable state** — the filters' seen-sets plus the number of documents
  already consumed are persisted to JSON, so a killed run continues from the
  same document with the same dedup decisions (no re-reading, no re-emitting).

Torch-free: imports only the stdlib plus the torch-free ``data.*`` filters.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

from data.contamination import ContaminationFilter
from data.dedup import ExactDedupFilter, MinHashNearDupFilter
from data.types import Record

SCHEMA_VERSION = 1
MANIFEST_NAME = "ddm-hygiene-manifest"
STATE_SCHEMA_VERSION = 1

#: Suffixes we can read without any optional dependency.
_TEXT_SUFFIXES = (".jsonl", ".jsonl.gz", ".ndjson", ".json", ".json.gz", ".txt")


# ---------------------------------------------------------------------------
# Stable document identity
# ---------------------------------------------------------------------------
def stable_doc_id(text: str, source: Optional[str] = None) -> str:
    """Return a stable, content-addressed document ID.

    ``sha256(text)`` truncated to 128 bits, hex encoded. The ID depends only on
    the document text (and optionally the source path, when two sources may
    legitimately contain identical text and must stay distinguishable). It does
    *not* depend on position in the stream, on the shard layout, or on the run,
    so a document can be followed across corpora and across re-runs.

    Args:
        text: the document text.
        source: optional provenance string mixed into the hash.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be str, got {type(text).__name__}")
    h = hashlib.sha256()
    if source:
        h.update(source.encode("utf-8"))
        h.update(b"\x00")
    h.update(text.encode("utf-8"))
    return h.hexdigest()[:32]


# ---------------------------------------------------------------------------
# Deterministic document iteration
# ---------------------------------------------------------------------------
def _expand_paths(paths: Sequence[str]) -> List[str]:
    """Expand files/directories into a *sorted* list of readable files."""
    out: List[str] = []
    for p in paths:
        if os.path.isdir(p):
            for name in sorted(os.listdir(p)):
                full = os.path.join(p, name)
                if os.path.isfile(full) and name.lower().endswith(_TEXT_SUFFIXES):
                    out.append(full)
        elif os.path.isfile(p):
            out.append(p)
        else:
            raise FileNotFoundError(f"no such file or directory: {p}")
    # Sort by path so iteration never depends on shell glob order.
    return sorted(out)


def _open_text(path: str):
    if path.endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8")
    return open(path, "r", encoding="utf-8")


def _iter_file(path: str, text_field: str) -> Iterator[Tuple[str, Optional[str]]]:
    """Yield ``(text, url_or_none)`` for one file, in file order."""
    lower = path.lower()
    if lower.endswith((".jsonl", ".jsonl.gz", ".ndjson")):
        with _open_text(path) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                if isinstance(row, str):
                    yield row, None
                    continue
                text = row.get(text_field)
                if not isinstance(text, str):
                    raise ValueError(f"{path}: row has no str '{text_field}' field")
                yield text, row.get("url")
        return
    if lower.endswith((".json", ".json.gz")):
        with _open_text(path) as fh:
            rows = json.load(fh)
        if not isinstance(rows, list):
            raise ValueError(f"{path}: JSON input must be a list of documents")
        for row in rows:
            if isinstance(row, str):
                yield row, None
                continue
            text = row.get(text_field)
            if not isinstance(text, str):
                raise ValueError(f"{path}: row has no str '{text_field}' field")
            yield text, row.get("url")
        return
    if lower.endswith(".parquet"):
        try:
            import pyarrow.parquet as pq  # type: ignore[import-not-found]
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError(
                f"reading {path} needs pyarrow (optional): pip install pyarrow"
            ) from exc
        table = pq.read_table(path, columns=[text_field])
        for text in table.column(text_field).to_pylist():
            yield text, None
        return
    if lower.endswith(".txt"):
        # One whole file == one document (a directory of .txt files is the
        # classic "one document per file" corpus layout).
        with _open_text(path) as fh:
            yield fh.read(), None
        return
    raise ValueError(f"unsupported input file type: {path}")


def iter_documents(
    paths: Sequence[str],
    text_field: str = "text",
    limit: Optional[int] = None,
    id_with_source: bool = False,
) -> Iterator[Record]:
    """Deterministically iterate documents from ``paths``.

    Files are expanded and sorted; each file is read in order. Every record
    carries ``text``, ``doc_id`` (see :func:`stable_doc_id`), ``source`` (the
    file it came from) and ``doc_index`` (position within that file).

    Args:
        paths: files and/or directories.
        text_field: field holding the document text in JSON/Parquet inputs.
        limit: stop after this many documents.
        id_with_source: mix the source path into the doc ID (use when identical
            text in two sources must remain distinguishable).
    """
    if limit is not None and limit < 0:
        raise ValueError("limit must be >= 0")
    emitted = 0
    for path in _expand_paths(paths):
        for index, (text, url) in enumerate(_iter_file(path, text_field)):
            if limit is not None and emitted >= limit:
                return
            record: Record = {
                "text": text,
                "doc_id": stable_doc_id(text, source=path if id_with_source else None),
                "source": path,
                "doc_index": index,
            }
            if url is not None:
                record["url"] = url
            emitted += 1
            yield record


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class HygieneConfig:
    """Every parameter that can change the pipeline's output.

    The frozen dataclass *is* the config record: it is serialised verbatim into
    the manifest and into the resume state, and a resume whose config differs
    from the saved one is refused rather than silently producing a different
    corpus.
    """

    seed: int = 0
    min_chars: int = 1
    max_chars: int = 10_000_000
    exact_dedup: bool = True
    near_dedup: bool = True
    near_permutations: int = 64
    near_bands: int = 8
    near_rows_per_band: int = 8
    near_ngram: int = 5
    near_threshold: float = 0.5
    contamination_texts: Tuple[str, ...] = ()
    contamination_ids: Tuple[str, ...] = ()
    contamination_fuzzy_ngram: int = 0
    contamination_action: str = "drop"

    def as_dict(self) -> Dict[str, Any]:
        return {
            "seed": self.seed,
            "min_chars": self.min_chars,
            "max_chars": self.max_chars,
            "exact_dedup": self.exact_dedup,
            "near_dedup": self.near_dedup,
            "near_permutations": self.near_permutations,
            "near_bands": self.near_bands,
            "near_rows_per_band": self.near_rows_per_band,
            "near_ngram": self.near_ngram,
            "near_threshold": self.near_threshold,
            "contamination_texts": list(self.contamination_texts),
            "contamination_ids": list(self.contamination_ids),
            "contamination_fuzzy_ngram": self.contamination_fuzzy_ngram,
            "contamination_action": self.contamination_action,
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "HygieneConfig":
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        kwargs = {k: v for k, v in payload.items() if k in known}
        kwargs["contamination_texts"] = tuple(kwargs.get("contamination_texts", ()))
        kwargs["contamination_ids"] = tuple(kwargs.get("contamination_ids", ()))
        return cls(**kwargs)


# ---------------------------------------------------------------------------
# Filter state export/import (resumability)
# ---------------------------------------------------------------------------
# ``ExactDedupFilter``/``MinHashNearDupFilter`` keep their seen-sets private
# (they are processors, not state machines). Reusing them as required means
# reading and restoring those two attributes; doing it here, in one place, with
# sorted output, keeps the state file byte-deterministic.
def _exact_state(f: ExactDedupFilter) -> Dict[str, Any]:
    return {"seen": sorted(f._seen)}


def _restore_exact(f: ExactDedupFilter, payload: Dict[str, Any]) -> None:
    f._seen = set(payload.get("seen", []))


def _near_state(f: MinHashNearDupFilter) -> Dict[str, Any]:
    return {"seen_bands": sorted([int(b), str(k)] for b, k in f._seen_bands)}


def _restore_near(f: MinHashNearDupFilter, payload: Dict[str, Any]) -> None:
    f._seen_bands = {(int(b), str(k)) for b, k in payload.get("seen_bands", [])}


def _norm_for_key(text: str) -> str:
    """Whitespace/case folding used by ``data.dedup`` for exact hashing."""
    return re.sub(r"\s+", " ", text.strip().lower())


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------
class HygienePipeline:
    """Run the configured hygiene stages, accounting every stage.

    Usage::

        pipe = HygienePipeline(HygieneConfig(min_chars=50))
        kept = list(pipe.run(iter_documents(["/data/shards"])))
        manifest = pipe.manifest()

    or, resumably::

        pipe = HygienePipeline(cfg)
        pipe.run_resumable(["/data/shards"], state_path="state.json")
    """

    def __init__(
        self,
        config: Optional[HygieneConfig] = None,
        token_counter: Optional[Callable[[str], int]] = None,
    ) -> None:
        self.config = config or HygieneConfig()
        self.token_counter = token_counter
        cfg = self.config
        if cfg.min_chars < 0 or cfg.max_chars < cfg.min_chars:
            raise ValueError("require 0 <= min_chars <= max_chars")

        self.exact: Optional[ExactDedupFilter] = (
            ExactDedupFilter(normalize=True, keep_first=True)
            if cfg.exact_dedup
            else None
        )
        self.near: Optional[MinHashNearDupFilter] = (
            MinHashNearDupFilter(
                permutations=cfg.near_permutations,
                bands=cfg.near_bands,
                rows_per_band=cfg.near_rows_per_band,
                ngram=cfg.near_ngram,
                threshold=cfg.near_threshold,
                seed=cfg.seed,
            )
            if cfg.near_dedup
            else None
        )
        self.contamination: Optional[ContaminationFilter] = (
            ContaminationFilter(
                contaminated_texts=cfg.contamination_texts,
                contaminated_ids=cfg.contamination_ids,
                fuzzy_ngram=cfg.contamination_fuzzy_ngram,
                action=cfg.contamination_action,
            )
            if (cfg.contamination_texts or cfg.contamination_ids)
            else None
        )
        self._stages = self._build_stages()
        self._stage_stats: Dict[str, Dict[str, int]] = {
            name: {"docs_in": 0, "docs_out": 0, "dropped": 0, "bytes_in": 0, "bytes_out": 0}
            for name, _stage in self._stages
        }
        self.docs_processed = 0
        self.docs_kept = 0
        self.bytes_in = 0
        self.bytes_out = 0
        self.chars_in = 0
        self.chars_out = 0
        self.tokens_in: Optional[int] = 0 if token_counter else None
        self.tokens_out: Optional[int] = 0 if token_counter else None
        self._kept_ids: List[str] = []

    # -- stages ------------------------------------------------------------
    def _build_stages(self) -> List[Tuple[str, Callable[[Record], Optional[Record]]]]:
        stages: List[Tuple[str, Callable[[Record], Optional[Record]]]] = []

        def length_stage(record: Record) -> Optional[Record]:
            n = len(record.get("text", ""))
            if n < self.config.min_chars or n > self.config.max_chars:
                return None
            return record

        stages.append(("length", length_stage))
        if self.exact is not None:
            stages.append((self.exact.name, self.exact.process))
        if self.near is not None:
            stages.append((self.near.name, self.near.process))
        if self.contamination is not None:
            stages.append((self.contamination.name, self.contamination.process))
        return stages

    @property
    def stage_names(self) -> List[str]:
        return [name for name, _ in self._stages]

    # -- running -----------------------------------------------------------
    def run(self, docs: Iterable[Record]) -> Iterator[Record]:
        """Yield kept documents, updating per-stage accounting as it goes."""
        for doc in docs:
            if not isinstance(doc.get("text"), str):
                raise ValueError("every document needs a str 'text' field")
            self.docs_processed += 1
            record: Optional[Record] = doc
            n_chars = len(doc["text"])
            n_bytes = len(doc["text"].encode("utf-8"))
            self.chars_in += n_chars
            self.bytes_in += n_bytes
            if self.token_counter is not None:
                self.tokens_in = int(self.tokens_in or 0) + int(
                    self.token_counter(doc["text"])
                )
            for name, stage in self._stages:
                if record is None:
                    break  # later stages only ever see surviving documents
                stats = self._stage_stats[name]
                stats["docs_in"] += 1
                stats["bytes_in"] += len(record["text"].encode("utf-8"))
                record = stage(record)
                if record is None:
                    stats["dropped"] += 1
                else:
                    stats["docs_out"] += 1
                    stats["bytes_out"] += len(record["text"].encode("utf-8"))
            if record is None:
                continue
            self.docs_kept += 1
            self.chars_out += n_chars
            self.bytes_out += n_bytes
            if self.token_counter is not None:
                self.tokens_out = int(self.tokens_out or 0) + int(
                    self.token_counter(record["text"])
                )
            doc_id = record.get("doc_id") or stable_doc_id(record["text"])
            record["doc_id"] = doc_id
            self._kept_ids.append(doc_id)
            yield record

    def run_resumable(
        self,
        paths: Sequence[str],
        state_path: Optional[str] = None,
        text_field: str = "text",
        limit: Optional[int] = None,
        id_with_source: bool = False,
        save_every: int = 1000,
        sink: Optional[Callable[[Record], None]] = None,
    ) -> Iterator[Record]:
        """Iterate ``paths``, resuming from ``state_path`` when it exists.

        Documents already consumed in a previous run are skipped (iteration is
        deterministic, so "the first N documents" is a stable definition), and
        the dedup filters are restored from the state file, so the kept set is
        identical to an uninterrupted run.

        ``sink`` receives every kept record (e.g. a JSONL writer); the generator
        also yields them. ``save_every`` checkpoints the state every N documents.
        """
        resume_from = 0
        if state_path and os.path.exists(state_path):
            resume_from = self.load_state(state_path)
        docs = iter_documents(
            paths, text_field=text_field, limit=limit, id_with_source=id_with_source
        )
        if resume_from:
            docs = _skip(docs, resume_from)
        since_save = 0
        for record in self.run(docs):
            since_save += 1
            if sink is not None:
                sink(record)
            if state_path and save_every > 0 and since_save >= save_every:
                self.save_state(state_path)
                since_save = 0
            yield record
        if state_path:
            self.save_state(state_path)

    # -- manifest ----------------------------------------------------------
    def manifest(self) -> Dict[str, Any]:
        """Deterministic, timestamp-free summary of everything the run did."""
        stages: Dict[str, Any] = {}
        for name, stats in self._stage_stats.items():
            docs_in = stats["docs_in"]
            stages[name] = {
                "docs_in": docs_in,
                "docs_out": stats["docs_out"],
                "dropped": stats["dropped"],
                "drop_rate": _rate(stats["dropped"], docs_in),
                "bytes_in": stats["bytes_in"],
                "bytes_out": stats["bytes_out"],
            }
        totals = {
            "docs_in": self.docs_processed,
            "docs_out": self.docs_kept,
            "dropped": self.docs_processed - self.docs_kept,
            "drop_rate": _rate(self.docs_processed - self.docs_kept, self.docs_processed),
            "bytes_in": self.bytes_in,
            "bytes_out": self.bytes_out,
            "chars_in": self.chars_in,
            "chars_out": self.chars_out,
            "tokens_in": self.tokens_in,
            "tokens_out": self.tokens_out,
        }
        for key, stage in (("exact", "exact_dedup"), ("near", "minhash_near_dedup")):
            if stage in stages:
                totals[f"dup_rate_{key}"] = stages[stage]["drop_rate"]
        ids_digest = hashlib.sha256(
            "\n".join(sorted(self._kept_ids)).encode("utf-8")
        ).hexdigest()
        return {
            "schema_version": SCHEMA_VERSION,
            "name": MANIFEST_NAME,
            "config": self.config.as_dict(),
            "seed": self.config.seed,
            "token_counts_available": self.token_counter is not None,
            "stages": stages,
            "totals": totals,
            "output": {
                "docs_kept": self.docs_kept,
                "kept_ids_sha256": ids_digest,
            },
        }

    # -- state -------------------------------------------------------------
    def state_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": STATE_SCHEMA_VERSION,
            "config": self.config.as_dict(),
            "docs_processed": self.docs_processed,
            "docs_kept": self.docs_kept,
            "bytes_in": self.bytes_in,
            "bytes_out": self.bytes_out,
            "chars_in": self.chars_in,
            "chars_out": self.chars_out,
            "tokens_in": self.tokens_in,
            "tokens_out": self.tokens_out,
            "stage_stats": self._stage_stats,
            "kept_ids": list(self._kept_ids),
            "exact": _exact_state(self.exact) if self.exact is not None else None,
            "near": _near_state(self.near) if self.near is not None else None,
        }

    def save_state(self, path: str) -> None:
        """Atomically write the resume state (tmp file + ``os.replace``)."""
        payload = json.dumps(self.state_dict(), sort_keys=True)
        tmp = f"{path}.tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(payload)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)

    def load_state(self, path: str) -> int:
        """Restore state from ``path``; returns the number of docs already done.

        Raises :class:`ValueError` when the saved config differs from this
        pipeline's config — resuming with different parameters would silently
        produce a different corpus, so it is refused instead.
        """
        with open(path, "r", encoding="utf-8") as fh:
            payload = json.load(fh)
        if int(payload.get("schema_version", -1)) != STATE_SCHEMA_VERSION:
            raise ValueError(
                f"state schema {payload.get('schema_version')!r} != {STATE_SCHEMA_VERSION}"
            )
        saved_cfg = payload.get("config", {})
        if saved_cfg != self.config.as_dict():
            raise ValueError(
                "resume config mismatch: the state file was written with different "
                "hygiene parameters; refusing to resume (start a new run instead)"
            )
        self.docs_processed = int(payload.get("docs_processed", 0))
        self.docs_kept = int(payload.get("docs_kept", 0))
        self.bytes_in = int(payload.get("bytes_in", 0))
        self.bytes_out = int(payload.get("bytes_out", 0))
        self.chars_in = int(payload.get("chars_in", 0))
        self.chars_out = int(payload.get("chars_out", 0))
        self.tokens_in = payload.get("tokens_in")
        self.tokens_out = payload.get("tokens_out")
        self._stage_stats = {
            name: {k: int(v) for k, v in stats.items()}
            for name, stats in payload.get("stage_stats", {}).items()
        }
        for name, _stage in self._stages:
            self._stage_stats.setdefault(
                name,
                {"docs_in": 0, "docs_out": 0, "dropped": 0, "bytes_in": 0, "bytes_out": 0},
            )
        self._kept_ids = [str(x) for x in payload.get("kept_ids", [])]
        if self.exact is not None and payload.get("exact"):
            _restore_exact(self.exact, payload["exact"])
        if self.near is not None and payload.get("near"):
            _restore_near(self.near, payload["near"])
        return self.docs_processed


def _skip(iterable: Iterable[Record], count: int) -> Iterator[Record]:
    it = iter(iterable)
    for _ in range(count):
        try:
            next(it)
        except StopIteration:
            return
    return it


def _rate(num: int, den: int) -> float:
    return round(num / den, 6) if den else 0.0


# ---------------------------------------------------------------------------
# Optional token counting (pure-Python Talos BPE, still torch-free)
# ---------------------------------------------------------------------------
def load_token_counter(tokenizer_json: str) -> Callable[[str], int]:
    """Return ``len(encode(text))`` for the Talos BPE at ``tokenizer_json``.

    Optional: token counts are recorded in the manifest only when a counter is
    supplied, so a missing tokenizer never blocks a hygiene run.
    """
    from tokenizer.tokenizer import ByteLevelBPETokenizer

    tok = ByteLevelBPETokenizer.from_file(tokenizer_json)

    def count(text: str) -> int:
        return len(tok.encode(text))

    return count


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _build_arg_parser():
    import argparse

    p = argparse.ArgumentParser(
        description="DDM hygiene: deterministic dedup/decontamination with a manifest."
    )
    p.add_argument("--input", nargs="+", required=True, help="files and/or directories")
    p.add_argument("--out-dir", required=True, help="where kept docs + manifest go")
    p.add_argument("--text-field", default="text")
    p.add_argument("--limit", type=int, default=None, help="cap on documents read")
    p.add_argument("--min-chars", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-exact-dedup", action="store_true")
    p.add_argument("--no-near-dedup", action="store_true")
    p.add_argument("--near-threshold", type=float, default=0.5)
    p.add_argument(
        "--contamination-file",
        default=None,
        help="JSON list of reference strings (or {texts: [...], ids: [...]})",
    )
    p.add_argument("--contamination-fuzzy-ngram", type=int, default=0)
    p.add_argument("--tokenizer-json", default=None, help="optional: count tokens too")
    p.add_argument("--state", default=None, help="resume-state path (created/updated)")
    p.add_argument("--save-every", type=int, default=1000)
    return p


def _load_contamination(path: Optional[str]) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
    if not path:
        return (), ()
    with open(path, "r", encoding="utf-8") as fh:
        payload = json.load(fh)
    if isinstance(payload, list):
        return tuple(str(x) for x in payload), ()
    if isinstance(payload, dict):
        return (
            tuple(str(x) for x in payload.get("texts", [])),
            tuple(str(x) for x in payload.get("ids", [])),
        )
    raise ValueError("contamination file must be a JSON list or object")


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse
    import time

    args = _build_arg_parser().parse_args(argv)
    texts, ids = _load_contamination(args.contamination_file)
    cfg = HygieneConfig(
        seed=args.seed,
        min_chars=args.min_chars,
        exact_dedup=not args.no_exact_dedup,
        near_dedup=not args.no_near_dedup,
        near_threshold=args.near_threshold,
        contamination_texts=texts,
        contamination_ids=ids,
        contamination_fuzzy_ngram=args.contamination_fuzzy_ngram,
    )
    counter = load_token_counter(args.tokenizer_json) if args.tokenizer_json else None
    pipe = HygienePipeline(cfg, token_counter=counter)

    os.makedirs(args.out_dir, exist_ok=True)
    kept_path = os.path.join(args.out_dir, "kept.jsonl")
    started = time.time()
    with open(kept_path, "w", encoding="utf-8") as fh:

        def sink(record: Record) -> None:
            fh.write(json.dumps({k: record[k] for k in ("doc_id", "source", "text")}))
            fh.write("\n")

        for _ in pipe.run_resumable(
            args.input,
            state_path=args.state,
            text_field=args.text_field,
            limit=args.limit,
            save_every=args.save_every,
            sink=sink,
        ):
            pass

    manifest = pipe.manifest()
    manifest["provenance"] = {
        "wall_s": round(time.time() - started, 3),
        "inputs": list(args.input),
        "python": _python_version(),
        "tokenizer_json": args.tokenizer_json,
    }
    manifest_path = os.path.join(args.out_dir, "hygiene-manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, sort_keys=True)
        fh.write("\n")
    print(json.dumps(manifest["totals"], indent=2, sort_keys=True))
    print(f"WROTE {kept_path} and {manifest_path}")
    return 0


def _python_version() -> str:
    import platform

    return platform.python_version()


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
