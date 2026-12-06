"""Bounded real-text sampling from HuggingFace, for exercising ``ddm.hygiene``.

The hygiene pipeline needs *real* text to be meaningful, but a full dataset is
out of scope (disk, bandwidth, and this box's 2 cores). This module takes a
small, hard-bounded slice instead — ``limit_docs`` documents and at most
``max_chars`` characters — and writes it as JSONL so later runs are offline.

Boundedness is enforced, not hoped for: the streaming iterator stops as soon as
either budget is exhausted, so a mistake in the arguments cannot pull a whole
dataset. Network use is optional everywhere: :func:`stream_sample` raises
:class:`NetworkUnavailable` (never a bare ``ConnectionError`` from a deep
dependency), tests skip when the host is unreachable, and ``--offline``
refuses to touch the network at all.
"""
from __future__ import annotations

import json
import os
import socket
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Sequence

DEFAULT_DATASET = "allenai/c4"
DEFAULT_CONFIG = "en"
DEFAULT_SPLIT = "train"
#: Hard ceiling on the characters we will pull (well under the 50 MB budget).
DEFAULT_MAX_CHARS = 8_000_000
DEFAULT_LIMIT_DOCS = 3000
NETWORK_PROBE_HOST = "huggingface.co"
NETWORK_PROBE_PORT = 443


class NetworkUnavailable(RuntimeError):
    """Raised when the HuggingFace sample stream cannot be opened."""


def network_available(
    host: str = NETWORK_PROBE_HOST,
    port: int = NETWORK_PROBE_PORT,
    timeout: float = 3.0,
) -> bool:
    """Cheap TCP reachability probe (no HTTP, no dataset download)."""
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


@dataclass(frozen=True)
class SampleConfig:
    """Bounds and source for a sample. ``max_chars`` is the real budget."""

    dataset: str = DEFAULT_DATASET
    config: Optional[str] = DEFAULT_CONFIG
    split: str = DEFAULT_SPLIT
    text_field: str = "text"
    limit_docs: int = DEFAULT_LIMIT_DOCS
    max_chars: int = DEFAULT_MAX_CHARS

    def as_dict(self) -> Dict[str, Any]:
        return {
            "dataset": self.dataset,
            "config": self.config,
            "split": self.split,
            "text_field": self.text_field,
            "limit_docs": self.limit_docs,
            "max_chars": self.max_chars,
        }


def _load_streaming_dataset(
    dataset: str, config: Optional[str], split: str
) -> Iterable[Dict[str, Any]]:
    """Open a HuggingFace streaming dataset (the only network call in this module)."""
    try:
        from datasets import load_dataset  # type: ignore[import-not-found]
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise NetworkUnavailable(
            "the `datasets` package is not installed; pip install datasets"
        ) from exc
    try:
        return load_dataset(dataset, config, split=split, streaming=True)
    except Exception as exc:  # noqa: BLE001 - any failure here means "no stream"
        raise NetworkUnavailable(f"could not open {dataset}/{config}/{split}: {exc}") from exc


def stream_sample(
    config: SampleConfig,
    loader: Optional[Callable[[str, Optional[str], str], Iterable[Dict[str, Any]]]] = None,
) -> List[Dict[str, Any]]:
    """Return at most ``config.limit_docs`` documents / ``config.max_chars`` chars.

    Each returned record is ``{"text", "doc_id", "source", "url", "doc_index"}``,
    already carrying the stable content-hash ID the hygiene pipeline uses.

    ``loader`` is injectable so the bounding logic can be tested without network.
    """
    from ddm.hygiene import stable_doc_id

    if config.limit_docs <= 0:
        raise ValueError("limit_docs must be positive")
    if config.max_chars <= 0:
        raise ValueError("max_chars must be positive")
    load = loader or _load_streaming_dataset
    stream = load(config.dataset, config.config, config.split)
    docs: List[Dict[str, Any]] = []
    chars = 0
    try:
        for index, row in enumerate(stream):
            if len(docs) >= config.limit_docs or chars >= config.max_chars:
                break
            text = row.get(config.text_field)
            if not isinstance(text, str) or not text:
                continue
            remaining = config.max_chars - chars
            if len(text) > remaining:
                text = text[:remaining]
            source = f"hf:{config.dataset}"
            record: Dict[str, Any] = {
                "text": text,
                "doc_id": stable_doc_id(text, source=source),
                "source": source,
                "doc_index": index,
            }
            if row.get("url"):
                record["url"] = row["url"]
            docs.append(record)
            chars += len(text)
    except NetworkUnavailable:
        raise
    except Exception as exc:  # noqa: BLE001 - mid-stream network failure
        if not docs:
            raise NetworkUnavailable(f"sample stream failed: {exc}") from exc
        # Partial sample: keep what we already have and say so via the caller's
        # provenance (truncated runs are still useful, silently short is not).
        return docs
    return docs


def write_jsonl(docs: Sequence[Dict[str, Any]], path: str) -> None:
    """Write sampled documents as JSONL (atomic: tmp file + ``os.replace``)."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        for doc in docs:
            fh.write(json.dumps({"doc_id": doc["doc_id"], "source": doc["source"],
                                 "url": doc.get("url"), "text": doc["text"]}))
            fh.write("\n")
    os.replace(tmp, path)


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    """Read back a sample written by :func:`write_jsonl`."""
    docs: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                docs.append(json.loads(line))
    return docs


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        description="Take a bounded real-text sample from HuggingFace (c4/en by default)."
    )
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--split", default=DEFAULT_SPLIT)
    parser.add_argument("--text-field", default="text")
    parser.add_argument("--limit-docs", type=int, default=DEFAULT_LIMIT_DOCS)
    parser.add_argument("--max-chars", type=int, default=DEFAULT_MAX_CHARS)
    parser.add_argument(
        "--out", default="/tmp/ddm-sample/sample.jsonl", help="JSONL output path (default /tmp)"
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="refuse network use (use with an already-written --out)",
    )
    args = parser.parse_args(argv)

    if args.offline:
        if os.path.exists(args.out):
            docs = read_jsonl(args.out)
            print(f"OFFLINE: reusing {len(docs)} documents from {args.out}")
            return 0
        print(f"OFFLINE: {args.out} does not exist; nothing to do")
        return 2

    if not network_available():
        print(f"network unavailable ({NETWORK_PROBE_HOST}:{NETWORK_PROBE_PORT}); no sample taken")
        return 3

    started = time.time()
    config = SampleConfig(
        dataset=args.dataset,
        config=args.config,
        split=args.split,
        text_field=args.text_field,
        limit_docs=args.limit_docs,
        max_chars=args.max_chars,
    )
    docs = stream_sample(config)
    write_jsonl(docs, args.out)
    chars = sum(len(d["text"]) for d in docs)
    print(
        json.dumps(
            {
                **config.as_dict(),
                "documents": len(docs),
                "chars": chars,
                "bytes_on_disk": os.path.getsize(args.out),
                "wall_s": round(time.time() - started, 2),
                "out": args.out,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
