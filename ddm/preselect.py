"""PreSelect-style **pool pre-selection** prototype (DDM pillar 3), CPU-only.

This is a faithful, *measured*, stdlib-primary re-implementation of the two
mechanisms in the PreSelect paper (a fastText-supervised document scorer used to
select a pool subset, validated with a small proxy model) — and nothing else.
It exists to answer one engineering question on a 2-core CPU box: *what does
the selection stage itself cost, per million characters and per million
tokens?* It does not, and cannot, answer whether the selection improves a 1B
transformer.

What is implemented
-------------------
``FeatureHasher``
    fastText-style hashed features: lowercased word unigrams + bigrams (bigram
    join ``"\\x1f"``), split on non-``[a-z0-9']``, ``md5`` mod ``2**18``
    buckets, a constant ``</s>`` feature, and optional char n-grams (off by
    default). Features are returned as ``{bucket: occurrence_count}`` — i.e.
    deduplicated indices **with** counts, which is what the update rule needs.
``FastTextScorer``
    embedding ``d=32``, ``h = mean(E[idx])`` (mean weighted by the occurrence
    counts), ``z = W h + b`` (2 outputs: positive / negative class),
    ``score = z_pos - z_neg``. Init ``E ~ U(-1/d, 1/d)``, ``W = b = 0``. SGD,
    one document per step, ``lr_t = lr0 * (1 - t/T)`` with ``lr0 = 0.3`` and
    ``T = epochs * n_train_docs``, per-epoch shuffle seeded from ``(seed,
    epoch)``, stable softmax. Documents with fewer than 10 words are excluded
    from *training* (counter persisted in the artifact) but are still scored.
``BigramLM`` / ``delta_nats``
    the tonight-only **surrogate signal**: a two-stage hashed bigram language
    model over the reference stream ``R`` (stage 1 = first 10 % of ``R``,
    stage 2 = 100 %), ``P(w|w')`` with ``alpha = 1.0`` additive interpolation
    toward the unigram distribution, and
    ``Δ(x) = mean[-log P_early + log P_late]`` in nats/token. Labels are the top
    20 % / bottom 20 % of ``Δ`` over pool documents **outside** ``R``.
``equal_budget_ab``
    the harness-correctness check: the *same* bigram LM trained on the selected
    arm vs the random arm, both trimmed to the same token budget, evaluated on
    the fixed held-out split. **This check is circular by construction** — the
    signal that defined the labels is the same family of model that scores the
    arms — so it is reported as a plumbing check, never as evidence.

Honest deviations from the method spec (all recorded in the artifact)
---------------------------------------------------------------------
* **Sparse lazy embedding init.** A dense ``2**18 x 32`` table of Python floats
  costs ~300 MB and 8.4 M ``random`` draws before any work happens. The table
  is allocated as ``array("f")`` (33 MB) and each *row is filled on first
  touch* from ``random.Random(seed * 2**32 ^ bucket)``. Rows that are never
  touched are never read, so the observable behaviour is identical to a full
  ``U(-1/d, 1/d)`` init; the init cost moves into the first epoch.
* **Pure Python.** No numpy/BLAS in the scorer: the reported CPU-seconds are
  for *this* implementation (interpreter-bound), not for fastText's C++ — the
  artifact says so next to every number.
* **Chars-per-token** is *measured* only if the repo's tokenizer asset loads;
  otherwise an assumption band (3.5-4.5 chars/token) is reported and labelled
  as an assumption, never as a measurement.

Torch-free: stdlib only (``hashlib``, ``math``, ``random``, ``array``,
``urllib`` for the optional pool fetch).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import random
import re
import resource
import statistics
import sys
import time
import urllib.error
import urllib.request
from array import array
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# Constants (the method spec, in one place)
# ---------------------------------------------------------------------------
SCHEMA_VERSION = 1
EXPERIMENT_NAME = "preselect-proto-cpu"

#: md5-mod-2^18 feature buckets.
BUCKETS = 1 << 18
#: Embedding width of the supervised scorer.
EMBED_DIM = 32
#: fastText's bigram join character.
BIGRAM_SEP = "\x1f"
#: Constant feature (fastText's end-of-line marker).
EOS_FEATURE = "</s>"
#: Documents shorter than this many words are excluded from scorer training.
MIN_TRAIN_WORDS = 10
#: Class index of the positive (high-Δ) label and of the negative one. The
#: public score is always ``z[POSITIVE] - z[NEGATIVE]`` (higher = more positive).
POSITIVE_CLASS = 1
NEGATIVE_CLASS = 0

WORD_SPLIT = re.compile(r"[^a-z0-9']+")

#: Chars-per-token assumption band used when no tokenizer asset is loadable.
CHARS_PER_TOKEN_BAND = (3.5, 4.5)

#: Claim-shaped phrases that must not appear in any artifact (see
#: :func:`check_forbidden_claims`).
FORBIDDEN_CLAIMS: Tuple[str, ...] = (
    "high-quality",
    "high quality",
    "better quality",
    "improves quality",
    "quality improvement",
    "token efficiency",
    "token-efficient",
    "outperforms",
    "beats random",
    "gpu throughput",
    "gpu forecast",
    "faster on gpu",
    "correlates with transformer",
    "replicates the paper",
    "state-of-the-art",
    "proves that",
)

#: Tokens that mark a line as a *negation* (a disclaimer, not a claim).
_NEGATION_TOKENS: Tuple[str, ...] = (
    "no ",
    "not ",
    "never",
    "absent",
    "doesn't",
    "isn't",
    "without",
)

#: What this artifact explicitly does NOT show. Rendered into every artifact.
NOT_CLAIMED: Tuple[str, ...] = (
    "No Argo-1B claim of any kind: this prototype never builds, trains or "
    "evaluates a transformer, and no Argo checkpoint exists.",
    "No text-quality judgement: the target is a bigram-LM surrogate score "
    "(Δ), not a human or model judgement of text.",
    "No token-efficiency claim and no perplexity-as-quality claim: the "
    "equal-budget harness number is a circular plumbing check.",
    "No claim that the bigram Δ ranks documents the way a transformer's Δloss "
    "would — that correlation is unmeasured here.",
    "No GPU throughput forecast: every timing is single-worker CPU wall-clock "
    "on this host, for a pure-Python implementation.",
    "The source paper's 30B-vs-300B scale comparison is NOT replicated. A real "
    "replication needs a transformer Δloss signal, that scale of compute, and "
    "PDF-verified constants; none of the three is available here.",
)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def utc_now() -> str:
    """UTC timestamp with second resolution."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_text(text: str) -> str:
    """Hex sha256 of the UTF-8 encoding of ``text``."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def words(text: str) -> List[str]:
    """Lowercase word tokens: split on anything outside ``[a-z0-9']``."""
    return [w for w in WORD_SPLIT.split(text.lower()) if w]


def bucket_of(token: str) -> int:
    """md5(token) mod ``2**18`` — the fastText bucket for ``token``."""
    digest = hashlib.md5(token.encode("utf-8")).hexdigest()
    return int(digest, 16) % BUCKETS


def word_ids(text: str) -> List[int]:
    """Hashed word ids for ``text`` (one per word, in order, with repeats)."""
    return [bucket_of(w) for w in words(text)]


def peak_rss_mib() -> float:
    """Peak resident set size of this process, in MiB."""
    # ru_maxrss is KiB on Linux, bytes on macOS.
    raw = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if platform.system() == "Darwin":
        return round(raw / (1024.0 * 1024.0), 1)
    return round(raw / 1024.0, 1)


def git_commit() -> Optional[str]:
    """Best-effort repo HEAD (never raises)."""
    import subprocess

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root, capture_output=True, text=True, timeout=10, check=False,
        )
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):  # pragma: no cover - env dep
        return None


# ---------------------------------------------------------------------------
# Documents and provenance
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Doc:
    """One pool document plus the provenance record the artifact stores."""

    doc_id: str
    text: str
    source: str
    offset: Optional[int] = None
    url: Optional[str] = None

    @property
    def n_chars(self) -> int:
        return len(self.text)

    @property
    def sha256(self) -> str:
        return sha256_text(self.text)

    def provenance(self) -> Dict[str, Any]:
        """``{id, source, offset/URL, n_chars, sha256}`` for this document."""
        record: Dict[str, Any] = {
            "id": self.doc_id,
            "source": self.source,
            "n_chars": self.n_chars,
            "sha256": self.sha256,
        }
        if self.offset is not None:
            record["offset"] = int(self.offset)
        if self.url is not None:
            record["url"] = self.url
        return record


def make_doc(
    text: str,
    *,
    source: str,
    offset: Optional[int] = None,
    url: Optional[str] = None,
    doc_id: Optional[str] = None,
) -> Doc:
    """Build a :class:`Doc` with a content-addressed id by default."""
    return Doc(
        doc_id=doc_id or sha256_text(text)[:16],
        text=text,
        source=source,
        offset=offset,
        url=url,
    )


# ---------------------------------------------------------------------------
# Hashed features
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class FeatureConfig:
    """Feature-extraction knobs (char n-grams are off by default)."""

    char_ngrams: bool = False
    char_ngram_range: Tuple[int, int] = (3, 5)


def feature_counts(text: str, config: Optional[FeatureConfig] = None) -> Dict[int, int]:
    """fastText-style hashed features as ``{bucket: occurrence_count}``.

    Unigrams, bigrams (join ``"\\x1f"``), the constant ``</s>`` feature, and —
    only when enabled — character n-grams of each padded word. The returned
    mapping is deduplicated: a feature seen ``c`` times appears once with
    ``count = c``, which is exactly what the scorer's update rule consumes.
    """
    cfg = config or FeatureConfig()
    tokens = words(text)
    counts: Dict[int, int] = {}

    def bump(token: str) -> None:
        idx = bucket_of(token)
        counts[idx] = counts.get(idx, 0) + 1

    bump(EOS_FEATURE)
    for tok in tokens:
        bump(tok)
    for prev, cur in zip(tokens, tokens[1:]):
        bump(prev + BIGRAM_SEP + cur)
    if cfg.char_ngrams:
        lo, hi = cfg.char_ngram_range
        for tok in tokens:
            padded = "<" + tok + ">"
            for n in range(int(lo), int(hi) + 1):
                if len(padded) < n:
                    continue
                for start in range(len(padded) - n + 1):
                    bump(padded[start:start + n])
    return counts


# ---------------------------------------------------------------------------
# Stable softmax + the supervised scorer
# ---------------------------------------------------------------------------
def softmax(logits: Sequence[float]) -> List[float]:
    """Numerically stable softmax (max-subtracted)."""
    if not logits:
        return []
    top = max(logits)
    exps = [math.exp(v - top) for v in logits]
    total = sum(exps)
    return [v / total for v in exps]


@dataclass(frozen=True)
class ScorerConfig:
    """Supervised-scorer hyper-parameters (the method spec's constants)."""

    dim: int = EMBED_DIM
    lr0: float = 0.3
    epochs: int = 10
    seed: int = 0
    min_words: int = MIN_TRAIN_WORDS
    char_ngrams: bool = False


class FastTextScorer:
    """Two-class fastText-style supervised scorer (pure Python).

    ``score(x) = z_pos - z_neg`` with ``z = W h + b`` and ``h`` the
    occurrence-weighted mean of the feature embeddings. Training is plain SGD,
    one document per step, with a linear learning-rate decay.
    """

    def __init__(self, config: Optional[ScorerConfig] = None) -> None:
        self.config = config or ScorerConfig()
        dim = int(self.config.dim)
        if dim <= 0:
            raise ValueError("dim must be positive")
        # Dense float32 table (33 MB for 2**18 x 32), rows filled on first use.
        self._table = array("f", bytes(BUCKETS * dim * 4))
        self._initialised = bytearray(BUCKETS)
        self.weights: List[List[float]] = [[0.0] * dim for _ in range(2)]
        self.biases: List[float] = [0.0, 0.0]
        self.short_docs_excluded = 0
        self.short_docs_scored = 0
        self.updates = 0
        self.lr_final: Optional[float] = None
        self._feat_cfg = FeatureConfig(char_ngrams=self.config.char_ngrams)

    # -- embeddings ------------------------------------------------------
    def _ensure_row(self, idx: int) -> int:
        """Fill ``idx``'s row on first touch; return its offset in the table."""
        base = int(idx) * int(self.config.dim)
        if not self._initialised[idx]:
            rnd = random.Random((int(self.config.seed) << 32) ^ int(idx))
            bound = 1.0 / float(self.config.dim)
            table = self._table
            for k in range(int(self.config.dim)):
                table[base + k] = rnd.uniform(-bound, bound)
            self._initialised[idx] = 1
        return base

    def _mean_embedding(self, feats: Dict[int, int]) -> List[float]:
        dim = int(self.config.dim)
        total = float(sum(feats.values())) or 1.0
        h = [0.0] * dim
        table = self._table
        for idx, count in feats.items():
            base = self._ensure_row(idx)
            weight = count / total
            for k in range(dim):
                h[k] += weight * table[base + k]
        return h

    # -- forward ---------------------------------------------------------
    def logits(self, h: Sequence[float]) -> List[float]:
        """``z = W h + b`` for the two classes."""
        dim = int(self.config.dim)
        return [
            sum(self.weights[r][k] * h[k] for k in range(dim)) + self.biases[r]
            for r in range(2)
        ]

    def score_features(self, feats: Dict[int, int]) -> float:
        """``z_pos - z_neg`` for an already-hashed document.

        ``z_pos`` is the logit of the positive (label 1) class and ``z_neg`` the
        logit of the negative (label 0) class, so a higher score means "more
        like the high-Δ half of the labelled pool".
        """
        z = self.logits(self._mean_embedding(feats))
        return z[POSITIVE_CLASS] - z[NEGATIVE_CLASS]

    def score(self, text: str) -> float:
        """Score a raw document (short documents included)."""
        feats = feature_counts(text, self._feat_cfg)
        if len(words(text)) < int(self.config.min_words):
            self.short_docs_scored += 1
        return self.score_features(feats)

    # -- one SGD step ----------------------------------------------------
    def train_step(self, feats: Dict[int, int], label: int, lr: float) -> None:
        """One SGD update for one document.

        ``label`` is 1 for the positive (high-Δ) class, 0 for the negative one.
        Gradient of the softmax cross-entropy: ``g_z = p - onehot(label)``,
        ``g_h = W^T g_z``, ``g_W += g_z ⊗ h``, ``g_b += g_z`` and — because
        ``h`` is the *occurrence-weighted* mean — ``g_E[idx] += (c_idx / Σc) *
        g_h``. Parameters move by ``-lr * grad``.
        """
        if int(label) not in (0, 1):
            raise ValueError(f"label must be 0 or 1, got {label!r}")
        dim = int(self.config.dim)
        h = self._mean_embedding(feats)
        probs = softmax(self.logits(h))
        target = float(int(label))
        g_z = [probs[0] - (1.0 - target), probs[1] - target]
        g_h = [
            self.weights[0][k] * g_z[0] + self.weights[1][k] * g_z[1]
            for k in range(dim)
        ]
        for r in range(2):
            row = self.weights[r]
            g = g_z[r]
            for k in range(dim):
                row[k] -= lr * g * h[k]
            self.biases[r] -= lr * g
        total = float(sum(feats.values())) or 1.0
        table = self._table
        for idx, count in feats.items():
            base = self._ensure_row(idx)
            step = lr * (count / total)
            for k in range(dim):
                table[base + k] -= step * g_h[k]
        self.updates += 1

    # -- training --------------------------------------------------------
    def fit(self, examples: Sequence[Tuple[Dict[int, int], int]]) -> None:
        """Train ``epochs`` passes over ``(features, label)`` pairs.

        Documents shorter than ``min_words`` must already be filtered by the
        caller (the pipeline does it and records the count); a per-epoch
        shuffle seeded from ``(seed, epoch)`` makes runs reproducible.
        """
        n = len(examples)
        epochs = int(self.config.epochs)
        total = max(1, epochs * n)
        step = 0
        for epoch in range(epochs):
            order = list(range(n))
            random.Random(int(self.config.seed) * 1_000_003 + epoch).shuffle(order)
            for i in order:
                lr = float(self.config.lr0) * (1.0 - step / total)
                self.lr_final = lr
                feats, label = examples[i]
                self.train_step(feats, label, lr)
                step += 1

    def config_dict(self) -> Dict[str, Any]:
        """Everything that determines a scorer's output (for the artifact)."""
        return {
            "dim": int(self.config.dim),
            "lr0": float(self.config.lr0),
            "epochs": int(self.config.epochs),
            "seed": int(self.config.seed),
            "min_train_words": int(self.config.min_words),
            "char_ngrams": bool(self.config.char_ngrams),
            "buckets": BUCKETS,
            "embedding_init": (
                "U(-1/d, 1/d) per row, filled lazily on first touch from "
                "random.Random((seed << 32) ^ bucket)"
            ),
            "short_docs_excluded": int(self.short_docs_excluded),
            "short_docs_scored": int(self.short_docs_scored),
            "updates": int(self.updates),
            "lr_final": None if self.lr_final is None else round(self.lr_final, 6),
        }


# ---------------------------------------------------------------------------
# Two-stage hashed bigram LM (the tonight-only surrogate signal)
# ---------------------------------------------------------------------------
class BigramLM:
    """Hashed bigram LM with ``alpha`` additive interpolation to unigrams.

    ``P(w | w') = (c(w', w) + alpha * P_uni(w)) / (c(w') + alpha)`` with
    ``P_uni(w) = c(w) / N`` and ``alpha = 1.0``. The first token of a document
    has no predecessor and is scored with ``P_uni`` — documented, not hidden.
    """

    def __init__(self, alpha: float = 1.0) -> None:
        self.alpha = float(alpha)
        self.unigrams: Dict[int, int] = {}
        self.bigrams: Dict[int, int] = {}
        self.total = 0
        self.documents = 0

    @classmethod
    def from_token_ids(
        cls, sequences: Iterable[Sequence[int]], alpha: float = 1.0
    ) -> "BigramLM":
        """Count a bigram LM over pre-hashed word-id sequences."""
        lm = cls(alpha=alpha)
        for ids in sequences:
            lm.documents += 1
            for idx in ids:
                lm.unigrams[idx] = lm.unigrams.get(idx, 0) + 1
                lm.total += 1
            for prev, cur in zip(ids, ids[1:]):
                key = prev * BUCKETS + cur
                lm.bigrams[key] = lm.bigrams.get(key, 0) + 1
        return lm

    def unigram_prob(self, idx: int) -> float:
        """Add-``alpha`` unigram probability (never zero)."""
        n = max(1, self.total)
        return (self.unigrams.get(idx, 0) + self.alpha) / (n + self.alpha * BUCKETS)

    def logprob(self, prev: Optional[int], cur: int) -> float:
        """``log P(cur | prev)`` with ``alpha`` interpolation to unigrams."""
        if prev is None:
            return math.log(self.unigram_prob(cur))
        context = self.unigrams.get(prev, 0)
        pair = self.bigrams.get(prev * BUCKETS + cur, 0)
        p = (pair + self.alpha * self.unigram_prob(cur)) / (context + self.alpha)
        return math.log(p)

    def mean_nll(self, sequences: Iterable[Sequence[int]]) -> Tuple[float, int]:
        """Mean negative log-likelihood (nats/token) and the token count."""
        total = 0.0
        tokens = 0
        for ids in sequences:
            prev: Optional[int] = None
            for cur in ids:
                total -= self.logprob(prev, cur)
                tokens += 1
                prev = cur
        return (total / tokens if tokens else 0.0), tokens

    def to_dict(self) -> Dict[str, Any]:
        return {
            "alpha": self.alpha,
            "documents": int(self.documents),
            "tokens": int(self.total),
            "unique_unigrams": len(self.unigrams),
            "unique_bigrams": len(self.bigrams),
        }


def delta_nats(
    early: BigramLM, late: BigramLM, ids: Sequence[int]
) -> Optional[float]:
    """``Δ = mean[-log P_early + log P_late]`` in nats/token.

    Positive Δ means the *late* reference model likes the document more than
    the *early* one. Documents with fewer than two words have no bigram and
    return ``None`` (excluded from labelling, never silently zero).
    """
    if len(ids) < 2:
        return None
    total = 0.0
    for prev, cur in zip(ids, ids[1:]):
        total += -early.logprob(prev, cur) + late.logprob(prev, cur)
    return total / float(len(ids) - 1)


# ---------------------------------------------------------------------------
# Splits and selection
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ProtoConfig:
    """Everything that determines a prototype run (echoed into the artifact)."""

    seed: int = 0
    pool_size: int = 2000
    val_frac: float = 0.15
    ref_frac: float = 0.40
    stage1_frac: float = 0.10
    label_frac: float = 0.20
    select_frac: float = 0.30
    scorer_val_frac: float = 0.10
    alpha: float = 1.0
    dim: int = EMBED_DIM
    lr0: float = 0.3
    epochs: int = 10
    char_ngrams: bool = False
    allow_network: bool = True
    pool_source: Optional[str] = None

    def with_quick(self, quick: bool) -> "ProtoConfig":
        """Return a copy sized for tests (``--quick``: 400 documents)."""
        if not quick:
            return self
        return ProtoConfig(**{**self.__dict__, "pool_size": 400})

    def to_dict(self) -> Dict[str, Any]:
        return {
            "seed": int(self.seed),
            "pool_size": int(self.pool_size),
            "val_frac": float(self.val_frac),
            "ref_frac": float(self.ref_frac),
            "stage1_frac": float(self.stage1_frac),
            "label_frac": float(self.label_frac),
            "select_frac": float(self.select_frac),
            "scorer_val_frac": float(self.scorer_val_frac),
            "alpha": float(self.alpha),
            "dim": int(self.dim),
            "lr0": float(self.lr0),
            "epochs": int(self.epochs),
            "char_ngrams": bool(self.char_ngrams),
            "allow_network": bool(self.allow_network),
            "pool_source": self.pool_source,
        }


@dataclass
class Splits:
    """Index splits of the pool (indices into the pool list, in pool order)."""

    val: List[int] = field(default_factory=list)
    main: List[int] = field(default_factory=list)
    ref: List[int] = field(default_factory=list)
    label_pool: List[int] = field(default_factory=list)
    selected: List[int] = field(default_factory=list)
    random_arm: List[int] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "n_val": len(self.val),
            "n_main": len(self.main),
            "n_ref": len(self.ref),
            "n_label_pool": len(self.label_pool),
            "n_selected": len(self.selected),
            "n_random_arm": len(self.random_arm),
        }


def make_splits(n_docs: int, config: ProtoConfig) -> Splits:
    """``val`` / ``main`` split, then ``R`` (ref) and ``L`` (label pool) in main.

    Order inside each split is the pool order (deterministic); the random arm
    is drawn with ``random.Random(seed)`` so it is reproducible.
    """
    if n_docs < 20:
        raise ValueError(f"need at least 20 documents, got {n_docs}")
    n_val = int(round(n_docs * float(config.val_frac)))
    n_val = max(1, min(n_val, n_docs - 1))
    val = list(range(n_val))
    main = list(range(n_val, n_docs))
    n_ref = int(round(len(main) * float(config.ref_frac)))
    n_ref = max(1, min(n_ref, len(main) - 1))
    ref = main[:n_ref]
    label_pool = main[n_ref:]
    n_selected = max(1, int(round(len(main) * float(config.select_frac))))
    n_random = n_selected
    rnd = random.Random(int(config.seed))
    random_arm = sorted(rnd.sample(main, min(n_random, len(main))))
    return Splits(
        val=val, main=main, ref=ref, label_pool=label_pool,
        selected=[], random_arm=random_arm,
    )


def quantile_threshold(scores: Sequence[float], quantile: float) -> float:
    """Score threshold that keeps the top ``quantile`` fraction (higher=better).

    ``quantile = 0.3`` returns the 70th percentile: the smallest score that the
    top 30 % of documents meet or exceed. Monotone non-decreasing in
    ``quantile``; ``0.0`` returns ``+inf`` (select nothing) and ``1.0``
    returns ``-inf`` (select everything).
    """
    q = float(quantile)
    if not 0.0 <= q <= 1.0:
        raise ValueError(f"quantile must be in [0, 1], got {quantile!r}")
    if not scores:
        return float("inf")
    if q <= 0.0:
        return float("inf")
    if q >= 1.0:
        return float("-inf")
    ordered = sorted(scores)
    # Keep exactly round(q * n) documents: threshold just below the (1-q) cut.
    keep = max(1, int(round(q * len(ordered))))
    cut = len(ordered) - keep
    return ordered[cut]


def select_top(
    scores: Sequence[float], indices: Sequence[int], quantile: float
) -> List[int]:
    """Indices whose score is at or above the top-``quantile`` threshold."""
    if not indices:
        return []
    threshold = quantile_threshold([scores[i] for i in indices], quantile)
    kept = [i for i in indices if scores[i] >= threshold]
    # A threshold sitting on ties can keep more than the budget; trim by score.
    keep_n = max(1, int(round(float(quantile) * len(indices))))
    kept.sort(key=lambda i: (-scores[i], i))
    return sorted(kept[:keep_n])


# ---------------------------------------------------------------------------
# Diagnostics: Platt scaling, deciles, rank agreement
# ---------------------------------------------------------------------------
def fit_platt(
    scores: Sequence[float], labels: Sequence[int], iterations: int = 400, lr: float = 0.05
) -> Dict[str, Any]:
    """Fit ``p = sigmoid(a * score + b)`` by fixed-iteration gradient descent.

    Diagnostic only — the fitted ``a``/``b`` are reported and never used for
    selection (selection is the raw top-quantile of ``score``).
    """
    if len(scores) != len(labels) or not scores:
        raise ValueError("scores and labels must be non-empty and equal length")
    a, b = 1.0, 0.0
    n = float(len(scores))
    for _ in range(int(iterations)):
        g_a = 0.0
        g_b = 0.0
        for s, y in zip(scores, labels):
            z = a * s + b
            p = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))
            err = p - float(y)
            g_a += err * s
            g_b += err
        a -= lr * g_a / n
        b -= lr * g_b / n
    return {"a": round(a, 6), "b": round(b, 6), "iterations": int(iterations),
            "lr": float(lr), "used_for_selection": False}


def rank_agreement(scores: Sequence[float], labels: Sequence[int]) -> Optional[float]:
    """Pairwise concordance (AUC): P(score(pos) > score(neg)).

    ``0.5`` is chance, ``1.0`` is perfect separation. Returns ``None`` when a
    class is missing.
    """
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    if not pos or not neg:
        return None
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return round(wins / (len(pos) * len(neg)), 4)


def spearman(xs: Sequence[float], ys: Sequence[float]) -> Optional[float]:
    """Spearman rank correlation (average ranks for ties); None if constant."""
    if len(xs) != len(ys) or len(xs) < 3:
        return None

    def ranks(values: Sequence[float]) -> List[float]:
        order = sorted(range(len(values)), key=lambda i: values[i])
        out = [0.0] * len(values)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
                j += 1
            avg = (i + j) / 2.0 + 1.0
            for k in range(i, j + 1):
                out[order[k]] = avg
            i = j + 1
        return out

    rx, ry = ranks(xs), ranks(ys)
    mx, my = statistics.fmean(rx), statistics.fmean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    dy = math.sqrt(sum((b - my) ** 2 for b in ry))
    if dx == 0.0 or dy == 0.0:
        return None
    return round(num / (dx * dy), 4)


def score_deciles(
    scores: Sequence[float], deltas: Sequence[Optional[float]], lengths: Sequence[int]
) -> List[Dict[str, Any]]:
    """Ten score buckets, low to high: count, mean score, mean Δ, mean length."""
    if not scores:
        return []
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    out: List[Dict[str, Any]] = []
    n = len(order)
    for d in range(10):
        lo = d * n // 10
        hi = (d + 1) * n // 10
        chunk = order[lo:hi]
        if not chunk:
            out.append({"decile": d + 1, "n": 0})
            continue
        ds = [deltas[i] for i in chunk if deltas[i] is not None]
        out.append({
            "decile": d + 1,
            "n": len(chunk),
            "mean_score": round(statistics.fmean([scores[i] for i in chunk]), 6),
            "mean_delta_nats": round(statistics.fmean(ds), 6) if ds else None,
            "mean_chars": round(statistics.fmean([lengths[i] for i in chunk]), 1),
        })
    return out


# ---------------------------------------------------------------------------
# Equal-budget harness (CIRCULAR BY CONSTRUCTION)
# ---------------------------------------------------------------------------
def trimmed_stream(
    sequences: Sequence[Sequence[int]], budget: Optional[int] = None
) -> List[int]:
    """Flatten word-id sequences into one stream, truncated to ``budget``."""
    flat: List[int] = []
    for ids in sequences:
        for idx in ids:
            if budget is not None and len(flat) >= budget:
                return flat
            flat.append(idx)
    return flat


def unique_bigram_ratio(stream: Sequence[int]) -> float:
    """Distinct bigrams / total bigrams in a token stream (0.0 if none)."""
    if len(stream) < 2:
        return 0.0
    pairs = set()
    total = 0
    for prev, cur in zip(stream, stream[1:]):
        pairs.add(prev * BUCKETS + cur)
        total += 1
    return round(len(pairs) / total, 6)


def equal_budget_ab(
    selected_streams: Sequence[Sequence[int]],
    random_streams: Sequence[Sequence[int]],
    val_streams: Sequence[Sequence[int]],
    *,
    alpha: float = 1.0,
) -> Dict[str, Any]:
    """Train the same bigram LM on each arm and score the fixed val split.

    **CIRCULAR BY CONSTRUCTION.** The labels that produced the selected arm came
    from the same bigram-LM family used here, so a favourable number is a
    plumbing check (the harness can tell two different corpora apart), not
    evidence about data quality. Both arms are trimmed to the same token
    budget, so the comparison is equal-budget by construction.
    """
    sel = trimmed_stream(selected_streams)
    rnd = trimmed_stream(random_streams)
    budget = min(len(sel), len(rnd))
    sel = sel[:budget]
    rnd = rnd[:budget]
    lm_sel = BigramLM.from_token_ids([sel], alpha=alpha)
    lm_rnd = BigramLM.from_token_ids([rnd], alpha=alpha)
    nll_sel, tokens = lm_sel.mean_nll(val_streams)
    nll_rnd, _ = lm_rnd.mean_nll(val_streams)
    return {
        "circular_by_construction": True,
        "label": (
            "harness-correctness check, not evidence: the same bigram-LM "
            "family defines the labels and scores the arms"
        ),
        "token_budget": int(budget),
        "val_tokens": int(tokens),
        "selected_mean_nll_nats": round(nll_sel, 6),
        "random_mean_nll_nats": round(nll_rnd, 6),
        "selected_minus_random_nll_nats": round(nll_sel - nll_rnd, 6),
        "unique_bigram_ratio_selected": unique_bigram_ratio(sel),
        "unique_bigram_ratio_random": unique_bigram_ratio(rnd),
    }


# ---------------------------------------------------------------------------
# Stage timing
# ---------------------------------------------------------------------------
class StageTimer:
    """``perf_counter`` timings and item counts per named stage."""

    def __init__(self) -> None:
        self.stages: Dict[str, Dict[str, float]] = {}

    @contextmanager
    def stage(self, name: str, count: int = 0) -> Iterator[None]:
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.add(name, time.perf_counter() - t0, count)

    def add(self, name: str, seconds: float, count: int = 0) -> None:
        entry = self.stages.setdefault(name, {"cpu_s": 0.0, "count": 0})
        entry["cpu_s"] = round(float(entry["cpu_s"]) + float(seconds), 4)
        entry["count"] = int(entry["count"]) + int(count)

    def total_s(self) -> float:
        return round(sum(float(v["cpu_s"]) for v in self.stages.values()), 4)

    def to_dict(self) -> Dict[str, Dict[str, float]]:
        return {k: dict(v) for k, v in self.stages.items()}


# ---------------------------------------------------------------------------
# Pool fetching (network ladder: c4/en -> Gutenberg -> repo-local text)
# ---------------------------------------------------------------------------
C4_ROWS_URL = (
    "https://datasets-server.huggingface.co/rows"
    "?dataset=allenai%2Fc4&config=en&split=train&offset={offset}&length={length}"
)
GUTENBERG_URLS: Tuple[str, ...] = (
    "https://www.gutenberg.org/files/1342/1342-0.txt",
    "https://www.gutenberg.org/files/84/84-0.txt",
    "https://www.gutenberg.org/files/11/11-0.txt",
)
ROWS_PER_CALL = 100


def _http_get(url: str, timeout: float = 30.0) -> bytes:
    """Fetch ``url`` with a plain urllib GET (no third-party client)."""
    request = urllib.request.Request(url, headers={"User-Agent": "talos-ddm-preselect/1"})
    with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
        return response.read()


def fetch_c4_docs(
    pool_size: int, *, timeout: float = 30.0, max_chars: int = 50_000_000
) -> List[Doc]:
    """``allenai/c4`` (en) documents via the HF datasets-server rows API.

    ``ROWS_PER_CALL`` documents per request, offsets walked deterministically
    from 0. Raises on network failure (the caller walks the ladder).
    """
    docs: List[Doc] = []
    offset = 0
    chars = 0
    while len(docs) < int(pool_size) and chars < int(max_chars):
        length = min(ROWS_PER_CALL, int(pool_size) - len(docs))
        payload = json.loads(_http_get(C4_ROWS_URL.format(offset=offset, length=length), timeout))
        rows = payload.get("rows") or []
        if not rows:
            break
        for row in rows:
            text = (row.get("row") or {}).get("text") or ""
            if not text.strip():
                continue
            docs.append(
                make_doc(
                    text,
                    source="allenai/c4:en:train",
                    offset=int(row.get("row_idx", offset)),
                    url=(row.get("row") or {}).get("url"),
                )
            )
            chars += len(text)
        offset += len(rows)
    if not docs:
        raise RuntimeError("c4/en rows API returned no documents")
    return docs


def fetch_gutenberg_docs(pool_size: int, *, timeout: float = 30.0) -> List[Doc]:
    """Public-domain Gutenberg texts, chunked into paragraph documents."""
    docs: List[Doc] = []
    for url in GUTENBERG_URLS:
        try:
            raw = _http_get(url, timeout).decode("utf-8", errors="replace")
        except (urllib.error.URLError, OSError):
            continue
        for para_idx, para in enumerate(raw.split("\n\n")):
            para = para.strip()
            if len(para) < 200:
                continue
            docs.append(
                make_doc(para, source="gutenberg", offset=para_idx, url=url)
            )
            if len(docs) >= int(pool_size):
                return docs
    if not docs:
        raise RuntimeError("gutenberg fallback returned no documents")
    return docs


def local_fallback_docs(pool_size: int) -> List[Doc]:
    """Repo-local text, chunked. **Pipeline-validation only — not a corpus.**"""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    candidates = [
        os.path.join(root, name)
        for name in ("README.md", "PHASE1.md", "PHASE2.md", "PHASE3.md", "LICENSE")
    ]
    docs: List[Doc] = []
    for path in candidates:
        if not os.path.exists(path):
            continue
        with open(path, "r", encoding="utf-8", errors="replace") as handle:
            text = handle.read()
        for para_idx, para in enumerate(text.split("\n\n")):
            para = para.strip()
            if len(para) < 120:
                continue
            docs.append(
                make_doc(
                    para,
                    source="repo-local (pipeline-validation only)",
                    offset=para_idx,
                    url=os.path.basename(path),
                )
            )
            if len(docs) >= int(pool_size):
                return docs
    if not docs:  # pragma: no cover - the repo always has a README
        raise RuntimeError("repo-local fallback found no text")
    return docs


def fetch_pool(
    config: ProtoConfig, *, timeout: float = 30.0
) -> Tuple[List[Doc], Dict[str, Any]]:
    """Walk the pool ladder: c4/en -> Gutenberg -> repo-local text.

    Returns ``(docs, source_record)``. ``source_record`` records which rung won
    and every rung that was tried, so a degraded run is visible in the artifact
    rather than silent. A forced ``config.pool_source`` skips the network.
    """
    attempts: List[Dict[str, Any]] = []
    forced = config.pool_source
    if forced:
        if forced == "local":
            docs = local_fallback_docs(config.pool_size)
            return docs, {
                "pool_source": "repo-local (pipeline-validation only)",
                "forced": True,
                "attempts": attempts,
            }
        raise ValueError(f"unknown forced pool source: {forced!r}")
    if not config.allow_network:
        docs = local_fallback_docs(config.pool_size)
        attempts.append({"rung": "network", "ok": False, "reason": "disabled by --no-network"})
        return docs, {
            "pool_source": "repo-local (pipeline-validation only)",
            "forced": False,
            "attempts": attempts,
        }
    ladder = (
        ("c4/en (datasets-server rows API)", fetch_c4_docs),
        ("gutenberg", fetch_gutenberg_docs),
    )
    for name, fn in ladder:
        try:
            docs = fn(config.pool_size, timeout=timeout)
        except Exception as exc:  # noqa: BLE001 - the ladder exists for this
            attempts.append({"rung": name, "ok": False, "reason": f"{type(exc).__name__}: {exc}"})
            continue
        attempts.append({"rung": name, "ok": True, "reason": None, "docs": len(docs)})
        return docs, {"pool_source": name, "forced": False, "attempts": attempts}
    docs = local_fallback_docs(config.pool_size)
    attempts.append({"rung": "repo-local (pipeline-validation only)", "ok": True, "reason": None})
    return docs, {
        "pool_source": "repo-local (pipeline-validation only)",
        "forced": False,
        "attempts": attempts,
    }


# ---------------------------------------------------------------------------
# Chars-per-token (measured when a tokenizer asset loads, else an assumption)
# ---------------------------------------------------------------------------
#: Loaded tokenizers, keyed by path (the 49K BPE file is ~49K merges to parse).
_BPE_CACHE: Dict[str, Any] = {}


def chars_per_token(texts: Sequence[str]) -> Dict[str, Any]:
    """Chars-per-token: measured when a tokenizer loads, else an assumption band.

    The torch-free path loads the committed ``talos_1b_49k`` BPE file directly
    through ``tokenizer.tokenizer.ByteLevelBPETokenizer`` (the asset *registry*
    imports ``configs`` -> ``model`` -> torch, which is not installed here).
    """
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    try:  # pragma: no cover - depends on the repo's tokenizer asset
        from tokenizer.tokenizer import ByteLevelBPETokenizer  # noqa: PLC0415

        path = os.path.join(root, "assets", "tokenizers", "talos_1b_49k.json")
        tokenizer = _BPE_CACHE.get(path)
        if tokenizer is None:
            tokenizer = ByteLevelBPETokenizer.from_file(path)
            _BPE_CACHE[path] = tokenizer
        n_chars = sum(len(t) for t in texts)
        n_tokens = sum(len(tokenizer.encode(t)) for t in texts)
        if n_tokens <= 0:
            raise RuntimeError("tokenizer produced no tokens")
        return {
            "measured": True,
            "chars_per_token": round(n_chars / n_tokens, 4),
            "source": "assets/tokenizers/talos_1b_49k.json (torch-free BPE encode)",
            "n_chars": n_chars,
            "n_tokens": n_tokens,
        }
    except Exception as exc:  # noqa: BLE001 - any failure means "not measured"
        lo, hi = CHARS_PER_TOKEN_BAND
        return {
            "measured": False,
            "chars_per_token": None,
            "assumption_band": [lo, hi],
            "reason": f"{type(exc).__name__}: {exc}",
            "source": "assumption (no tokenizer asset loadable on this box)",
        }


# ---------------------------------------------------------------------------
# The prototype run
# ---------------------------------------------------------------------------
def run_prototype(
    config: Optional[ProtoConfig] = None,
    *,
    docs: Optional[Sequence[Doc]] = None,
    timer: Optional[StageTimer] = None,
    timeout: float = 30.0,
) -> Dict[str, Any]:
    """Run the whole prototype and return the artifact dictionary.

    ``docs`` bypasses the network (tests pass a local pool). Every stage is
    timed; nothing is estimated except the chars-per-token band, which is
    labelled as an assumption.
    """
    cfg = config or ProtoConfig()
    clock = timer or StageTimer()
    started = time.perf_counter()

    # ---- pool ------------------------------------------------------------
    if docs is None:
        with clock.stage("fetch"):
            pool, source = fetch_pool(cfg, timeout=timeout)
    else:
        pool = list(docs)
        source = {
            "pool_source": cfg.pool_source or "caller-supplied",
            "forced": True,
            "attempts": [],
        }
    if len(pool) > int(cfg.pool_size):
        pool = pool[: int(cfg.pool_size)]
    if docs is None:
        clock.add("fetch", 0.0, len(pool))
    n_docs = len(pool)
    total_chars = sum(len(d.text) for d in pool)

    # ---- hashed features + word ids (one pass) ---------------------------
    feat_cfg = FeatureConfig(char_ngrams=cfg.char_ngrams)
    feats: List[Dict[int, int]] = []
    ids: List[List[int]] = []
    n_words = 0
    with clock.stage("hash_features", count=n_docs):
        for doc in pool:
            feats.append(feature_counts(doc.text, feat_cfg))
            doc_ids = word_ids(doc.text)
            n_words += len(doc_ids)
            ids.append(doc_ids)

    splits = make_splits(n_docs, cfg)
    n_stage1 = max(1, int(round(len(splits.ref) * float(cfg.stage1_frac))))

    # ---- two-stage reference LM -----------------------------------------
    with clock.stage("ref_stage1", count=n_stage1):
        early = BigramLM.from_token_ids(
            [ids[i] for i in splits.ref[:n_stage1]], alpha=cfg.alpha
        )
    with clock.stage("ref_stage2", count=len(splits.ref)):
        late = BigramLM.from_token_ids([ids[i] for i in splits.ref], alpha=cfg.alpha)

    # ---- Δ over the label pool ------------------------------------------
    deltas: List[Optional[float]] = [None] * n_docs
    with clock.stage("delta_label", count=len(splits.label_pool)):
        for i in splits.label_pool:
            deltas[i] = delta_nats(early, late, ids[i])
    labelled = sorted(
        (i for i in splits.label_pool if deltas[i] is not None),
        key=lambda i: (deltas[i], i),
    )
    n_per_class = max(1, int(round(len(labelled) * float(cfg.label_frac))))
    negatives = labelled[:n_per_class]
    positives = labelled[-n_per_class:]
    examples_all: List[Tuple[int, int]] = [(i, 1) for i in positives] + [
        (i, 0) for i in negatives
    ]
    examples_all.sort()

    # ---- scorer: train on the labelled docs (10 % held out) -------------
    rnd = random.Random(int(cfg.seed) * 7919 + 17)
    shuffled = list(examples_all)
    rnd.shuffle(shuffled)
    n_scorer_val = max(1, int(round(len(shuffled) * float(cfg.scorer_val_frac))))
    scorer_val = shuffled[:n_scorer_val]
    scorer_train = shuffled[n_scorer_val:]
    train_examples = [
        (feats[i], label) for i, label in scorer_train if len(ids[i]) >= MIN_TRAIN_WORDS
    ]
    excluded = len(scorer_train) - len(train_examples)

    scorer = FastTextScorer(
        ScorerConfig(
            dim=int(cfg.dim), lr0=float(cfg.lr0), epochs=int(cfg.epochs),
            seed=int(cfg.seed), char_ngrams=bool(cfg.char_ngrams),
        )
    )
    scorer.short_docs_excluded = excluded
    with clock.stage("scorer_train", count=len(train_examples)):
        scorer.fit(train_examples)

    val_scores = [scorer.score_features(feats[i]) for i, _ in scorer_val]
    val_labels = [label for _, label in scorer_val]
    concordance = rank_agreement(val_scores, val_labels)
    platt = fit_platt(val_scores, val_labels)

    # ---- score the whole pool, select the top 30 % of main --------------
    scores: List[float] = [0.0] * n_docs
    with clock.stage("score_pool", count=n_docs):
        for i, doc in enumerate(pool):
            scores[i] = scorer.score_features(feats[i])
            if len(ids[i]) < MIN_TRAIN_WORDS:
                scorer.short_docs_scored += 1

    with clock.stage("select", count=len(splits.main)):
        splits.selected = select_top(scores, splits.main, cfg.select_frac)

    # ---- equal-budget harness check (circular) --------------------------
    with clock.stage("ab_harness", count=len(splits.selected) + len(splits.random_arm)):
        ab = equal_budget_ab(
            [ids[i] for i in splits.selected],
            [ids[i] for i in splits.random_arm],
            [ids[i] for i in splits.val],
            alpha=cfg.alpha,
        )

    cpt = chars_per_token([d.text for d in pool[:200]])
    total_cpu_s = clock.total_s() or (time.perf_counter() - started)

    def _mean(values: Sequence[float]) -> Optional[float]:
        return round(statistics.fmean(values), 6) if values else None

    sel_deltas = [deltas[i] for i in splits.selected if deltas[i] is not None]
    rnd_deltas = [deltas[i] for i in splits.random_arm if deltas[i] is not None]
    n_pool_with_delta = len(labelled)

    def _per_million(seconds: float, chars: int, tokens: Optional[int]) -> Dict[str, Any]:
        per_chars = round(seconds * 1e6 / chars, 4) if chars else None
        per_tokens = (
            round(seconds * 1e6 / tokens, 4) if tokens else None
        )
        return {"cpu_s_per_1m_chars": per_chars, "cpu_s_per_1m_tokens": per_tokens}

    tokens_measured = bool(cpt.get("measured"))
    n_tokens = (
        int(round(total_chars / cpt["chars_per_token"])) if tokens_measured else None
    )
    stage_table: Dict[str, Dict[str, Any]] = {}
    for name, entry in clock.to_dict().items():
        row = {
            "count": int(entry["count"]),
            "cpu_s": round(float(entry["cpu_s"]), 4),
        }
        row.update(_per_million(float(entry["cpu_s"]), total_chars, n_tokens))
        stage_table[name] = row

    artifact: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "experiment": EXPERIMENT_NAME,
        "timestamp_utc": utc_now(),
        "status": "ok",
        "provenance": {
            "host_python": platform.python_version(),
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "git_commit": git_commit(),
            "peak_rss_mib": peak_rss_mib(),
            "workers": 1,
            "implementation": "pure Python (stdlib only)",
        },
        "config": cfg.to_dict(),
        "pool": {
            "source": source,
            "n_docs": n_docs,
            "n_chars": total_chars,
            "n_words": n_words,
            "mean_chars_per_doc": round(total_chars / n_docs, 1) if n_docs else None,
            "provenance_sample": [d.provenance() for d in pool[:5]],
        },
        "splits": splits.to_dict(),
        "signal": {
            "kind": "bigram-LM surrogate Δ (tonight-only; NOT a transformer signal)",
            "alpha": float(cfg.alpha),
            "ref_stage1_docs": n_stage1,
            "ref_stage2_docs": len(splits.ref),
            "stage1_frac": float(cfg.stage1_frac),
            "label_frac": float(cfg.label_frac),
            "n_positives": len(positives),
            "n_negatives": len(negatives),
            "n_pool_with_delta": n_pool_with_delta,
            "delta_stats": {
                "min": round(min([deltas[i] for i in labelled]), 6) if labelled else None,
                "max": round(max([deltas[i] for i in labelled]), 6) if labelled else None,
                "mean": _mean([deltas[i] for i in labelled]),
                "median": round(statistics.median([deltas[i] for i in labelled]), 6)
                if labelled else None,
            },
            "early_lm": early.to_dict(),
            "late_lm": late.to_dict(),
        },
        "scorer": {
            **scorer.config_dict(),
            "scorer_val_docs": len(scorer_val),
            "scorer_train_docs": len(train_examples),
            "val_rank_agreement_auc": concordance,
            "platt": platt,
            "diagnostics": {
                "score_deciles": score_deciles(
                    scores, deltas, [len(d.text) for d in pool]
                ),
                "score_vs_length_spearman": spearman(
                    scores, [float(len(d.text)) for d in pool]
                ),
                "red_flag_threshold": (
                    "|spearman| > 0.5 means the scorer is mostly measuring "
                    "length, not content — treat any selection as invalid"
                ),
            },
        },
        "selection": {
            "quantile": float(cfg.select_frac),
            "n_selected": len(splits.selected),
            "n_main": len(splits.main),
            "selected_score_mean": _mean([scores[i] for i in splits.selected]),
            "main_score_mean": _mean([scores[i] for i in splits.main]),
            "selected_delta_mean": _mean(sel_deltas),
            "random_delta_mean": _mean(rnd_deltas),
        },
        "stages": stage_table,
        "budget": {
            "cpu_s_total": round(total_cpu_s, 4),
            "cpu_s_per_1m_chars": round(total_cpu_s * 1e6 / total_chars, 4)
            if total_chars else None,
            "cpu_s_per_1m_tokens": round(total_cpu_s * 1e6 / n_tokens, 4)
            if n_tokens else None,
            "chars_per_token": cpt,
            "scorer_train_cpu_s": stage_table.get("scorer_train", {}).get("cpu_s"),
            "pool_scan_cpu_s": stage_table.get("score_pool", {}).get("cpu_s"),
            "fetch_cpu_s": stage_table.get("fetch", {}).get("cpu_s"),
            "extrapolation": (
                "linear, single worker, wall ≈ CPU-s; a 10x larger pool is "
                "≈10x the measured CPU-seconds. No GPU number is implied."
            ),
        },
        "bottom_line": {
            "selected_minus_random_mean_delta_nats": (
                round(statistics.fmean(sel_deltas) - statistics.fmean(rnd_deltas), 6)
                if sel_deltas and rnd_deltas else None
            ),
            "unique_bigram_ratio_selected": ab["unique_bigram_ratio_selected"],
            "unique_bigram_ratio_random": ab["unique_bigram_ratio_random"],
            "harness_delta_nll_nats": ab["selected_minus_random_nll_nats"],
            "harness_circular": True,
            "harness_label": ab["label"],
            "not_measured": [
                "no transformer was trained or evaluated",
                "no downstream-loss delta was computed",
                "no GPU timing exists for this pipeline",
            ],
        },
        "ab_harness": ab,
        "claims": {
            "forbidden_phrases": list(FORBIDDEN_CLAIMS),
            "not_claimed": list(NOT_CLAIMED),
            "what_a_real_replication_needs": [
                "a transformer Δloss signal (not a bigram surrogate)",
                "the paper's scale (its 30B-vs-300B comparison is not replicated here)",
                "constants re-derived from the PDF rather than remembered",
            ],
        },
        "wall_s": round(time.perf_counter() - started, 3),
    }
    artifact["claims"]["forbidden_present"] = check_forbidden_claims(
        json.dumps(artifact, sort_keys=True)
    )
    return artifact


# ---------------------------------------------------------------------------
# Forbidden-claims enforcement
# ---------------------------------------------------------------------------
def check_forbidden_claims(text: str) -> List[Dict[str, str]]:
    """Return claim-shaped phrases found in ``text`` (disclaimer lines ignored).

    A line that also carries a negation (``no``, ``not``, ``never``, ...) is a
    disclaimer, not a claim, and is skipped — otherwise the artifact's own
    "what this does NOT show" section would flag itself.
    """
    violations: List[Dict[str, str]] = []
    for line in text.splitlines():
        low = line.lower()
        if any(tok in low for tok in _NEGATION_TOKENS):
            continue
        for phrase in FORBIDDEN_CLAIMS:
            if phrase in low:
                violations.append({"phrase": phrase, "line": line.strip()[:200]})
    return violations


# ---------------------------------------------------------------------------
# Artifact rendering
# ---------------------------------------------------------------------------
def render_markdown(results: Dict[str, Any]) -> str:
    """Human-readable rendering of the artifact (same numbers, same caveats)."""
    pool = results.get("pool", {})
    budget = results.get("budget", {})
    bottom = results.get("bottom_line", {})
    sel = results.get("selection", {})
    scorer = results.get("scorer", {})
    diag = scorer.get("diagnostics", {})
    cpt = budget.get("chars_per_token", {})
    lines: List[str] = []
    lines.append("# PreSelect-style CPU prototype — measured selection overhead")
    lines.append("")
    lines.append(
        f"(schema v{results.get('schema_version')}, experiment "
        f"`{results.get('experiment')}`, {results.get('timestamp_utc')})."
    )
    lines.append("")
    lines.append("## What this is")
    lines.append("")
    lines.append(
        "A torch-free re-implementation of the PreSelect selection stage: a "
        "fastText-style supervised scorer trained on weak labels derived from a "
        "**bigram-LM surrogate signal**, used to pick the top "
        f"top {float(sel.get('quantile') or 0.0):.0%} of a document pool. The purpose is to measure "
        "what the selection stage costs on CPU; it says nothing about Argo-1B."
    )
    lines.append("")
    lines.append("## What this is NOT")
    lines.append("")
    for item in results.get("claims", {}).get("not_claimed", []):
        lines.append(f"- {item}")
    lines.append("")
    lines.append("## Pool and splits")
    lines.append("")
    lines.append(
        f"- source: `{pool.get('source', {}).get('pool_source')}`"
        f" ({pool.get('n_docs')} docs, {pool.get('n_chars')} chars)"
    )
    splits = results.get("splits", {})
    lines.append(
        f"- val {splits.get('n_val')} / main {splits.get('n_main')} / "
        f"R {splits.get('n_ref')} / label pool {splits.get('n_label_pool')} / "
        f"selected {splits.get('n_selected')} / random arm {splits.get('n_random_arm')}"
    )
    lines.append(
        f"- labels: {results.get('signal', {}).get('n_positives')} positive / "
        f"{results.get('signal', {}).get('n_negatives')} negative "
        "(top/bottom quantile of Δ)"
    )
    lines.append("")
    lines.append("## Measured overhead per stage")
    lines.append("")
    lines.append(
        "| stage | count | CPU-s | CPU-s / 1M chars | CPU-s / 1M tokens |"
    )
    lines.append("| --- | ---: | ---: | ---: | ---: |")
    for name, row in results.get("stages", {}).items():
        lines.append(
            f"| {name} | {row.get('count')} | {row.get('cpu_s')} | "
            f"{row.get('cpu_s_per_1m_chars')} | {row.get('cpu_s_per_1m_tokens')} |"
        )
    lines.append("")
    lines.append(
        f"- total: {budget.get('cpu_s_total')} CPU-s "
        f"({budget.get('cpu_s_per_1m_chars')} s/1M chars, "
        f"{budget.get('cpu_s_per_1m_tokens')} s/1M tokens)"
    )
    lines.append(
        f"- scorer training: {budget.get('scorer_train_cpu_s')} CPU-s; "
        f"pool scan: {budget.get('pool_scan_cpu_s')} CPU-s; "
        f"fetch: {budget.get('fetch_cpu_s')} CPU-s (reported separately)"
    )
    lines.append(
        f"- chars/token: "
        + (
            f"{cpt.get('chars_per_token')} (measured, {cpt.get('source')})"
            if cpt.get("measured")
            else f"not measured — assumption band {cpt.get('assumption_band')}"
        )
    )
    lines.append(
        f"- peak RSS: {results.get('provenance', {}).get('peak_rss_mib')} MiB; "
        f"{results.get('provenance', {}).get('implementation')}, "
        f"{results.get('provenance', {}).get('workers')} worker"
    )
    lines.append(
        "- extrapolation: linear in characters, single worker, wall ≈ CPU-s; "
        "no GPU number is implied by these timings."
    )
    lines.append("")
    lines.append("## Signal diagnostics (red flags first)")
    lines.append("")
    lines.append(
        f"- score vs document length (Spearman): "
        f"{diag.get('score_vs_length_spearman')} — {diag.get('red_flag_threshold')}"
    )
    lines.append(
        f"- scorer held-out concordance (AUC): {scorer.get('val_rank_agreement_auc')}"
    )
    platt = scorer.get("platt", {})
    lines.append(
        f"- Platt scaling (diagnostic only, never used for selection): "
        f"a={platt.get('a')}, b={platt.get('b')}"
    )
    lines.append("")
    lines.append("| score decile | n | mean score | mean Δ (nats/token) | mean chars |")
    lines.append("| --- | ---: | ---: | ---: | ---: |")
    for row in diag.get("score_deciles", []):
        lines.append(
            f"| {row.get('decile')} | {row.get('n')} | {row.get('mean_score')} | "
            f"{row.get('mean_delta_nats')} | {row.get('mean_chars')} |"
        )
    lines.append("")
    lines.append("## Bottom line")
    lines.append("")
    lines.append(
        f"- selected − random mean Δ: "
        f"{bottom.get('selected_minus_random_mean_delta_nats')} nats/token "
        "(surrogate signal, same family that made the labels)"
    )
    lines.append(
        f"- unique-bigram ratio: selected "
        f"{bottom.get('unique_bigram_ratio_selected')} vs random "
        f"{bottom.get('unique_bigram_ratio_random')}"
    )
    lines.append(
        f"- equal-budget harness Δ (mean NLL, selected − random): "
        f"{bottom.get('harness_delta_nll_nats')} nats/token — "
        f"**{bottom.get('harness_label')}**"
    )
    lines.append("")
    lines.append("## What was not measured / not claimed")
    lines.append("")
    for item in bottom.get("not_measured", []):
        lines.append(f"- {item}")
    lines.append("")
    return "\n".join(lines)


def write_atomic(path: str, text: str) -> None:
    """Write ``text`` to ``path`` atomically (tmp file + ``os.replace``)."""
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def write_artifacts(
    results: Dict[str, Any], *, json_path: str, md_path: str
) -> Tuple[str, str]:
    """Write the JSON + Markdown artifacts atomically; return both paths."""
    write_atomic(json_path, json.dumps(results, indent=2, sort_keys=False) + "\n")
    write_atomic(md_path, render_markdown(results) + "\n")
    return json_path, md_path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def make_arg_parser() -> "Any":
    """Command-line interface (``python -m ddm.preselect``)."""
    import argparse

    parser = argparse.ArgumentParser(
        prog="python -m ddm.preselect",
        description=(
            "PreSelect-style CPU prototype: train a fastText-style scorer on "
            "bigram-LM surrogate labels, select a pool subset, and measure what "
            "the selection stage costs. Torch-free; no GPU, no transformer."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--pool-size", type=int, default=2000,
                        help="pool documents (20000 = the c4/en max, ~50M chars)")
    parser.add_argument("--quick", action="store_true",
                        help="400-document run (tests / smoke)")
    parser.add_argument("--seed", type=int, default=0, help="run seed")
    parser.add_argument("--epochs", type=int, default=10,
                        help="scorer training epochs")
    parser.add_argument("--dim", type=int, default=EMBED_DIM,
                        help="scorer embedding width")
    parser.add_argument("--lr0", type=float, default=0.3, help="initial SGD lr")
    parser.add_argument("--alpha", type=float, default=1.0,
                        help="bigram-LM interpolation alpha")
    parser.add_argument("--label-frac", type=float, default=0.20,
                        help="top/bottom fraction of Δ used as labels")
    parser.add_argument("--select-frac", type=float, default=0.30,
                        help="top fraction of main selected by the scorer")
    parser.add_argument("--char-ngrams", action="store_true",
                        help="enable char n-gram features (off by default)")
    parser.add_argument("--no-network", action="store_true",
                        help="skip c4/en + Gutenberg; use repo-local text "
                             "(pipeline-validation only)")
    parser.add_argument("--timeout", type=float, default=30.0,
                        help="per-request network timeout (seconds)")
    parser.add_argument("--json-out", default=os.path.join(
        "benchmarks", "preselect-proto-cpu.json"))
    parser.add_argument("--md-out", default=os.path.join(
        "benchmarks", "preselect-proto-cpu.md"))
    parser.add_argument("--print-json", action="store_true",
                        help="print the artifact JSON to stdout")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the prototype and write both artifacts."""
    args = make_arg_parser().parse_args(argv)
    config = ProtoConfig(
        seed=args.seed,
        pool_size=args.pool_size,
        alpha=args.alpha,
        label_frac=args.label_frac,
        select_frac=args.select_frac,
        dim=args.dim,
        lr0=args.lr0,
        epochs=args.epochs,
        char_ngrams=args.char_ngrams,
        allow_network=not args.no_network,
    ).with_quick(bool(args.quick))
    results = run_prototype(config, timeout=args.timeout)
    write_artifacts(results, json_path=args.json_out, md_path=args.md_out)
    violations = check_forbidden_claims(
        render_markdown(results) + json.dumps(results, sort_keys=True)
    )
    if violations:
        print("error: forbidden claim found in the artifact:", file=sys.stderr)
        for violation in violations:
            print(f"  - {violation['phrase']}: {violation['line']}", file=sys.stderr)
        return 2
    budget = results["budget"]
    print(
        f"[preselect] {results['pool']['n_docs']} docs, "
        f"{results['pool']['n_chars']} chars, {budget['cpu_s_total']} CPU-s total "
        f"({budget['cpu_s_per_1m_chars']} s/1M chars)"
    )
    print(f"[preselect] wrote {args.json_out} and {args.md_out}")
    if args.print_json:
        print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    raise SystemExit(main())
