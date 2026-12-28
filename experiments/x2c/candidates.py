"""X2C candidate registry: one identifiable, reversible entry per candidate.

Every Phase 1 candidate from spec §2 is registered with its hypothesis
hygiene fields (expected memory mechanism, throughput cost/benefit, whether it
touches the active decode path, extra memory introduced, correctness risk,
where it should/should not help, and the evidence that accepts/rejects it).
The harness only benchmarks names present here, and the registry is the
single source of truth for the matrix rows.
"""
from __future__ import annotations

from typing import Any, Dict, List

PHASE0_ARMS: Dict[str, Dict[str, Any]] = {
    "T0": {"kind": "control", "phase": 0, "exact": True, "description": "resident KV baseline (per-session KVCache)"},
    "TALLX1": {"kind": "control", "phase": 0, "exact": True, "description": "TALL control (OptimizedTieredKVCache, TALL flags untouched)"},
}

PHASE1: Dict[str, Dict[str, Any]] = {
    "X2C-D8": {
        "kind": "cache",
        "bank": "D8",
        "hypothesis": "bounded tail slabs avoid repeated suffix cloning and growing concatenations",
        "memory_mechanism": "eliminates repeated suffix materialization during block splitting",
        "throughput_expectation": "positive or neutral on W1 (fewer bytes copied); never changes I/O volume",
        "active_decode_path": True,
        "extra_memory": "unused tail slab capacity charged as staging",
        "correctness_risk": "slab lifetime under asynchronous writes; exact bytes required",
        "helps": ["W1", "W2", "W3", "W4", "W5"],
        "not_helps": "cells whose footprint is dominated by genuine resident KV",
        "evidence": "copy census before/after + W1 TPR delta + exact greedy",
        "factory": "cache:X2C-D8",
    },
    "X2C-STAGE": {
        "kind": "cache",
        "bank": "D1",
        "hypothesis": "a fixed-size staging pool keeps DDM buffers bounded instead of growing with prefix",
        "memory_mechanism": "caps retained read/write staging at slots*slot_bytes + write budget; declared in ledger",
        "throughput_expectation": "small negative: extent reads are chunked through the pool",
        "active_decode_path": True,
        "extra_memory": "1 x 256 KiB fleet read pool + transient 256 KiB write chunk and serialization",
        "correctness_risk": "single dispatcher serializes, never drop or corrupt a read",
        "helps": ["W1", "W2", "W4", "W5"],
        "not_helps": "cells where the prefix is short enough that TALLX1 staging is already small",
        "evidence": "staging bytes constant vs context length + pool wait/fallback counters",
        "factory": "cache:X2C-STAGE",
    },
    "X2C-IO": {
        "kind": "cache",
        "bank": "D3",
        "hypothesis": "one vectored read per contiguous extent per step reduces syscall/queue overhead",
        "memory_mechanism": "extent buffers are released at the step boundary; retained staging is 0 between steps",
        "throughput_expectation": "positive at long context/restore; read amplification is measured",
        "active_decode_path": True,
        "extra_memory": "one step's extent span (bounded by the prefix); released each step",
        "correctness_risk": "extent gap handling and iovec ordering; exact bytes required",
        "helps": ["W1", "W2", "W5"],
        "not_helps": "prefix-heavy cells where sharing, not I/O, dominates",
        "evidence": "read-size histogram, extent count, restore latency, W5 TPR",
        "factory": "cache:X2C-IO",
    },
    "X2C-IO-COLD": {
        "kind": "cache",
        "bank": "D6",
        "hypothesis": "DONTNEED after every write and read makes attributable page cache ~0",
        "memory_mechanism": "removes DDM-attributable page cache from the host footprint",
        "throughput_expectation": "negative on warm-page reads; that is the honest cold-path cost",
        "active_decode_path": True,
        "extra_memory": "none; O_DIRECT probe recorded",
        "correctness_risk": "advisory eviction only; data remains in the file",
        "helps": ["W2", "W4", "W5"],
        "not_helps": "cells with no cold-tier traffic",
        "evidence": "mincore attributable page cache before/after + O_DIRECT support + W2 MR",
        "factory": "cache:X2C-IO-COLD",
    },
    "X2C-IDLE": {
        "kind": "session",
        "bank": "A1+A3",
        "hypothesis": "idle sessions can leave RAM entirely (active resident KV, used portion spilled on idle)",
        "memory_mechanism": "evict idle sessions after two-stage hysteresis; active sessions are never selected",
        "throughput_expectation": "return TTFT increases unless restore is hidden; active decode unaffected",
        "active_decode_path": False,
        "extra_memory": "one sidecar file per evicted session (SSD, counted); idle metadata",
        "correctness_risk": "partial tail must be restored exactly; guardrail test for active KV",
        "helps": ["W2", "W4", "W5"],
        "not_helps": "W1/W3 where every session stays active",
        "evidence": "W2/W4 MR + TPR + guardrail test + restore bytes",
        "factory": "session:X2C-IDLE",
    },
    "X2C-RESTORE": {
        "kind": "session",
        "bank": "A2 (heuristic)",
        "hypothesis": "queued reactivation signals can hide restore before the next request",
        "memory_mechanism": "same as IDLE; prefetch temporarily re-inflates RAM until the request arrives",
        "throughput_expectation": "lower reactivation TTFT, at the cost of false-positive bytes",
        "active_decode_path": False,
        "extra_memory": "prefetched KV resident before use; counted as RAM until consumed",
        "correctness_risk": "prefetch must not alter KV; false positives are waste, not corruption",
        "helps": ["W2", "W5"],
        "not_helps": "unpredictable reactivation patterns",
        "evidence": "false-positive bytes, restore misses, W2/W5 TTFT",
        "factory": "session:X2C-RESTORE",
    },
    "X2C-RESTORE-oracle": {
        "kind": "session",
        "bank": "A2 (trace oracle, oracle-assisted)",
        "hypothesis": "an upper bound on predictive restore: the trace reveals the next activation",
        "memory_mechanism": "same as IDLE, with just-in-time restore from the oracle",
        "throughput_expectation": "best attainable restore latency for this policy family",
        "active_decode_path": False,
        "extra_memory": "same as X2C-RESTORE",
        "correctness_risk": "same as X2C-RESTORE",
        "helps": ["W2", "W5"],
        "not_helps": "anything without future knowledge; NOT a deployable candidate",
        "evidence": "oracle row labeled oracle-assisted; false positives, restore misses, TTFT",
        "factory": "session:X2C-RESTORE-oracle",
    },
    "X2C-PFX": {
        "kind": "session",
        "bank": "B1+B3+B5",
        "hypothesis": "an app-declared shared prefix is stored once and referenced by all sessions",
        "memory_mechanism": "shared immutable prefix bytes are reference counted; private tails only",
        "throughput_expectation": "positive: prefix prefill work is avoided after the first session",
        "active_decode_path": True,
        "extra_memory": "one shared prefix copy + reference metadata",
        "correctness_risk": "strict reuse-key/config invalidation; concurrent readers must be exact",
        "helps": ["W3", "W4"],
        "not_helps": "workloads without a reusable prefix",
        "evidence": "W3 MR + concurrent-reader test + invalidation test",
        "factory": "session:X2C-PFX",
    },
    "X2C-PFX-COW": {
        "kind": "session",
        "bank": "B4",
        "hypothesis": "sharing a partial tail block too (copy-on-write) increases shared bytes safely",
        "memory_mechanism": "immutable shared blocks including a partial block; private copies only on divergence",
        "throughput_expectation": "neutral; no per-step locks",
        "active_decode_path": True,
        "extra_memory": "COW copies of private tails after divergence",
        "correctness_risk": "lifetime/refcount underflow and aliasing; divergence-heavy test",
        "helps": ["W3", "W4"],
        "not_helps": "workloads where the prefix is already block aligned",
        "evidence": "divergence cell bytes + lifetime test + W3/W4 MR",
        "factory": "session:X2C-PFX-COW",
    },
    "X2C-ADMIT": {
        "kind": "session",
        "bank": "A5",
        "hypothesis": "recompute can beat restore for short/slow-to-read sessions",
        "memory_mechanism": "recompute lets cold state be discarded instead of retained",
        "throughput_expectation": "positive on W5 if prefill is cheaper than the measured restore",
        "active_decode_path": False,
        "extra_memory": "recompute activations only; cold bytes may be dropped",
        "correctness_risk": "recomputed KV must be exact; admission estimate error is measured",
        "helps": ["W5", "W2"],
        "not_helps": "long prefixes on a loaded accelerator",
        "evidence": "W5 TPR/TTFT + estimated-vs-actual error + discarded cold bytes",
        "factory": "session:X2C-ADMIT",
    },
}

PHASE2 = {
    'X2C-COLD-COMP': dict(bank='C1+C6', exact=True, policy='zlib/raw idle spill'),
    'X2C-ADMIT-2': dict(bank='E3', exact=True, policy='tier budgets / LRU control'),
    'X2C-E2': dict(bank='E2', exact=True, policy='cost-weighted reuse vs LRU'),
    'X2C-A4': dict(bank='A4', exact=True, policy='quota and renewable idle lease'),
    'X2C-E5': dict(bank='E5', exact=True, policy='pressure-driven warm target'),
    'X2C-Q8': dict(bank='C2+C3', exact=False, policy='approximate int8 host KV'),
    'X2C-D4': dict(bank='D4', exact=True, policy='bounded dispatch-order read ahead'),
}

PHASE2B = {
    'X2C-D4': PHASE2['X2C-D4'],
    'X2C-D4+A4': dict(bank='D4+A4', exact=True, policy='dispatch-order read ahead with A4 leases'),
    'X2C-A4': PHASE2['X2C-A4'],
}

PHASE2C = {
    'X2C-D4+A4': PHASE2B['X2C-D4+A4'],
    'X2C-D4+A4+TRUNC': dict(bank='D4+A4', exact=True, policy='verified truncate and queued replay'),
    'X2C-A4+TRUNC': dict(bank='A4', exact=True, policy='verified truncate and demand replay'),
}

ALL_CANDIDATES: Dict[str, Dict[str, Any]] = {**PHASE0_ARMS, **PHASE1, **PHASE2, **PHASE2B, **PHASE2C}


def build_arm(name: str, model: Any) -> Any:
    """Instantiate one arm's manager.  Never mutates TALLX1/T0."""
    if name == "T0":
        from experiments.x2c.sessions import ResidentT0Manager

        return ResidentT0Manager(model)
    if name == "TALLX1":
        from experiments.x2c.sessions import Tallx1ControlManager

        return Tallx1ControlManager(model)
    if name == "TALLX2-PFX-COW":
        from experiments.x2c.tallx2 import PublicCacheManager

        return PublicCacheManager(model)
    if name == 'X2C-Q8':
        from experiments.x2c.q8 import Q8Manager
        return Q8Manager(model)
    if name == 'X2C-D4+A4':
        from experiments.x2c.policies import ScheduledLeaseManager
        return ScheduledLeaseManager(model)
    if name in PHASE2C:
        from experiments.x2c.eviction import BareTruncate, ScheduledTruncate
        return {m.candidate: m for m in (BareTruncate, ScheduledTruncate)}[name](model)
    if name in PHASE2:
        from experiments.x2c.cold import ColdCompressionManager
        from experiments.x2c.policies import (BudgetManager, UtilityManager, LeaseManager,
                                              PressureManager, SchedulerManager)
        managers = (ColdCompressionManager, BudgetManager, UtilityManager, LeaseManager,
                    PressureManager, SchedulerManager)
        return {m.candidate: m for m in managers}[name](model)
    spec = PHASE1.get(name)
    if spec is None:
        raise ValueError(f"unknown arm {name!r}")
    kind, _, ident = spec["factory"].partition(":")
    if kind == "session":
        from experiments.x2c.sessions import build_session_candidate

        return build_session_candidate(ident, model)
    if kind == "cache":
        from experiments.x2c.sessions import CandidateCacheManager
        return CandidateCacheManager(model, ident)
    raise ValueError(f"bad factory spec for {name}: {spec['factory']}")


def candidate_names(include_oracle: bool = True) -> List[str]:
    names = list(PHASE1)
    if not include_oracle:
        names = [n for n in names if n != "X2C-RESTORE-oracle"]
    return names