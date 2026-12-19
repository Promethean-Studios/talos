"""TALLX2 candidate development (X2C) — Phase 0 harness + Phase 1 candidates.

Additive only: this package imports the frozen TALLX1 implementation
(:mod:`experiments.ddm_kv_cache`, :mod:`experiments.ddm_kv_tier_opt`) and never
modifies it.  The X2C qualification protocol (owner directive 2026-12-15, spec
``/home/team/shared/tasks/tallx2-x2c-spec.md``) is implemented here:

* :mod:`experiments.x2c.accounting` — full host-memory ledger, attributable
  page-cache measurement, paired statistics;
* :mod:`experiments.x2c.traces` — the five fixed, seeded, on-disk workload
  traces (W1..W5);
* :mod:`experiments.x2c.caches` — Phase 1 cache-level candidates
  (X2C-D8, X2C-STAGE, X2C-IO, X2C-IO-COLD);
* :mod:`experiments.x2c.sessions` — Phase 1 session-level candidates
  (X2C-IDLE, X2C-RESTORE[-oracle], X2C-PFX, X2C-PFX-COW, X2C-ADMIT);
* :mod:`experiments.x2c.candidates` — the candidate registry and arm builder;
* :mod:`experiments.x2c.harness` — trace execution, correctness, TPR/MR.

Nothing here is a TALLX2 label: that label is only earned by the Phase 4
release gate (MR >= 90% AND TPR >= 90% per cell, exact mode).
"""
from __future__ import annotations

SCHEMA_VERSION = 1
EXPERIMENT_NAME = "talos-x2c-phase0-phase1"

# Owner hard gate (per cell, simultaneous).
MR_MIN = 0.90
TPR_MIN = 0.90

# Qualification protocol constants.
WARMUP_RUNS = 2
PAIRED_REPEATS = 5
BOOTSTRAP_SAMPLES = 10_000

CELLS = ("W1", "W2", "W3", "W4", "W5")
