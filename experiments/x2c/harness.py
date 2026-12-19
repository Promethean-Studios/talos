"""X2C Phase 0 qualification harness.

Runs the five fixed traces (W1..W5) for the T0 resident baseline, the TALLX1
control and each X2C arm.  Every arm is executed ``repeats`` times, paired with
a T0 run in the same order-alternating schedule used by the TALLX1 study
(2 warmups excluded).  The harness records:

* full per-arm memory ledgers at the fixed trace measure step,
* useful output tok/s (first submission -> last completion, queue + prefill +
  decode + DDM I/O), prefill/decode tok/s, TTFT and inter-token percentiles,
* exact-greedy continuation equality against the resident baseline on every
  session of every repeat,
* paired TPR with bootstrap 95% CIs and per-cell MR with the denominator
  stated explicitly.
"""
from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from experiments.x2c import (
    BOOTSTRAP_SAMPLES,
    CELLS,
    EXPERIMENT_NAME,
    MR_MIN,
    PAIRED_REPEATS,
    SCHEMA_VERSION,
    TPR_MIN,
    WARMUP_RUNS,
)
from experiments.x2c import accounting
from experiments.x2c.candidates import ALL_CANDIDATES, PHASE0_ARMS, PHASE1, build_arm, candidate_names
from experiments.x2c.traces import load_all, load_trace, submission_steps

HONESTY_THRESHOLD_MIN_BYTES = 2 * 1024 * 1024
HONESTY_THRESHOLD_FRACTION = 0.10


def build_model(trace: Dict[str, Any]) -> Any:
    """Deterministic tiny model pinned per trace (weights identical every arm)."""
    from configs.presets import tiny_config
    from model import TalosGPT
    from model.utils import set_seed

    cfg = tiny_config().derive()
    cfg.max_seq_len = int(trace["model"]["max_seq_len"])
    set_seed(20261215)
    model = TalosGPT(cfg)
    model.eval()
    return model


def model_fingerprint(model: Any) -> str:
    import hashlib

    h = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        h.update(name.encode())
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def _next_activation_map(trace: Dict[str, Any]) -> Dict[int, Dict[str, int]]:
    """step -> {session_id: its next activation start strictly after step}."""
    by_session = {s["id"]: [a["start"] for a in s["activations"]] for s in trace["sessions"]}
    out: Dict[int, Dict[str, int]] = {}
    for step in range(trace["total_steps"]):
        m: Dict[str, int] = {}
        for sid, starts in by_session.items():
            future = [x for x in starts if x > step]
            if future:
                m[sid] = min(future)
        out[step] = m
    return out


def _decode_maps(trace: Dict[str, Any]) -> Tuple[Dict[int, List[Tuple[str, int]]], Dict[int, List[Tuple[str, int]]]]:
    """step -> [(session, activation_index)] for first emissions and decodes."""
    first: Dict[int, List[Tuple[str, int]]] = {}
    decodes: Dict[int, List[Tuple[str, int]]] = {}
    for s in trace["sessions"]:
        for idx, act in enumerate(s["activations"]):
            start, n = int(act["start"]), int(act["tokens"])
            if idx == 0:
                first.setdefault(start, []).append((s["id"], idx))
                for step in range(start + 1, start + n):
                    decodes.setdefault(step, []).append((s["id"], idx))
            else:
                first.setdefault(start, []).append((s["id"], idx))
                for step in range(start + 1, start + n):
                    decodes.setdefault(step, []).append((s["id"], idx))
    return first, decodes


def _session_meta(trace: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    return {s["id"]: s for s in trace["sessions"]}


def run_trace_arm(trace: Dict[str, Any], arm: str, model: Any, keep_outputs: bool = True) -> Dict[str, Any]:
    """Execute one arm over one trace; returns timings, correctness, ledger."""
    torch.set_num_threads(1)
    manager = build_arm(arm, model)
    sessions = _session_meta(trace)
    first_map, decode_map = _decode_maps(trace)
    oracle = _next_activation_map(trace)
    continuations: Dict[str, List[int]] = {sid: [] for sid in sessions}
    ttft_ms: Dict[str, float] = {}
    inter_token_ms: List[float] = []
    per_activation_ttft: List[Dict[str, Any]] = []
    last_token: Dict[str, int] = {}
    prefill_s = 0.0
    decode_s = 0.0
    decode_calls = 0
    prefill_calls = 0
    completions = 0
    expected_completions = len(sessions)
    ledger_snapshot: Dict[str, Any] = {}
    correctness_internal = True
    baseline_rss = int(accounting.process_memory().get("rss_bytes") or 0)
    sampler = accounting.RSSSampler(interval_s=0.001)
    t_first_submission: Optional[float] = None
    t_last_completion: Optional[float] = None
    with sampler:
        for step in range(int(trace["total_steps"])):
            step_start = time.perf_counter()
            if t_first_submission is None and (first_map.get(step) or decode_map.get(step)):
                t_first_submission = step_start
            manager.begin_step(step, [], oracle_next=oracle.get(step))
            # -- submissions / reactivation first emissions -------------------
            for sid, act_idx in first_map.get(step, []):
                meta = sessions[sid]
                act = meta["activations"][act_idx]
                prompt = torch.tensor(meta["prompt"], dtype=torch.long).view(1, -1)
                is_first_activation = act_idx == 0
                t0 = time.perf_counter()
                if is_first_activation:
                    logits = manager.prefill(
                        sid,
                        prompt,
                        torch.zeros((1, 1), dtype=torch.long),  # prefill ignores the first-token arg
                        reuse_key=meta.get("reuse_key"),
                        prefix_len=int(meta.get("prefix_len", 0)),
                        session_max_len=int(trace["model"]["max_seq_len"]),
                    )
                    prefill_s += time.perf_counter() - t0
                    prefill_calls += 1
                    if logits is None:
                        raise RuntimeError(f"{arm}: no prefill logits for {sid}")
                    tok = int(logits[0, -1, :].argmax())
                else:
                    # Later activation: the first output token of this burst is
                    # produced by a decode step at this same step.
                    tok_tensor = torch.tensor([[last_token[sid]]], dtype=torch.long)
                    out = manager.decode(sid, tok_tensor)
                    decode_s += time.perf_counter() - t0
                    decode_calls += 1
                    tok = int(out[0, -1, :].argmax())
                    elapsed_ms = (time.perf_counter() - step_start) * 1000.0
                    ttft_ms[f"{sid}#{act_idx}"] = elapsed_ms
                    per_activation_ttft.append(
                        {"session": sid, "activation": act_idx, "step": step,
                         "ttft_ms": elapsed_ms, "kind": "decode_reactivation"}
                    )
                    last_token[sid] = tok
                    if keep_outputs:
                        continuations[sid].append(tok)
                    if len(continuations[sid]) == sum(a["tokens"] for a in meta["activations"]):
                        completions += 1
                        t_last_completion = time.perf_counter()
                    continue
                elapsed_ms = (time.perf_counter() - step_start) * 1000.0
                ttft_ms[f"{sid}#{act_idx}"] = elapsed_ms
                per_activation_ttft.append(
                    {"session": sid, "activation": act_idx, "step": step, "ttft_ms": elapsed_ms, "kind": "prefill"}
                )
                last_token[sid] = tok
                if keep_outputs:
                    continuations[sid].append(tok)
                if len(continuations[sid]) == sum(a["tokens"] for a in meta["activations"]):
                    completions += 1
                    t_last_completion = time.perf_counter()
            # -- decode steps ---------------------------------------------------
            for sid, act_idx in decode_map.get(step, []):
                meta = sessions[sid]
                is_first_emission = len(continuations[sid]) == sum(
                    a["tokens"] for a in meta["activations"][:act_idx]
                )
                t0 = time.perf_counter()
                tok_tensor = torch.tensor([[last_token[sid]]], dtype=torch.long)
                out = manager.decode(sid, tok_tensor)
                dt = time.perf_counter() - t0
                decode_s += dt
                decode_calls += 1
                nxt = int(out[0, -1, :].argmax())
                if is_first_emission:
                    elapsed_ms = (time.perf_counter() - step_start) * 1000.0
                    ttft_ms[f"{sid}#{act_idx}"] = elapsed_ms
                    per_activation_ttft.append(
                        {"session": sid, "activation": act_idx, "step": step, "ttft_ms": elapsed_ms,
                         "kind": "decode_reactivation"}
                    )
                else:
                    inter_token_ms.append(dt * 1000.0)
                last_token[sid] = nxt
                if keep_outputs:
                    continuations[sid].append(nxt)
                if len(continuations[sid]) == sum(a["tokens"] for a in meta["activations"]):
                    completions += 1
                    t_last_completion = time.perf_counter()
            manager.end_step(step)
            if step == int(trace["measure_step"]):
                ledger_snapshot = _snapshot_ledger(manager, sampler, baseline_rss, arm)
    elapsed = (t_last_completion - t_first_submission) if (t_first_submission and t_last_completion) else float("nan")
    total_tokens = int(trace["expected_output_tokens"])
    useful_tps = total_tokens / elapsed if elapsed and elapsed > 0 else 0.0
    stats = manager.stats()
    result: Dict[str, Any] = {
        "arm": arm,
        "cell": trace["cell"],
        "trace_sha256": trace["trace_sha256"],
        "elapsed_s": elapsed,
        "output_tokens": total_tokens,
        "useful_output_tokens_per_s": useful_tps,
        "prefill_s": prefill_s,
        "decode_s": decode_s,
        "prefill_calls": prefill_calls,
        "decode_calls": decode_calls,
        "prefill_tokens_per_s": (sum(len(s["prompt"]) for s in sessions.values()) / prefill_s)
        if prefill_s > 0 else 0.0,
        "decode_tokens_per_s": (decode_calls / decode_s) if decode_s > 0 else 0.0,
        "ttft_ms": ttft_ms,
        "per_activation_ttft": per_activation_ttft,
        "inter_token_ms": accounting.summary(inter_token_ms),
        "completion_rate": completions / expected_completions if expected_completions else 1.0,
        "completions": completions,
        "expected_completions": expected_completions,
        "dropped_requests": max(0, expected_completions - completions),
        "continuations": continuations if keep_outputs else {},
        "ledger": ledger_snapshot,
        "manager_stats": stats,
    }
    manager.close()
    return result


def _snapshot_ledger(manager: Any, sampler: accounting.RSSSampler, baseline_rss: int, arm: str) -> Dict[str, Any]:
    comp = manager.memory_components()
    led = accounting.MemoryLedger(arm)
    led.resident_kv_hot_bytes = int(comp["resident_kv_hot_bytes"])
    led.resident_kv_warm_bytes = int(comp["resident_kv_warm_bytes"])
    led.resident_kv_cold_bytes = int(comp["resident_kv_cold_bytes"])
    led.staging_capacity_bytes = int(comp["staging_capacity_bytes"])
    led.staging_transient_peak_bytes = int(comp["staging_transient_peak_bytes"])
    led.metadata_bytes = int(comp["metadata_bytes"])
    led.cold_file_bytes = int(comp["cold_file_bytes"])
    led.page_cache_attributable_bytes = int(comp["page_cache_attributable_bytes"])
    led.page_cache_file_bytes = int(comp["page_cache_file_bytes"])
    led.rss_peak_bytes = int(sampler.peak_rss)
    led.pss_peak_bytes = int(sampler.peak_pss)
    led.io = _collect_io(manager)
    led.extra["manager"] = {k: v for k, v in comp.items() if k != "cold_paths"}
    led.extra["manager_stats"] = manager.stats()
    threshold = int(HONESTY_THRESHOLD_MIN_BYTES)
    led.finalize_slack(baseline_rss, threshold)
    return led.to_dict()


def _collect_io(manager: Any) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for cache in getattr(manager, "caches", {}).values():
        led = getattr(cache, "ledger", None)
        if led is None:
            continue
        out["bytes_read_total"] = out.get("bytes_read_total", 0) + int(led.bytes_read_total)
        out["bytes_written_total"] = out.get("bytes_written_total", 0) + int(led.bytes_written_total)
        out["blocks_read"] = out.get("blocks_read", 0) + int(led.blocks_read)
        out["blocks_written"] = out.get("blocks_written", 0) + int(led.blocks_written)
        out["move_time_ms"] = out.get("move_time_ms", 0.0) + float(led.move_time_total_ms)
        out["syscalls"] = {
            k: out.get("syscalls", {}).get(k, 0) + int(v)
            for k, v in dict(getattr(led, "syscalls", {})).items()
        }
        x2c_reads = getattr(cache, "x2c_reads", None)
        if x2c_reads:
            out["x2c_read_sizes"] = x2c_reads["read_sizes"][-4096:]
            out["x2c_fallbacks"] = out.get("x2c_fallbacks", 0) + int(x2c_reads["fallbacks"])
        copies = getattr(cache, "x2c_copies", None)
        if copies:
            for key, value in copies.items():
                out[key] = out.get(key, 0) + int(value)
        extra = getattr(cache, "x2c_extra", None)
        if extra:
            out.setdefault("x2c_extra", []).append(extra)
    return out


def _correctness(t0_run: Dict[str, Any], arm_run: Dict[str, Any]) -> Dict[str, Any]:
    t0 = t0_run["continuations"]
    got = arm_run["continuations"]
    mismatches: List[Dict[str, Any]] = []
    positions = 0
    matches = 0
    for sid, ref in t0.items():
        cand = got.get(sid, [])
        if len(ref) != len(cand):
            mismatches.append({"session": sid, "reason": "length", "ref": len(ref), "got": len(cand)})
            continue
        for i, (a, b) in enumerate(zip(ref, cand)):
            positions += 1
            if a == b:
                matches += 1
            else:
                mismatches.append({"session": sid, "index": i, "ref": a, "got": b})
                break
    return {
        "exact_greedy_match": not mismatches and positions > 0,
        "positions_compared": positions,
        "positions_matched": matches,
        "mismatch_count": len(mismatches),
        "mismatches": mismatches[:10],
    }


def _cell_row(arm: str, trace: Dict[str, Any], arm_runs: List[Dict[str, Any]],
              t0_runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    per_repeat = []
    correctness_ok = True
    for idx, (arm_run, t0_run) in enumerate(zip(arm_runs, t0_runs)):
        corr = _correctness(t0_run, arm_run)
        correctness_ok = correctness_ok and corr["exact_greedy_match"]
        per_repeat.append(
            {
                "repeat": idx,
                "tpr": arm_run["useful_output_tokens_per_s"] / t0_run["useful_output_tokens_per_s"]
                if t0_run["useful_output_tokens_per_s"] > 0 else float("nan"),
                "arm_useful_tps": arm_run["useful_output_tokens_per_s"],
                "t0_useful_tps": t0_run["useful_output_tokens_per_s"],
                "correctness": corr,
            }
        )
    t0_tps = [r["useful_output_tokens_per_s"] for r in t0_runs]
    arm_tps = [r["useful_output_tokens_per_s"] for r in arm_runs]
    paired = accounting.paired_ratio(arm_tps, t0_tps, samples=BOOTSTRAP_SAMPLES)
    t0_ledger = t0_runs[len(t0_runs) // 2]["ledger"]
    arm_ledger = arm_runs[len(arm_runs) // 2]["ledger"]
    mr = accounting.memory_reduction(arm_ledger["host_footprint_bytes"], t0_ledger["host_footprint_bytes"])
    exact = bool(ALL_CANDIDATES.get(arm, {}).get("exact", True))
    passes = bool(
        exact
        and correctness_ok
        and mr["mr"] >= MR_MIN
        and paired["median_ratio"]["point"] >= TPR_MIN
        and arm_ledger["honesty_ok"]
        and all(r["completion_rate"] >= 1.0 for r in arm_runs)
    )
    return {
        "cell": trace["cell"],
        "arm": arm,
        "exact_mode": exact,
        "repeats": len(arm_runs),
        "mr": mr,
        "tpr": paired,
        "correctness": {
            "exact_greedy_match_all_repeats": correctness_ok,
            "per_repeat": [r["correctness"] for r in per_repeat],
        },
        "latency_ms": {
            "ttft": accounting.summary([x["ttft_ms"] for r in arm_runs for x in r["per_activation_ttft"]]),
            "inter_token": arm_runs[len(arm_runs) // 2]["inter_token_ms"],
        },
        "throughput": {
            "arm_useful_tps": accounting.summary(arm_tps),
            "t0_useful_tps": accounting.summary(t0_tps),
            "prefill_tokens_per_s": accounting.summary([r["prefill_tokens_per_s"] for r in arm_runs]),
            "decode_tokens_per_s": accounting.summary([r["decode_tokens_per_s"] for r in arm_runs]),
        },
        "completion_rate_min": min(r["completion_rate"] for r in arm_runs),
        "dropped_requests_max": max(r["dropped_requests"] for r in arm_runs),
        "ledger_arm": arm_ledger,
        "ledger_t0": t0_ledger,
        "honesty_ok": arm_ledger["honesty_ok"],
        "simultaneous_90_90": passes,
        "per_repeat": per_repeat,
        "manager_stats": arm_runs[len(arm_runs) // 2]["manager_stats"],
    }


def run_cell(cell: str, arms: Sequence[str], repeats: int = PAIRED_REPEATS,
             warmups: int = WARMUP_RUNS, verbose: bool = True) -> Dict[str, Any]:
    trace = load_trace(cell)
    model = build_model(trace)
    finger = model_fingerprint(model)
    arm_runs: Dict[str, List[Dict[str, Any]]] = {a: [] for a in arms}
    t0_runs: List[Dict[str, Any]] = []
    total = warmups + repeats
    for rep in range(total):
        order = ["T0", *arms] if rep % 2 == 0 else [*arms, "T0"]
        run_t0: Optional[Dict[str, Any]] = None
        current: Dict[str, Any] = {}
        for arm in order:
            run = run_trace_arm(trace, arm, model)
            if arm == "T0":
                run_t0 = run
            else:
                current[arm] = run
            if verbose:
                print(f"    {cell} rep {rep + 1}/{total} {arm} tps={run['useful_output_tokens_per_s']:.2f} "
                      f"elapsed={run['elapsed_s']:.4f}s", flush=True)
        if rep < warmups:
            continue
        assert run_t0 is not None
        t0_runs.append(run_t0)
        for arm in arms:
            arm_runs[arm].append(current[arm])
    rows = {arm: _cell_row(arm, trace, arm_runs[arm], t0_runs) for arm in arms}
    return {
        "cell": cell,
        "trace": {k: v for k, v in trace.items() if k not in ("sessions", "decode_schedule")},
        "model_fingerprint": finger,
        "repeats": repeats,
        "warmups_excluded": warmups,
        "rows": rows,
        "t0_reference": {
            "useful_tps_mean": sum(r["useful_output_tokens_per_s"] for r in t0_runs) / len(t0_runs),
            "ledger": t0_runs[len(t0_runs) // 2]["ledger"],
            "continuation_sessions": len(t0_runs[0]["continuations"]),
        },
    }


def run_suite(cells: Sequence[str] = CELLS, arms: Sequence[str] = tuple(PHASE1),
              repeats: int = PAIRED_REPEATS, warmups: int = WARMUP_RUNS,
              verbose: bool = True) -> Dict[str, Any]:
    results: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "experiment_name": EXPERIMENT_NAME,
        "gate": {"mr_min": MR_MIN, "tpr_min": TPR_MIN, "per_cell_simultaneous": True},
        "repeats": repeats,
        "warmups_excluded": warmups,
        "cells": {},
    }
    for cell in cells:
        if verbose:
            print(f"  running {cell} for {len(arms)} arms x {repeats} paired repeats", flush=True)
        results["cells"][cell] = run_cell(cell, arms, repeats=repeats, warmups=warmups, verbose=verbose)
    return results
