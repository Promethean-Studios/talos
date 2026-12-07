"""DDM tier-optimization benchmark: 8 conditions on the Talos tiny CPU prototype.

Conditions (spec ``tasks/ddm-tier-optimization-spec.md``): ``R`` (resident KV),
``T0`` (original disk-tiered cache), ``T1_prefetch``, ``T2_residency``,
``T3_batched_io``, ``T4_async_workers``, ``T5_cost_aware`` (one optimization each,
flags otherwise off), and ``TALL`` (all five on). Every condition is compared to
``R`` for quality (logits, greedy agreement, teacher-forced loss), memory
(persistent-KV peak vs resident) and throughput (paired median tok/s ratio with
bootstrap CI). Checkpoint, prompt, timing and statistics helpers are reused from
``tools/ddm_experiment.py`` and ``experiments/ddm_kv_cache.py``; nothing there is
modified.

Writes ``benchmarks/ddm-tier-opt-cpu.{json,md}`` atomically. Repeats default to
15 paired R/condition pairs; ``--reduced-repeats 5`` runs a labelled reduced matrix.
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import time
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from experiments import ddm_kv_tier_opt as tier
from experiments.ddm_kv_cache import DiskTieredKVCache
from inference.generate import decode_step, prefill
from tools import ddm_experiment as base

SCHEMA_VERSION = 1
EXPERIMENT_NAME = "talos-tiny-ddm-kv-tier-opt"
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_OUT = os.path.join(_REPO_ROOT, "benchmarks", "ddm-tier-opt-cpu.json")
BASELINE_RESIDENT_KV_BYTES = 262_152  # spec baseline: resident persistent KV at the tiny geometry
CONDITIONS: Tuple[str, ...] = ("R", "T0", *tier.CONDITION_FLAGS.keys())
TIERED_CONDITIONS: Tuple[str, ...] = tuple(c for c in CONDITIONS if c != "R")
TIER_T0 = "T0"
TALL = "TALL"
RAM_REDUCTION_MIN = base.RAM_REDUCTION_MIN
THROUGHPUT_RATIO_MIN = base.THROUGHPUT_RATIO_MIN
RULES_VERBATIM = (
    "TALL passes the original gate iff paired-median tok/s ratio vs R >= 0.90 AND persistent-KV reduction >= 75%.",
    "Any condition that raises the ratio over T0 but drops the reduction below 75% is reported as an explicit labelled trade with exact bytes.",
    "A measured failure at this scale is a result, not a bug: it is reported and not tuned away.",
    "Quality guards are required before any performance is interpreted: logit max|diff| <= 1e-4 (prefill and each decode step), greedy agreement at every position, teacher-forced loss |delta| <= 1e-5.",
)
NOT_MEASURED = (
    "1B-scale, GPU, and T4/A100/L4 behaviour: not measured (owner-gated; the CPU tiny prototype only).",
    "Throughput on the warm page cache: cold-tier reads are file-backed; a warm-page measurement is not a cold-storage measurement.",
    "Structural floor: full attention needs the whole prefix resident in RAM transiently at every decode step; the saving is persistent KV only.",
    "TALL: residency is inert because cost_aware owns placement when both flags are set; the single hot budget (one record) is applied once.",
    "Syscall counts for T0 are derived from the parent ledger counters (blocks read/written, fdatasync, fadvise); the parent read/write path is not instrumented.",
)


# ---------------------------------------------------------------------------
# Transactions (same timing scope as ``base.run_transaction``)
# ---------------------------------------------------------------------------
def _make_cache(model: Any, condition: str) -> Any:
    if condition == "R":
        return model.new_cache(1, "cpu", next(model.parameters()).dtype)
    return tier.build_cache(model, condition)


def _transaction(
    model: Any, condition: str, prompt: torch.Tensor, first_token: torch.Tensor, capture: bool = False
) -> Dict[str, Any]:
    """One fresh-cache transaction: 384-token prefill + 128 greedy decode steps."""
    cache = _make_cache(model, condition)
    try:
        prefill_logits: List[torch.Tensor] = []
        step_logits: List[torch.Tensor] = []
        decode_ms: List[float] = []
        with torch.no_grad():
            t0 = time.perf_counter()
            logits, cache = prefill(model, prompt, cache=cache)
            if capture:
                prefill_logits.append(logits[0].clone())
            tok = first_token
            for _ in range(base.DECODE_TOKENS):
                t1 = time.perf_counter()
                out = decode_step(model, cache, tok, cache.length)
                decode_ms.append((time.perf_counter() - t1) * 1000.0)
                if capture:
                    step_logits.append(out[0, 0].clone())
                tok = out[:, -1:, :].argmax(dim=-1)
            total_s = time.perf_counter() - t0
        prefill_ms = total_s * 1000.0 - sum(decode_ms)
        result: Dict[str, Any] = {
            "prefill_ms": prefill_ms,
            "decode_ms": decode_ms,
            "prefill_plus_decode_ms": total_s * 1000.0,
            "transaction_tokens_per_sec": base.TRANSACTION_TOKENS / total_s,
            "decode_tokens_per_sec": base.DECODE_TOKENS / (sum(decode_ms) / 1000.0),
        }
        if capture:
            step_t = torch.stack(step_logits)
            continuation = [int(first_token[0, 0])] + [int(i) for i in step_t.argmax(dim=-1)[: base.DECODE_TOKENS - 1]]
            result["prefill_logits"] = prefill_logits[0]
            result["step_logits"] = step_t
            result["continuation"] = continuation
        if condition != "R":
            wait = getattr(cache, "_wait_writes", None)  # queued async writes must land before the ledger is read
            if wait is not None:
                wait()
            result["ledger"] = cache.ledger.to_dict()
        return result
    finally:
        if condition != "R":
            cache.close()


def _syscalls(condition: str, ledger: Dict[str, Any]) -> Dict[str, Any]:
    if condition == TIER_T0:
        return {
            "pread_per_block": ledger["blocks_read"],
            "pwrite_per_block": ledger["blocks_written"],
            "fdatasync": ledger["fdatasync"]["calls"],
            "fadvise_dontneed": ledger["cold_page_eviction"]["requested"],
            "derived_from_parent_counters": True,
        }
    return {**ledger["syscalls"], "derived_from_parent_counters": False}


# ---------------------------------------------------------------------------
# Child-process workers (spawned; module-level for pickling)
# ---------------------------------------------------------------------------
def _quality_worker(payload: Dict[str, Any], q: Any) -> None:
    try:
        torch.set_num_threads(base.CPU_THREADS)
        model = base.load_model(payload["checkpoint_path"])
        prompt = torch.tensor(payload["prompt"], dtype=torch.long).view(1, -1)
        first_token = torch.tensor([[payload["first_token"]]], dtype=torch.long)
        loss_seqs = [torch.tensor(s, dtype=torch.long) for s in payload["loss_sequences"]]
        with torch.no_grad():
            ref = _transaction(model, "R", prompt, first_token, capture=True)
            resident_losses = [
                base._teacher_forced_loss(model, seq, model.new_cache(1, "cpu", torch.float32)) for seq in loss_seqs
            ]
            per_condition: Dict[str, Any] = {}
            for cond in TIERED_CONDITIONS:
                got = _transaction(model, cond, prompt, first_token, capture=True)
                losses = []
                for seq, loss_r in zip(loss_seqs, resident_losses):
                    cache = tier.build_cache(model, cond)
                    try:
                        loss_t = base._teacher_forced_loss(model, seq, cache)
                    finally:
                        cache.close()
                    losses.append({"resident": loss_r, "condition": loss_t, "loss_delta": loss_t - loss_r})
                per_condition[cond] = {
                    "prefill_logits": base._compare_logits(ref["prefill_logits"], got["prefill_logits"]),
                    "decode_step_logits": base._compare_logits(ref["step_logits"], got["step_logits"]),
                    "continuation_match": ref["continuation"] == got["continuation"],
                    "losses": losses,
                    "ledger": got["ledger"],
                    "syscalls": _syscalls(cond, got["ledger"]),
                }
        resident_cache = base.load_model(payload["checkpoint_path"]).new_cache(1, "cpu", torch.float32)
        resident_bytes = sum(b.nbytes for b in resident_cache.buffers())
        del resident_cache
        q.put(
            (
                "ok",
                {
                    "resident_persistent_kv_bytes": resident_bytes,
                    "model_parameter_bytes": sum(p.numel() * p.element_size() for p in model.parameters()),
                    "per_condition": per_condition,
                    "ru_maxrss_kb_informational": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                },
            )
        )
    except Exception:  # pragma: no cover - surfaced to the parent verbatim
        import traceback

        q.put(("error", traceback.format_exc()))


def _pair_worker(payload: Dict[str, Any], q: Any) -> None:
    """Warm up R and one tiered condition, then one timed alternating pair."""
    try:
        torch.set_num_threads(base.CPU_THREADS)
        model = base.load_model(payload["checkpoint_path"])
        prompt = torch.tensor(payload["prompt"], dtype=torch.long).view(1, -1)
        first_token = torch.tensor([[payload["first_token"]]], dtype=torch.long)
        cond = payload["condition"]
        order: Tuple[str, ...] = tuple(payload["order"])
        timed: Dict[str, Any] = {}
        with torch.no_grad():
            for _ in range(base.WARMUP_PER_CONDITION):
                for c in ("R", cond):
                    _transaction(model, c, prompt, first_token)
            for c in order:
                res = _transaction(model, c, prompt, first_token)
                res.pop("ledger", None)
                timed[c] = res
        timed["peak_rss_kb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        q.put(("ok", timed))
    except Exception:  # pragma: no cover
        import traceback

        q.put(("error", traceback.format_exc()))


# ---------------------------------------------------------------------------
# Verdicts and artifact
# ---------------------------------------------------------------------------
def _quality_ok(q: Dict[str, Any]) -> bool:
    ok = (
        q["prefill_logits"]["max_abs_diff"] <= base.LOGIT_ATOL
        and q["decode_step_logits"]["max_abs_diff"] <= base.LOGIT_ATOL
        and q["prefill_logits"]["greedy_agreement_count"] == q["prefill_logits"]["positions"]
        and q["decode_step_logits"]["greedy_agreement_count"] == q["decode_step_logits"]["positions"]
        and q["continuation_match"]
    )
    return ok and max(abs(x["loss_delta"]) for x in q["losses"]) <= base.LOSS_DELTA_ATOL


def _condition_row(
    cond: str,
    quality: Dict[str, Any],
    resident_bytes: int,
    r_samples: List[float],
    c_samples: List[float],
) -> Dict[str, Any]:
    ratios = [c / r for r, c in zip(r_samples, c_samples)]
    ledger = quality["ledger"]
    peak = ledger["persistent_kv_ram_peak_bytes"]
    reduction_pct = (1.0 - peak / resident_bytes) * 100.0
    loss_deltas = [x["loss_delta"] for x in quality["losses"]]
    return {
        "condition": cond,
        "flags": tier.CONDITION_FLAGS.get(cond, {"original_tiered_cache": True}),
        "pair_count": len(ratios),
        "per_repeat_ratio_t_over_r": [round(x, 4) for x in ratios],
        "median_ratio_t_over_r": {
            "point": round(sorted(ratios)[len(ratios) // 2], 4),
            **base._bootstrap_median_ratio_ci(ratios),
        },
        "tokens_per_sec": {"resident": base._summary(r_samples), "condition": base._summary(c_samples)},
        "quality": {
            "prefill_logits": quality["prefill_logits"],
            "decode_step_logits": quality["decode_step_logits"],
            "continuation_match": quality["continuation_match"],
            "loss_delta_max_abs": max(abs(x) for x in loss_deltas),
            "quality_ok": quality["quality_ok"],
        },
        "memory_ledger": {
            "resident_persistent_kv_bytes": resident_bytes,
            "persistent_kv_ram_peak_bytes": peak,
            "persistent_kv_reduction_pct": round(reduction_pct, 2),
            "transient_kv_staging_peak_bytes": ledger.get("transient_kv_staging_peak_bytes"),
            "hot_tier": ledger.get("hot_tier"),
            "file_payload_peak_bytes": ledger.get("file_payload_peak_bytes"),
            "bytes_read_total": ledger.get("bytes_read_total"),
            "bytes_written_total": ledger.get("bytes_written_total"),
            "syscalls": quality["syscalls"],
        },
    }


def _verdict(rows: Dict[str, Dict[str, Any]], reduced: bool) -> Dict[str, Any]:
    tall = rows[TALL]
    tall_ratio = tall["median_ratio_t_over_r"]["point"]
    tall_red = tall["memory_ledger"]["persistent_kv_reduction_pct"]
    tall_pass = bool(tall["quality"]["quality_ok"] and tall_ratio >= THROUGHPUT_RATIO_MIN and tall_red >= RAM_REDUCTION_MIN * 100.0)
    t0_ratio = rows[TIER_T0]["median_ratio_t_over_r"]["point"]
    labelled_trades = []
    for cond, row in rows.items():
        if cond in ("R", TIER_T0):
            continue
        red = row["memory_ledger"]["persistent_kv_reduction_pct"]
        ratio = row["median_ratio_t_over_r"]["point"]
        if ratio > t0_ratio and red < RAM_REDUCTION_MIN * 100.0:
            labelled_trades.append(
                {
                    "condition": cond,
                    "median_ratio": ratio,
                    "persistent_kv_peak_bytes": row["memory_ledger"]["persistent_kv_ram_peak_bytes"],
                    "reduction_pct": red,
                    "note": "raises the ratio over T0 but drops the reduction below 75%",
                }
            )
    failing_quality = [c for c, r in rows.items() if not r["quality"]["quality_ok"]]
    if tall_pass:
        conclusion = "TALL PASSES the original gate at tiny CPU scale (ratio >= 0.90 and reduction >= 75%)."
    elif failing_quality:
        conclusion = "QUALITY FAILURE in " + ", ".join(failing_quality) + ": performance is not interpreted."
    else:
        conclusion = (
            f"TALL DOES NOT PASS the original gate at tiny CPU scale (ratio {tall_ratio:.4f}, "
            f"reduction {tall_red:.1f}%). A measured failure is reported, not tuned away."
        )
    if reduced:
        conclusion += " [REDUCED REPEATS: labelled, see reduced_repeats]"
    return {
        "conclusion": conclusion,
        "tall_passes_original_gate": tall_pass,
        "tall": {"median_ratio_t_over_r": tall_ratio, "persistent_kv_reduction_pct": tall_red, "quality_ok": tall["quality"]["quality_ok"]},
        "labelled_trades": labelled_trades,
        "rules_verbatim": list(RULES_VERBATIM),
    }


def render_markdown(results: Dict[str, Any]) -> str:
    v = results["verdict"]
    rows = results["conditions"]
    env = results["environment"]
    lines = [
        f"# DDM tier optimizations — {results['experiment_name']} (schema v{results['schema_version']})",
        "",
        f"* Branch `{env['git']['branch']}` @ `{str(env['git']['commit'])[:12]}` · torch {env['torch']} · "
        f"{env['cpu_model']} · {env['torch_num_threads']} threads · {results['config']['repeats']} paired repeats"
        + (" · **REDUCED REPEATS (labelled)**" if results["reduced_repeats"] else ""),
        "",
        "## Verdict",
        "",
        f"**{v['conclusion']}**",
        "",
        "## Condition table (paired-median tok/s ratio vs R; persistent-KV vs 262,152 B resident baseline)",
        "",
        "| Condition | Flags | Median T/R | 95% CI | Mean tok/s (cond vs R) | Persistent KV peak (B) | Reduction | Quality | Logit max Δ (prefill / decode) | Greedy agree | Loss Δ max |",
        "|---|---|---:|---:|---:|---:|---:|:---:|---:|:---:|---:|",
    ]
    for cond in CONDITIONS[1:]:
        r = rows[cond]
        m = r["memory_ledger"]
        q = r["quality"]
        med = r["median_ratio_t_over_r"]
        flags = ", ".join(f"{k}={val}" for k, val in r["flags"].items()) or "none"
        lines.append(
            f"| {cond} | {flags} | {med['point']:.4f} | [{med['ci95_lower']:.4f}, {med['ci95_upper']:.4f}] | "
            f"{r['tokens_per_sec']['condition']['mean']:,.2f} vs {r['tokens_per_sec']['resident']['mean']:,.2f} | "
            f"{m['persistent_kv_ram_peak_bytes']:,} | {m['persistent_kv_reduction_pct']:.1f}% | "
            f"{'PASS' if q['quality_ok'] else 'FAIL'} | {q['prefill_logits']['max_abs_diff']:.2e} / "
            f"{q['decode_step_logits']['max_abs_diff']:.2e} | {q['decode_step_logits']['greedy_agreement_count']}/"
            f"{q['decode_step_logits']['positions']} | {q['loss_delta_max_abs']:.2e} |"
        )
    lines += ["", "## Memory ledger per condition (one transaction, exact logical bytes)", ""]
    lines += [
        "| Condition | Persistent KV peak (B) | Transient staging peak (B) | Hot tier (peak B / budget) | Cold file payload peak (B) | Bytes read / written (B) | pread-like | pwrite-like | fdatasync | fadvise |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cond in CONDITIONS[1:]:
        m = rows[cond]["memory_ledger"]
        s = m["syscalls"]
        hot = m["hot_tier"] or {}
        budget = rows[cond]["flags"].get("hot_budget_bytes", 0)
        hot_txt = f"{hot.get('bytes_peak', 0):,} / {budget:,}" if budget else "none"
        pread = s.get("pread_per_block", s.get("preadv", 0))
        pwrite = s.get("pwrite_per_block", s.get("pwritev", 0))
        fdata = s.get("fdatasync", 0)
        fadv = s.get("fadvise_dontneed", s.get("fadvise", 0))
        lines.append(
            f"| {cond} | {m['persistent_kv_ram_peak_bytes']:,} | {(m['transient_kv_staging_peak_bytes'] or 0):,} | "
            f"{hot_txt} | {(m['file_payload_peak_bytes'] or 0):,} | {(m['bytes_read_total'] or 0):,} / "
            f"{(m['bytes_written_total'] or 0):,} | {pread} | {pwrite} | {fdata} | {fadv} |"
        )
    lines += ["", "R (resident) persistent KV: " + f"{rows['R']['memory_ledger']['resident_persistent_kv_bytes']:,} B.", ""]
    lines += ["## Labelled trades", ""]
    lines += (
        [f"- {t['condition']}: ratio {t['median_ratio']:.4f}, reduction {t['reduction_pct']:.1f}% ({t['persistent_kv_peak_bytes']:,} B) — {t['note']}" for t in v["labelled_trades"]]
        or ["- none"]
    )
    lines += ["", "## Rules (verbatim from spec)", ""]
    lines += [f"- {rule}" for rule in v["rules_verbatim"]]
    lines += ["", "## Not measured / structural floor", ""]
    lines += [f"- {x}" for x in results["not_measured"]]
    lines += ["", "## Fixed configuration", "", "```json", json.dumps(results["config"], indent=2, sort_keys=True), "```"]
    return "\n".join(lines) + "\n"


def _atomic_write(path: str, text: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(text)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def run_matrix(repeats: int = base.FULL_REPEATS, reduced: bool = False, out_path: str = DEFAULT_OUT) -> Dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="talos-ddm-tier-opt-") as workdir:
        prep = base.prepare_checkpoint("cpu", workdir)
        seed_model = base.load_model(prep["checkpoint_path"])
        with torch.no_grad():
            prompt_t = torch.tensor(prep["prompt"], dtype=torch.long).view(1, -1)
            first_token = int(seed_model(prompt_t)[0][0, -1].argmax())
        del seed_model

        quality_raw = base._run_child(
            _quality_worker,
            {"checkpoint_path": prep["checkpoint_path"], "prompt": prep["prompt"], "loss_sequences": prep["loss_sequences"], "first_token": first_token},
        )
        resident_bytes = quality_raw["resident_persistent_kv_bytes"]
        if resident_bytes != BASELINE_RESIDENT_KV_BYTES:
            raise RuntimeError(f"resident persistent KV is {resident_bytes} B, expected baseline {BASELINE_RESIDENT_KV_BYTES} B")

        samples: Dict[str, Dict[str, List[float]]] = {c: {"R": [], "C": []} for c in TIERED_CONDITIONS}
        orders: Dict[str, List[List[str]]] = {c: [] for c in TIERED_CONDITIONS}
        for cond in TIERED_CONDITIONS:
            for pair_id in range(repeats):
                order = ("R", cond) if pair_id % 2 == 0 else (cond, "R")
                res = base._run_child(
                    _pair_worker,
                    {"checkpoint_path": prep["checkpoint_path"], "prompt": prep["prompt"], "first_token": first_token, "condition": cond, "order": list(order)},
                )
                samples[cond]["R"].append(res["R"]["transaction_tokens_per_sec"])
                samples[cond]["C"].append(res[cond]["transaction_tokens_per_sec"])
                orders[cond].append(list(order))
                print(f"  {cond} pair {pair_id + 1}/{repeats} done ({'→'.join(order)})", flush=True)

    pooled_r = [x for c in TIERED_CONDITIONS for x in samples[c]["R"]]
    rows: Dict[str, Dict[str, Any]] = {"R": {
        "condition": "R", "flags": {"resident": True}, "pair_count": 0, "per_repeat_ratio_t_over_r": [],
        "median_ratio_t_over_r": {"point": 1.0, "bootstrap_samples": 0, "ci95_lower": 1.0, "ci95_upper": 1.0},
        "tokens_per_sec": {"resident": base._summary(pooled_r), "condition": base._summary(pooled_r)},
        "quality": {"prefill_logits": {"max_abs_diff": 0.0, "positions": 1, "greedy_agreement_count": 1}, "decode_step_logits": {"max_abs_diff": 0.0, "positions": base.DECODE_TOKENS, "greedy_agreement_count": base.DECODE_TOKENS}, "continuation_match": True, "loss_delta_max_abs": 0.0, "quality_ok": True},
        "memory_ledger": {"resident_persistent_kv_bytes": resident_bytes, "persistent_kv_ram_peak_bytes": resident_bytes, "persistent_kv_reduction_pct": 0.0, "transient_kv_staging_peak_bytes": 0, "hot_tier": None, "file_payload_peak_bytes": 0, "bytes_read_total": 0, "bytes_written_total": 0, "syscalls": {}},
    }}
    for cond in TIERED_CONDITIONS:
        q = quality_raw["per_condition"][cond]
        q_full = {
            **q,
            "quality_ok": False,
        }
        q_full["quality_ok"] = _quality_ok({**q, "losses": q["losses"]})
        rows[cond] = _condition_row(cond, q_full, resident_bytes, samples[cond]["R"], samples[cond]["C"])
    rows = {c: rows[c] for c in CONDITIONS}

    for cond in CONDITIONS[1:]:
        rows[cond]["pair_orders"] = orders.get(cond, [])

    verdict = _verdict(rows, reduced)
    results: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "experiment_name": EXPERIMENT_NAME,
        "run_kind": "reduced" if reduced else "full",
        "reduced_repeats": reduced,
        "environment": base._environment_info(),
        "config": {
            "preset": "configs.presets.tiny_config().derive()",
            "parameters": base.CANONICAL_PRESETS["tiny"][0],
            "batch": 1,
            "dtype": "float32",
            "device": "cpu",
            "prompt_tokens": base.PROMPT_TOKENS,
            "decode_tokens": base.DECODE_TOKENS,
            "block_size": base.BLOCK_SIZE,
            "decode_policy": "greedy",
            "cpu_threads": base.CPU_THREADS,
            "warmup_per_condition": base.WARMUP_PER_CONDITION,
            "repeats": repeats,
            "conditions": list(CONDITIONS),
            "hot_budget_bytes": tier.HOT_BUDGET_BYTES,
            "remaining_steps": tier.REMAINING_STEPS,
            "logit_atol": base.LOGIT_ATOL,
            "loss_delta_atol": base.LOSS_DELTA_ATOL,
            "train_final_loss": prep["train_final_loss"],
            "train_stats": prep["train_stats"],
            "model_parameter_bytes": quality_raw["model_parameter_bytes"],
        },
        "conditions": rows,
        "verdict": verdict,
        "not_measured": list(NOT_MEASURED),
        "informational_peak_rss_kb_quality_child": quality_raw["ru_maxrss_kb_informational"],
    }
    _atomic_write(out_path, json.dumps(results, indent=2) + "\n")
    md_path = os.path.splitext(out_path)[0] + ".md"
    md = render_markdown(results)
    _atomic_write(md_path, md)
    print(md)
    print(f"WROTE {out_path} and {md_path}")
    return results


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="DDM tier-optimization CPU benchmark (8 conditions).")
    ap.add_argument("--repeats", type=int, default=base.FULL_REPEATS, help="paired repeats (default 15)")
    ap.add_argument("--reduced-repeats", type=int, default=None, help="labelled reduced matrix, e.g. 5")
    ap.add_argument("--out", default=DEFAULT_OUT)
    args = ap.parse_args(argv)
    if args.reduced_repeats is not None:
        run_matrix(repeats=args.reduced_repeats, reduced=True, out_path=args.out)
    else:
        run_matrix(repeats=args.repeats, reduced=False, out_path=args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
