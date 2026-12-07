# DDM tier optimizations — talos-tiny-ddm-kv-tier-opt (schema v1)

* Branch `ddm/tier-optimizations` @ `e7d3dcc0bcfd` · torch 2.15.0+cpu · Intel(R) Xeon(R) Processor @ 2.90GHz · 2 threads · 15 paired repeats

## Verdict

**TALL DOES NOT PASS the original gate at tiny CPU scale (ratio 0.7047, reduction 81.5%). A measured failure is reported, not tuned away.**

## Condition table (paired-median tok/s ratio vs R; persistent-KV vs 262,152 B resident baseline)

| Condition | Flags | Median T/R | 95% CI | Mean tok/s (cond vs R) | Persistent KV peak (B) | Reduction | Quality | Logit max Δ (prefill / decode) | Greedy agree | Loss Δ max |
|---|---|---:|---:|---:|---:|---:|:---:|---:|:---:|---:|
| T0 | original_tiered_cache=True | 0.8307 | [0.8212, 0.8391] | 2,792.42 vs 3,405.10 | 32,256 | 87.7% | PASS | 0.00e+00 / 0.00e+00 | 128/128 | 0.00e+00 |
| T1_prefetch | prefetch_depth=2 | 0.7339 | [0.7281, 0.7441] | 2,485.81 vs 3,372.73 | 32,256 | 87.7% | PASS | 0.00e+00 / 0.00e+00 | 128/128 | 0.00e+00 |
| T2_residency | residency=True, hot_budget_bytes=16384 | 0.7264 | [0.7222, 0.7329] | 2,475.39 vs 3,408.95 | 48,640 | 81.5% | PASS | 0.00e+00 / 0.00e+00 | 128/128 | 0.00e+00 |
| T3_batched_io | batched_io=True | 0.7700 | [0.7584, 0.7718] | 2,603.82 vs 3,388.32 | 32,256 | 87.7% | PASS | 0.00e+00 / 0.00e+00 | 128/128 | 0.00e+00 |
| T4_async_workers | async_workers=True | 0.7418 | [0.7403, 0.7489] | 2,509.17 vs 3,435.15 | 32,256 | 87.7% | PASS | 0.00e+00 / 0.00e+00 | 128/128 | 0.00e+00 |
| T5_cost_aware | cost_aware=True, hot_budget_bytes=16384, transfer_cost=1.0, remaining_steps=129 | 0.7132 | [0.7113, 0.7151] | 2,459.58 vs 3,384.13 | 48,640 | 81.5% | PASS | 0.00e+00 / 0.00e+00 | 128/128 | 0.00e+00 |
| TALL | prefetch_depth=2, residency=True, cost_aware=True, hot_budget_bytes=16384, batched_io=True, async_workers=True, transfer_cost=1.0, remaining_steps=129 | 0.7047 | [0.7011, 0.7063] | 2,350.86 vs 3,431.30 | 48,640 | 81.5% | PASS | 0.00e+00 / 0.00e+00 | 128/128 | 0.00e+00 |

## Memory ledger per condition (one transaction, exact logical bytes)

| Condition | Persistent KV peak (B) | Transient staging peak (B) | Hot tier (peak B / budget) | Cold file payload peak (B) | Bytes read / written (B) | pread-like | pwrite-like | fdatasync | fadvise |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| T0 | 32,256 | 131,072 | none | 262,144 | 27,328,512 / 262,144 | 1668 | 16 | 16 | 16 |
| T1_prefetch | 32,256 | 131,072 | none | 262,144 | 27,590,656 / 262,144 | 258 | 0 | 16 | 16 |
| T2_residency | 48,640 | 131,072 | 16,384 / 16,384 | 262,144 | 25,264,128 / 262,144 | 0 | 0 | 16 | 16 |
| T3_batched_io | 32,256 | 131,072 | none | 262,144 | 27,262,976 / 262,144 | 256 | 6 | 3 | 3 |
| T4_async_workers | 32,256 | 131,072 | none | 262,144 | 27,328,512 / 262,144 | 0 | 0 | 16 | 16 |
| T5_cost_aware | 48,640 | 131,072 | 16,384 / 16,384 | 262,144 | 25,247,744 / 262,144 | 0 | 0 | 16 | 16 |
| TALL | 48,640 | 131,072 | 16,384 / 16,384 | 262,144 | 27,525,120 / 262,144 | 258 | 6 | 3 | 3 |

R (resident) persistent KV: 262,152 B.

## Labelled trades

- none

## Rules (verbatim from spec)

- TALL passes the original gate iff paired-median tok/s ratio vs R >= 0.90 AND persistent-KV reduction >= 75%.
- Any condition that raises the ratio over T0 but drops the reduction below 75% is reported as an explicit labelled trade with exact bytes.
- A measured failure at this scale is a result, not a bug: it is reported and not tuned away.
- Quality guards are required before any performance is interpreted: logit max|diff| <= 1e-4 (prefill and each decode step), greedy agreement at every position, teacher-forced loss |delta| <= 1e-5.

## Not measured / structural floor

- 1B-scale, GPU, and T4/A100/L4 behaviour: not measured (owner-gated; the CPU tiny prototype only).
- Throughput on the warm page cache: cold-tier reads are file-backed; a warm-page measurement is not a cold-storage measurement.
- Structural floor: full attention needs the whole prefix resident in RAM transiently at every decode step; the saving is persistent KV only.
- TALL: residency is inert because cost_aware owns placement when both flags are set; the single hot budget (one record) is applied once.
- Syscall counts for T0 are derived from the parent ledger counters (blocks read/written, fdatasync, fadvise); the parent read/write path is not instrumented.

## Fixed configuration

```json
{
  "batch": 1,
  "block_size": 64,
  "conditions": [
    "R",
    "T0",
    "T1_prefetch",
    "T2_residency",
    "T3_batched_io",
    "T4_async_workers",
    "T5_cost_aware",
    "TALL"
  ],
  "cpu_threads": 2,
  "decode_policy": "greedy",
  "decode_tokens": 128,
  "device": "cpu",
  "dtype": "float32",
  "hot_budget_bytes": 16384,
  "logit_atol": 0.0001,
  "loss_delta_atol": 1e-05,
  "model_parameter_bytes": 1017088,
  "parameters": 254272,
  "preset": "configs.presets.tiny_config().derive()",
  "prompt_tokens": 384,
  "remaining_steps": 129,
  "repeats": 15,
  "train_final_loss": null,
  "train_stats": {
    "batch": 4,
    "loss_final_batch": 3.2361,
    "loss_initial": 6.9411,
    "lr": 0.001,
    "seq_len": 64,
    "steps": 100,
    "train_seconds": 0.842,
    "train_tokens": 25200,
    "train_tokens_per_sec": 29914.5
  },
  "warmup_per_condition": 2
}
```
