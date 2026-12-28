# X2C Phase 2 — tiny CPU, individual arms

**No exact 90/90 result.** No combination, production change or GPU qualification. Reproduce on Linux with torch, NumPy and psutil: `TMPDIR=/tmp python tools/x2c_qualify.py --phase2 --approximate` (omit the last switch for exact-only). The [raw run](x2c-phase2.json) contains every measured ledger, paired bootstrap 95% intervals, model fingerprints and run orders. Same W1–W5 traces, two excluded warmups, five paired repeats, one CPU thread for torch. Each entry is median **full host MR % / useful TPR %** vs T0 in that cell. MR includes resident file pages at the fixed trace position; TPR includes queueing, prefill and I/O through completion. A dagger means a failed ledger check, not a pass.

|Arm|W1 active|W2 idle|W3 prefix|W4 mixed|W5 storm|
|---|---:|---:|---:|---:|---:|
|T0|0.00 / 100.00|0.00 / 100.00|0.00 / 100.00|0.00 / 100.00|0.00 / 100.00|
|TALLX1|-360.37 / 56.62|-122.02 / 56.44|-192.19 / 55.59|-159.73 / 55.60|-118.88 / 57.01|
|X2C-COLD-COMP|-0.23 / 101.01|46.35 / 63.35|-0.06 / 99.97|23.57 / 81.06|53.00 / 69.25|
|X2C-ADMIT-2|-0.27 / 97.91|36.56 / 90.06|-0.08 / 100.06|16.22 / 94.30|42.67 / 89.94|
|X2C-E2|-0.27 / 98.12|36.56 / 89.00|-0.08 / 99.94|16.22 / 95.25|42.67 / 90.67|
|X2C-A4|-0.19 / 98.87|42.68 / 88.23|-0.06 / 99.73|21.66 / 93.33|48.80 / 88.93|
|X2C-E5|-0.61 / 89.25|36.55 / 87.16|-0.10 / 98.29|20.28 / 92.96|42.65 / 90.59|
|X2C-Q8 (approximate)|66.40 / 80.38|74.89 / 75.59|70.35 / 75.71|71.97 / 76.39|75.02 / 78.80|
|X2C-D4|-0.21 / 99.13|42.68 / 89.63|-0.06 / 98.36|21.66 / 94.98|48.81 / 91.90|

All exact arms matched every greedy continuation; all requests completed. `mincore` still saw 16,384 of 16,384 calibration bytes after DONTNEED. The successful aligned I/O probe does not establish physical bypass. W1 and W3 have no idle restores; idle policies cannot shrink that active floor. W4 also keeps 20 active allocations at its snapshot. On W2/W5 spilled pages still consume host memory.

## Lossless codec and policy evidence

COLD-COMP uses actual zlib-1 trial size per ≤16 KiB block, with raw fallback and an in-memory signed length index charged as metadata. Ratios exclude the index. Scratch is transient (512 KiB workspace budget, not retained); per-block samples and CPU times are in `stats.codec`. Median totals below separate codec work from I/O, including the raw decision and restore copy. No spill in W1/W3.

|Cell|Input / stored B|Ratio|Raw blocks|Encode / decode ms|Block p95 encode / decode µs|Restore p95 ms|
|---|---:|---:|---:|---:|---:|---:|
|W2|7483392 / 6778242|1.104×|444 / 896|115.49 / 36.50|248.96 / 89.31|1.05|
|W4|4276224 / 3857286|1.109×|256 / 512|65.63 / 21.11|249.97 / 89.25|1.08|
|W5|4243456 / 3843134|1.104×|256 / 512|64.74 / 20.75|248.47 / 89.34|1.03|

ADMIT-2 is the LRU reference: active/warm/cold caps 10 MiB / 1,048,608 B / 16 MiB. E2 substitutes reuse × restore bytes per allocated byte with idle decay. E5 adjusts the warm target one slot at a time using measured host pressure, active reservations, restore delay and an 85/65% deadband. A4 uses a 128 KiB populated-byte soft quota with renewable idle leases and bounded backoff. D4 reads ahead two jobs in dispatch order, without oracle data.

|Cell|LRU / E2 warm hits|E5 adjustments|A4 protected session-steps|D4 prefetched / missed|D4 return TTFT p95 ms|
|---|---:|---:|---:|---:|---:|
|W1|0 / 0|0|0|0 / 0|—|
|W2|8 / 8|0|84|56 / 0|32.01|
|W3|0 / 0|0|0|0 / 0|—|
|W4|8 / 8|8|48|32 / 0|19.48|
|W5|4 / 4|0|0|32 / 1|32.34|

## Q8 — approximate, never exact eligible

Int8 host history with independent per-head/token absmax calibration for K and V, native last 64 tokens. Unfused only; no fused implementation to compare. Greedy match is free-running. The separate untimed probe measures token-weighted mean NLL change on **T0 greedy targets with identical histories** (nats/token, not held-out quality); see JSON for each prompt length and teacher-forced match. K-only, V-only and window 128 are quality probes, not timed arms.

|Cell|Greedy match %|Quantize / reconstruct ms|Δ K64|Δ V64|Δ KV64|Δ KV128|
|---|---:|---:|---:|---:|---:|---:|
|W1|100.000|14.98 / 6.78|-0.0000000|-0.0000000|-0.0000001|+0.0000001|
|W2|100.000|74.01 / 16.79|-0.0000000|-0.0000009|-0.0000009|-0.0000002|
|W3|100.000|63.31 / 15.91|-0.0000000|+0.0000032|+0.0000032|+0.0000028|
|W4|100.000|97.04 / 23.08|+0.0000000|-0.0000009|-0.0000009|-0.0000007|
|W5|100.000|47.94 / 10.52|+0.0000000|-0.0000000|-0.0000001|-0.0000003|

## Disposition and ranked follow-ups

1. Test D4 with an idle policy against the identical policy without prefetch before combining further. D4 missed a median one restore out of 32 on W5 and retained 91.90% throughput, but still carried about half the T0 host footprint. A4 backoff protected returning sessions but did not clear W2 or W5 throughput. Prioritize reducing charged page residency over tightening leases.
2. Retain ADMIT-2 as the bounded reference. E2 bought no additional warm hits on these homogeneous bursts; test skewed return costs before preferring it. E5 adjusted only on W4 and lost throughput on W1; measure under sustained pressure before deploying feedback.
3. Reject zlib-1 for the hot path: ~1.10× cold payload compression did not pay for codec time. Only reconsider for storage-constrained idle tiers. Q8 also missed throughput in every cell; do not infer trained-model quality from tiny random weights or include it in exact combinations.
