# X2C — Phase 1 CPU qualification, not a release

**No cell cleared both gates.** 60/60 rows matched every T0 greedy token, including the warmup checks. 60/60 rows cleared RSS reconciliation in all paired measurements. 0 dropped activations. The highest measured candidate MR was 80.71%. This is the tiny CPU preset with seeded weights, not Argo-1B evidence. No GPU run.

## Per-cell matrix

MR and TPR are **percentages**; brackets are paired 95% bootstrap intervals. Negative MR means more host memory than T0. Exact is the total matching/measured token count over five repeats. The oracle is diagnostic only. Each row fails the simultaneous exact ≥90% MR **and** ≥90% TPR gate; no cross-cell averages.

### W1 — long-context-active: one session at a time, ladder 512 -> 2048 (pipeline cost cell).

Step 99, after the step and before release. Paired T0 denominators (bytes): 1054146, 1054138, 1054130, 1054122, 1054114. Seed 1101; 96 output tokens/repeat.

| Arm | MR % [95% CI] | TPR % [95% CI] | Exact | Ledger | Useful tok/s |
|---|---:|---:|---:|---|---:|
| T0 | 0.00 [0.00, 0.00] | 100.00 [100.00, 100.00] | 480/480 | OK | 493.7 |
| TALLX1 | -360.36 [-360.36, -360.35] | 64.86 [62.87, 70.01] | 480/480 | OK | 320.2 |
| X2C-D8 | -360.47 [-360.48, -360.47] | 64.10 [61.79, 70.66] | 480/480 | OK | 317.3 |
| X2C-STAGE | -95.78 [-95.78, -95.78] | 64.65 [63.35, 72.12] | 480/480 | OK | 322.0 |
| X2C-IO | -360.40 [-360.41, -360.40] | 62.62 [51.60, 69.00] | 480/480 | OK | 309.8 |
| X2C-IO-COLD | -360.40 [-360.41, -360.40] | 65.15 [62.61, 70.96] | 480/480 | OK | 318.6 |
| X2C-IDLE | -0.13 [-0.13, -0.13] | 102.37 [98.21, 110.95] | 480/480 | OK | 500.9 |
| X2C-RESTORE | -0.15 [-0.16, -0.15] | 101.03 [98.51, 106.39] | 480/480 | OK | 498.7 |
| X2C-RESTORE (oracle-assisted) | -0.15 [-0.15, -0.15] | 102.18 [97.49, 110.79] | 480/480 | OK | 497.4 |
| X2C-PFX | -0.39 [-0.39, -0.39] | 100.71 [97.97, 112.91] | 480/480 | OK | 495.8 |
| X2C-PFX-COW | -0.39 [-0.39, -0.39] | 102.95 [93.72, 105.68] | 480/480 | OK | 503.8 |
| X2C-ADMIT | -11.19 [-11.19, -11.19] | 100.93 [96.02, 110.44] | 480/480 | OK | 494.5 |

### W2 — idle-heavy fleet: 32 sessions, 4 active throughout, 28 idle with scheduled reactivations.

Step 20, after the step and before release. Paired T0 denominators (bytes): 8473726, 8473718, 8473710, 8473702, 8473694. Seed 2202; 592 output tokens/repeat.

| Arm | MR % [95% CI] | TPR % [95% CI] | Exact | Ledger | Useful tok/s |
|---|---:|---:|---:|---|---:|
| T0 | 0.00 [0.00, 0.00] | 100.00 [100.00, 100.00] | 2960/2960 | OK | 753.4 |
| TALLX1 | -122.02 [-122.02, -122.02] | 70.65 [67.07, 71.07] | 2960/2960 | OK | 529.3 |
| X2C-D8 | -133.58 [-133.58, -133.58] | 68.44 [67.72, 70.12] | 2960/2960 | OK | 520.2 |
| X2C-STAGE | 25.19 [25.19, 25.19] | 73.92 [72.40, 74.97] | 2960/2960 | OK | 558.3 |
| X2C-IO | -122.09 [-122.09, -122.09] | 69.12 [67.80, 72.04] | 2960/2960 | OK | 526.6 |
| X2C-IO-COLD | -122.17 [-122.17, -122.17] | 70.46 [68.25, 71.96] | 2960/2960 | OK | 533.8 |
| X2C-IDLE | 42.69 [42.69, 42.69] | 95.03 [93.11, 96.84] | 2960/2960 | OK | 721.2 |
| X2C-RESTORE | 42.69 [42.69, 42.69] | 92.57 [91.01, 94.75] | 2960/2960 | OK | 706.6 |
| X2C-RESTORE (oracle-assisted) | 42.69 [42.69, 42.69] | 94.59 [93.52, 96.29] | 2960/2960 | OK | 716.9 |
| X2C-PFX | -0.05 [-0.05, -0.05] | 99.89 [98.11, 101.00] | 2960/2960 | OK | 752.2 |
| X2C-PFX-COW | -0.05 [-0.05, -0.05] | 100.49 [98.34, 100.96] | 2960/2960 | OK | 755.4 |
| X2C-ADMIT | 39.58 [39.58, 39.58] | 92.44 [91.14, 93.29] | 2960/2960 | OK | 698.0 |

### W3 — prefix-heavy fleet: 16 sessions share a 256-token system prompt, then 64-token tails.

Step 16, after the step and before release. Paired T0 denominators (bytes): 4238662, 4238654, 4238646, 4238638, 4238630. Seed 3303; 512 output tokens/repeat.

| Arm | MR % [95% CI] | TPR % [95% CI] | Exact | Ledger | Useful tok/s |
|---|---:|---:|---:|---|---:|
| T0 | 0.00 [0.00, 0.00] | 100.00 [100.00, 100.00] | 2560/2560 | OK | 771.6 |
| TALLX1 | -192.18 [-192.18, -192.18] | 69.38 [68.94, 70.03] | 2560/2560 | OK | 532.7 |
| X2C-D8 | -201.64 [-201.64, -201.64] | 68.77 [67.35, 69.39] | 2560/2560 | OK | 527.9 |
| X2C-STAGE | -11.03 [-11.03, -11.03] | 71.91 [71.26, 72.33] | 2560/2560 | OK | 551.8 |
| X2C-IO | -192.26 [-192.26, -192.25] | 69.47 [67.74, 70.03] | 2560/2560 | OK | 536.6 |
| X2C-IO-COLD | -192.33 [-192.33, -192.33] | 69.08 [68.26, 70.07] | 2560/2560 | OK | 534.4 |
| X2C-IDLE | -0.04 [-0.04, -0.04] | 99.22 [98.18, 100.62] | 2560/2560 | OK | 765.2 |
| X2C-RESTORE | -0.04 [-0.04, -0.04] | 99.75 [98.39, 101.26] | 2560/2560 | OK | 765.9 |
| X2C-RESTORE (oracle-assisted) | -0.04 [-0.04, -0.04] | 100.02 [97.62, 100.89] | 2560/2560 | OK | 771.8 |
| X2C-PFX | 80.71 [80.71, 80.71] | 102.90 [100.78, 104.30] | 2560/2560 | OK | 790.1 |
| X2C-PFX-COW | 80.71 [80.71, 80.71] | 103.16 [102.52, 104.35] | 2560/2560 | OK | 793.1 |
| X2C-ADMIT | -3.98 [-3.98, -3.98] | 99.23 [99.08, 100.14] | 2560/2560 | OK | 766.4 |

### W4 — mixed: W2 idle fleet + W3 shared-prefix fleet in one trace.

Step 20, after the step and before release. Paired T0 denominators (bytes): 9534416, 9534416, 9534416, 9534416, 9534416. Seed 4404; 768 output tokens/repeat.

| Arm | MR % [95% CI] | TPR % [95% CI] | Exact | Ledger | Useful tok/s |
|---|---:|---:|---:|---|---:|
| T0 | 0.00 [0.00, 0.00] | 100.00 [100.00, 100.00] | 3840/3840 | OK | 736.8 |
| TALLX1 | -159.73 [-159.73, -159.73] | 69.54 [68.76, 72.43] | 3840/3840 | OK | 514.3 |
| X2C-D8 | -167.47 [-167.47, -167.47] | 68.37 [68.11, 71.00] | 3840/3840 | OK | 506.1 |
| X2C-STAGE | 4.30 [4.30, 4.30] | 72.24 [71.07, 73.39] | 3840/3840 | OK | 531.7 |
| X2C-IO | -159.80 [-159.80, -159.80] | 69.33 [67.55, 71.72] | 3840/3840 | OK | 512.4 |
| X2C-IO-COLD | -159.87 [-159.87, -159.87] | 69.04 [68.46, 72.12] | 3840/3840 | OK | 516.4 |
| X2C-IDLE | 21.67 [21.67, 21.67] | 97.90 [95.68, 100.16] | 3840/3840 | OK | 723.4 |
| X2C-RESTORE | 21.67 [21.67, 21.67] | 98.59 [96.25, 101.45] | 3840/3840 | OK | 732.7 |
| X2C-RESTORE (oracle-assisted) | 21.67 [21.67, 21.67] | 97.15 [96.69, 100.59] | 3840/3840 | OK | 715.8 |
| X2C-PFX | 33.12 [33.12, 33.12] | 102.06 [100.49, 105.72] | 3840/3840 | OK | 763.2 |
| X2C-PFX-COW | 36.64 [36.64, 36.64] | 102.15 [100.60, 104.30] | 3840/3840 | OK | 753.3 |
| X2C-ADMIT | 18.07 [18.07, 18.07] | 96.50 [95.49, 99.12] | 3840/3840 | OK | 714.4 |

### W5 — restore storm: 32 sessions idle, then a burst reactivation at step 40.

Step 20, after the step and before release. Paired T0 denominators (bytes): 8473498, 8473498, 8473498, 8473498, 8473498. Seed 5505; 384 output tokens/repeat.

| Arm | MR % [95% CI] | TPR % [95% CI] | Exact | Ledger | Useful tok/s |
|---|---:|---:|---:|---|---:|
| T0 | 0.00 [0.00, 0.00] | 100.00 [100.00, 100.00] | 1920/1920 | OK | 715.6 |
| TALLX1 | -118.88 [-118.88, -118.88] | 70.76 [70.15, 71.23] | 1920/1920 | OK | 506.5 |
| X2C-D8 | -130.85 [-130.85, -130.85] | 69.69 [68.83, 69.97] | 1920/1920 | OK | 498.2 |
| X2C-STAGE | 28.33 [28.33, 28.33] | 74.68 [74.00, 75.23] | 1920/1920 | OK | 534.3 |
| X2C-IO | -118.95 [-118.95, -118.95] | 70.38 [68.91, 71.18] | 1920/1920 | OK | 505.1 |
| X2C-IO-COLD | -119.02 [-119.02, -119.02] | 69.97 [68.82, 71.09] | 1920/1920 | OK | 499.6 |
| X2C-IDLE | 48.82 [48.82, 48.82] | 97.17 [95.03, 97.63] | 1920/1920 | OK | 690.6 |
| X2C-RESTORE | 48.81 [48.81, 48.81] | 95.97 [95.36, 98.00] | 1920/1920 | OK | 688.9 |
| X2C-RESTORE (oracle-assisted) | 48.81 [48.81, 48.81] | 96.09 [95.23, 97.51] | 1920/1920 | OK | 687.6 |
| X2C-PFX | -0.05 [-0.05, -0.05] | 101.35 [98.69, 101.48] | 1920/1920 | OK | 718.5 |
| X2C-PFX-COW | -0.05 [-0.05, -0.05] | 100.72 [98.99, 101.49] | 1920/1920 | OK | 714.7 |
| X2C-ADMIT | 45.71 [45.71, 45.71] | 94.51 [93.16, 95.37] | 1920/1920 | OK | 672.7 |

## Individual decisions and bottlenecks

The four transfer variants modify one TALL-path mechanism at a time. The other six variants keep the active path resident: compare IDLE and PFX to T0; RESTORE and ADMIT to IDLE; PFX-COW to PFX. All rows have both concurrent controls. Unkeyed PFX requests explicitly use resident storage (`unkeyed_resident`); no fallback from an error. Measurements below are medians unless labeled totals.

- **TALLX1** — full-prefix reconstruction is costly even with warm file pages. W1 retained staging 3,047,424 B, metadata 732,691 B, attributable pages 1,024,000 B. W1 has no inactive fleet to evict. A smaller persistent KV counter alone does not show a host saving.
- **D8** — W1 logical cache copies 8,214 → 8,014, bytes 82,656,256 → 60,856,832; TPR change -0.76 points vs TALLX1. Slabs avoid cloning each remaining suffix, not full attention reconstruction. Copy reduction alone is insufficient.
- **STAGE** — one shared 262,144 B slot; retained capacities W1–W5: 262144, 262144, 262144, 262144, 262144 B versus TALLX1 3047424, 12582912, 7864320, 15728640, 12582912 B. Serial chunking bounds memory but gives up per-session read-ahead; W2 25.19% MR / 73.92% TPR. Enabling bound only.
- **IO** — W5 read histogram (all measured repeats): TALLX1 65,536 B × 3840; IO 196,608 B × 1920. Median total read service 40.66 → 28.00 ms per trace; reactivation TTFT p95 50.41 → 50.71 ms. Same layer-major format, so one span crosses 25,165,824 gap bytes per trace. Fewer calls do not solve amplification.
- **IO-COLD** — after each transfer, DONTNEED requested; W2 attributable pages 4,456,448 → 4,456,448 B, MR -122.02% → -122.17%. Calibration: hot 16,384 B, after advice 16,384 B. O_DIRECT aligned 4096 B write/read probe: {'supported': True, 'error': None, 'aligned_bytes': 4096, 'read_bytes': 4096}. Syscall success is not proof of physical bypass. Advice did **not** clear these pages; they remain charged.
- **IDLE** — inactive for two steps enters warm, six permits cold; a fresh activation renews the lease. W2 42.69% MR / 95.03% TPR with 3,784,704 B still cached. Even perfect cold eviction would leave four of 32 equal-capacity sessions active. W4 21.67% MR / 97.90% TPR; 20 of 36 still decoding at the snapshot. W5 48.82% MR / 97.17% TPR with 4,325,376 B cached even while all sessions are idle. Useful savings but not a pass.
- **RESTORE** — rolling four-slot queue, one reader, signal at actual request arrival. **RESTORE oracle-assisted** sees two steps ahead and cannot qualify. Miss = not ready at dispatch; TTFT includes queueing. No artificial sleeps between empty W5 steps. Measured return bursts below; a smaller miss count is not by itself a lower queue tail.
  - W2 X2C-IDLE: p95 return TTFT 48.67 ms, p95 restore service 0.297 ms, 56/56 misses, 0 false-positive B.
  - W2 X2C-RESTORE: p95 return TTFT 49.61 ms, p95 restore service 1.471 ms, 0/56 misses, 0 false-positive B.
  - W2 X2C-RESTORE-oracle: p95 return TTFT 47.23 ms, p95 restore service 1.319 ms, 0/56 misses, 0 false-positive B.
  - W5 X2C-IDLE: p95 return TTFT 48.03 ms, p95 restore service 0.232 ms, 32/32 misses, 0 false-positive B.
  - W5 X2C-RESTORE: p95 return TTFT 49.68 ms, p95 restore service 1.516 ms, 1/32 misses, 0 false-positive B.
  - W5 X2C-RESTORE-oracle: p95 return TTFT 49.58 ms, p95 restore service 1.498 ms, 1/32 misses, 0 false-positive B.
- **PFX** — W3 80.71% MR / 102.90% TPR with 15 hits and 131,072 immutable shared bytes. Private divergent suffixes and metadata remain. Avoided prefill work is distinct from memory saved; the T0 cache reserves full 512-token capacity while keyed tails grow on demand.
- **PFX-COW** — W4 16 partial forks at token 300 versus PFX's block boundary 256. MR 33.12% → 36.64%, TPR 102.06% → 102.15%. Private storage begins at divergence; no change to the unkeyed fleet. W3 has aligned prefixes, so no additional sharing is possible there.
- **ADMIT** — W5 45.71% MR / 94.51% TPR. 0/160 returns chose recompute. Median estimated prefill 3.451 ms vs timed calibration read 0.167 ms; median actual selected path 0.321 ms, mean absolute error 0.182 ms. Calibration reads and retained token histories are charged. Not a deployment recommendation on this filesystem.

## Reading and reproducing the measurements

From the repository root with CPU torch, NumPy and psutil installed: `TMPDIR=/tmp OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MALLOC_ARENA_MAX=2 python tools/x2c_qualify.py` (`--controls` for Phase 0). Use Linux with measurable mincore, preadv/pwritev and fadvise. The local temporary filesystem is an overlay, **not a verified physical SSD**. The probe and all measurements use the same mount. The tool refuses an all-zero hot-file calibration.

`x2c-phase0.json` is the preliminary control freeze. All rows here use fresh controls from `x2c-phase1.json`; see `cells.Wn.rows.<arm>.runs` for every measured ledger, timings, matching counts, and per-session telemetry. Fixed saved traces and hashes, one CPU thread for torch, two full warmups excluded, five paired repeats, deterministic shuffle of non-T0 arms with T0 alternating first/last. Intervals are 10,000 seeded percentile resamples of the median of **paired** observations; five repeats give coarse uncertainty. MR = 1 − arm host bytes / paired T0 host bytes. TPR = arm useful tok/s / paired T0 useful tok/s. The clock includes dispatch, prefill, queueing, I/O, decode, snapshot overhead and draining final cache work. First token comes from prefill; subsequent bursts use the preceding token. Inter-token latency is between emissions within a burst, not kernel execution time. TTFT p95 here is the median of per-run p95s. W1 uses sequential 512/1024/2016 prompts, 32 emitted tokens per rung (2048 final total), releasing finished sessions. W5 MR is the pre-storm idle snapshot, not a peak saving.

Full steady-state host = hot + warm + cold resident KV, retained staging (including prefetch slots, worker-held write batch and slab slack), estimated Python metadata including indexes and event logs, compression scratch, page-rounded mincore residency of each private file, and positive RSS residual. Residual = snapshot RSS growth above non-file accounted bytes; >2 MiB rejects a run. The RSS baseline is a warmed process; allocator reuse can make the residual zero. Exact Python allocator ownership is not observable. Logical file span (including holes) is separate from charged pages. The historical `cold_file_bytes_on_ssd` field means logical cold-file size, not an SSD hardware claim. Sampled psutil process RSS/PSS peaks include model and transient compute; they are not steady-state denominators. Staging transient high-water estimates are separate from retained bytes; no GPU, pinned buffers or compression. Copy census is logical TALL-path user-space KV operations (tail, split, serialization, reconstruction and promotions), not hardware traffic; zero outside the instrumented path means not applicable. The per-session census includes all activations. Whole-session sidecar transfers and latency are in `stats`; `calibration_bytes` is additional read work.

## Ranked next experiments (not run)

1. Repeat idle eviction on a verified cold block device with aligned direct I/O and independent page-residency checks. The present filesystem retained the spill, especially costly on W5.
2. Isolate W3/W4 private-tail allocation from sharing with a grow-on-demand resident comparator, then measure lossless cold compression only if the read/write and decode costs are separately budgeted.
3. Profile W1 reconstruction and the asynchronous writer’s retained batch. A single all-active exact session has no idle fleet or duplicate prefix to reclaim. Do not infer 90% savings from a fleet cell or combine unqualified results.
