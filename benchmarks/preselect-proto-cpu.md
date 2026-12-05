# PreSelect-style CPU prototype — measured selection overhead

(schema v1, experiment `preselect-proto-cpu`, 2026-12-05T06:46:48Z).

## What this is

A torch-free re-implementation of the PreSelect selection stage: a fastText-style supervised scorer trained on weak labels derived from a **bigram-LM surrogate signal**, used to pick the top top 30% of a document pool. The purpose is to measure what the selection stage costs on CPU; it says nothing about Argo-1B.

## What this is NOT

- No Argo-1B claim of any kind: this prototype never builds, trains or evaluates a transformer, and no Argo checkpoint exists.
- No text-quality judgement: the target is a bigram-LM surrogate score (Δ), not a human or model judgement of text.
- No token-efficiency claim and no perplexity-as-quality claim: the equal-budget harness number is a circular plumbing check.
- No claim that the bigram Δ ranks documents the way a transformer's Δloss would — that correlation is unmeasured here.
- No GPU throughput forecast: every timing is single-worker CPU wall-clock on this host, for a pure-Python implementation.
- The source paper's 30B-vs-300B scale comparison is NOT replicated. A real replication needs a transformer Δloss signal, that scale of compute, and PDF-verified constants; none of the three is available here.

## Pool and splits

- source: `c4/en (datasets-server rows API)` (2000 docs, 4450078 chars)
- val 300 / main 1700 / R 680 / label pool 1020 / selected 510 / random arm 510
- labels: 204 positive / 204 negative (top/bottom quantile of Δ)

## Measured overhead per stage

| stage | count | CPU-s | CPU-s / 1M chars | CPU-s / 1M tokens |
| --- | ---: | ---: | ---: | ---: |
| fetch | 2000 | 3.8417 | 0.8633 | 3.8224 |
| hash_features | 2000 | 2.8307 | 0.6361 | 2.8165 |
| ref_stage1 | 68 | 0.0153 | 0.0034 | 0.0152 |
| ref_stage2 | 680 | 0.141 | 0.0317 | 0.1403 |
| delta_label | 1020 | 0.5367 | 0.1206 | 0.534 |
| scorer_train | 366 | 7.9674 | 1.7904 | 7.9273 |
| score_pool | 2000 | 4.1405 | 0.9304 | 4.1197 |
| select | 1700 | 0.0279 | 0.0063 | 0.0278 |
| ab_harness | 1020 | 0.4649 | 0.1045 | 0.4626 |

- total: 19.9661 CPU-s (4.4867 s/1M chars, 19.8657 s/1M tokens)
- scorer training: 7.9674 CPU-s; pool scan: 4.1405 CPU-s; fetch: 3.8417 CPU-s (reported separately)
- chars/token: 4.4277 (measured, assets/tokenizers/talos_1b_49k.json (torch-free BPE encode))
- peak RSS: 204.8 MiB; pure Python (stdlib only), 1 worker
- extrapolation: linear in characters, single worker, wall ≈ CPU-s; no GPU number is implied by these timings.

## Signal diagnostics (red flags first)

- score vs document length (Spearman): 0.23 — |spearman| > 0.5 means the scorer is mostly measuring length, not content — treat any selection as invalid
- scorer held-out concordance (AUC): 0.8269
- Platt scaling (diagnostic only, never used for selection): a=0.936114, b=0.847156

| score decile | n | mean score | mean Δ (nats/token) | mean chars |
| --- | ---: | ---: | ---: | ---: |
| 1 | 200 | -0.103441 | 0.516392 | 904.3 |
| 2 | 200 | -0.099377 | 0.874439 | 1581.5 |
| 3 | 200 | -0.098049 | 1.089165 | 1717.5 |
| 4 | 200 | -0.09716 | 1.126698 | 2462.5 |
| 5 | 200 | -0.096385 | 1.139602 | 2425.0 |
| 6 | 200 | -0.095673 | 1.320356 | 2411.4 |
| 7 | 200 | -0.094919 | 1.255224 | 2823.2 |
| 8 | 200 | -0.094122 | 1.341129 | 2842.2 |
| 9 | 200 | -0.093165 | 1.403374 | 3376.0 |
| 10 | 200 | -0.090948 | 1.516035 | 1706.8 |

## Bottom line

- selected − random mean Δ: 0.244205 nats/token (surrogate signal, same family that made the labels)
- unique-bigram ratio: selected 0.526351 vs random 0.586489
- equal-budget harness Δ (mean NLL, selected − random): -0.036298 nats/token — **harness-correctness check, not evidence: the same bigram-LM family defines the labels and scores the arms**

## What was not measured / not claimed

- no transformer was trained or evaluated
- no downstream-loss delta was computed
- no GPU timing exists for this pipeline

