# DDM corpus QC — /home/team/shared/corpus-1b-49k

Generated 2026-12-05T06:35:47Z by `ddm/corpus_qc.py` (schema v1, git `777f9c62f979`).

## Corpus

- shards: **218** ({'train': 204, 'val': 14}), seq_len 512, dtype uint16
- rows: **429,698** ({'train': 400386, 'val': 29312})
- tokens incl. padding: **220,005,376**
- pad tokens: 141; real tokens: **220,005,235**
- bytes on disk: 440,038,656

## Totals vs `run_metadata.json`

- all matched: **True**
  - rows: measured 429,698 vs expected 429,698 → True
  - train_rows: measured 400,386 vs expected 400,386 → True
  - val_rows: measured 29,312 vs expected 29,312 → True
  - tokens_incl_padding: measured 220,005,376 vs expected 220,005,376 → True
  - pad_tokens: measured 141 vs expected 141 → True

## Duplicates (exact, row level)

- duplicate rows: **0** of 429,698 = **0.0000%**
- duplicate rows by phase: {'train': 0, 'val': 0}
- duplicate tokens incl. padding: 0
- train/val row-level overlap: **0** rows (0.000000% of val rows)

## Near-duplicates (sampled MinHash estimate)

- sampling stride by phase: {'train': 200, 'val': 14}
- train: 2000 sampled rows, 1,999,000 pairs; 0 pairs at Jaccard >= 0.8 (rate 0.0); max estimate 0.0625
- val: 2000 sampled rows, 1,999,000 pairs; 0 pairs at Jaccard >= 0.8 (rate 0.0); max estimate 0.125

## Contamination

- row level: 0 train rows identical to a val row (0.000000% of val)
- shingle level (train sample vs val sample): 1,924 of 2,000 sampled train rows share at least one 5-token shingle with val (96.2000%), mean shared fraction 0.01207935
- control (train half vs train half): 90.2000%, mean shared fraction 0.00760861 — the gap between the two is the contamination signal

## Tokens

- total: 220,005,376; distinct ids: 48,935 of 65,536
- entropy: **11.044148 bits/token** (perplexity-equivalent 2111.64)
- Zipf log-log slope over top 1000: -0.9065
- special ids: {'49149': 217386, '49150': 141}

### Top tokens

| rank | token_id | count | share |
| ---: | ---: | ---: | ---: |
| 1 | 261 | 8,899,772 | 4.045% |
| 2 | 44 | 8,698,085 | 3.954% |
| 3 | 46 | 8,373,558 | 3.806% |
| 4 | 278 | 5,534,026 | 2.515% |
| 5 | 287 | 4,889,845 | 2.223% |
| 6 | 10 | 4,425,678 | 2.012% |
| 7 | 289 | 4,352,397 | 1.978% |
| 8 | 257 | 3,238,417 | 1.472% |
| 9 | 282 | 3,089,569 | 1.404% |
| 10 | 45 | 2,288,400 | 1.040% |
| 11 | 309 | 2,145,631 | 0.975% |
| 12 | 331 | 1,656,265 | 0.753% |
| 13 | 327 | 1,431,378 | 0.651% |
| 14 | 350 | 1,146,366 | 0.521% |
| 15 | 352 | 1,082,170 | 0.492% |
| 16 | 343 | 1,078,014 | 0.490% |
| 17 | 353 | 1,077,007 | 0.490% |
| 18 | 330 | 1,001,068 | 0.455% |
| 19 | 308 | 931,867 | 0.424% |
| 20 | 354 | 888,864 | 0.404% |

## Treatment-arm feasibility

**NOT FEASIBLE: 220,005,235 unique tokens need 2.27 passes for 500,000,000 tokens (> 2)**

```
220,005,376 tokens incl. padding
- 141 pad tokens
- 0 tokens in exact-duplicate rows
= 220,005,235 unique tokens (upper bound)
500,000,000 target / 220,005,235 unique = 2.2727 passes (limit 2)
```

## What this measurement does NOT cover

- The frozen notebook streams c4/en and does not read this asset; the verdict below concerns a hypothetical Stage-A leg backed by this corpus.
- Duplicate detection is exact at ROW granularity; a duplicated document that straddles row boundaries is not fully counted, so the unique-token estimate is an upper bound.
- Near-duplicate and shingle-level contamination numbers are estimates from a deterministic sample; exact duplicate rows and token frequencies cover every row in the corpus.
- Document-level duplicates: a packed corpus has no document boundaries, so document-level dedup rates are not measurable here.
- Quality filtering, language ID, or any semantic notion of usefulness.
- Any GPU/training effect of the duplicate rate (no 1B run has been executed).
