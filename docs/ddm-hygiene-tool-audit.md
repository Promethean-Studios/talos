# DDM hygiene tool audit (data-selection groundwork)

Scope: what the Talos data path already provides for a *reproducible* data-selection
workflow, and what is missing. Read-only audit of the frozen baseline `777f9c6`;
nothing here changes the production path.

## What exists

| Capability | Where | Notes |
| --- | --- | --- |
| Exact dedup | `data/dedup.py:41` `ExactDedupFilter` | SHA-256 over whitespace/case-folded text (`data/dedup.py:36`); seen-set is in-memory only (`:66`), optional cap `max_seen` (`:79`). |
| Near dedup | `data/dedup.py:125` `MinHashNearDupFilter` | Character-shingle MinHash + banded LSH, seeded (`:100` signature, `:170` band keys, cap `max_seen_bands` `:161`). Real algorithm, deterministic. |
| Contamination | `data/contamination.py:40` `ContaminationFilter` | Caller supplies reference strings/IDs (`:53`); exact substring on normalised text (`:85`), optional word n-gram fuzzy margin (`:89`), doc-id match (`:79`). |
| Composable pipeline | `data/pipeline.py:49` `run_pipeline` | Config-driven readers → processors → mixer → sharded writer; deterministic mixing via seeded `WeightedMixer` (`data/mixer.py:24`). |
| Packed-corpus provenance | `scripts/prepare_corpus.py:802`–`:803` | `manifest.json` + `run_metadata.json`: dataset revision, tokenizer sha256 (`:712`–`:733`), doc ranges per phase (`:756`–`:763`), token accounting incl. padding. Best provenance in the repo. |
| Stream position / exposure | `notebooks/talos_data.py:243` `StreamPosition`, `:287` `RowStream`, `:413` `assert_repeat_exposure` | Exact resumable position and a guard against over-cycling a small dataset. |

## What is missing for a reproducible data-selection workflow

1. **Stable document IDs.** Nothing assigns a content-addressed ID: the packer and
   `data/tokenized.py:194` track documents only by *position* (`doc_idx`), so a document
   cannot be followed across runs, sources, or a re-pack.
2. **Per-stage manifests.** `PipelineStats` (`data/types.py:50`) counts drops, but
   `data/pipeline.py:121` labels a whole processor *chain* with one name, and
   `data/writers.py:171` writes only shard counts — no seeds, thresholds, or parameters,
   so two runs cannot be compared from their outputs.
3. **Resumable hygiene state.** The dedup filters keep private in-memory sets
   (`data/dedup.py:66`, `:170`) and are rebuilt from scratch each run: a killed
   dedup/decontamination pass must restart, and its decisions are not reproducible from
   anything on disk.
4. **Contamination checks against the *packed* corpus.** `ContaminationFilter` operates
   on text records; nothing checks a `(rows, seq)` asset, and nothing measures
   **train-vs-val overlap** at all — the split is only guaranteed by document ordering
   (`scripts/prepare_corpus.py:20`), never verified on the bytes.
5. **Corpus QC.** No tool reports duplicate rows, near-duplicate rate, token frequency /
   entropy, or per-shard sizes for a packed corpus; `run_metadata.json` is self-reported
   and never cross-checked against the shards.
6. **Bounded real-text sampling.** No way to pull a small, reproducible slice of a real
   source to exercise the pipeline without a full download.

## What this branch adds (`ddm/`)

`ddm/hygiene.py` (stable IDs, deterministic iteration, per-stage manifest, resumable
state, reusing the filters above), `ddm/corpus_qc.py` (packed-corpus QC incl. exact
duplicate rows and train/val contamination), `ddm/sample_stream.py` (bounded HF sample).
The frozen path (`scripts/prepare_corpus.py`, `data/*`, `notebooks/*`, `model/*`,
`configs/*`) is untouched.
