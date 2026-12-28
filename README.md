<img width="432" height="124" alt="Talos" src="https://github.com/user-attachments/assets/b4cbb3f5-875f-419d-a74f-1eb073459a78" />

# Talos

**Talos** is an open-source research project by **Promethean Studios** building a
family of small, reproducible decoder-only language models on one code path, and
documenting exactly what has and has not been measured at each scale.

## Status at a glance (2026-11-06)

- **Architecture and tooling: complete** for four canonical presets (254K, 1M,
  10M, 100M parameters) and three 1B presets. All are CI-tested at their exact
  parameter counts.
- **Trained:** the 254K and 1M presets, on small public corpora. Both produce
  incoherent text — they are pipeline validations, not useful models.
- **Argo (the Talos 1B model): implemented, not trained.** **Argo** is the
  display name of the Talos 1B model — the training notebook, the live display
  table and the training tracker all call it Argo, while every code identifier
  (`talos_1b` preset, `talos_1b_49k` tokenizer asset, checkpoint filenames)
  stays as it is. No 1B checkpoint exists, and no 1B-scale measurement (loss,
  throughput, VRAM) exists. The architecture is tested on the meta device.
- **Not trained:** the 10M and 100M presets (configs only), and every larger
  design config.

The full evidence table — one row per area, each labeled *measured* / *verified
in CI* / *historical* / *estimate* / *design only* — is in
[`docs/STATUS.md`](docs/STATUS.md). Read that before quoting any number from
this repository.

## Model presets

### Canonical ladder (configs frozen, exact counts registry-pinned)

All four are dense decoder-only, vocab 1,024, 2:1 GQA, RoPE (theta 1e4),
head_dim 16, SwiGLU FFN at 4× hidden, max sequence 512, un-tied embeddings, no
biases, FP32.

| preset | parameters | hidden | layers | Q / KV heads | FFN |
|---|---:|---:|---:|---:|---:|
| `tiny` | **254,272** | 64 | 2 | 4 / 2 | 256 |
| `tiny_1m` | **1,000,320** | 128 | 3 | 8 / 4 | 512 |
| `tiny_10m` | **9,952,320** | 448 | 3 | 28 / 14 | 1,792 |
| `tiny_100m` | **96,482,304** | 1,024 | 6 | 64 / 32 | 4,096 |

The counts are enforced by `configs/canonical.py` and asserted by the tests, so
a drift fails CI rather than quietly changing the model.

### Argo — the Talos 1B model (tied embeddings; vocab 49,152 primary / 32,000 siblings)

*Argo* is the display name of the Talos 1B model; `talos_1b` remains the preset
key, and `talos_1b_49k` the tokenizer asset.

Common architecture: max sequence 2,048 · hidden 2,048 ·
16 query / 4 KV heads (4:1 GQA) · head_dim 128 · RMSNorm pre-norm · RoPE ·
SwiGLU dense FFN · no biases · **tied** input/output embeddings · SDPA with a
plain functional fallback · BF16/FP16 AMP, gradient checkpointing and gradient
accumulation available as opt-in trainer flags. Vocabulary: **49,152** for the
primary `talos_1b` (owner decision 2026-11-07), **32,000** for `talos_1b_21l`
and `talos_1b_spec16`.

| preset | layers | FFN | parameters | note |
|---|---:|---:|---:|---|
| `talos_1b` | 16 | 7,808 | **1,036,060,672** | **primary** — the owner's FFN-adjusted 1B (2026-11-04) at vocab 49,152 (2026-11-07) |
| `talos_1b_21l` | 21 | 5,504 | **995,973,120** | earlier depth-adjusted variant, preserved (vocab 32,000) |
| `talos_1b_spec16` | 16 | 5,504 | **774,440,960** | the literal 16-layer spec (vocab 32,000) |

These are **architecture, not results**: the presets are validated on the meta
device (the dev box cannot hold a 1B fp32 model), and no training run has been
started. See [`docs/SCALING.md`](docs/SCALING.md) §7 for the parameter and
memory arithmetic.

## Tokenizers

| asset | vocab | encoder | paired with | status |
|---|---:|---|---|---|
| `talos_1b_49k` | 49,152 | exact BPE | `talos_1b` | **primary** 1B tokenizer (owner decision 2026-11-07) |
| `talos_1b_32k` (**v2**) | 32,000 | exact BPE | `talos_1b_21l`, `talos_1b_spec16` | paired with the two 32K siblings |
| vocab-1024 BPE | 1,024 | legacy heap encoder (retained) | trained inside each canonical run | unchanged workflow for 254K/1M/10M/100M |

`talos_1b_32k` v2 is trained on a documented 16,000-row FineWeb-Edu sample
(ODC-By 1.0, sha256-pinned, not committed) and measures **4.5039 chars/token on
a 200-row held-out slice and 4.5195 on a 1,000-row held-out slice**, versus
4.4216 / 4.4273 for v1 on the identical text — i.e. **1.83% / 2.04% fewer
tokens**. Higher chars/token is better. `talos_1b_49k` measures 4.6411 / 4.6525
(−4.73% / −4.84% tokens vs v1, ~3% fewer tokens than the 32K v2).

**The owner decided the 1B vocabulary on 2026-11-07:** the primary `talos_1b`
moves to vocab 49,152 with `talos_1b_49k` (**1,036,060,672 params**), while
`talos_1b_21l` (995,973,120) and `talos_1b_spec16` (774,440,960) keep vocab
32,000 and `talos_1b_32k`. Both assets are sha256-pinned and unchanged.

Two rules that matter in practice:

1. **Assets are sha256-verified at load time**, and a tokenizer must pair with
   its model exactly (the 1B assets refuse every canonical preset; a
   1,024-vocab tokenizer refuses every 1B preset; `talos_1b_49k` and
   `talos_1b_32k` refuse each other's presets). Mismatches fail loudly.
2. **Any dataset tokenized with a different tokenizer — including the old
   1,024-vocab one, 32K v1, and the 32K asset itself once you train `talos_1b`
   — must be regenerated before use.** The pairing guard refuses mismatched IDs
   rather than silently training on them.

Details: [`docs/tokenizer.md`](docs/tokenizer.md).

## Training

The trainer (`scripts/train_oasst1.py`) supports two data paths — a JSONL path
that trains its BPE on the fly, and a packed-token path
(`scripts/prepare_corpus.py` → `.npy` shards + manifest). Implemented and
tested features:

- **AMP:** `--amp fp16` (autocast + GradScaler) or `--amp bf16` (autocast, no
  scaler; requires SM80+, so not on a T4). Default is FP32 and bit-identical to
  the pre-AMP engine.
- **Attention:** `--attention-backend sdpa` (default `auto` prefers it) with the
  plain functional fallback available and used by the canonical tests.
- **Memory:** `--grad-checkpoint` (activation checkpointing) and `--grad-accum N`
  (gradient accumulation; `--batch` is then the micro-batch).
- **Stability:** NaN/Inf loss and gradient detection is always on — a bad step
  skips the optimizer update, logs a structured event, writes a safety
  checkpoint, and aborts after `--max-consecutive-bad-steps` (default 3).
  `--grad-clip` bounds the norm and records the pre-clip value.
- **Checkpoints:** atomic writes, `--save-every-tokens N` intra-epoch cadence,
  `--token-budget` stop, step-cap and no-overwrite guards, completed-optimizer-
  step accounting, and resume validation on preset, parameter count, tokenizer
  fingerprint and corpus identity.

The training corpus is **owner-prepared and not in this repository**: 205,002,065
train + 15,001,394 validation tokens in 46 packed seq-512 shards, held on the
owner's Drive. Nothing in the repo can reproduce those exact tokens from a
clone.

Reference: [`docs/trainer.md`](docs/trainer.md).

## Argo training run on Colab (the notebook)

The 1B run is [`notebooks/talos_colab_train.ipynb`](notebooks/talos_colab_train.ipynb);
the full workflow is in
[`docs/training-1b-notebook.md`](docs/training-1b-notebook.md). The numbers that
matter before you start it:

- **Budget:** Stage A defaults to **4B tokens** (`STAGE_A_TOKENS_DEFAULT`, ≈3.9
  tokens/parameter) with a **2B floor** — anything below `STAGE_A_TOKENS_FLOOR`
  prints a loud warning. `STAGE_A_HOURS` is a deliberate time-box, not the
  default. 4B tokens is 30,518 optimizer steps at the fixed 131,072 tokens/step.
- **Precision:** parameters stay **fp32 (master weights)** with bf16 (L4/A100) or
  fp16 + GradScaler (T4) autocast — never bf16/fp16 *parameters*, which rounds
  away sub-resolution updates and which bitsandbytes' `AdamW8bit` refuses. 8-bit
  AdamW is **required** on the L4 tier: a bitsandbytes failure stops the run with
  instructions instead of silently falling back to plain AdamW.
- **Checkpoint size:** ~6.4 GiB each with 8-bit AdamW (3.86 GiB of fp32 weights +
  ~2.07 GB of optimizer state), ~12.6 GiB with plain fp32 AdamW — computed from
  the 1,036,060,672-parameter count, not measured on a GPU yet.
- **Where they go:** `/content/drive/MyDrive/Talos/Argo_1B/stage-a` (or
  `stage-b`) when Drive mounts; otherwise a local directory with a loud warning
  that Colab deletes it when the runtime ends.
- **Resume:** every checkpoint records the full training config (seed, shuffle
  buffer, optimizer identity, precision, effective batch, LR schedule,
  grad-clip, weight decay, budget, repo pin, dependency versions) and all three
  skip counters. A resume that disagrees is refused, listing every mismatched
  field, unless the change is explicitly acknowledged
  (`RESUME_ACKNOWLEDGE=repo_pin,token_budget`, or `RESUME_ACKNOWLEDGE=grad_clip`
  for a deliberate clip-value change — likewise `weight_decay`).

## Checkpoint storage (Colab runs)

Argo writes checkpoints to `OUT_DIR` on the mounted Google Drive: it is the only
store that survives a runtime recycle, and it has a quota. The policy in
[`notebooks/talos_checkpoints_storage.py`](notebooks/talos_checkpoints_storage.py)
(owner decision 2026-11-24) is what the notebook's save cell goes through:

- **Tiering.** The newest checkpoint stays on Drive (`OUT_DIR`, unchanged
  semantics). Every older one is *moved* to Colab's local disk
  (`/content/talos_checkpoints`): copy → verify (byte size, streaming sha256,
  and a real load through the existing checkpoint loader/validator) → and only
  then delete the Drive original. A copy that fails verification keeps the
  Drive original, warns loudly, retries once, then leaves it alone.
- **Bounded local disk.** 10 GiB by default; past that, the oldest local
  checkpoint is evicted first.
- **Two never-delete guards, one implementation** shared by eviction and the
  quota fallback: the globally newest checkpoint and the only valid recovery
  checkpoint are never deleted. A store that cannot shrink safely stays over
  budget and says so.
- **Resume** tries candidates newest → older across both stores through the
  existing validator, so a corrupt newest checkpoint falls back to an older one
  instead of ending the run.
- **Drive-quota save fallback.** A save that fails with a quota-shaped error —
  `EDQUOT`/`ENOSPC`, or a message matching "quota exceeded" /
  "storageQuotaExceeded" / "disk quota exceeded" — frees Drive space by
  deleting older Drive checkpoints (verified-local copies first, then Drive-only
  ones, oldest first, under the same two guards) and retries the save **once**.
  A retry that still fails warns loudly and re-raises the original error, so a
  step is never reported as saved when it was not. Any other error re-raises
  untouched with nothing deleted.

Checkpoint format (`talos-training-checkpoint-v1`), the save/load APIs and
`OUT_DIR` semantics are unchanged. Overrides: `TALOS_LOCAL_CHECKPOINT_DIR` and
`TALOS_LOCAL_CHECKPOINT_LIMIT_BYTES`.

**Verified:** the policy is CPU-only unit-tested (24 tests in
[`tests/test_checkpoint_storage.py`](tests/test_checkpoint_storage.py) —
verified moves, failed-verification retention, eviction order, both never-delete
guards, cross-store resume, and four quota-fallback cases), and the notebook
cells that wire it run under CI integration tests. **Not verified:** nothing
here has run on a GPU — notebook execution on a T4 or A100 is unverified, and
the quota fallback has not yet been exercised against a genuinely full Drive.

## Quick start

```bash
# parameter counts for every preset (no download, no GPU)
python -m configs.compute --summary

# tiny forward/backward smoke test on CPU
python -m scripts.cli --steps 3 --seq 64

# train the 254K preset on a deterministic synthetic corpus (CPU, ~45 s)
python -m tools.make_synthetic_oasst1 --docs 400 --seed 0 --output /tmp/oasst1.jsonl
python -m scripts.train_oasst1 --data /tmp/oasst1.jsonl --out-dir /tmp/talos_run \
    --epochs 3 --seq 64 --batch 4 --seed 0

# eval + generation on the resulting checkpoint
python -m scripts.eval_checkpoint --checkpoint /tmp/talos_run --seed 0
python -m scripts.generate --checkpoint /tmp/talos_run \
    --prompt "The capital of France is" --max-new-tokens 32

# tokenizer compression on a held-out JSONL slice
python -m scripts.measure_tokenizer_compression --asset talos_1b_32k \
    --slice heldout=/tmp/fw_heldout_1k.jsonl

# test suite
python -m pytest -q
```

Expect incoherent text from the 254K model — the point of that run is a
deterministic config → data → train → checkpoint → eval → generate loop, not
language quality.

## TALLX2 (PFX-COW) — exact inference cache

Use TALLX2 when multiple live prompts start with the same tokens, or when you
want to branch a generation. It shares immutable KV blocks in memory and gives
each writer its own storage on divergence. This is a **functional release, not
90/90 qualification**. The default resident cache, TALL and TALLX1 are unchanged.

### Try it on CPU

Use Python 3.10+ in a virtual environment. Before merge, add
`--branch ddm/ship-tallx2-pfx-cow` to `git clone`.

```sh
git clone https://github.com/Promethean-Studios/talos.git
cd talos
python -m pip install -e .
python examples/tallx2_quickstart.py
```

The [worked example](examples/tallx2_quickstart.py) runs real inference on the
randomly initialized 254,272-parameter tiny preset, not a trained chatbot. Two
prompts share five tokens (a four-token block and a one-token block), then the
second session forks. On a clean clone of `876ac64` with Python 3.12.3 and
PyTorch 2.15.0+cpu, the four greedy IDs were `[270, 610, 505, 319]` and
`[517, 752, 515, 30]`. The run recorded **2 prefix block hits**, next IDs 870
and 929 after branches 8 and 9, and **0 live blocks** after release.

### Enable on your model

Create one pool per fixed `model.eval()` instance. Reuse it for overlapping
sessions; serialize calls. Each `prompt` is a `[1, length]` token tensor on the
model device. This example keys the first five tokens:

```python
import torch
from ddm.tallx2 import Tallx2Pool
from inference import decode_step

pool = Tallx2Pool(model, prefix_len=5)
with torch.no_grad():
    logits, cache = pool.prefill(prompt)
    try:
        token = logits[:, -1].argmax(-1, keepdim=True)
        logits = decode_step(model, cache, token, cache.length)
    finally:
        cache.release_session()
```

| `Tallx2Pool` option | Default | Meaning |
|---|---:|---|
| `block_size` | 64 | Maximum tokens per block. Decode allocates private blocks on demand, capped by remaining context. |
| `prefix_len` | 0 | Number of leading tokens to key, overridable per `prefill`. Zero explicitly uses resident `KVCache` (`cache.is_resident`). |
| `max_shared_blocks` | 1024 | Pool limit on sealed blocks, including forks. Overflow raises `MemoryError`, not a silent fallback. Not a total RAM limit. |
| `exact` | `True` | Only exact mode is supported; `False` raises `ValueError`. |

A cumulative SHA-256 of token IDs locates a block. Only byte-identical K/V
can share it; mismatches stay private. `child = cache.fork()` seals a keyed
session's history, including partial blocks, and increments references without
copying the history. Call `release_session()` on **each** session, including
children, even on errors. The last release removes the block and its index
entry. `pool.stats()` reports `live_blocks`, `shared_blocks` (sealed),
`multi_owner_blocks`, `private_blocks`, `references`, cumulative `freed_blocks`,
`resident_sessions`, allocated KV bytes (`kv_bytes`) and allocation bounds.

### Measured against resident T0 — tiny CPU only

| Phase 1 trace | Host memory reduction | Throughput retained | Greedy match |
|---|---:|---:|---:|
| W3 prefix-heavy (16 keyed) | 71.65% | 85.09% | 512/512 per repeat |
| W4 mixed (16 keyed, 20 resident) | 32.91% | 89.90% | 768/768 per repeat |

These are paired medians for the **public API**, not the earlier experimental
candidate. One CPU thread, fp32, two excluded warmups and five alternating
pairs per trace. Memory reduction is `1 − TALLX2/T0` using the full host ledger
at the same trace step, not peak process RSS. Throughput is the ratio of useful
output tokens/s including prefill and decode. All measured pairs completed,
passed ledger reconciliation and matched every greedy token. Neither cell met
both 90% thresholds; full qualification remains a separate program.

The cache trades speed for retained memory: each new prompt still uses full
resident prefill to preserve numerical behavior, and decode materializes dense
K/V per layer. Forking reuses existing history without a second prefill. Only
batch-one, single-token decode is supported. GPU and Argo-1B are unverified.
See [paired runs, ledgers and confidence intervals](benchmarks/tallx2-release.json).
To replay from the clone, install `psutil` and run
`python -m experiments.x2c.tallx2 > results-tallx2.json`.

## Repository layout

```text
talos/
├── model/          # Transformer: attention backends, RoPE, RMSNorm, SwiGLU, MoE, KV cache
├── configs/        # Presets, canonical registry, parameter/FLOP helper
├── tokenizer/      # Byte-level BPE (train/encode/decode), committed-asset registry + guards
├── assets/tokenizers/  # Committed tokenizer assets + MANIFEST.json (sha256 pins)
├── data/           # Streaming data pipeline + packed-token dataset
├── training/       # Training-side utilities (schedules, synthetic corpora)
├── scripts/        # CLIs: corpus prep, training, eval, generation, tokenizer tools, benchmarks
├── inference/      # Canonical prefill/decode + generation
├── evaluation/     # Reproducible checkpoint evaluation harness
├── quantization/   # int8 experiments
├── distributed/    # Distributed-training scaffolding (not implemented)
├── benchmarks/     # Committed measurement artifacts
├── docs/           # Architecture, scaling, tokenizer, trainer, status
└── tests/          # Test suite
```

## Documentation

| Document | Covers |
|---|---|
| [`docs/STATUS.md`](docs/STATUS.md) | **Start here.** The single project-status overview, with an evidence level per row. |
| [`docs/architecture.md`](docs/architecture.md) | Every model design decision: GQA, RoPE/YaRN, RMSNorm, SwiGLU, MoE routing, attention abstraction, KV cache. |
| [`docs/SCALING.md`](docs/SCALING.md) | Measured scaling progression, metric conventions, the 1B parameter/memory arithmetic. |
| [`docs/tokenizer.md`](docs/tokenizer.md) | Tokenizer design, the shipped 32K/49K assets, pairing guards, regeneration rules. |
| [`docs/trainer.md`](docs/trainer.md) | Training execution reference: flags, guards, checkpoint format, resume semantics. |
| [`benchmarks/`](benchmarks/) | Committed measurement artifacts and their provenance. |
| [`data/README.md`](data/README.md) | The streaming data pipeline. |

## Scope

The long-term research direction is a much larger sparse (MoE) model; the
relevant configs exist as **design artifacts only** and are owner-gated — see
[`docs/architecture.md`](docs/architecture.md) §9. Nothing in this repository
trains, benchmarks, or simulates that model today.

## License

See the repository license for the current licensing terms.
