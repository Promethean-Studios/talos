"""Task 3 tests: plan parity, telemetry, and the OOM ladder's fake device.

These import the benchmark script, which imports torch, so they run in CI (and
on any box that has torch). They are CPU-only: no GPU, no launch.
"""
from __future__ import annotations

import argparse

import pytest

torch = pytest.importorskip("torch")

from scripts.benchmark_1b import (  # noqa: E402
    LOSS_PARITY_TOL,
    PLAN_GRAD_ACCUM,
    PLAN_MATRIX_CELLS,
    PLAN_MICRO_BATCH,
    PLAN_SEQ,
    PLAN_USE_8BIT_ADAM,
    LadderResult,
    MatrixEntry,
    TrainBenchResult,
    bootstrap_ci,
    build_plan_parity_matrix,
    ladder_microbatches,
    log_attention_backend,
    loss_parity_guard,
    make_arg_parser,
    paired_median_delta,
    plan_parity_report,
    run_oom_ladder,
)


# ---------------------------------------------------------------------------
# 1. Plan parity against the frozen L4 plan
# ---------------------------------------------------------------------------
def test_defaults_match_the_frozen_l4_plan():
    args = make_arg_parser().parse_args([])
    assert args.preset == "talos_1b"
    assert args.grad_accum == PLAN_GRAD_ACCUM == 16
    assert args.seq == PLAN_SEQ == 2048
    assert args.amp == "bf16"
    assert args.attention_backend == "sdpa"
    assert args.grad_checkpoint is True          # plan: checkpointing ON
    assert args.adam_8bit is PLAN_USE_8BIT_ADAM is True


def test_parity_report_is_green_on_the_defaults_and_checks_the_notebook_code():
    report = plan_parity_report(make_arg_parser().parse_args([]))
    assert report["ok"] is True, [c for c in report["checks"] if not c["ok"]]
    notebook = report["notebook_cross_check"]
    # The notebook's own sizing function must agree with the harness constants.
    assert notebook["micro_batch"] == PLAN_MICRO_BATCH
    assert notebook["grad_accum"] == PLAN_GRAD_ACCUM
    assert notebook["rows_per_step"] == PLAN_MICRO_BATCH * PLAN_GRAD_ACCUM


def test_parity_report_flags_a_deviation_and_names_the_override():
    args = make_arg_parser().parse_args(["--grad-accum", "1", "--no-adam-8bit"])
    report = plan_parity_report(args)
    assert report["ok"] is False
    failed = {c["check"] for c in report["checks"] if not c["ok"]}
    assert {"grad_accum", "adam_8bit"} <= failed
    assert "grad_accum" in report["override_flags"]


def test_plan_parity_matrix_is_the_plans_cells_with_ckpt_on_and_off():
    plan = build_plan_parity_matrix(seq=2048)
    shapes = {(c.microbatch, c.grad_accum) for c in plan}
    assert shapes == set(PLAN_MATRIX_CELLS) == {(4, 16), (2, 32)}
    assert {c.grad_checkpoint for c in plan} == {False, True}
    assert len(plan) == 4
    for cfg in plan:
        assert cfg.amp == "bf16" and cfg.attention_backend == "sdpa"
        assert cfg.seq == 2048
        # 64 rows per optimizer step in every cell: the schedule is unchanged.
        assert cfg.microbatch * cfg.grad_accum == 64


# ---------------------------------------------------------------------------
# 2. OOM ladder with a device that raises instead of returning an OOM result
# ---------------------------------------------------------------------------
def test_ladder_catches_a_raising_oom_device_and_keeps_halving():
    oom = torch.cuda.OutOfMemoryError("CUDA out of memory (simulated device)")
    seen = []

    def raising_attempt(mb):
        seen.append(mb)
        if mb > 2:
            raise oom
        return TrainBenchResult(label=f"mb={mb}", config={}, ok=True,
                                tokens_per_sec=100.0 * mb, tokens=1)

    result = run_oom_ladder(raising_attempt, start=8, seq=2048)
    assert seen == [8, 4, 2]
    assert [r.status for r in result.rungs] == ["oom", "oom", "ok"]
    assert result.winner_microbatch == 2
    assert result.winner_tokens_per_sec == 200.0


def test_ladder_records_a_non_oom_error_without_aborting():
    def bad_attempt(mb):
        raise RuntimeError("device fell over")

    result = run_oom_ladder(bad_attempt, start=4, seq=64)
    assert [r.status for r in result.rungs] == ["error", "error", "error"]
    assert result.winner_microbatch is None


def test_ladder_still_halves_8_4_2_1():
    assert ladder_microbatches(8) == [8, 4, 2, 1]


# ---------------------------------------------------------------------------
# 3. Telemetry: bootstrap CI and paired medians
# ---------------------------------------------------------------------------
def test_bootstrap_ci_is_deterministic_and_brackets_the_median():
    samples = [100.0, 101.0, 99.0, 500.0, 100.5]
    first = bootstrap_ci(samples, seed=0)
    second = bootstrap_ci(samples, seed=0)
    assert first == second
    assert first["median"] == pytest.approx(100.5)
    low, high = first["ci95"]
    assert low <= first["median"] <= high
    assert first["n"] == 5


def test_bootstrap_ci_degrades_honestly_with_no_or_one_sample():
    assert bootstrap_ci([])["median"] is None
    single = bootstrap_ci([42.0])
    assert single["median"] == 42.0 and single["ci95"] is None


def test_paired_median_delta_uses_the_paired_repeats_only():
    a = [100.0, 100.0, 100.0]
    b = [90.0, 92.0, 94.0]
    out = paired_median_delta(a, b)
    assert out["pairs"] == 3
    assert out["median_delta"] == pytest.approx(-8.0)
    short = paired_median_delta(a, b[:2])
    assert short["pairs"] == 2


# ---------------------------------------------------------------------------
# 4. Matched-seed loss guard + skipped-update telemetry
# ---------------------------------------------------------------------------
def _entry(mb, accum, ckpt, loss, skipped=0):
    return MatrixEntry(
        label=f"amp=bf16/mb={mb}/accum={accum}/ckpt={ckpt}",
        config={
            "amp": "bf16", "attention_backend": "sdpa", "grad_checkpoint": ckpt,
            "grad_accum": accum, "microbatch": mb, "seq": 2048,
        },
        status="ok",
        loss=loss,
        skipped_updates=skipped,
    )


def test_loss_guard_passes_when_ckpt_on_and_off_agree():
    guard = loss_parity_guard([_entry(4, 16, False, 9.0), _entry(4, 16, True, 9.0 + 1e-6)])
    assert guard["ok"] is True
    assert guard["pairs"][0]["abs_delta"] <= LOSS_PARITY_TOL


def test_loss_guard_fails_when_ckpt_changes_the_computation():
    guard = loss_parity_guard([_entry(4, 16, False, 9.0), _entry(4, 16, True, 9.5)])
    assert guard["ok"] is False
    assert guard["pairs"][0]["abs_delta"] == pytest.approx(0.5)


def test_loss_guard_skips_pairs_that_were_not_both_measured():
    guard = loss_parity_guard([_entry(4, 16, False, 9.0), _entry(4, 16, True, None)])
    assert guard["ok"] is None
    assert guard["pairs"][0]["compared"] is False


# ---------------------------------------------------------------------------
# 5. The one-line attention-backend log
# ---------------------------------------------------------------------------
class _FakeModel:
    class backend:  # noqa: N801 - stand-in for the real backend instance
        pass


def test_attention_backend_log_reports_the_effective_backend(capsys):
    model = _FakeModel()
    model.backend = type("PlainAttentionBackend", (), {})()
    info = log_attention_backend("sdpa", model)
    out = capsys.readouterr().out
    assert "attention backend:" in out
    assert out.count("\n") == 1
    assert info["effective"] == "PlainAttentionBackend"
    assert info["plain_fallback"] is True


def test_attention_backend_log_sees_an_sdpa_model():
    model = _FakeModel()
    model.backend = type("SDPAAttentionBackend", (), {})()
    info = log_attention_backend("sdpa", model)
    assert info["plain_fallback"] is False
