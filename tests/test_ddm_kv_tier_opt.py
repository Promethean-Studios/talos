"""Tests for the DDM tier-optimization study (``experiments/ddm_kv_tier_opt.py``).

Spec tests (a)-(h) from ``tasks/ddm-tier-optimization-spec.md``:

(a) batched single ``preadv`` returns bytes identical to per-block reads;
(b) residency promote/demote hysteresis state machine, budget respected;
(c) prefetch thread stages correct blocks, depth respected, clean close;
(d) async writer queue drains fully before ``close()`` unlinks (close mid-queue);
(e) cost-aware decisions deterministic, no wall-clock inputs;
(f) logits identical across resident / T0 / each optimization / TALL within 1e-4
    over prefill + 128 decode steps, and exactly equal across two TALL runs;
(g) ledger arithmetic (bytes, counts) consistent;
(h) flags default-off constructs a cache behaviourally equal to the original.

Pure-Python state-machine tests still import the module, which imports torch,
so the whole file is gated on torch being importable (run with
``PYTHONPATH=/opt/torchsite``). Tiny geometry, deterministic seeds, CPU only.
"""
from __future__ import annotations

import os
import threading

import pytest

torch = pytest.importorskip("torch")

from configs.presets import tiny_config  # noqa: E402
from experiments import ddm_kv_tier_opt as opt  # noqa: E402
from experiments.ddm_kv_cache import DiskTieredKVCache  # noqa: E402
from experiments.ddm_kv_tier_opt import (  # noqa: E402
    CONDITION_FLAGS,
    HOT_BUDGET_BYTES,
    OptimizedTieredKVCache,
    PlacementState,
    build_cache,
)
from inference.generate import decode_step, prefill  # noqa: E402
from model import TalosGPT  # noqa: E402
from model.utils import set_seed  # noqa: E402

LOGIT_ATOL = 1e-4
LAYERS, KV_HEADS, HEAD_DIM, MAX_SEQ, BLOCK = 2, 2, 16, 512, 64
RECORD = 1 * KV_HEADS * BLOCK * HEAD_DIM * 4 * 2  # 16,384 B per layer per block


def _new(**flags) -> OptimizedTieredKVCache:
    return OptimizedTieredKVCache(LAYERS, KV_HEADS, HEAD_DIM, MAX_SEQ, block_size=BLOCK, **flags)


def _fill(cache, n_tokens: int, seed: int = 0):
    """Prefill every layer with ``n_tokens`` random fp32 K/V; return the tensors written."""
    g = torch.Generator().manual_seed(seed)
    written = []
    for layer in range(LAYERS):
        k = torch.randn(1, KV_HEADS, n_tokens, HEAD_DIM, generator=g)
        v = torch.randn(1, KV_HEADS, n_tokens, HEAD_DIM, generator=g)
        cache.update(layer, k, v, 0)
        written.append((k, v))
    return written


# ---------------------------------------------------------------------------
# (a) batched contiguous read == per-block reads, byte for byte
# ---------------------------------------------------------------------------
def test_a_batched_single_pread_matches_per_block_reads():
    cache = _new(batched_io=True)
    try:
        written = _fill(cache, 256)  # 4 completed blocks per layer
        cache._wait_writes()
        n = 4
        k_ref, v_ref = written[0]
        out_k = torch.empty(1, KV_HEADS, n * BLOCK, HEAD_DIM)
        out_v = torch.empty_like(out_k)
        before = cache.ledger.syscalls["preadv"]
        cache._read_run_into(0, 0, n, out_k, out_v)
        assert cache.ledger.syscalls["preadv"] == before + 1  # one syscall for the whole prefix

        per_k = torch.empty_like(out_k)
        per_v = torch.empty_like(out_v)
        for b in range(n):
            cache._read_block_into(0, b, per_k, per_v)
        assert torch.equal(out_k, per_k) and torch.equal(out_v, per_v)
        assert torch.equal(out_k, k_ref[:, :, : n * BLOCK]) and torch.equal(out_v, v_ref[:, :, : n * BLOCK])
    finally:
        cache.close()


# ---------------------------------------------------------------------------
# (b) residency hysteresis state machine + budget
# ---------------------------------------------------------------------------
def test_b_residency_promote_at_k_demote_only_after_m_low_steps():
    st = PlacementState(record_bytes=10, budget_bytes=100, promote_k=2, window=4, demote_m=2)
    key = (0, 0)
    st.observe(key, 1)
    st.observe(key, 2)
    assert st.may_promote(key, 2)  # 2 accesses in the window >= k
    st.promote(key, "payload")
    assert st.hot_bytes == 10

    # Window is steps (t-4, t]; accesses at {1, 2}. Count stays >= k through step 4.
    assert st.residency_demotions(0, 3) == []
    assert st.residency_demotions(0, 4) == []
    # Step 5: one access in window (low) -> streak 1 < m, no demotion yet.
    assert st.residency_demotions(0, 5) == []
    # Step 6: zero in window -> streak 2 == m -> demote.
    assert st.residency_demotions(0, 6) == [key]
    st.demote(key)
    assert st.hot_bytes == 0


def test_b_budget_is_respected_and_only_the_quiet_block_is_demoted():
    st = PlacementState(record_bytes=10, budget_bytes=20, promote_k=2, window=4, demote_m=3)
    a, b, c = (0, 0), (0, 1), (0, 2)
    for step in (1, 2):
        st.observe(a, step)
        st.observe(b, step)
    st.promote(a, "a")
    st.promote(b, "b")
    assert not st.may_promote(c, 2)  # budget full: 2 * 10 == 20
    with pytest.raises(ValueError):
        st.promote(c, "c")
    assert st.hot_bytes <= st.budget_bytes

    # `a` keeps being used at steps 3..4; `b` goes quiet after step 2.
    st.observe(a, 3)
    st.observe(a, 4)
    assert st.residency_demotions(0, 3) == []
    assert st.residency_demotions(0, 4) == []
    assert st.residency_demotions(0, 5) == []  # b: 1 low step < m
    assert st.residency_demotions(0, 6) == []  # b: 2 low steps < m
    assert st.residency_demotions(0, 7) == [b]  # b: 3 consecutive low steps == m; a is still in use
    st.demote(b)
    assert st.hot_bytes == 10  # only `a` remains hot
    assert st.hot_bytes <= st.budget_bytes


# ---------------------------------------------------------------------------
# (c) prefetch thread: correct blocks, depth respected, clean close
# ---------------------------------------------------------------------------
def test_c_prefetch_stages_correct_blocks_respects_depth_and_closes_cleanly():
    cache = _new(prefetch_depth=2)
    p = cache._prefetcher
    assert p is not None
    try:
        written = _fill(cache, 192)  # 3 completed blocks per layer
        # The step boundary requested one prefix read per layer; depth=2 leaves one slot per layer.
        assert len(p._outstanding[0]) == 1
        assert len(p._free[0]) == 1
        assert p.request(0, 3) is True  # takes the last free slot
        dropped_before = cache.ledger.prefetch["dropped"]
        assert p.request(0, 1) is False  # depth respected: no slot left
        assert cache.ledger.prefetch["dropped"] == dropped_before + 1

        entry = p.take(0)
        assert entry is not None and entry.m == 3
        staged = torch.frombuffer(
            memoryview(entry.buf)[: 3 * RECORD], dtype=torch.float32, count=3 * RECORD // 4
        ).view(3, 2, 1, KV_HEADS, BLOCK, HEAD_DIM)
        k_ref, v_ref = written[0]
        for b in range(3):
            assert torch.equal(staged[b, 0], k_ref[:, :, b * BLOCK : (b + 1) * BLOCK])
            assert torch.equal(staged[b, 1], v_ref[:, :, b * BLOCK : (b + 1) * BLOCK])
        p.release(entry)
        p.drain()
    finally:
        thread = p._thread
        cache.close()
    assert cache._prefetcher is None
    assert not thread.is_alive()
    assert not os.path.exists(cache.path)


# ---------------------------------------------------------------------------
# (d) async writer drains fully before close() unlinks (close mid-queue)
# ---------------------------------------------------------------------------
def test_d_async_queue_drains_before_close_unlinks():
    cache = _new(async_workers=True, write_queue_items=1)
    writer = cache._writer
    assert writer is not None
    _fill(cache, 320)  # 5 blocks x 2 layers = 10 queued writes, queue depth 1 -> mid-queue at close
    path = cache.path
    cache.close()
    assert not writer.is_alive()
    assert cache.ledger.blocks_written == 10
    assert cache.ledger.bytes_written_total == 10 * RECORD
    assert cache.ledger.file_payload_current_bytes == 10 * RECORD
    assert not os.path.exists(path)


# ---------------------------------------------------------------------------
# (e) cost-aware placement: deterministic, no wall-clock input
# ---------------------------------------------------------------------------
class _NoClock:
    def perf_counter(self):  # pragma: no cover - must never be reached
        raise AssertionError("wall clock used in placement decision path")

    def time(self):  # pragma: no cover
        raise AssertionError("wall clock used in placement decision path")


def _access_pattern(st: PlacementState) -> None:
    for step in range(1, 7):
        st.observe((0, 0), step)
    st.observe((0, 3), 5)
    st.observe((0, 3), 6)
    st.observe((0, 1), 2)
    st.observe((0, 2), 1)  # seen once, long ago: positive but small value


def test_e_cost_aware_decisions_are_deterministic_and_clock_free(monkeypatch):
    monkeypatch.setattr(opt, "time", _NoClock())
    runs = []
    for _ in range(2):
        st = PlacementState(record_bytes=RECORD, budget_bytes=2 * RECORD)
        _access_pattern(st)
        runs.append(st.cost_plan(0, range(4), 6, 20, 1.0, 2 * RECORD))
    (rows_a, sel_a), (rows_b, sel_b) = runs
    assert rows_a == rows_b
    assert sel_a == sel_b
    assert len(sel_a) * RECORD <= 2 * RECORD
    assert {r["decision"] for r in rows_a} <= {"hot", "cold"}
    assert len(rows_a) == 4  # one decision row per candidate block
    # Highest-value blocks (0 and 3, the recently and repeatedly used ones) take the budget.
    assert sel_a == {0, 3}
    # The transfer-cost constant scales every value equally, so the selection is unchanged.
    st = PlacementState(record_bytes=RECORD, budget_bytes=2 * RECORD)
    _access_pattern(st)
    _, sel_scaled = st.cost_plan(0, range(4), 6, 20, 3.0, 2 * RECORD)
    assert sel_scaled == sel_a


# ---------------------------------------------------------------------------
# Model-driven helpers for (f) and (h)
# ---------------------------------------------------------------------------
PROMPT = 384
DECODE = 128


@pytest.fixture(scope="module")
def tiny_model():
    set_seed(0)
    model = TalosGPT(tiny_config().derive())
    model.eval()
    return model


def _transaction(model, cache, prompt, first_token):
    logits_out = []
    with torch.no_grad():
        logits, cache = prefill(model, prompt, cache=cache)
        logits_out.append(logits[0].clone())
        tok = first_token
        steps = []
        for _ in range(DECODE):
            out = decode_step(model, cache, tok, cache.length)
            steps.append(out[0, 0].clone())
            tok = out[:, -1:, :].argmax(dim=-1)
    return logits_out[0], torch.stack(steps)


def _prompt_and_token(model):
    g = torch.Generator().manual_seed(1)
    prompt = torch.randint(0, model.config.vocab_size, (1, PROMPT), generator=g)
    with torch.no_grad():
        seed_logits, _ = prefill(model, prompt)
    first = seed_logits[:, -1:, :].argmax(dim=-1)
    return prompt, first


def test_f_logits_match_resident_across_all_conditions(tiny_model):
    assert set(CONDITION_FLAGS) == {"T1_prefetch", "T2_residency", "T3_batched_io", "T4_async_workers", "T5_cost_aware", "TALL"}
    prompt, first = _prompt_and_token(tiny_model)
    resident_cache = tiny_model.new_cache(1, "cpu", torch.float32)
    ref_prefill, ref_steps = _transaction(tiny_model, resident_cache, prompt, first)
    for name in ("T0", "T1_prefetch", "T2_residency", "T3_batched_io", "T4_async_workers", "T5_cost_aware", "TALL"):
        cache = build_cache(tiny_model, name)
        try:
            got_prefill, got_steps = _transaction(tiny_model, cache, prompt, first)
        finally:
            cache.close()
        assert (ref_prefill - got_prefill).abs().max().item() <= LOGIT_ATOL, name
        assert (ref_steps - got_steps).abs().max().item() <= LOGIT_ATOL, name
        assert torch.equal(ref_steps.argmax(-1), got_steps.argmax(-1)), name  # greedy agreement at every position

    tall_a = build_cache(tiny_model, "TALL")
    tall_b = build_cache(tiny_model, "TALL")
    try:
        _, steps_a = _transaction(tiny_model, tall_a, prompt, first)
        _, steps_b = _transaction(tiny_model, tall_b, prompt, first)
    finally:
        tall_a.close()
        tall_b.close()
    assert torch.equal(steps_a, steps_b)  # exact across runs: threads affect timing only


# ---------------------------------------------------------------------------
# (g) ledger arithmetic
# ---------------------------------------------------------------------------
def test_g_ledger_arithmetic_is_consistent_after_all_on_run():
    cache = _new(**CONDITION_FLAGS["TALL"])
    try:
        _fill(cache, 320)
        g = torch.Generator().manual_seed(7)
        for step in range(70):  # one-token decode appends across both layers
            for layer in range(LAYERS):
                k = torch.randn(1, KV_HEADS, 1, HEAD_DIM, generator=g)
                v = torch.randn(1, KV_HEADS, 1, HEAD_DIM, generator=g)
                cache.update(layer, k, v, cache._layer_len[layer])
        cache._wait_writes()
        led = cache.ledger
        with led.lock:
            assert led.bytes_written_total == led.blocks_written * RECORD
            assert led.bytes_read_total == led.blocks_read * RECORD
            assert led.file_payload_current_bytes == led.blocks_written * RECORD
            assert led.file_payload_peak_bytes >= led.file_payload_current_bytes
            assert led.hot["bytes_current"] == len(cache._state.hot) * RECORD
            assert led.hot["bytes_peak"] <= HOT_BUDGET_BYTES
            assert led.placement_counts["hot"] + led.placement_counts["cold"] == len(led.placement_table)
            assert led.syscalls["pwritev"] >= 1  # batched commits used
            assert led.syscalls["preadv"] >= 1  # batched prefix reads used
            assert led.to_dict()["persistent_kv_ram_peak_bytes"] >= led.hot["bytes_current"]
            out = led.to_dict()
        assert out["syscalls"]["fadvise"] == led.syscalls["fadvise"]
        assert out["hot_tier"]["bytes_peak"] <= HOT_BUDGET_BYTES
    finally:
        cache.close()


# ---------------------------------------------------------------------------
# (h) flags default-off == original DiskTieredKVCache
# ---------------------------------------------------------------------------
def test_h_default_off_is_behaviourally_the_original():
    base = DiskTieredKVCache(LAYERS, KV_HEADS, HEAD_DIM, MAX_SEQ, block_size=BLOCK)
    off = _new()
    try:
        assert off._all_off and off._prefetcher is None and off._writer is None and off._write_q is None
        assert isinstance(off, DiskTieredKVCache)
        g = torch.Generator().manual_seed(3)
        for layer in range(LAYERS):
            k = torch.randn(1, KV_HEADS, 100, HEAD_DIM, generator=g)
            v = torch.randn(1, KV_HEADS, 100, HEAD_DIM, generator=g)
            a = base.update(layer, k, v, 0)
            b = off.update(layer, k, v, 0)
            assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
        for step in range(20):
            for layer in range(LAYERS):
                k = torch.randn(1, KV_HEADS, 1, HEAD_DIM, generator=g)
                v = torch.randn(1, KV_HEADS, 1, HEAD_DIM, generator=g)
                pos = 100 + step
                a = base.update(layer, k, v, pos)
                b = off.update(layer, k, v, pos)
                assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
        assert base.ledger.bytes_written_total == off.ledger.bytes_written_total
        assert base.ledger.bytes_read_total == off.ledger.bytes_read_total
        assert base.persistent_kv_bytes() == off.persistent_kv_bytes()
    finally:
        base.close()
        off.close()
