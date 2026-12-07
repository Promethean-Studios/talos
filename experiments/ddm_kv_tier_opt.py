"""Optimized disk-tiered KV cache for the DDM tier-optimization study.

``OptimizedTieredKVCache`` composes the existing :class:`DiskTieredKVCache`
file layout (same header, same 64-token blocks, same per-layer fp32 K-then-V
record of 16,384 B at the tiny geometry, same offsets) with five independently
toggleable optimizations:

1. ``prefetch_depth`` — a background reader thread stages prefix reads for the
   next decode step into a bounded ring of buffers (``depth`` slots per layer).
2. ``residency`` — a RAM hot tier with a byte budget; threshold promotion
   (``promote_k`` accesses inside a ``window``) and demotion hysteresis
   (``demote_m`` consecutive low-use steps).
3. ``batched_io`` — one ``pread``/``preadv`` per contiguous run of completed
   blocks on the read side; on the write side, deferred block commits flushed
   once per decode step (one contiguous write per run, one ``fdatasync``, one
   advisory ``fadvise`` per batch).
4. ``async_workers`` — materialize→write→sync→advise runs on a background
   writer with a bounded queue; the decode path only enqueues. Reads and
   ``close()`` wait for the queue to drain.
5. ``cost_aware`` — deterministic placement: ranks blocks by window access rate
   times remaining steps times a transfer-cost constant, then fills the RAM
   budget greedily. No clocks in the decision path; every decision is appended
   to the ledger's placement table.

With every flag off the instance delegates to :class:`DiskTieredKVCache`, so it
is behaviourally identical to the original (checked by a test).

Floor, stated plainly: full attention needs the whole completed prefix in RAM
transiently at every decode step. Persistent RAM can be cut, but no placement
policy removes the prefix from RAM at attention time; the optimizations target
read volume, syscall count and overlap.
"""
from __future__ import annotations

import collections
import os
import queue
import threading
import time
from typing import Any, Deque, Dict, List, Optional, Sequence, Set, Tuple

import torch

from experiments.ddm_kv_cache import HEADER_BYTES, CacheLedger, DiskTieredKVCache

__all__ = [
    "OptimizedTieredKVCache",
    "OptimizedLedger",
    "PlacementState",
    "FLAG_NAMES",
]

FLAG_NAMES: Tuple[str, ...] = ("prefetch_depth", "residency", "batched_io", "async_workers", "cost_aware")
_F32 = 4
Key = Tuple[int, int]


def _tobytes(t: torch.Tensor) -> bytes:
    return t.detach().cpu().contiguous().numpy().tobytes()


def _runs(blocks: Sequence[int]) -> List[Tuple[int, int]]:
    """Group ascending block indices into (first, count) contiguous runs."""
    out: List[Tuple[int, int]] = []
    for b in blocks:
        if out and out[-1][0] + out[-1][1] == b:
            out[-1] = (out[-1][0], out[-1][1] + 1)
        else:
            out.append((b, 1))
    return out


# ---------------------------------------------------------------------------
# Ledger
# ---------------------------------------------------------------------------
class OptimizedLedger(CacheLedger):
    """:class:`CacheLedger` plus syscall, hot-tier, prefetch and staging counters.

    ``lock`` guards every mutation because the writer and prefetch threads
    update the same counters as the decode thread.
    """

    def __init__(self, fdatasync_enabled: bool) -> None:
        super().__init__(fdatasync_enabled)
        self.lock = threading.RLock()
        self._reset_extras()

    def _reset_extras(self) -> None:
        self.syscalls: Dict[str, int] = {"pread": 0, "preadv": 0, "pwrite": 0, "pwritev": 0, "fdatasync": 0, "fadvise": 0}
        self.hot: Dict[str, int] = {"bytes_current": 0, "bytes_peak": 0, "promotions": 0, "demotions": 0, "hit_blocks": 0}
        self.prefetch: Dict[str, int] = {"requests": 0, "dropped": 0, "consumed": 0, "blocks_served": 0, "staging_bytes_peak": 0}
        self.staging: Dict[str, int] = {"read_buffer_capacity_bytes": 0, "pending_write_bytes_peak": 0, "write_queue_peak_items": 0}
        self.placement_table: List[Dict[str, Any]] = []
        self.placement_counts: Dict[str, int] = {"hot": 0, "cold": 0}

    def clear(self) -> None:
        with self.lock:
            super().clear()
            self._reset_extras()

    def to_dict(self) -> Dict[str, Any]:
        with self.lock:
            out = super().to_dict()
            out.update(
                {
                    "syscalls": dict(self.syscalls),
                    "hot_tier": dict(self.hot),
                    "prefetch": dict(self.prefetch),
                    "staging": dict(self.staging),
                    "placement_counts": dict(self.placement_counts),
                }
            )
        return out


# ---------------------------------------------------------------------------
# Pure placement bookkeeping (no I/O, no clocks)
# ---------------------------------------------------------------------------
class PlacementState:
    """Hot-tier bookkeeping keyed by ``(layer, block_index)``.

    ``step`` is supplied by the caller (decode-step counter). Payloads are
    opaque; the cache stores ``(k, v)`` tensors in them. ``hot_bytes`` is always
    ``len(hot) * record_bytes`` and never exceeds ``budget_bytes``.
    """

    def __init__(
        self,
        record_bytes: int,
        budget_bytes: int,
        promote_k: int = 2,
        window: int = 8,
        demote_m: int = 4,
    ) -> None:
        if record_bytes <= 0:
            raise ValueError("record_bytes must be positive")
        if budget_bytes < 0:
            raise ValueError("budget_bytes must be >= 0")
        if promote_k < 1 or window < promote_k or demote_m < 1:
            raise ValueError("require promote_k >= 1, window >= promote_k, demote_m >= 1")
        self.record_bytes = int(record_bytes)
        self.budget_bytes = int(budget_bytes)
        self.promote_k = int(promote_k)
        self.window = int(window)
        self.demote_m = int(demote_m)
        self.hot: Dict[Key, Any] = {}
        self._accesses: Dict[Key, Deque[int]] = {}
        self._first_seen: Dict[Key, int] = {}
        self._low_streak: Dict[Key, int] = {}

    @property
    def hot_bytes(self) -> int:
        return len(self.hot) * self.record_bytes

    def observe(self, key: Key, step: int) -> None:
        """Record one access of ``key`` at ``step`` (at most one per step)."""
        if key not in self._first_seen:
            self._first_seen[key] = step
        dq = self._accesses.get(key)
        if dq is None:
            dq = collections.deque(maxlen=self.window)
            self._accesses[key] = dq
        if dq and dq[-1] == step:
            return
        dq.append(step)

    def window_count(self, key: Key, step: int) -> int:
        dq = self._accesses.get(key)
        if not dq:
            return 0
        return sum(1 for s in dq if s > step - self.window)

    def observed_steps(self, key: Key, step: int) -> int:
        return max(1, min(self.window, step - self._first_seen[key] + 1))

    def residency_demotions(self, layer: int, step: int) -> List[Key]:
        """Advance hysteresis counters for this layer's hot blocks; return keys to demote."""
        out: List[Key] = []
        for key in sorted(k for k in self.hot if k[0] == layer):
            if self.window_count(key, step) < self.promote_k:
                self._low_streak[key] = self._low_streak.get(key, 0) + 1
            else:
                self._low_streak[key] = 0
            if self._low_streak[key] >= self.demote_m:
                out.append(key)
        return out

    def may_promote(self, key: Key, step: int) -> bool:
        return (
            key not in self.hot
            and self.window_count(key, step) >= self.promote_k
            and self.hot_bytes + self.record_bytes <= self.budget_bytes
        )

    def promote(self, key: Key, payload: Any) -> None:
        if key in self.hot:
            raise ValueError(f"{key} is already hot")
        if self.hot_bytes + self.record_bytes > self.budget_bytes:
            raise ValueError("hot-tier budget would be exceeded")
        self.hot[key] = payload
        self._low_streak[key] = 0

    def demote(self, key: Key) -> None:
        self.hot.pop(key)
        self._low_streak.pop(key, None)

    def cost_plan(
        self,
        layer: int,
        blocks: Sequence[int],
        step: int,
        remaining_steps: int,
        transfer_cost: float,
        available_bytes: int,
    ) -> Tuple[List[Dict[str, Any]], Set[int]]:
        """Deterministic hot/cold decision table for one layer's blocks.

        value = window access rate x remaining steps x transfer cost. The cost
        constant is a recorded input; it scales every value by the same factor,
        so the ranking (and therefore the selection) does not depend on it.
        Ties go to the newer block index. Blocks with value 0 stay cold.
        """
        if transfer_cost <= 0:
            raise ValueError("transfer_cost must be > 0")
        remaining = max(0, int(remaining_steps) - int(step))
        scored: List[Tuple[float, int, int, float]] = []
        for b in blocks:
            key = (layer, b)
            cnt = self.window_count(key, step)
            rate = cnt / self.observed_steps(key, step)
            scored.append((rate * remaining * float(transfer_cost), b, cnt, rate))
        scored.sort(key=lambda r: (-r[0], -r[1]))
        selected: Set[int] = set()
        used = 0
        rows: List[Dict[str, Any]] = []
        for value, b, cnt, rate in scored:
            decision = "cold"
            if value > 0 and used + self.record_bytes <= available_bytes:
                selected.add(b)
                used += self.record_bytes
                decision = "hot"
            rows.append(
                {
                    "step": int(step),
                    "layer": int(layer),
                    "block": int(b),
                    "accesses_in_window": int(cnt),
                    "rate": round(rate, 6),
                    "value": value,
                    "decision": decision,
                }
            )
        return rows, selected


# ---------------------------------------------------------------------------
# Background prefetch reader
# ---------------------------------------------------------------------------
class _PrefetchEntry:
    __slots__ = ("layer", "m", "slot", "buf", "event", "error")

    def __init__(self, layer: int, m: int, slot: int, buf: bytearray) -> None:
        self.layer = layer
        self.m = m
        self.slot = slot
        self.buf = buf
        self.event = threading.Event()
        self.error: Optional[BaseException] = None


class _Prefetcher:
    """Reads a layer's completed prefix ahead of demand into reusable slots.

    ``depth`` slots per layer bound the outstanding requests for that layer.
    Only the main thread touches slot bookkeeping; the worker only writes into
    a slot it was handed and signals its event.
    """

    def __init__(self, cache: "OptimizedTieredKVCache", depth: int) -> None:
        self._cache = cache
        self._depth = int(depth)
        layers = cache.num_layers
        self._slots: List[List[bytearray]] = [[bytearray() for _ in range(self._depth)] for _ in range(layers)]
        self._free: List[List[int]] = [list(range(self._depth)) for _ in range(layers)]
        self._outstanding: List[Deque[_PrefetchEntry]] = [collections.deque() for _ in range(layers)]
        self._q: "queue.Queue[Optional[_PrefetchEntry]]" = queue.Queue()
        self._thread = threading.Thread(target=self._loop, name="talos-ddm-prefetch", daemon=True)
        self._thread.start()

    def request(self, layer: int, m: int) -> bool:
        cache = self._cache
        if not self._free[layer]:
            with cache.ledger.lock:
                cache.ledger.prefetch["dropped"] += 1
            return False
        slot = self._free[layer].pop(0)
        need = m * cache._record_bytes
        if len(self._slots[layer][slot]) < need:
            self._slots[layer][slot] = bytearray(need)
        entry = _PrefetchEntry(layer, m, slot, self._slots[layer][slot])
        self._outstanding[layer].append(entry)
        staged = sum(len(b) for per_layer in self._slots for b in per_layer)
        with cache.ledger.lock:
            cache.ledger.prefetch["requests"] += 1
            cache.ledger.prefetch["staging_bytes_peak"] = max(cache.ledger.prefetch["staging_bytes_peak"], staged)
        self._q.put(entry)
        return True

    def _loop(self) -> None:
        cache = self._cache
        while True:
            entry = self._q.get()
            if entry is None:
                return
            try:
                cache._wait_writes()  # committed bytes only
                cache._preadv_into(
                    memoryview(entry.buf)[: entry.m * cache._record_bytes],
                    cache._block_offset(entry.layer, 0),
                )
                with cache.ledger.lock:  # count the prefix read at the syscall, consumed or not
                    cache.ledger.bytes_read_total += entry.m * cache._record_bytes
                    cache.ledger.blocks_read += entry.m
            except BaseException as exc:  # surfaced on take()
                entry.error = exc
            finally:
                entry.event.set()

    def take(self, layer: int) -> Optional[_PrefetchEntry]:
        q = self._outstanding[layer]
        if not q:
            return None
        entry = q.popleft()
        entry.event.wait()
        if entry.error is not None:
            self.release(entry)
            raise OSError("prefetch read failed") from entry.error
        return entry

    def release(self, entry: _PrefetchEntry) -> None:
        self._free[entry.layer].append(entry.slot)

    def drain(self) -> None:
        for q in self._outstanding:
            while q:
                entry = q.popleft()
                entry.event.wait()
                self.release(entry)

    def shutdown(self) -> None:
        self.drain()
        self._q.put(None)
        self._thread.join()


# ---------------------------------------------------------------------------
# The cache
# ---------------------------------------------------------------------------
class OptimizedTieredKVCache(DiskTieredKVCache):
    """:class:`DiskTieredKVCache` with five independently toggleable optimizations.

    See the module docstring. All keyword flags default to off; with every flag
    off this class delegates to the parent implementation.
    """

    def __init__(
        self,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        max_seq_len: int,
        batch_size: int = 1,
        dtype: torch.dtype = torch.float32,
        device: Optional[torch.device] = None,
        block_size: int = 64,
        sync: bool = True,
        path: Optional[str] = None,
        run_id: Optional[str] = None,
        *,
        prefetch_depth: int = 0,
        residency: bool = False,
        hot_budget_bytes: int = 0,
        promote_k: int = 2,
        window: int = 8,
        demote_m: int = 4,
        batched_io: bool = False,
        async_workers: bool = False,
        write_queue_items: int = 8,
        cost_aware: bool = False,
        transfer_cost: float = 1.0,
        remaining_steps: int = 0,
    ) -> None:
        # Validate everything before the parent creates the temp file.
        if prefetch_depth < 0:
            raise ValueError("prefetch_depth must be >= 0")
        if hot_budget_bytes < 0:
            raise ValueError("hot_budget_bytes must be >= 0")
        if hot_budget_bytes > 0 and not (residency or cost_aware):
            raise ValueError("hot_budget_bytes requires residency=True or cost_aware=True")
        if write_queue_items < 1:
            raise ValueError("write_queue_items must be >= 1")
        if cost_aware and transfer_cost <= 0:
            raise ValueError("transfer_cost must be > 0")
        record_bytes = int(batch_size) * int(num_kv_heads) * int(block_size) * int(head_dim) * _F32 * 2
        self._state = PlacementState(record_bytes, hot_budget_bytes, promote_k, window, demote_m)

        super().__init__(
            num_layers,
            num_kv_heads,
            head_dim,
            max_seq_len,
            batch_size=batch_size,
            dtype=dtype,
            device=device,
            block_size=block_size,
            sync=sync,
            path=path,
            run_id=run_id,
        )
        self.ledger = OptimizedLedger(fdatasync_enabled=self.sync)
        self.ledger.fadvise["supported"] = self._fadvise_available

        self._prefetch_depth = int(prefetch_depth)
        self._batched = bool(batched_io)
        self._async = bool(async_workers)
        self._residency = bool(residency)
        self._cost_aware = bool(cost_aware)
        self._hot_enabled = bool(residency or cost_aware)
        self._transfer_cost = float(transfer_cost)
        self._remaining_steps = int(remaining_steps)
        self._all_off = not (self._prefetch_depth or self._hot_enabled or self._batched or self._async)
        self._pending: List[Tuple[int, int, torch.Tensor, torch.Tensor]] = []
        self._pending_bytes = 0
        self._blocks_completed: List[int] = [0] * self.num_layers
        self._step = 0
        self._read_buf = bytearray()
        self._write_q: Optional["queue.Queue[Any]"] = None
        self._writer: Optional[threading.Thread] = None
        self._write_error: Optional[BaseException] = None
        self._prefetcher: Optional[_Prefetcher] = None
        if self._async:
            self._write_q = queue.Queue(maxsize=int(write_queue_items))
            self._writer = threading.Thread(target=self._writer_loop, name="talos-ddm-writer", daemon=True)
            self._writer.start()
        if self._prefetch_depth:
            self._prefetcher = _Prefetcher(self, self._prefetch_depth)

    @classmethod
    def for_model_optimized(cls, model: Any, *, block_size: int = 64, sync: bool = True, **flags: Any) -> "OptimizedTieredKVCache":
        cfg = model.config
        return cls(
            cfg.num_layers,
            cfg.num_kv_heads,
            cfg.head_dim,
            cfg.max_seq_len,
            batch_size=1,
            dtype=next(model.parameters()).dtype,
            device=torch.device("cpu"),
            block_size=block_size,
            sync=sync,
            **flags,
        )

    # -- protocol -------------------------------------------------------------------
    def update(self, layer: int, key: torch.Tensor, value: torch.Tensor, start_pos: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if self._all_off:
            return super().update(layer, key, value, start_pos)
        if self._closed:
            raise RuntimeError("DiskTieredKVCache is closed")
        if layer < 0 or layer >= self.num_layers:
            raise IndexError(f"layer {layer} out of range [0, {self.num_layers})")
        self._validate_kv(key, "key")
        self._validate_kv(value, "value")
        t = key.shape[2]
        if t < 1:
            raise ValueError(f"update() requires at least one token, got T={t}")
        if start_pos < 0:
            raise ValueError(f"start_pos must be >= 0, got {start_pos}")
        layer_len = self._layer_len[layer]
        is_prefill = start_pos == 0 and layer_len == 0
        if not is_prefill and start_pos != layer_len:
            raise ValueError(
                "DiskTieredKVCache supports sequential appends only: "
                f"layer {layer} holds {layer_len} tokens, got start_pos={start_pos}"
            )
        end = start_pos + t
        if end > self.max_seq_len:
            raise ValueError(f"sequence end {end} exceeds max_seq_len {self.max_seq_len}")
        self._raise_if_writer_failed()
        self._append_tail_opt(layer, key, value)
        if is_prefill:
            returned = (key, value)
        else:
            returned = self._reconstruct_opt(layer, end)
        self._layer_len[layer] = end
        if layer == self.num_layers - 1:
            self._step_boundary()
        self.ledger.note_persistent(self._persistent_bytes())
        return returned

    def _persistent_bytes(self) -> int:
        return super()._persistent_bytes() + self._state.hot_bytes

    def reset(self) -> None:
        if self._all_off:
            return super().reset()
        if self._closed:
            raise RuntimeError("DiskTieredKVCache is closed")
        if self._prefetcher is not None:
            self._prefetcher.drain()
        self._wait_writes()
        self._pending.clear()
        self._pending_bytes = 0
        for key in list(self._state.hot):
            self._state.demote(key)
        self._state._accesses.clear()
        self._state._first_seen.clear()
        self._layer_len = [0] * self.num_layers
        self._tail_k = [None] * self.num_layers
        self._tail_v = [None] * self.num_layers
        self._blocks_completed = [0] * self.num_layers
        self._step = 0
        os.ftruncate(self._fd, HEADER_BYTES)
        self.ledger.clear()

    def close(self) -> None:
        """Drain every queue, stop workers, then close and unlink. Idempotent; never raises."""
        if self._closed:
            return
        self._closed = True
        if not self._all_off:
            try:
                self._shutdown_threads()
            except Exception:
                pass
        fd, path = self._fd, self.path
        self._fd = -1
        if fd is not None and fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            os.unlink(path)
        except OSError:
            pass

    def _shutdown_threads(self) -> None:
        if self._batched and self._pending:
            self._flush_pending()
        if self._prefetcher is not None:
            self._prefetcher.shutdown()
            self._prefetcher = None
        if self._writer is not None and self._write_q is not None:
            self._write_q.join()
            self._write_q.put(None)
            self._writer.join()
            self._writer = None

    # -- tail + write path ---------------------------------------------------------
    def _append_tail_opt(self, layer: int, key: torch.Tensor, value: torch.Tensor) -> None:
        tk, tv = self._tail_k[layer], self._tail_v[layer]
        self._tail_k[layer] = key if tk is None else torch.cat((tk, key), dim=2)
        self._tail_v[layer] = value if tv is None else torch.cat((tv, value), dim=2)
        T = self.block_size
        while True:
            tk, tv = self._tail_k[layer], self._tail_v[layer]
            if tk is None or int(tk.shape[2]) < T:
                return
            idx = self._blocks_completed[layer]
            self._blocks_completed[layer] = idx + 1
            # clone() forces owned storage so retained blocks never pin the old tail.
            bk = tk[:, :, :T, :].clone()
            bv = tv[:, :, :T, :].clone()
            rest_k = tk[:, :, T:, :]
            rest_v = tv[:, :, T:, :]
            if int(rest_k.shape[2]) == 0:
                self._tail_k[layer] = None
                self._tail_v[layer] = None
            else:
                self._tail_k[layer] = rest_k.clone()
                self._tail_v[layer] = rest_v.clone()
            item = (layer, idx, bk, bv)
            if self._batched:
                self._pending.append(item)
                self._pending_bytes += self._record_bytes
                with self.ledger.lock:
                    self.ledger.staging["pending_write_bytes_peak"] = max(
                        self.ledger.staging["pending_write_bytes_peak"], self._pending_bytes
                    )
            else:
                self._submit([item])

    def _flush_pending(self) -> None:
        if not self._pending:
            return
        items = self._pending
        self._pending = []
        self._pending_bytes = 0
        self._submit(items)

    def _submit(self, items: List[Tuple[int, int, torch.Tensor, torch.Tensor]]) -> None:
        self._raise_if_writer_failed()
        if self._write_q is None:
            self._commit(items)
            return
        self._write_q.put(items)  # bounded: blocks only when the writer is full
        with self.ledger.lock:
            self.ledger.staging["write_queue_peak_items"] = max(
                self.ledger.staging["write_queue_peak_items"], self._write_q.qsize()
            )

    def _writer_loop(self) -> None:
        q = self._write_q
        assert q is not None
        while True:
            items = q.get()
            try:
                if items is None:
                    return
                if self._write_error is None:
                    self._commit(items)
            except BaseException as exc:  # surfaced on the next read/submit/close
                self._write_error = exc
            finally:
                q.task_done()

    def _wait_writes(self) -> None:
        if self._write_q is not None:
            self._write_q.join()
        self._raise_if_writer_failed()

    def _raise_if_writer_failed(self) -> None:
        if self._write_error is not None:
            raise OSError("async cold-tier writer failed") from self._write_error

    def _commit(self, items: List[Tuple[int, int, torch.Tensor, torch.Tensor]]) -> None:
        if self._batched:
            self._commit_batched(items)
        else:
            for item in items:
                self._commit_one(item)

    def _pwrite_all(self, data: bytes, offset: int) -> None:
        view = memoryview(data)
        pos = 0
        while pos < len(view):
            written = os.pwrite(self._fd, view[pos:], offset + pos)
            if written <= 0:  # pragma: no cover - full device
                raise OSError(f"pwrite returned {written} at offset {offset + pos}")
            pos += written
        with self.ledger.lock:
            self.ledger.syscalls["pwrite"] += 1

    def _commit_one(self, item: Tuple[int, int, torch.Tensor, torch.Tensor]) -> None:
        """Per-block commit with the parent's semantics (write, fdatasync, fadvise)."""
        layer, idx, bk, bv = item
        t0 = time.perf_counter()
        data = _tobytes(bk) + _tobytes(bv)
        offset = self._block_offset(layer, idx)
        t1 = time.perf_counter()
        self._pwrite_all(data, offset)
        t2 = time.perf_counter()
        if self.sync:
            try:
                os.fdatasync(self._fd)
                with self.ledger.lock:
                    self.ledger.fdatasync["calls"] += 1
                    self.ledger.syscalls["fdatasync"] += 1
            except OSError:
                with self.ledger.lock:
                    self.ledger.fdatasync["failed"] += 1
        t3 = time.perf_counter()
        self._advise(offset, len(data))
        t4 = time.perf_counter()
        total_ms = (t4 - t0) * 1000.0
        with self.ledger.lock:
            led = self.ledger
            led.write_events.append(
                {
                    "block_tokens": self.block_size,
                    "layer": int(layer),
                    "block_index": int(idx),
                    "payload_bytes": len(data),
                    "write_materialize_ms": round((t1 - t0) * 1000.0, 6),
                    "write_pwrite_ms": round((t2 - t1) * 1000.0, 6),
                    "write_sync_ms": round((t3 - t2) * 1000.0, 6),
                    "write_total_ms": round(total_ms, 6),
                }
            )
            led.bytes_written_total += len(data)
            led.blocks_written += 1
            led.move_time_total_ms += total_ms
            led.file_payload_current_bytes += len(data)
            led.file_payload_peak_bytes = max(led.file_payload_peak_bytes, led.file_payload_current_bytes)

    def _commit_batched(self, items: List[Tuple[int, int, torch.Tensor, torch.Tensor]]) -> None:
        """One pwritev per contiguous run, one fdatasync and one fadvise for the batch."""
        if not items:
            return
        t0 = time.perf_counter()
        ordered = sorted(items, key=lambda it: (it[0], it[1]))
        runs: List[List[Tuple[int, int, torch.Tensor, torch.Tensor]]] = []
        for it in ordered:
            if runs and runs[-1][-1][0] == it[0] and runs[-1][-1][1] + 1 == it[1]:
                runs[-1].append(it)
            else:
                runs.append([it])
        total = 0
        min_off = None
        max_end = 0
        for run in runs:
            parts: List[bytes] = []
            for _l, _i, bk, bv in run:
                parts.append(_tobytes(bk))
                parts.append(_tobytes(bv))
            off = self._block_offset(run[0][0], run[0][1])
            nbytes = sum(len(p) for p in parts)
            written = os.pwritev(self._fd, parts, off)
            with self.ledger.lock:
                self.ledger.syscalls["pwritev"] += 1
            if written < nbytes:  # rare short write: finish the run with plain pwrite
                self._pwrite_all(b"".join(parts)[written:], off + written)
            total += nbytes
            min_off = off if min_off is None else min(min_off, off)
            max_end = max(max_end, off + nbytes)
        t1 = time.perf_counter()
        if self.sync:
            try:
                os.fdatasync(self._fd)
                with self.ledger.lock:
                    self.ledger.fdatasync["calls"] += 1
                    self.ledger.syscalls["fdatasync"] += 1
            except OSError:
                with self.ledger.lock:
                    self.ledger.fdatasync["failed"] += 1
        self._advise(min_off or 0, max_end - (min_off or 0))
        total_ms = (time.perf_counter() - t0) * 1000.0
        with self.ledger.lock:
            led = self.ledger
            led.write_events.append(
                {
                    "batch_blocks": len(items),
                    "runs": len(runs),
                    "payload_bytes": total,
                    "write_pwrite_ms": round((t1 - t0) * 1000.0, 6),
                    "write_total_ms": round(total_ms, 6),
                }
            )
            led.bytes_written_total += total
            led.blocks_written += len(items)
            led.move_time_total_ms += total_ms
            led.file_payload_current_bytes += total
            led.file_payload_peak_bytes = max(led.file_payload_peak_bytes, led.file_payload_current_bytes)

    def _advise(self, offset: int, nbytes: int) -> None:
        if not self._fadvise_available:
            return
        try:
            os.posix_fadvise(self._fd, offset, nbytes, os.POSIX_FADV_DONTNEED)
            with self.ledger.lock:
                self.ledger.fadvise["requested"] += 1
                self.ledger.syscalls["fadvise"] += 1
        except OSError:
            with self.ledger.lock:
                self.ledger.fadvise["failed"] += 1

    # -- read path -----------------------------------------------------------------
    def _preadv_into(self, mv: memoryview, offset: int) -> None:
        got = 0
        n = len(mv)
        while got < n:
            r = os.preadv(self._fd, [mv[got:]], offset + got)
            if r <= 0:
                raise OSError(f"cold-store short read at offset {offset + got}")
            got += r
        with self.ledger.lock:
            self.ledger.syscalls["preadv"] += 1

    def _read_run_into(self, layer: int, first: int, count: int, out_k: torch.Tensor, out_v: torch.Tensor) -> None:
        """One preadv for ``count`` contiguous records, copied into the output prefix."""
        T, B, H, D = self.block_size, self.batch_size, self.num_kv_heads, self.head_dim
        nbytes = count * self._record_bytes
        if len(self._read_buf) < nbytes:
            self._read_buf = bytearray(nbytes)
            with self.ledger.lock:
                self.ledger.staging["read_buffer_capacity_bytes"] = len(self._read_buf)
        mv = memoryview(self._read_buf)[:nbytes]
        t0 = time.perf_counter()
        self._preadv_into(mv, self._block_offset(layer, first))
        t1 = time.perf_counter()
        recs = torch.frombuffer(mv, dtype=torch.float32, count=nbytes // _F32).view(count, 2, B, H, T, D)
        for i in range(count):
            s = (first + i) * T
            out_k[:, :, s : s + T].copy_(recs[i, 0])
            out_v[:, :, s : s + T].copy_(recs[i, 1])
        with self.ledger.lock:
            led = self.ledger
            led.bytes_read_total += nbytes
            led.blocks_read += count
            led.move_time_total_ms += (t1 - t0) * 1000.0
            led.read_events.append(
                {"block_tokens": T, "layer": int(layer), "first_block": int(first), "blocks": count,
                 "payload_bytes": nbytes, "read_pread_ms": round((t1 - t0) * 1000.0, 6)}
            )

    def _read_block_into(self, layer: int, b: int, out_k: torch.Tensor, out_v: torch.Tensor) -> None:
        """Parent-style per-block pread, copied into the output prefix."""
        T, B, H, D = self.block_size, self.batch_size, self.num_kv_heads, self.head_dim
        nbytes = self._record_bytes
        offset = self._block_offset(layer, b)
        t0 = time.perf_counter()
        data = os.pread(self._fd, nbytes, offset)
        t1 = time.perf_counter()
        if len(data) != nbytes:
            raise OSError(f"cold-store short read at offset {offset}: got {len(data)} of {nbytes} bytes")
        with self.ledger.lock:
            self.ledger.syscalls["pread"] += 1
        recs = torch.frombuffer(bytearray(data), dtype=torch.float32).view(2, B, H, T, D)
        out_k[:, :, b * T : (b + 1) * T].copy_(recs[0])
        out_v[:, :, b * T : (b + 1) * T].copy_(recs[1])
        with self.ledger.lock:
            led = self.ledger
            led.bytes_read_total += nbytes
            led.blocks_read += 1
            led.move_time_total_ms += (t1 - t0) * 1000.0
            led.read_events.append(
                {"block_tokens": T, "layer": int(layer), "block_index": int(b), "payload_bytes": nbytes,
                 "read_pread_ms": round((t1 - t0) * 1000.0, 6)}
            )

    def _reconstruct_opt(self, layer: int, end: int) -> Tuple[torch.Tensor, torch.Tensor]:
        T, B, H, D = self.block_size, self.batch_size, self.num_kv_heads, self.head_dim
        n = end // T
        t0 = time.perf_counter()
        if layer == 0:
            self._step += 1
        step = self._step
        st = self._state
        out_k = torch.empty((B, H, end, D), dtype=torch.float32)
        out_v = torch.empty((B, H, end, D), dtype=torch.float32)
        for b in range(n):
            st.observe((layer, b), step)
        pend = {idx: (k, v) for (lyr, idx, k, v) in self._pending if lyr == layer}
        entry = self._prefetcher.take(layer) if self._prefetcher is not None else None
        staged_n = 0
        recs_staged = None
        if entry is not None:
            staged_n = min(entry.m, n)
            recs_staged = torch.frombuffer(
                memoryview(entry.buf)[: entry.m * self._record_bytes],
                dtype=torch.float32,
                count=entry.m * self._record_bytes // _F32,
            ).view(entry.m, 2, B, H, T, D)
        file_needed: List[int] = []
        hits = 0
        for b in range(n):
            key = (layer, b)
            if key in st.hot:
                hk, hv = st.hot[key]
                out_k[:, :, b * T : (b + 1) * T].copy_(hk)
                out_v[:, :, b * T : (b + 1) * T].copy_(hv)
                hits += 1
            elif b in pend:
                pk, pv = pend[b]
                out_k[:, :, b * T : (b + 1) * T].copy_(pk)
                out_v[:, :, b * T : (b + 1) * T].copy_(pv)
            elif recs_staged is not None and b < staged_n:
                out_k[:, :, b * T : (b + 1) * T].copy_(recs_staged[b, 0])
                out_v[:, :, b * T : (b + 1) * T].copy_(recs_staged[b, 1])
            else:
                file_needed.append(b)
        if file_needed:
            self._wait_writes()
            if self._batched:
                for first, count in _runs(file_needed):
                    self._read_run_into(layer, first, count, out_k, out_v)
            else:
                for b in file_needed:
                    self._read_block_into(layer, b, out_k, out_v)
        if entry is not None:
            if staged_n:
                with self.ledger.lock:
                    self.ledger.prefetch["consumed"] += 1
                    self.ledger.prefetch["blocks_served"] += staged_n
            self._prefetcher.release(entry)
        tk, tv = self._tail_k[layer], self._tail_v[layer]
        if tk is not None:
            out_k[:, :, n * T : end].copy_(tk)
            out_v[:, :, n * T : end].copy_(tv)
        if n > 0:
            self.ledger.note_transient((out_k.numel() + out_v.numel()) * _F32)
        self._apply_placement(layer, n, step, out_k, out_v)
        with self.ledger.lock:
            self.ledger.hot["hit_blocks"] += hits
        total_ms = (time.perf_counter() - t0) * 1000.0
        with self.ledger.lock:
            self.ledger.step_events.append(
                {
                    "layer": int(layer),
                    "start_pos": end - 1,
                    "cur_len": end,
                    "blocks_read": len(file_needed),
                    "blocks_hot_or_staged_or_pending": n - len(file_needed),
                    "tier_prepare_ms": round(total_ms, 6),
                    "persistent_after_bytes": self._persistent_bytes(),
                }
            )
        return out_k, out_v

    # -- placement -------------------------------------------------------------------
    def _apply_placement(self, layer: int, n: int, step: int, out_k: torch.Tensor, out_v: torch.Tensor) -> None:
        if not self._hot_enabled:
            return
        st = self._state
        T = self.block_size

        def payload(b: int) -> Tuple[torch.Tensor, torch.Tensor]:
            return (out_k[:, :, b * T : (b + 1) * T].clone(), out_v[:, :, b * T : (b + 1) * T].clone())

        led = self.ledger
        if self._cost_aware:
            layer_hot = [k for k in st.hot if k[0] == layer]
            other = st.hot_bytes - len(layer_hot) * self._record_bytes
            rows, selected = st.cost_plan(
                layer, list(range(n)), step, self._remaining_steps, self._transfer_cost,
                available_bytes=st.budget_bytes - other,
            )
            for key in sorted(layer_hot):
                if key[1] not in selected:
                    st.demote(key)
                    with led.lock:
                        led.hot["demotions"] += 1
            for b in sorted(selected):
                if (layer, b) not in st.hot:
                    st.promote((layer, b), payload(b))
                    with led.lock:
                        led.hot["promotions"] += 1
            with led.lock:
                led.placement_table.extend(rows)
                for row in rows:
                    led.placement_counts[row["decision"]] += 1
        elif self._residency:
            for key in st.residency_demotions(layer, step):
                st.demote(key)
                with led.lock:
                    led.hot["demotions"] += 1
            for b in range(n):
                if st.may_promote((layer, b), step):
                    st.promote((layer, b), payload(b))
                    with led.lock:
                        led.hot["promotions"] += 1
        with led.lock:
            led.hot["bytes_current"] = st.hot_bytes
            led.hot["bytes_peak"] = max(led.hot["bytes_peak"], st.hot_bytes)

    def _step_boundary(self) -> None:
        """Runs after the last layer of each forward call: flush batch, stage next prefixes."""
        if self._batched:
            self._flush_pending()
        if self._prefetcher is not None:
            for layer in range(self.num_layers):
                m = self._blocks_completed[layer]
                if m:
                    self._prefetcher.request(layer, m)


# ---------------------------------------------------------------------------
# Study conditions (shared by the tests and tools/ddm_tier_opt_experiment.py)
# ---------------------------------------------------------------------------
HOT_BUDGET_BYTES = 16_384  # one 64-token K+V record at the tiny geometry: the hot tier may hold one block
REMAINING_STEPS = 129  # prefill step + 128 decode steps

CONDITION_FLAGS: Dict[str, Dict[str, Any]] = {
    "T1_prefetch": {"prefetch_depth": 2},
    "T2_residency": {"residency": True, "hot_budget_bytes": HOT_BUDGET_BYTES},
    "T3_batched_io": {"batched_io": True},
    "T4_async_workers": {"async_workers": True},
    "T5_cost_aware": {
        "cost_aware": True,
        "hot_budget_bytes": HOT_BUDGET_BYTES,
        "transfer_cost": 1.0,
        "remaining_steps": REMAINING_STEPS,
    },
    # All five flags on. When both residency and cost_aware are set, cost_aware owns placement.
    "TALL": {
        "prefetch_depth": 2,
        "residency": True,
        "cost_aware": True,
        "hot_budget_bytes": HOT_BUDGET_BYTES,
        "batched_io": True,
        "async_workers": True,
        "transfer_cost": 1.0,
        "remaining_steps": REMAINING_STEPS,
    },
}


def build_cache(model: Any, condition: str) -> DiskTieredKVCache:
    """``T0`` is the original :class:`DiskTieredKVCache`; the others are optimized caches with their flags."""
    if condition == "T0":
        return DiskTieredKVCache.for_model(model, block_size=64, sync=True)
    if condition not in CONDITION_FLAGS:
        raise ValueError(f"unknown tier condition {condition!r}")
    return OptimizedTieredKVCache.for_model_optimized(model, block_size=64, sync=True, **CONDITION_FLAGS[condition])
