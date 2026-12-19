"""X2C Phase 1 cache-level candidates.

TALLX1 (:mod:`experiments.ddm_kv_tier_opt`) is imported and never edited.  The
control class below is a behaviour-preserving subclass used by the harness to
observe transient bytes and cold files; every candidate is a further subclass
with exactly one mechanism enabled on top of the TALL flag set.
"""
from __future__ import annotations

import os
import sys
import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from experiments.ddm_kv_cache import DiskTieredKVCache
from experiments.ddm_kv_tier_opt import (
    CONDITION_FLAGS,
    OptimizedTieredKVCache,
    _runs,
    _tobytes,
)
from experiments.x2c import accounting
from experiments.x2c.pools import StagingPool

TALL_FLAGS: Dict[str, Any] = dict(CONDITION_FLAGS["TALL"])
_F32 = 4


def _mv_bytes(t: torch.Tensor) -> memoryview:
    """Byte-view of a contiguous CPU tensor (no copy)."""
    return memoryview(t.detach().cpu().contiguous().numpy()).cast("B")


def _tensor_flat_bytes(t: torch.Tensor) -> memoryview:
    """A flat, writable byte view of a contiguous tensor's storage."""
    if not t.is_contiguous():
        t = t.contiguous()
    return memoryview(t.numpy()).cast("B")


def _preadv_iov_exact(fd: int, iov: List[memoryview], offset: int) -> int:
    """Read exactly ``sum(len(v))`` bytes into ``iov``; return bytes read.

    Regular files almost always fill a preadv call; a short read is completed
    by reading the remainder and scattering it into the iovec views so the
    caller never sees partial/corrupt data.
    """
    total = sum(len(v) for v in iov)
    if total == 0:
        return 0
    got = os.preadv(fd, iov, offset)
    if got == total:
        return got
    if got <= 0:
        raise OSError(f"cold-store short read at offset {offset}: {got}")
    done = 0
    for v in iov:
        if done + len(v) <= got:
            done += len(v)
            continue
        take = max(0, got - done)
        if take:
            v[:take] = v[:take]  # no-op; slice already populated by the kernel
        done += len(v)
    remaining = total - got
    tail = os.pread(fd, remaining, offset + got)
    if len(tail) != remaining:
        raise OSError(f"cold-store short continuation at offset {offset + got}")
    pos = 0
    skip = got
    for v in iov:
        if skip >= len(v):
            skip -= len(v)
            continue
        n = min(len(v) - skip, len(tail) - pos)
        if n:
            v[skip : skip + n] = tail[pos : pos + n]
            pos += n
            skip = 0
        if pos >= len(tail):
            break
    return total


class X2CCacheMixin:
    """Observation hooks shared by the control and cache-level candidates."""

    def _x2c_init_observation(self) -> None:
        self.last_transient_bytes = 0
        self.x2c_copies: Dict[str, int] = {
            "copies": 0,
            "copy_bytes": 0,
            "avoided_copies": 0,
            "avoided_copy_bytes": 0,
        }
        self.x2c_reads: Dict[str, Any] = {
            "read_calls": 0,
            "read_bytes": 0,
            "read_sizes": [],
            "fallbacks": 0,
        }
        self.x2c_cold_advice = {"writes": 0, "reads": 0, "failed": 0}
        self.x2c_extra: Dict[str, Any] = {}
        self.x2c_staging_capacity = 0

    # -- observation of the reconstructed prefix --------------------------------
    def _reconstruct_opt(self, layer: int, end: int) -> Tuple[torch.Tensor, torch.Tensor]:
        k, v = super()._reconstruct_opt(layer, end)  # type: ignore[misc]
        self.last_transient_bytes = (k.numel() + v.numel()) * k.element_size()
        return k, v

    # -- helpers used by the harness -------------------------------------------
    def cold_paths(self) -> List[str]:
        path = getattr(self, "path", None)
        return [path] if path and os.path.exists(path) else []

    def current_cold_file_bytes(self) -> int:
        return sum(os.path.getsize(p) for p in self.cold_paths())

    def retained_staging_bytes(self) -> int:
        total = int(getattr(self, "x2c_staging_capacity", 0))
        total += len(getattr(self, "_read_buf", b""))
        prefetcher = getattr(self, "_prefetcher", None)
        if prefetcher is not None:
            total += sum(len(b) for per_layer in prefetcher._slots for b in per_layer)
        total += int(getattr(self, "_pending_bytes", 0))
        return total

    def metadata_bytes(self) -> int:
        led = getattr(self, "ledger", None)
        return accounting.deep_sizeof(led.to_dict() if led is not None else {})


class Tallx1ControlCache(X2CCacheMixin, OptimizedTieredKVCache):
    """The TALLX1 control: TALL flags, no candidate mechanism."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        flags = dict(TALL_FLAGS)
        flags.update(kwargs.pop("flags", {}) or {})
        super().__init__(*args, **flags, **kwargs)
        self._x2c_init_observation()


# ---------------------------------------------------------------------------
# X2C-D8: copy elimination
# ---------------------------------------------------------------------------
class D8CopyEliminatedCache(Tallx1ControlCache):
    """Remove host copies on the cold-write and cold-read paths.

    Writes use ``pwritev`` directly from the K/V tensor storage (TALLX1
    materialises ``bytes(K)+bytes(V)`` first).  Reads use ``preadv`` iovecs that
    point straight into the per-head slices of the output prefix tensors
    (TALLX1 reads into a growing ``_read_buf`` and then copies every block into
    the output).  Copy counts/bytes are recorded per request in ``x2c_copies``.
    """

    def _pwritev_tensor_parts(self, parts: Sequence[memoryview], offset: int) -> int:
        written = os.pwritev(self._fd, list(parts), offset)
        with self.ledger.lock:
            self.ledger.syscalls["pwritev"] += 1
        if written < 0:
            raise OSError(f"pwritev returned {written}")
        return written

    def _commit_batched(self, items: List[Tuple[int, int, torch.Tensor, torch.Tensor]]) -> None:
        if not items:
            return
        import time as _time

        t0 = _time.perf_counter()
        ordered = sorted(items, key=lambda it: (it[0], it[1]))
        runs: List[List[Tuple[int, int, torch.Tensor, torch.Tensor]]] = []
        for it in ordered:
            if runs and runs[-1][-1][0] == it[0] and runs[-1][-1][1] + 1 == it[1]:
                runs[-1].append(it)
            else:
                runs.append([it])
        total = 0
        min_off: Optional[int] = None
        max_end = 0
        for run in runs:
            parts: List[memoryview] = []
            for _l, _i, bk, bv in run:
                parts.append(_mv_bytes(bk))
                parts.append(_mv_bytes(bv))
            off = self._block_offset(run[0][0], run[0][1])
            nbytes = sum(len(p) for p in parts)
            written = self._pwritev_tensor_parts(parts, off)
            if written != nbytes:
                # Rare short write: finish with plain pwrite from a joined copy.
                data = b"".join(bytes(p) for p in parts)[written:]
                pos = 0
                while pos < len(data):
                    n = os.pwrite(self._fd, data[pos:], off + written + pos)
                    if n <= 0:
                        raise OSError("short pwrite")
                    pos += n
                self.x2c_copies["copies"] += 1
                self.x2c_copies["copy_bytes"] += len(data)
            total += nbytes
            self.x2c_copies["avoided_copies"] += 2 * len(run)
            self.x2c_copies["avoided_copy_bytes"] += nbytes
            min_off = off if min_off is None else min(min_off, off)
            max_end = max(max_end, off + nbytes)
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
        total_ms = (_time.perf_counter() - t0) * 1000.0
        with self.ledger.lock:
            led = self.ledger
            led.write_events.append(
                {
                    "batch_blocks": len(items),
                    "runs": len(runs),
                    "payload_bytes": total,
                    "write_total_ms": round(total_ms, 6),
                    "x2c_d8_direct_tensor_pwritev": True,
                }
            )
            led.bytes_written_total += total
            led.blocks_written += len(items)
            led.move_time_total_ms += total_ms
            led.file_payload_current_bytes += total
            led.file_payload_peak_bytes = max(led.file_payload_peak_bytes, led.file_payload_current_bytes)

    def _read_run_into(self, layer: int, first: int, count: int, out_k: torch.Tensor, out_v: torch.Tensor) -> None:
        T, B, H, D = self.block_size, self.batch_size, self.num_kv_heads, self.head_dim
        nbytes = count * self._record_bytes
        offset = self._block_offset(layer, first)
        end = int(out_k.shape[2])
        flat_k = _tensor_flat_bytes(out_k)
        flat_v = _tensor_flat_bytes(out_v)
        row_bytes = D * _F32
        iov: List[memoryview] = []
        for i in range(count):
            s = (first + i) * T
            for h in range(H):
                base = (h * end + s) * row_bytes
                iov.append(flat_k[base : base + T * row_bytes])
            for h in range(H):
                base = (h * end + s) * row_bytes
                iov.append(flat_v[base : base + T * row_bytes])
        t0 = __import__("time").perf_counter()
        got = _preadv_iov_exact(self._fd, iov, offset)
        t1 = __import__("time").perf_counter()
        if got != nbytes:
            raise OSError(f"D8 short extent read: {got} of {nbytes}")
        with self.ledger.lock:
            led = self.ledger
            led.syscalls["preadv"] += 1
            led.bytes_read_total += nbytes
            led.blocks_read += count
            led.move_time_total_ms += (t1 - t0) * 1000.0
            led.read_events.append(
                {
                    "block_tokens": T,
                    "layer": int(layer),
                    "first_block": int(first),
                    "blocks": count,
                    "payload_bytes": nbytes,
                    "read_total_ms": round((t1 - t0) * 1000.0, 6),
                    "x2c_d8_direct_tensor_preadv": True,
                }
            )
        self.x2c_reads["read_calls"] += 1
        self.x2c_reads["read_bytes"] += nbytes
        self.x2c_reads["read_sizes"].append(nbytes)
        self.x2c_copies["avoided_copies"] += 2 * count
        self.x2c_copies["avoided_copy_bytes"] += nbytes

    def _read_block_into(self, layer: int, b: int, out_k: torch.Tensor, out_v: torch.Tensor) -> None:
        self._read_run_into(layer, b, 1, out_k, out_v)


# ---------------------------------------------------------------------------
# X2C-STAGE: bounded staging pool
# ---------------------------------------------------------------------------
class BoundedStagingCache(Tallx1ControlCache):
    """Fixed-size read staging pool + bounded prefetch/write staging.

    TALLX1's ``_read_buf`` and prefetch slots grow with the prefix.  This
    candidate declares a fixed pool (``slots`` x ``slot_bytes``) in the ledger;
    reads larger than a slot are chunked through the pool, and prefetch/write
    staging is capped at the same budget.  Extra chunking is the measured TPR
    cost of bounding memory.
    """

    def __init__(
        self,
        *args: Any,
        staging_slots: int = 2,
        slot_bytes: int = 262_144,
        write_budget_bytes: int = 262_144,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.pool = StagingPool(staging_slots, slot_bytes)
        self.write_budget_bytes = int(write_budget_bytes)
        self.x2c_staging_capacity = self.pool.capacity_bytes + self.write_budget_bytes
        self.x2c_extra["staging_pool"] = self.pool.stats()
        self.x2c_extra["write_budget_bytes"] = self.write_budget_bytes

    def _read_run_into(self, layer: int, first: int, count: int, out_k: torch.Tensor, out_v: torch.Tensor) -> None:
        T, B, H, D = self.block_size, self.batch_size, self.num_kv_heads, self.head_dim
        remaining = count
        b0 = first
        t0 = __import__("time").perf_counter()
        while remaining > 0:
            chunk = min(remaining, max(1, self.pool.slot_bytes // self._record_bytes))
            slot = self.pool.try_acquire()
            if slot is None:
                # Pool exhausted: process in the caller's slot serially rather
                # than allocating unbounded staging (bounded by construction).
                self.x2c_reads["fallbacks"] += 1
                slot = 0
                self.x2c_extra["pool_serial_fallbacks"] = self.x2c_extra.get("pool_serial_fallbacks", 0) + 1
            nbytes = chunk * self._record_bytes
            mv = self.pool.view(slot, nbytes)
            try:
                got = 0
                while got < nbytes:
                    r = os.preadv(self._fd, [mv[got:]], self._block_offset(layer, b0) + got)
                    if r <= 0:
                        raise OSError("cold-store short read")
                    got += r
                recs = torch.frombuffer(mv, dtype=torch.float32, count=nbytes // _F32).view(chunk, 2, B, H, T, D)
                for i in range(chunk):
                    s = (b0 + i) * T
                    out_k[:, :, s : s + T].copy_(recs[i, 0])
                    out_v[:, :, s : s + T].copy_(recs[i, 1])
                self.x2c_copies["copies"] += 2 * chunk
                self.x2c_copies["copy_bytes"] += nbytes
            finally:
                self.pool.release(slot)
            self.x2c_reads["read_calls"] += 1
            self.x2c_reads["read_bytes"] += nbytes
            self.x2c_reads["read_sizes"].append(nbytes)
            with self.ledger.lock:
                led = self.ledger
                led.syscalls["preadv"] += 1
                led.bytes_read_total += nbytes
                led.blocks_read += chunk
                led.move_time_total_ms += (__import__("time").perf_counter() - t0) * 1000.0
                led.read_events.append(
                    {
                        "block_tokens": T,
                        "layer": int(layer),
                        "first_block": int(b0),
                        "blocks": chunk,
                        "payload_bytes": nbytes,
                        "x2c_stage_pool_slot_bytes": self.pool.slot_bytes,
                    }
                )
            b0 += chunk
            remaining -= chunk
        self.x2c_extra["staging_pool"] = self.pool.stats()

    def _read_block_into(self, layer: int, b: int, out_k: torch.Tensor, out_v: torch.Tensor) -> None:
        self._read_run_into(layer, b, 1, out_k, out_v)

    def _append_tail_opt(self, layer: int, key: torch.Tensor, value: torch.Tensor) -> None:
        super()._append_tail_opt(layer, key, value)
        if self._pending_bytes >= self.write_budget_bytes:
            self._flush_pending()

    def _step_boundary(self) -> None:
        if self._batched:
            self._flush_pending()
        if self._prefetcher is not None:
            for layer in range(self.num_layers):
                m = self._blocks_completed[layer]
                if m and m * self._record_bytes <= self.pool.slot_bytes:
                    self._prefetcher.request(layer, m)
                elif m:
                    with self.ledger.lock:
                        self.ledger.prefetch["dropped"] += 1
        self.x2c_extra["staging_pool"] = self.pool.stats()


# ---------------------------------------------------------------------------
# X2C-IO: coalesced sequential extents + larger transfer granularity
# ---------------------------------------------------------------------------
class CoalescedIOCache(Tallx1ControlCache):
    """One vectored read per contiguous extent per decode step across all layers.

    TALLX1 issues per-layer runs (and, with prefetch, per-layer prefix reads).
    This candidate computes the file-needed runs for every layer at the start
    of the step, merges them into maximal contiguous extents, and reads each
    extent with a single ``preadv`` whose iovecs point into per-run buffers.
    Completed writes are buffered up to ``extent_bytes`` so a batch commit is a
    larger sequential extent.  Read amplification (gaps included in an extent)
    and any fallback are counted explicitly.
    """

    def __init__(self, *args: Any, extent_bytes: int = 262_144, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.extent_bytes = int(extent_bytes)
        self._xio_spans: List[bytearray] = []
        self._xio_runs: Dict[Tuple[int, int, int], memoryview] = {}
        self.x2c_io = {
            "extents": 0,
            "extent_bytes": 0,
            "needed_bytes": 0,
            "read_amplification_bytes": 0,
            "write_flushes": 0,
            "write_extent_bytes": 0,
            "prefetch_requests_skipped": 0,
        }
        self.x2c_extra["extent_bytes_config"] = self.extent_bytes

    # -- write side: buffer completed blocks into larger extents ---------------
    def _step_boundary(self) -> None:
        if self._batched and self._pending_bytes >= self.extent_bytes:
            self._flush_pending()
            self.x2c_io["write_flushes"] += 1
            self.x2c_io["write_extent_bytes"] += self._pending_bytes
        # Skip TALL's per-layer prefix prefetch: this candidate reads the whole
        # step's extents in one vectored operation instead.
        if self._prefetcher is not None:
            self.x2c_io["prefetch_requests_skipped"] += sum(
                1 for m in self._blocks_completed if m
            )

    # -- read side --------------------------------------------------------------
    def _prefetch_extent(self, end: int) -> None:
        self._xio_spans = []
        self._xio_runs = {}
        n = end // self.block_size
        if n <= 0:
            return
        pend: Dict[int, set] = {layer: set() for layer in range(self.num_layers)}
        for lyr, idx, _k, _v in self._pending:
            pend.setdefault(lyr, set()).add(idx)
        runs: List[Tuple[int, int, int]] = []  # (offset, nbytes, layer, first, count)
        for layer in range(self.num_layers):
            needed = [
                b
                for b in range(n)
                if (layer, b) not in self._state.hot and b not in pend.get(layer, set())
            ]
            for first, count in _runs(needed):
                runs.append(
                    (self._block_offset(layer, first), count * self._record_bytes, layer, first, count)
                )
        if not runs:
            return
        runs.sort()
        spans: List[Dict[str, Any]] = []
        for off, nbytes, layer, first, count in runs:
            if spans and off <= spans[-1]["offset"] + spans[-1]["nbytes"]:
                span = spans[-1]
                span["nbytes"] = max(span["nbytes"], off + nbytes - span["offset"])
                span["runs"].append((off, nbytes, layer, first, count))
            else:
                spans.append({"offset": off, "nbytes": nbytes, "runs": [(off, nbytes, layer, first, count)]})
        needed_bytes = sum(r[1] for r in runs)
        extent_bytes = sum(s["nbytes"] for s in spans)
        for span in spans:
            buf = bytearray(span["nbytes"])
            iov: List[memoryview] = []
            for off, nbytes, layer, first, count in span["runs"]:
                rel = off - span["offset"]
                view = memoryview(buf)[rel : rel + nbytes]
                iov.append(view)
                self._xio_runs[(layer, first, count)] = view
            got = 0
            while got < span["nbytes"]:
                r = os.preadv(self._fd, iov, span["offset"] + got)
                if r <= 0:
                    raise OSError(f"cold-store short extent read at {span['offset'] + got}")
                got += r
                if got < span["nbytes"]:
                    # Rebuild the remainder as one iovec; short preadv is rare.
                    iov = [memoryview(buf)[got:]]
            self._xio_spans.append(buf)
            with self.ledger.lock:
                self.ledger.syscalls["preadv"] += 1
            self.x2c_io["extents"] += 1
            self.x2c_io["extent_bytes"] += span["nbytes"]
        self.x2c_io["needed_bytes"] += needed_bytes
        self.x2c_io["read_amplification_bytes"] += extent_bytes - needed_bytes
        with self.ledger.lock:
            led = self.ledger
            led.bytes_read_total += extent_bytes
            led.blocks_read += sum(r[4] for r in runs)
            led.read_events.append(
                {
                    "x2c_io_extents": len(spans),
                    "extent_bytes": extent_bytes,
                    "needed_bytes": needed_bytes,
                    "blocks": sum(r[4] for r in runs),
                }
            )
        self.x2c_reads["read_calls"] += len(spans)
        self.x2c_reads["read_bytes"] += extent_bytes
        self.x2c_reads["read_sizes"].extend(s["nbytes"] for s in spans)
        self.x2c_staging_capacity = sum(len(b) for b in self._xio_spans)

    def _reconstruct_opt(self, layer: int, end: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if layer == 0:
            self._prefetch_extent(end)
        k, v = super()._reconstruct_opt(layer, end)
        self.last_transient_bytes = (k.numel() + v.numel()) * k.element_size()
        self.x2c_staging_capacity = sum(len(b) for b in self._xio_spans)
        return k, v

    def _read_run_into(self, layer: int, first: int, count: int, out_k: torch.Tensor, out_v: torch.Tensor) -> None:
        view = self._xio_runs.get((layer, first, count))
        if view is None:
            self.x2c_reads["fallbacks"] += 1
            return super()._read_run_into(layer, first, count, out_k, out_v)
        T, B, H, D = self.block_size, self.batch_size, self.num_kv_heads, self.head_dim
        nbytes = count * self._record_bytes
        recs = torch.frombuffer(view, dtype=torch.float32, count=nbytes // _F32).view(count, 2, B, H, T, D)
        for i in range(count):
            s = (first + i) * T
            out_k[:, :, s : s + T].copy_(recs[i, 0])
            out_v[:, :, s : s + T].copy_(recs[i, 1])
        self.x2c_copies["copies"] += 2 * count
        self.x2c_copies["copy_bytes"] += nbytes
        self.x2c_extra["last_extent_read"] = {"layer": layer, "first": first, "blocks": count, "bytes": nbytes}

    def _read_block_into(self, layer: int, b: int, out_k: torch.Tensor, out_v: torch.Tensor) -> None:
        view = self._xio_runs.get((layer, b, 1))
        if view is None:
            self.x2c_reads["fallbacks"] += 1
            return super()._read_block_into(layer, b, out_k, out_v)
        self._read_run_into(layer, b, 1, out_k, out_v)


# ---------------------------------------------------------------------------
# X2C-IO-COLD: page-cache honesty path
# ---------------------------------------------------------------------------
class PageCacheHonestCache(Tallx1ControlCache):
    """``POSIX_FADV_DONTNEED`` after every tier write and every tier read.

    TALLX1 advises after writes only.  This candidate also advises after read
    paths (including the prefetch thread), records an O_DIRECT support probe,
    and lets the harness measure the resulting attributable page cache with
    ``mincore``.  Page cache is never silently counted as freed memory.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.x2c_odirect = accounting.probe_o_direct(os.path.dirname(self.path) or ".")
        self.x2c_extra["o_direct_probe"] = dict(self.x2c_odirect)
        self.x2c_extra["fadvise_after_every_read"] = True

    def _advise_read(self, offset: int, nbytes: int) -> None:
        if not self._fadvise_available:
            return
        try:
            os.posix_fadvise(self._fd, offset, nbytes, os.POSIX_FADV_DONTNEED)
            with self.ledger.lock:
                self.ledger.fadvise["requested"] += 1
                self.ledger.syscalls["fadvise"] += 1
            self.x2c_cold_advice["reads"] += 1
        except OSError:
            with self.ledger.lock:
                self.ledger.fadvise["failed"] += 1
            self.x2c_cold_advice["failed"] += 1

    def _read_run_into(self, layer: int, first: int, count: int, out_k: torch.Tensor, out_v: torch.Tensor) -> None:
        super()._read_run_into(layer, first, count, out_k, out_v)
        self._advise_read(self._block_offset(layer, first), count * self._record_bytes)

    def _read_block_into(self, layer: int, b: int, out_k: torch.Tensor, out_v: torch.Tensor) -> None:
        super()._read_block_into(layer, b, out_k, out_v)
        self._advise_read(self._block_offset(layer, b), self._record_bytes)

    def _advise(self, offset: int, nbytes: int) -> None:
        super()._advise(offset, nbytes)
        self.x2c_cold_advice["writes"] += 1


CACHE_CANDIDATES: Dict[str, type] = {
    "X2C-D8": D8CopyEliminatedCache,
    "X2C-STAGE": BoundedStagingCache,
    "X2C-IO": CoalescedIOCache,
    "X2C-IO-COLD": PageCacheHonestCache,
}


def build_cache_candidate(name: str, model: Any) -> Any:
    if name == "TALLX1":
        cls: type = Tallx1ControlCache
    elif name in CACHE_CANDIDATES:
        cls = CACHE_CANDIDATES[name]
    else:
        raise ValueError(f"unknown cache candidate {name!r}")
    cfg = model.config
    return cls(
        cfg.num_layers,
        cfg.num_kv_heads,
        cfg.head_dim,
        cfg.max_seq_len,
        batch_size=1,
        dtype=next(model.parameters()).dtype,
        device=torch.device("cpu"),
        block_size=64,
        sync=True,
    )
