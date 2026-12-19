"""Instrumentation over the imported TALL implementation; its flags stay intact."""
from collections import Counter
import os
import torch
from experiments.x2c import accounting
from time import perf_counter

from experiments.ddm_kv_tier_opt import CONDITION_FLAGS, OptimizedTieredKVCache


class Tallx1ControlCache(OptimizedTieredKVCache):
    """Observe, without changing placement, transfer, sync or worker semantics."""
    def __init__(self, *args, **kwargs):
        self.read_sizes = Counter()
        self.read_ms = 0.
        self.copy_ops = self.copy_bytes = self.writer_hold = 0
        self.avoided_ops = self.avoided_bytes = 0
        self.extra = Counter()
        super().__init__(*args, **kwargs)

    def _preadv_into(self, mv, offset):
        start = perf_counter()
        super()._preadv_into(mv, offset)
        self.read_ms += (perf_counter() - start) * 1000
        self.read_sizes[len(mv)] += 1

    def _commit_batched(self, items):
        # The original writer holds `items` while blocking on its next q.get().
        self.writer_hold = len(items) * self._record_bytes if self._async else 0
        super()._commit_batched(items)

    def _append_tail_opt(self, layer, key, value):
        # Count logical user-space tensor transfers (not kernel I/O).
        prev = self._layer_len[layer] % self.block_size
        n = prev + key.size(2)
        unit = self._record_bytes // self.block_size
        if prev:
            self.copy_ops += 2
            self.copy_bytes += n * unit
        while n >= self.block_size:
            self.copy_ops += 2 + 2 * (n > self.block_size)
            self.copy_bytes += n * unit  # block clone plus remainder clone
            n -= self.block_size
        super()._append_tail_opt(layer, key, value)

    def settle(self):
        self._wait_writes()
        if self._prefetcher:
            for row in self._prefetcher._outstanding:
                for entry in row:
                    entry.event.wait()
                    if entry.error:
                        raise entry.error

    def staging(self):
        slots = self._prefetcher._slots if self._prefetcher else []
        return (sum(len(b) for row in slots for b in row) + len(self._read_buf)
                + self._pending_bytes + self.writer_hold)

    def census(self):
        self.settle()
        led = self.ledger
        # Each reconstruction copies every complete K/V record and its tail;
        # add promoted clones and the batched write's serialized K/V byte strings.
        units = [e['cur_len'] for e in led.step_events]
        blocks = led.blocks_written + led.hot['promotions']
        count = sum((n + self.block_size - 1) // self.block_size for n in units)
        size = sum(units) * (self._record_bytes // self.block_size)
        return dict(copies=self.copy_ops + 2 * (blocks + count),
                    copy_bytes=self.copy_bytes + size + blocks * self._record_bytes,
                    avoided_copies=self.avoided_ops, avoided_copy_bytes=self.avoided_bytes,
                    read_sizes=dict(self.read_sizes), read_ms=self.read_ms,
                    read_bytes=led.bytes_read_total, written_bytes=led.bytes_written_total,
                    prefetch_drops=led.prefetch['dropped'], advice_failed=led.fadvise['failed'],
                    sync_failed=led.fdatasync['failed'], **self.extra)


CACHE_CANDIDATES = {'TALLX1': Tallx1ControlCache}


def build_cache_candidate(name, model, **kwargs):
    return CACHE_CANDIDATES[name].for_model_optimized(
        model, block_size=64, sync=True, **CONDITION_FLAGS['TALL'], **kwargs)

class D8CopyEliminatedCache(Tallx1ControlCache):
    """Slice the input once. Never repeatedly clone the unconsumed prefill suffix.

    Reuse one block of tail storage per layer. A queued block must own its
    bytes until the TALL worker is done; don't recycle it underneath a write.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.slabs = [None] * self.num_layers

    def _append_tail_opt(self, layer, key, value):
        T = self.block_size
        prev, new = self._layer_len[layer] % T, key.shape[2]
        unit = self._record_bytes // T
        # Reference work removed: growing cat + each residual suffix clone.
        if prev:
            self.avoided_ops += 2
            self.avoided_bytes += (new + prev) * unit
        for left in range(new + prev - T, 0, -T):
            self.avoided_ops += 2
            self.avoided_bytes += left * unit
        pos = 0
        while pos < new:
            if self.slabs[layer] is None:
                self.slabs[layer] = tuple(x.new_empty((self.batch_size, self.num_kv_heads, T, self.head_dim))
                                          for x in (key, value))
            k, v = self.slabs[layer]
            n = min(T - prev, new - pos)
            for slab, src in ((k, key), (v, value)):
                slab[:, :, prev:prev+n].copy_(src[:, :, pos:pos+n])
            self.copy_ops += 2
            self.copy_bytes += n * unit
            pos += n
            prev += n
            if prev == T:
                self._pending.append((layer, self._blocks_completed[layer], k, v))
                self._pending_bytes += self._record_bytes
                self._blocks_completed[layer] += 1
                self.slabs[layer] = None
                prev = 0
        self._tail_k[layer] = k[:, :, :prev] if prev else None
        self._tail_v[layer] = v[:, :, :prev] if prev else None

    def staging(self):
        return super().staging() + sum(self._record_bytes - 2 * k.nbytes
                                       for k in self._tail_k if k is not None)


class BoundedStagingCache(Tallx1ControlCache):
    """Replace per-session speculative buffers with fleet-wide fixed slots.

    Serialize dispatch through a shared pool. A write chunk (including any
    preceding tail) produces <= one slot of pending records; commit it before
    another chunk is admitted. The original TALL serializer uses <= one more
    chunk of transient byte strings; it is not a retained pool.
    """
    def __init__(self, *args, pool, **kwargs):
        kwargs.update(prefetch_depth=0, async_workers=False)
        super().__init__(*args, **kwargs)
        self.pool = pool
        self.chunk = pool.slot_bytes // self._record_bytes
        if not self.chunk:
            raise ValueError('pool must fit a record')

    def _append_tail_opt(self, layer, key, value):
        span = self.chunk * self.block_size
        for pos in range(0, key.shape[2], span):
            super()._append_tail_opt(layer, key[:, :, pos:pos+span], value[:, :, pos:pos+span])
            self._flush_pending()

    def _read_run_into(self, layer, first, count, out_k, out_v):
        slot = self.pool.try_acquire()
        if slot is None:
            raise RuntimeError('single-dispatcher staging bound exceeded')
        T = self.block_size
        try:
            for pos in range(0, count, self.chunk):
                n = min(count - pos, self.chunk)
                view = self.pool.view(slot, n * self._record_bytes)
                self._preadv_into(view, self._block_offset(layer, first + pos))
                data = torch.frombuffer(view, dtype=torch.float32).view(
                    n, 2, self.batch_size, self.num_kv_heads, T, self.head_dim)
                for j in range(n):
                    start = (first + pos + j) * T
                    out_k[:, :, start:start+T].copy_(data[j, 0])
                    out_v[:, :, start:start+T].copy_(data[j, 1])
                self.ledger.bytes_read_total += len(view)
                self.ledger.blocks_read += n
        finally:
            self.pool.release(slot)


class CoalescedIOCache(Tallx1ControlCache):
    """One sequential read spanning the TALL layer runs, including file gaps.

    The single TALL reader requests layers in order. Supply the first layer
    directly, keeping only the remaining span until the last layer consumes it.
    File layout, worker and placement unchanged. Count amplification explicitly.
    """
    def __init__(self, *args, **kwargs):
        self.rest = None
        super().__init__(*args, **kwargs)

    def _preadv_into(self, mv, offset):
        first = self._block_offset(0, 0)
        last = self._block_offset(self.num_layers - 1, 0)
        if offset == first:
            span = last - first
            self.rest = bytearray(span)
            self.extra['extent_scratch_peak'] = max(self.extra['extent_scratch_peak'], span)
            self.extra['gap_bytes'] += span - (self.num_layers - 1) * len(mv)
            start = perf_counter()
            n = os.preadv(self._fd, [mv, self.rest], first)
            self.read_ms += (perf_counter() - start) * 1000
            if n != span + len(mv):
                raise OSError('short extent read')
            self.read_sizes[n] += 1
            self.ledger.syscalls['preadv'] += 1
        else:
            pos = offset - first - len(mv)
            mv[:] = memoryview(self.rest)[pos:pos+len(mv)]
            self.copy_bytes += len(mv)
            self.copy_ops += 1
            if offset == last:
                self.rest = None

    def census(self):
        row = super().census()
        row['read_bytes'] += self.extra['gap_bytes']
        return row


class PageCacheHonestCache(Tallx1ControlCache):
    """Whole-file DONTNEED includes unaligned header and boundary pages."""
    def _drop(self, fd):
        if not accounting.fadvise_dontneed(fd):
            raise OSError('DONTNEED failed')
        self.extra['drop_requests'] += 1

    def _write_header(self, fd):
        super()._write_header(fd)
        os.fdatasync(fd)
        self._drop(fd)

    def _commit_batched(self, items):
        # TALL batches contiguous layer runs. Sync and advise EACH write,
        # not just the last run. Its worker retains the whole input list.
        for layer in sorted({it[0] for it in items}):
            super()._commit_batched([it for it in items if it[0] == layer])
        self.writer_hold = len(items) * self._record_bytes

    def _advise(self, offset, nbytes):
        self._drop(self._fd)

    def _preadv_into(self, mv, offset):
        super()._preadv_into(mv, offset)
        self._drop(self._fd)


CACHE_CANDIDATES.update({'X2C-D8': D8CopyEliminatedCache, 'X2C-STAGE': BoundedStagingCache,
                         'X2C-IO': CoalescedIOCache, 'X2C-IO-COLD': PageCacheHonestCache})
