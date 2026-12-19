"""Instrumentation over the imported TALL implementation; its flags stay intact."""
from collections import Counter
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
