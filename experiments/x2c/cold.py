"""Lossless spill of idle, populated KV rows. No codec in active attention."""
from __future__ import annotations

import os
import tempfile
import zlib
from collections import Counter
from time import perf_counter_ns, thread_time_ns

from experiments.x2c import accounting
from experiments.x2c.sessions import IdleEvictionManager, views


class ColdCodec:
    """Trial-code each block: actual encoded size is the entropy proxy.

    Signed lengths live in the charged in-memory index, not in the file.
    Thus even an all-raw spill never expands *payload*. The codec works on
    CPU caches only; device staging, if any, is the caller's responsibility.
    """
    block_bytes = 16384

    def __init__(self):
        self.counts = Counter()
        self.latency = {'compress': [], 'decompress': []}

    def blocks(self, cache, length):
        for row in views(cache, length):
            for pos in range(0, len(row), self.block_bytes):
                yield row[pos:pos + self.block_bytes]

    def record(self, op, wall, cpu):
        self.counts[op + '_cpu_ns'] += thread_time_ns() - cpu
        self.latency[op].append((perf_counter_ns() - wall) / 1000)

    def write(self, f, cache, length):
        index = []
        for block in self.blocks(cache, length):
            wall, cpu = perf_counter_ns(), thread_time_ns()
            encoded = zlib.compress(block, level=1)
            raw = len(encoded) >= len(block)
            payload = block if raw else encoded
            self.record('compress', wall, cpu)
            index.append(-len(payload) if raw else len(payload))
            self.counts['raw_blocks' if raw else 'zlib_blocks'] += 1
            self.counts['input_bytes'] += len(block)
            self.counts['stored_bytes'] += len(payload)
            if f.write(payload) != len(payload):
                raise OSError('short compressed spill')
        return tuple(index)

    def read(self, f, cache, length, index):
        for block, size in zip(self.blocks(cache, length), index, strict=True):
            data = f.read(abs(size))
            if len(data) != abs(size):
                raise OSError('short compressed restore')
            wall, cpu = perf_counter_ns(), thread_time_ns()
            if size > 0:
                data = zlib.decompress(data)
            if len(data) != len(block):
                raise ValueError('bad decoded block length')
            block[:] = data
            self.record('decompress', wall, cpu)
        if f.read(1):
            raise ValueError('trailing spill data')
        cache._length.fill_(length)

    def stats(self):
        c = self.counts
        result = dict(c, block_bytes=self.block_bytes,
                      ratio=c['input_bytes'] / c['stored_bytes'] if c['stored_bytes'] else None,
                      # Released between operations; conservative zlib workspace + buffers.
                      scratch_budget_bytes=512 * 1024 if c['input_bytes'] else 0)
        for op, samples in self.latency.items():
            result[op + '_block_us'] = accounting.summary(samples) if samples else None
            result[op + '_ms'] = sum(samples) / 1000
            result[op + '_cpu_ms'] = c[op + '_cpu_ns'] / 1e6
        return result


class ColdCompressionManager(IdleEvictionManager):
    candidate = 'X2C-COLD-COMP'

    def __init__(self, model):
        super().__init__(model)
        self.codec = ColdCodec()
        self.index = {}

    def evict(self, sid):
        if sid in self.active or self.step - self.last[sid] < self.cold_age:
            raise ValueError('active or leased session cannot be evicted')
        cache = self.caches[sid]
        with tempfile.NamedTemporaryFile(delete=False, buffering=0) as f:
            try:
                idx = self.codec.write(f, cache, cache.length)
                size = f.tell()
                os.fdatasync(f.fileno())
                if not accounting.fadvise_dontneed(f.fileno()):
                    raise OSError('spill DONTNEED failed')
            except BaseException:
                os.unlink(f.name)
                raise
        self.index[sid] = idx
        self.cold[sid] = f.name, cache.length, size
        self.extra['written_bytes'] += size
        self.extra['evictions'] += 1
        del self.caches[sid]

    def read(self, sid):
        start = perf_counter_ns()
        path, length, _ = self.cold[sid]
        cache = self.make_cache()
        with open(path, 'rb', buffering=0) as f:
            self.codec.read(f, cache, length, self.index[sid])
            if not accounting.fadvise_dontneed(f.fileno()):
                raise OSError('restore DONTNEED failed')
        return cache, (perf_counter_ns() - start) / 1e6

    def restore(self, sid):
        super().restore(sid)
        del self.index[sid]

    def ledger(self, baseline):
        result = super().ledger(baseline)
        result['codec'] = self.codec.stats()
        return result

    def stats(self):
        return dict(super().stats(), codec=self.codec.stats())
