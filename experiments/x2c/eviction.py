"""Phase 2c: measure spill residency, never infer reclamation from syscall success."""
from __future__ import annotations

import mmap
import os
import tempfile
from time import perf_counter

import torch

from experiments.x2c import accounting
from experiments.x2c.policies import LeaseManager, ScheduledLeaseManager
from experiments.x2c.sessions import views


def truncate_range(path: str, fd: int) -> dict:
    """Discard a whole staging file, then probe the same inode and byte range.

    Re-extend as a hole: measuring a zero-length file would skip mincore!
    Keep the sparse range in the normal file ledger until restore/release.
    """
    before, size = accounting.resident_file_pages(path)
    if not size or not os.path.samefile(path, fd):
        raise ValueError('expected a nonempty spill on the given descriptor')
    os.ftruncate(fd, 0)
    os.ftruncate(fd, size)
    after, end = accounting.resident_file_pages(path)
    if end != size:
        raise OSError('spill range changed during mincore')
    return dict(offset=0, length=size, before_bytes=before, after_bytes=after,
                verified=before > 0 and after == 0)


def probe_mechanisms() -> dict:
    """Untimed mechanism selection on separate page-aligned, known-hot files."""
    page = mmap.PAGESIZE
    size = 33 * page
    payload = os.urandom(size)
    probes = {}
    for method in ('private_madvise', 'direct_overwrite', 'truncate'):
        with tempfile.NamedTemporaryFile(buffering=0) as f:
            fd = f.fileno()
            if f.write(payload) != size:
                raise OSError('short calibration write')
            os.fdatasync(fd)
            if method == 'truncate':
                probes[method] = truncate_range(f.name, fd)
                continue
            before, _ = accounting.resident_file_pages(f.name)
            result = dict(offset=0, length=size, before_bytes=before)
            try:
                if method == 'private_madvise':
                    with mmap.mmap(fd, size, access=mmap.ACCESS_COPY) as mm:
                        mm.madvise(mmap.MADV_DONTNEED)
                else:
                    with mmap.mmap(-1, size) as buf:
                        buf[:] = payload
                        direct = os.open(f.name, os.O_RDWR | os.O_DIRECT)
                        try:
                            if os.pwritev(direct, [buf], 0) != size:
                                raise OSError('short direct write')
                            os.fdatasync(direct)
                        finally:
                            os.close(direct)
            except (AttributeError, OSError) as exc:
                result['error'] = str(exc)
            result['after_bytes'], _ = accounting.resident_file_pages(f.name)
            start = perf_counter()
            result['payload_intact'] = os.pread(fd, size, 0) == payload
            result['read_verify_ms'] = (perf_counter() - start) * 1000
            probes[method] = result
    return dict(page_bytes=page, probes=probes)


class TruncateReplay:
    """A4 spill with destructive reclamation, not a transparent SSD restore.

    Record the actual inputs in their original forward-call boundaries. Python
    bytes (including content) and readings are charged by metadata_size. The
    existing worker replays only past inputs; no trace or future tokens.
    """
    def __init__(self, model):
        super().__init__(model)
        if model.training:
            raise ValueError('replay requires eval mode')
        self.history = {}
        self.ranges = []

    def forward(self, sid, ids):
        if ids.dtype != torch.long or ids.size(0) != 1:
            raise ValueError('expected one int64 token sequence')
        token = super().forward(sid, ids)
        self.history.setdefault(sid, []).append(ids.numpy().tobytes())
        return token

    def evict(self, sid):
        if sid in self.active or self.step - self.last[sid] < self.cold_age:
            raise ValueError('active or leased session cannot be evicted')
        start = perf_counter()
        cache = self.caches[sid]
        n = cache.length
        if sum(map(len, self.history[sid])) != n * 8:
            raise RuntimeError('incomplete replay history')
        with tempfile.NamedTemporaryFile(delete=False) as f:
            try:
                parts = list(views(cache, n))
                size = os.pwritev(f.fileno(), parts, 0)
                if size != sum(map(len, parts)):
                    raise OSError('short spill')
                os.fdatasync(f.fileno())
                reading = truncate_range(f.name, f.fileno())
            except BaseException:
                os.unlink(f.name)
                raise
        self.ranges.append(dict(reading, session=sid, step=self.step,
                                spill_ms=(perf_counter() - start) * 1000))
        self.cold[sid] = f.name, n, 0  # no KV bytes to read back
        self.extra['written_bytes'] += size
        self.extra['evictions'] += 1
        del self.caches[sid]

    @torch.no_grad()  # executor threads don't inherit the caller's no_grad
    def read(self, sid):
        start = perf_counter()
        cache = self.make_cache()
        for chunk in self.history[sid]:
            ids = torch.frombuffer(bytearray(chunk), dtype=torch.long).view(1, -1)
            self.model(ids, use_cache=True, cache=cache)
        if cache.length != self.cold[sid][1]:
            raise RuntimeError('short replay')
        return cache, (perf_counter() - start) * 1000

    def restore(self, sid):
        super().restore(sid)
        self.extra['replayed_tokens'] += self.caches[sid].length

    def release(self, sid):
        super().release(sid)
        self.history.pop(sid, None)

    def ledger(self, baseline):
        result = super().ledger(baseline)
        result['extra']['history_payload_in_metadata_bytes'] = sum(
            len(chunk) for chunks in self.history.values() for chunk in chunks)
        return result

    def stats(self):
        return dict(super().stats(), mincore_ranges=self.ranges)


class ScheduledTruncate(TruncateReplay, ScheduledLeaseManager):
    candidate = 'X2C-D4+A4+TRUNC'


class BareTruncate(TruncateReplay, LeaseManager):
    candidate = 'X2C-A4+TRUNC'
