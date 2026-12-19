"""Single-dispatcher CPU managers. Session IDs are scoped to one trace."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
import os
import tempfile
import threading

import torch




from experiments.x2c import accounting
from experiments.x2c.caches import Tallx1ControlCache, build_cache_candidate


class ResidentT0Manager:
    candidate = 'T0'

    def __init__(self, model):
        self.model = model
        self.caches = {}
        self.active = set()
        self.completed_io = {}
        self.extra = Counter()
        self.transient_peak = 0

    def begin_step(self, step, active, signals, oracle):
        self.active = set(active)
        self.step = step

    def end_step(self):
        pass

    def make_cache(self):
        return self.model.new_cache(1, torch.device('cpu'), next(self.model.parameters()).dtype)

    def forward(self, sid, ids):
        logits, _ = self.model(ids, use_cache=True, cache=self.caches[sid])
        return int(logits[0, -1].argmax())

    def prefill(self, sid, ids, meta):
        self.caches[sid] = self.make_cache()
        return self.forward(sid, ids)

    def decode(self, sid, ids):
        return self.forward(sid, ids)

    def release(self, sid):
        cache = self.caches.pop(sid)
        if isinstance(cache, Tallx1ControlCache):
            self.completed_io[sid] = cache.census()
            cache.close()

    def close(self):
        for sid in list(self.caches):
            self.release(sid)

    def memory(self):
        hot = staging = 0
        files = []
        for cache in self.caches.values():
            if isinstance(cache, Tallx1ControlCache):
                cache.settle()
                hot += cache.ledger.persistent_kv_bytes()
                staging += cache.staging()
                files.append(cache.path)
                self.transient_peak = max(self.transient_peak, cache.ledger.transient_peak_bytes)
            else:
                hot += sum(b.untyped_storage().nbytes() for b in cache.buffers())
        return hot, 0, staging, files

    def ledger(self, baseline):
        led = accounting.MemoryLedger(self.candidate)
        hot, warm, staging, paths = self.memory()
        pm = accounting.process_memory()
        led.resident_kv_hot_bytes, led.resident_kv_warm_bytes = hot, warm
        led.staging_capacity_bytes = staging
        led.staging_transient_peak_bytes = self.transient_peak
        led.metadata_bytes = accounting.metadata_size(self, exclude=[self.model])
        for path in paths:
            resident, size = accounting.resident_file_pages(path)
            led.page_cache_attributable_bytes += resident
            led.page_cache_file_bytes += size
            led.cold_file_bytes += size
        # Page cache isn't mapped into process RSS. Never offset a residual with it.
        led.finalize_slack(baseline, 2 * 1024**2, pm)
        return led.to_dict()

    def stats(self):
        return dict(self.extra)

    def io(self):
        by_request = dict(self.completed_io)
        for sid, cache in self.caches.items():
            if isinstance(cache, Tallx1ControlCache):
                by_request[sid] = cache.census()
        sizes, totals = Counter(), Counter()
        for row in by_request.values():
            sizes.update(row.pop('read_sizes'))
            totals.update(row)
        return dict(totals, read_sizes=dict(sizes), per_session=by_request)


class Tallx1ControlManager(ResidentT0Manager):
    candidate = 'TALLX1'

    def make_cache(self):
        return build_cache_candidate(self.candidate, self.model)


class CandidateCacheManager(Tallx1ControlManager):
    def __init__(self, model, candidate):
        super().__init__(model)
        self.candidate = candidate
        if candidate == 'X2C-STAGE':
            from experiments.x2c.pools import StagingPool
            self.pool = StagingPool(1, 256 * 1024)
        else:
            self.pool = None

    def make_cache(self):
        kwargs = {'pool': self.pool} if self.pool else {}
        return build_cache_candidate(self.candidate, self.model, **kwargs)

    def memory(self):
        hot, warm, staging, paths = super().memory()
        if self.pool:
            staging += self.pool.capacity_bytes
            self.transient_peak = max(self.transient_peak, 2 * self.pool.slot_bytes)
        if self.candidate == 'X2C-IO':
            self.transient_peak = max(self.transient_peak, *(c.extra['extent_scratch_peak']
                                                              for c in self.caches.values()))
        return hot, warm, staging, paths

    def stats(self):
        return self.pool.stats() if self.pool else {}


# Whole-session policies deliberately use resident T0 on the active path.
def views(cache, length):
    """Scatter/gather only the populated rows; preserve layer/head order."""
    for tensor in (cache.k_cache, cache.v_cache):
        for layer in tensor:
            for head in layer[0]:
                yield memoryview(head[:length].numpy()).cast('B')


class IdleEvictionManager(ResidentT0Manager):
    candidate = 'X2C-IDLE'
    limit = 4
    warm_age, cold_age = 2, 6

    def __init__(self, model):
        super().__init__(model)
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.last, self.cold, self.pending = {}, {}, {}
        self.restore_ms = []
        self.extra.update(restore_misses=0, false_positive_bytes=0, prefetched=0,
                          restores=0, evictions=0, written_bytes=0, read_bytes=0)

    def evict(self, sid):
        if sid in self.active or self.step - self.last[sid] < self.cold_age:
            raise ValueError('active or leased session cannot be evicted')
        cache = self.caches[sid]
        n = cache.length
        with tempfile.NamedTemporaryFile(delete=False) as f:
            parts = list(views(cache, n))
            size = os.pwritev(f.fileno(), parts, 0)
            if size != sum(map(len, parts)):
                os.unlink(f.name)
                raise OSError('short spill')
            os.fdatasync(f.fileno())
            if not accounting.fadvise_dontneed(f.fileno()):
                os.unlink(f.name)
                raise OSError('spill DONTNEED failed')
        self.cold[sid] = f.name, n, size
        self.extra['written_bytes'] += size
        self.extra['evictions'] += 1
        del self.caches[sid]

    def end_step(self):
        for sid in self.active:
            self.last[sid] = self.step
        for sid in list(self.caches):
            if self.step - self.last[sid] >= self.cold_age:
                self.evict(sid)
        for sid, (future, deadline) in list(self.pending.items()):
            if deadline <= self.step:
                future.result()
                self.extra['false_positive_bytes'] += self.cold[sid][2]
                del self.pending[sid]

    def read(self, sid):
        start = perf_counter()
        path, n, size = self.cold[sid]
        cache = self.make_cache()
        with open(path, 'rb') as f:
            if os.preadv(f.fileno(), list(views(cache, n)), 0) != size:
                raise OSError('short restore')
            if not accounting.fadvise_dontneed(f.fileno()):
                raise OSError('restore DONTNEED failed')
        cache._length.fill_(n)
        return cache, (perf_counter() - start) * 1000

    def enqueue(self, sid, deadline):
        if sid not in self.cold or sid in self.pending or len(self.pending) >= self.limit:
            return
        self.pending[sid] = self.worker.submit(self.read, sid), deadline
        self.extra['read_bytes'] += self.cold[sid][2]
        self.extra['peak_pending'] = max(self.extra['peak_pending'], len(self.pending))

    def restore(self, sid):
        if sid not in self.pending or not self.pending[sid][0].done():
            self.extra['restore_misses'] += 1
        if sid not in self.pending:
            if len(self.pending) == self.limit:
                victim = next(iter(self.pending))
                self.pending.pop(victim)[0].result()
                self.extra['false_positive_bytes'] += self.cold[victim][2]
            self.enqueue(sid, self.step)
        cache, ms = self.pending.pop(sid)[0].result()
        self.caches[sid] = cache
        self.restore_ms.append(ms)
        self.extra['restores'] += 1
        os.unlink(self.cold.pop(sid)[0])

    def decode(self, sid, ids):
        if sid in self.cold:
            self.restore(sid)
        return super().decode(sid, ids)

    def memory(self):
        hot, warm, staging, files = super().memory()
        for sid, cache in self.caches.items():
            if self.step - self.last[sid] >= self.warm_age:
                size = sum(b.nbytes for b in cache.buffers())
                hot -= size
                warm += size
        for future, _ in self.pending.values():
            staging += sum(b.nbytes for b in future.result()[0].buffers())
        return hot, warm, staging, [d[0] for d in self.cold.values()]

    def stats(self):
        return dict(self.extra, restore_ms=accounting.summary(self.restore_ms) if self.restore_ms else None)

    def close(self):
        self.worker.shutdown(wait=True)
        for path, _, _ in self.cold.values():
            os.unlink(path)
        self.cold.clear()
        super().close()


class RestoreManager(IdleEvictionManager):
    """Use queued arrivals only, or a separately labeled two-step oracle."""
    def __init__(self, model, oracle=False):
        super().__init__(model)
        self.oracle = oracle
        self.candidate = 'X2C-RESTORE-oracle' if oracle else 'X2C-RESTORE'

    def begin_step(self, step, active, signals, oracle):
        super().begin_step(step, active, signals, oracle)
        self.queued = list(signals)
        if self.oracle:
            self.prefetch(oracle, step + 2)
        self.prefetch(self.queued, step)

    def prefetch(self, arrivals, deadline):
        for sid in arrivals:
            if len(self.pending) == self.limit:
                break
            before = len(self.pending)
            self.enqueue(sid, deadline)
            self.extra['prefetched'] += len(self.pending) - before

    def restore(self, sid):
        super().restore(sid)
        self.prefetch(self.queued, self.step)

    def stats(self):
        return dict(super().stats(), mode='oracle-assisted' if self.oracle else 'arrival-signal')


class AdmitManager(IdleEvictionManager):
    """Price each returning session with its measured prefill and timed cold read.

    Charge calibration to the arm, including opening, allocating and reading
    the complete record. Keep exact input history, not just the prompt.
    """
    candidate = 'X2C-ADMIT'

    def __init__(self, model):
        super().__init__(model)
        self.history, self.prefill_per_token, self.read_cost = {}, {}, {}
        self.decisions = []

    def prefill(self, sid, ids, meta):
        start = perf_counter()
        token = super().prefill(sid, ids, meta)
        self.prefill_per_token[sid] = (perf_counter() - start) * 1000 / ids.numel()
        self.history[sid] = ids[0].tolist()
        return token

    def decode(self, sid, ids):
        token = super().decode(sid, ids)
        self.history[sid].append(ids.item())
        return token

    def evict(self, sid):
        super().evict(sid)
        probe, self.read_cost[sid] = self.read(sid)
        self.transient_peak = max(self.transient_peak, sum(b.nbytes for b in probe.buffers()))
        self.extra['calibration_bytes'] += self.cold[sid][2]

    def restore(self, sid):
        prefill_ms = self.prefill_per_token[sid] * len(self.history[sid])
        read_ms = self.read_cost[sid]
        recompute = prefill_ms < read_ms
        start = perf_counter()
        if recompute:
            path, _, size = self.cold.pop(sid)
            os.unlink(path)
            self.extra['discarded_bytes'] += size
            self.extra['recomputes'] += 1
            super().prefill(sid, torch.tensor([self.history[sid]]), {})
        else:
            super().restore(sid)
        actual = (perf_counter() - start) * 1000
        self.decisions.append(dict(session=sid, step=self.step, prefill_ms=prefill_ms,
                                   read_ms=read_ms, recompute=recompute, actual_ms=actual,
                                   abs_error_ms=abs(actual - min(prefill_ms, read_ms))))

    def stats(self):
        return dict(super().stats(), decisions=self.decisions)


class SharedPrefix:
    """Read-only by construction: no shared tensor is a cache.update target."""
    def __init__(self, cache, length):
        self.length = length
        self.refs = 0
        self.blocks = tuple(tuple(t[:, :, :, i:min(i+64, length)].clone()
                                  for t in (cache.k_cache, cache.v_cache))
                            for i in range(0, length, 64))

    def buffers(self):
        for pair in self.blocks:
            yield from pair


class ForkCache:
    """Immutable segmented prefix plus private append-only tail. No decode locks."""
    def __init__(self, shared):
        self.shared = shared
        self.private = {}
        self.length = shared.length
        self.peak = 0

    def last_len(self):
        return self.length

    def buffers(self):
        for pair in self.private.values():
            yield from pair

    def update(self, layer, key, value, start_pos):
        suffix = self.private.get(layer)
        if start_pos != self.shared.length + (suffix[0].size(2) if suffix else 0):
            raise ValueError('prefix overwrite or non-contiguous append')
        # Out-of-place copy on divergence, including an unaligned boundary.
        # The immutable part of a split block does not need a private copy.
        tail = tuple(torch.cat((suffix[j], x), dim=2) if suffix else x.clone()
                     for j, x in enumerate((key, value)))
        self.private[layer] = tail
        self.length = start_pos + key.size(2)
        joined = tuple(torch.cat([b[j][layer] for b in self.shared.blocks] + [tail[j]], dim=2)
                       for j in (0, 1))
        self.peak = max(self.peak, sum(t.nbytes for t in joined))
        return joined


class PrefixSharingManager(ResidentT0Manager):
    candidate = 'X2C-PFX'
    cow = False

    def __init__(self, model):
        super().__init__(model)
        self.lock = threading.RLock()
        self.templates = {}
        self.config = self.signature()

    def signature(self):
        return (repr(self.model.config), self.model.training,
                tuple((id(p), p._version, p.dtype, p.device) for p in self.model.parameters()))

    def invalidate(self):
        with self.lock:
            self.templates.clear()
            self.config = self.signature()
            self.extra['invalidations'] += 1

    def prefill(self, sid, ids, meta):
        key = meta.get('reuse_key')
        n = meta.get('prefix_len', 0)
        if not key or not n:
            self.extra['unkeyed_resident'] += 1
            return super().prefill(sid, ids, meta)
        if not 0 < n < ids.size(1):
            raise ValueError('a declared template needs a non-empty private suffix')
        prefix = n if self.cow else n // 64 * 64
        if not prefix:
            self.extra['unaligned_resident'] += 1
            return super().prefill(sid, ids, meta)
        with self.lock:
            if self.config != self.signature():
                self.invalidate()
            # A caller-supplied key alone is never authority for a hit.
            identity = key, tuple(ids[0, :prefix].tolist())
            if identity not in self.templates:
                cache = self.make_cache()
                self.model(ids[:, :prefix], use_cache=True, cache=cache)
                self.templates[identity] = SharedPrefix(cache, prefix)
                self.transient_peak = max(self.transient_peak, sum(b.nbytes for b in cache.buffers()))
                del cache
            else:
                self.extra['template_hits'] += 1
            shared = self.templates[identity]
            shared.refs += 1
            self.caches[sid] = ForkCache(shared)
            if prefix % 64:
                self.extra['partial_block_forks'] += 1
        return self.forward(sid, ids[:, prefix:])

    def release(self, sid):
        with self.lock:
            cache = self.caches[sid]
            if isinstance(cache, ForkCache):
                shared = cache.shared
                shared.refs -= 1
                if not shared.refs:
                    self.templates = {k: v for k, v in self.templates.items() if v is not shared}
            super().release(sid)

    def memory(self):
        hot, warm, staging, paths = super().memory()
        forks = [c for c in self.caches.values() if isinstance(c, ForkCache)]
        shared = {c.shared for c in forks}
        size = sum(t.nbytes for s in shared for t in s.buffers())
        self.extra['shared_bytes'] = size
        for cache in forks:
            self.transient_peak = max(self.transient_peak, cache.peak)
        return hot + size, warm, staging, paths


class PrefixCOWManager(PrefixSharingManager):
    candidate = 'X2C-PFX-COW'
    cow = True


SESSION_CANDIDATES = {
    'X2C-IDLE': IdleEvictionManager,
    'X2C-RESTORE': RestoreManager,
    'X2C-RESTORE-oracle': lambda model: RestoreManager(model, oracle=True),
    'X2C-ADMIT': AdmitManager,
    'X2C-PFX': PrefixSharingManager,
    'X2C-PFX-COW': PrefixCOWManager,
}


def build_session_candidate(name, model):
    return SESSION_CANDIDATES[name](model)
