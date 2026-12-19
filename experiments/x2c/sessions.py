"""Single-dispatcher CPU managers. Session IDs are scoped to one trace."""
from collections import Counter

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
        import torch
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
