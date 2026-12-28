"""Independent whole-session policies. One dispatcher; no future trace access."""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import asdict, dataclass

from experiments.x2c.sessions import IdleEvictionManager


@dataclass(frozen=True)
class Budgets:
    # CPU tiny fleet: active allocation, idle allocation, logical SSD payload.
    hot: int = 10 * 1024**2
    warm: int = 4 * (512 * 512 + 8)
    cold: int = 16 * 1024**2

    def __post_init__(self):
        if min(self.hot, self.warm, self.cold) < 0:
            raise ValueError('negative tier budget')


class BudgetManager(IdleEvictionManager):
    """Reserve active slots before admission; LRU is the E2 control.

    Budget failures abort instead of silently overflowing or dropping jobs.
    Warm = all retained inactive allocations. SSD capacity is checked before
    each spill; staging, metadata and page cache remain in the full ledger.
    """
    candidate = 'X2C-ADMIT-2'
    cold_age = warm_age = 1

    def __init__(self, model, budgets=Budgets()):
        super().__init__(model)
        cfg = model.config
        self.row = (2 * cfg.num_layers * cfg.num_kv_heads * cfg.head_dim
                    * next(model.parameters()).element_size())
        self.slot = cfg.max_seq_len * self.row + 8  # includes int64 cursor
        self.budgets = budgets
        self.warm_limit = budgets.warm
        self.touches = Counter()

    def priority(self, sid):
        return self.last[sid]

    def adjust(self):
        pass

    def begin_step(self, step, active, signals, oracle):
        super().begin_step(step, active, signals, oracle)
        hot = len(self.active) * self.slot
        if hot > self.budgets.hot:
            raise MemoryError('active KV exceeds hot cap')
        self.extra['peak_hot_bytes'] = max(self.extra['peak_hot_bytes'], hot)
        self.adjust()
        idle = [s for s in self.caches if s not in self.active]
        victims = len(idle) - self.warm_limit // self.slot
        cold = sum(rec[2] for rec in self.cold.values())
        if victims > 0:
            for sid in sorted(idle, key=self.priority)[:victims]:
                cold += self.caches[sid].length * self.row
                if cold > self.budgets.cold:
                    raise MemoryError('cold KV exceeds spill cap')
                self.evict(sid)
        warm = (len(idle) - max(0, victims)) * self.slot
        self.extra['peak_warm_bytes'] = max(self.extra['peak_warm_bytes'], warm)
        self.extra['peak_cold_bytes'] = max(self.extra['peak_cold_bytes'], cold)
        self.extra['warm_hits'] += sum(s in self.caches for s in signals)

    def end_step(self):
        self.touches.update(self.active)
        for sid in self.active:
            self.last[sid] = self.step

    def ledger(self, baseline):
        result = super().ledger(baseline)
        result.update(budgets_bytes=asdict(self.budgets), warm_target_bytes=self.warm_limit)
        return result

    def stats(self):
        return dict(super().stats(), budgets_bytes=asdict(self.budgets), slot_bytes=self.slot)


class UtilityManager(BudgetManager):
    candidate = 'X2C-E2'

    def priority(self, sid):
        # Expected bytes saved per allocated byte, decayed by idle steps.
        # Prefer more recently active sessions on utility ties.
        reuse = self.touches[sid] / (self.step - self.last[sid])
        return reuse * self.caches[sid].length * self.row / self.slot, self.last[sid]


class PressureManager(BudgetManager):
    candidate = 'X2C-E5'

    def __init__(self, model, budgets=Budgets()):
        super().__init__(model, budgets)
        self.tight = False
        self.pressures = []

    def adjust(self):
        # Reserve headroom for active decode. A long restore favors retaining
        # warm sessions only while neither host nor active pool is stressed.
        import psutil
        host = psutil.virtual_memory().percent / 100
        active = len(self.active) * self.slot / max(1, self.budgets.hot)
        pressure = max(host, active)
        self.pressures.append(pressure)
        if pressure >= .85:
            self.tight = True
        elif pressure <= .65:
            self.tight = False
        old = self.warm_limit
        if self.tight:
            self.warm_limit = max(0, old - self.slot)
        elif pressure <= .65 and (self.step % 4 == 0 or self.restore_ms and self.restore_ms[-1] > 1):
            self.warm_limit = min(self.budgets.warm, old + self.slot)
        self.extra['adjustments'] += old != self.warm_limit
        self.extra['tight_steps'] += self.tight
        self.extra['peak_host_percent'] = max(self.extra['peak_host_percent'], host * 100)

    def stats(self):
        return dict(super().stats(), pressure=self.pressures, high=.85, low=.65)


class LeaseManager(IdleEvictionManager):
    candidate = 'X2C-A4'
    cold_age = 2

    def __init__(self, model, quota_bytes=128 * 1024):
        super().__init__(model)
        self.quota = quota_bytes
        self.until = {}
        self.returns = Counter()

    def restore(self, sid):
        super().restore(sid)
        self.returns[sid] += 1

    def end_step(self):
        for sid in self.active:
            self.last[sid] = self.step
            cache = self.caches[sid]
            used = 2 * cache.k_cache.nbytes * cache.length // cache.max_seq_len
            over = used > self.quota
            self.extra['over_quota_steps'] += over
            # Shorten over-quota leases, back off repeated spill/return cycles.
            duration = min(32, (2 if over else 8) << min(4, self.returns[sid]))
            self.until[sid] = self.step + duration
        for sid in list(self.caches):
            if self.step >= self.until[sid]:
                self.evict(sid)
            elif sid not in self.active and self.returns[sid]:
                self.extra['protected_steps'] += 1

    def stats(self):
        return dict(super().stats(), quota_bytes=self.quota, returns=dict(self.returns))


class SchedulerManager(IdleEvictionManager):
    """Sliding two-request horizon in current dispatch order, not an oracle."""
    candidate = 'X2C-D4'
    limit = 2

    def begin_step(self, step, active, signals, oracle):
        super().begin_step(step, active, signals, oracle)
        self.queue = deque(active)
        self.fill()

    def fill(self):
        for sid in list(self.queue)[:self.limit]:
            if sid in self.cold and sid not in self.pending:
                self.enqueue(sid, self.step)
                self.extra['prefetched'] += 1

    def forward(self, sid, ids):
        # Called after any demanded restore, just before computing this job.
        if self.queue.popleft() != sid:
            raise ValueError('dispatcher order changed')
        self.fill()
        return super().forward(sid, ids)


class ScheduledLeaseManager(SchedulerManager, LeaseManager):
    """D4 dispatch (begin_step/forward) over unchanged A4 restore and expiry.

    Both parents share one IdleEvictionManager: one cold index, worker and
    pending map. D4 only queues current jobs, so all reads must be consumed
    before A4 can expire any leases or the harness can take a snapshot.
    """
    candidate = 'X2C-D4+A4'

    def end_step(self):
        if self.queue or self.pending:
            raise RuntimeError('unfinished D4 dispatch at A4 lease boundary')
        super().end_step()
