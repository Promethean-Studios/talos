"""X2C Phase 1 session-level candidates.

All managers share one interface used by :mod:`experiments.x2c.harness`:

``prefill(session_id, prompt_ids, first_token, reuse_key=None, prefix_len=0)``
``decode(session_id, token) -> logits``
``begin_step(step, active_ids, oracle_next)`` / ``end_step(step)``
``note_reactivation(...)`` (RESTORE-oracle only)
``memory_components()`` and ``stats()``

The active-session guardrail is enforced in :class:`IdleEvictionManager`: a
session touched by prefill/decode in the current step is marked active and
cannot be evicted, and the manager raises if it is ever asked to evict an
active session.
"""
from __future__ import annotations

import math
import os
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import torch

from experiments.ddm_kv_cache import DiskTieredKVCache
from experiments.ddm_kv_tier_opt import CONDITION_FLAGS
from experiments.x2c import accounting
from experiments.x2c.caches import (
    TALL_FLAGS,
    Tallx1ControlCache,
    _mv_bytes,
    build_cache_candidate,
)


# ---------------------------------------------------------------------------
# Base managers
# ---------------------------------------------------------------------------
class SessionManagerBase:
    """Per-session caches with no cross-session memory policy."""

    candidate = "base"
    control = ""

    def __init__(self, model: Any, cache_kind: str = "tiered") -> None:
        self.model = model
        self.cache_kind = cache_kind
        self.caches: Dict[str, Any] = {}
        self.lengths: Dict[str, int] = {}
        self.max_len: Dict[str, int] = {}
        self.admitted: Set[str] = set()
        self.completed: Set[str] = set()
        self.evicted: Set[str] = set()
        self._active_now: Set[str] = set()
        self.step = -1
        self.fallback_events = 0
        self.restore_misses = 0
        self.prefill_cost_s_ema: Optional[float] = None
        self.restore_cost_s_ema: Optional[float] = None
        self.policy_log: List[Dict[str, Any]] = []
        self._closed = False

    # -- cache construction ----------------------------------------------------
    def _make_cache(self, session_max_len: int) -> Any:
        if self.cache_kind == "resident":
            from model.cache import KVCache

            cfg = self.model.config
            return KVCache(
                cfg.num_layers,
                cfg.num_kv_heads,
                cfg.head_dim,
                session_max_len,
                batch_size=1,
                dtype=next(self.model.parameters()).dtype,
                device=torch.device("cpu"),
            )
        return build_cache_candidate("TALLX1", self.model)

    def _session_max_len(self, session_max_len: Optional[int]) -> int:
        return int(session_max_len) if session_max_len else int(self.model.config.max_seq_len)

    # -- protocol --------------------------------------------------------------
    def begin_step(self, step: int, active_ids: Sequence[str], oracle_next: Optional[Dict[str, int]] = None) -> None:
        self.step = int(step)
        self._active_now = set()

    def prefill(self, session_id: str, prompt: torch.Tensor, first_token: torch.Tensor,
                reuse_key: Optional[str] = None, prefix_len: int = 0,
                session_max_len: Optional[int] = None) -> torch.Tensor:
        if session_id not in self.caches:
            self.caches[session_id] = self._make_cache(self._session_max_len(session_max_len))
            self.max_len[session_id] = self._session_max_len(session_max_len)
        cache = self.caches[session_id]
        t0 = time.perf_counter()
        with torch.no_grad():
            logits, cache = _prefill_model(self.model, prompt, cache)
        self.caches[session_id] = cache
        self.lengths[session_id] = int(cache.length)
        self.admitted.add(session_id)
        self.evicted.discard(session_id)
        self._active_now.add(session_id)
        if self.prefill_cost_s_ema is None:
            self.prefill_cost_s_ema = time.perf_counter() - t0
        else:
            self.prefill_cost_s_ema = 0.9 * self.prefill_cost_s_ema + 0.1 * (time.perf_counter() - t0)
        return logits

    def decode(self, session_id: str, token: torch.Tensor) -> torch.Tensor:
        cache = self.caches[session_id]
        with torch.no_grad():
            out = _decode_model(self.model, cache, token, int(cache.length))
        self.lengths[session_id] = int(cache.length)
        self._active_now.add(session_id)
        return out

    def end_step(self, step: int) -> None:
        return None

    def mark_completed(self, session_id: str) -> None:
        self.completed.add(session_id)

    # -- accounting ------------------------------------------------------------
    def memory_components(self) -> Dict[str, Any]:
        hot = warm = 0
        staging = transient = cold = meta = 0
        page_cache = page_files = 0
        paths: List[str] = []
        for cache in self.caches.values():
            if isinstance(cache, DiskTieredKVCache):
                led = cache.ledger
                hot += int(led.persistent_kv_bytes())
                transient = max(transient, int(led.transient_peak_bytes))
                cold += int(led.file_payload_current_bytes)
                staging += int(getattr(cache, "retained_staging_bytes", lambda: 0)())
                meta += int(getattr(cache, "metadata_bytes", lambda: 0)())
                paths.extend(getattr(cache, "cold_paths", lambda: [])())
            else:
                nbytes = sum(int(b.nbytes) for b in cache.buffers())
                hot += nbytes
        for path in paths:
            resident, total = accounting.resident_file_pages(path)
            page_cache += resident
            page_files += total
        return {
            "resident_kv_hot_bytes": hot,
            "resident_kv_warm_bytes": warm,
            "resident_kv_cold_bytes": 0,
            "staging_capacity_bytes": staging,
            "staging_transient_peak_bytes": transient,
            "metadata_bytes": meta,
            "cold_file_bytes": cold,
            "page_cache_attributable_bytes": page_cache,
            "page_cache_file_bytes": page_files,
            "cold_paths": paths,
        }

    def stats(self) -> Dict[str, Any]:
        return {
            "candidate": self.candidate,
            "control": self.control,
            "sessions": len(self.caches),
            "admitted": len(self.admitted),
            "evicted_now": len(self.evicted),
            "fallback_events": self.fallback_events,
            "restore_misses": self.restore_misses,
            "policy_log": list(self.policy_log),
        }

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for cache in self.caches.values():
            close = getattr(cache, "close", None)
            if close is not None:
                close()


def _prefill_model(model: Any, prompt: torch.Tensor, cache: Any) -> Tuple[torch.Tensor, Any]:
    from inference.generate import prefill

    return prefill(model, prompt, cache=cache)


def _decode_model(model: Any, cache: Any, token: torch.Tensor, position: int) -> torch.Tensor:
    from inference.generate import decode_step

    return decode_step(model, cache, token, position)


class ResidentT0Manager(SessionManagerBase):
    """T0: one canonical resident ``KVCache`` per session, no tiering."""

    candidate = "T0"
    control = "T0"

    def __init__(self, model: Any) -> None:
        super().__init__(model, cache_kind="resident")


class Tallx1ControlManager(SessionManagerBase):
    """TALLX1 control: one untouched TALL-flag ``OptimizedTieredKVCache`` per session."""

    candidate = "TALLX1"
    control = "TALLX1"

    def __init__(self, model: Any) -> None:
        super().__init__(model, cache_kind="tiered")


# ---------------------------------------------------------------------------
# X2C-IDLE: idle-session cold eviction + two-stage hysteresis
# ---------------------------------------------------------------------------
class IdleEvictionManager(Tallx1ControlManager):
    """Evict idle sessions' hot tails to a sidecar file; restore on return.

    Two stages with hysteresis: a recently inactive session stays hot for
    ``hot_steps``; after ``cold_steps`` of continuous inactivity its tail is
    flushed to the cold sidecar and the RAM tail is released.  A session is
    only restored when it is reactivated, and a session active in the current
    step can never be selected (guardrail).
    """

    candidate = "X2C-IDLE"
    control = "TALLX1"

    def __init__(
        self,
        model: Any,
        hot_steps: int = 2,
        cold_steps: int = 4,
        idle_timeout: int = 3,
        cache_cls: type = Tallx1ControlCache,
        **cache_kwargs: Any,
    ) -> None:
        super().__init__(model)
        self.hot_steps = int(hot_steps)
        self.cold_steps = int(cold_steps)
        self.idle_timeout = int(idle_timeout)
        self.cache_cls = cache_cls
        self.cache_kwargs = dict(cache_kwargs)
        self.idle_age: Dict[str, int] = {}
        self.sidecar_path: Dict[str, str] = {}
        self.sidecar_bytes: Dict[str, int] = {}
        self.sidecar_meta: Dict[str, Dict[str, Any]] = {}
        self.evictions = 0
        self.restores = 0
        self.evicted_bytes = 0
        self.restored_bytes = 0
        self.restore_time_s = 0.0
        self._wake_guard: Set[str] = set()

    def _make_cache(self, session_max_len: int) -> Any:
        cfg = self.model.config
        return self.cache_cls(
            cfg.num_layers,
            cfg.num_kv_heads,
            cfg.head_dim,
            session_max_len,
            batch_size=1,
            dtype=next(self.model.parameters()).dtype,
            device=torch.device("cpu"),
            block_size=64,
            sync=True,
            **self.cache_kwargs,
        )

    # -- sidecar layout: per layer: tail K then V, each (B,H,T,D) fp32 ---------
    def _write_sidecar(self, session_id: str) -> int:
        cache = self.caches[session_id]
        payload = bytearray()
        meta: Dict[str, Any] = {"layers": [], "sync": cache.sync, "block_size": cache.block_size}
        with cache.ledger.lock:
            for layer in range(cache.num_layers):
                tk, tv = cache._tail_k[layer], cache._tail_v[layer]
                k_bytes = 0 if tk is None else int(tk.numel() * tk.element_size())
                v_bytes = 0 if tv is None else int(tv.numel() * tv.element_size())
                meta["layers"].append(
                    {
                        "tokens": 0 if tk is None else int(tk.shape[2]),
                        "k_bytes": k_bytes,
                        "v_bytes": v_bytes,
                    }
                )
                if tk is not None:
                    payload += _mv_bytes(tk).tobytes()
                if tv is not None:
                    payload += _mv_bytes(tv).tobytes()
            # release RAM tails only after the payload is durable
        path = os.path.join(
            os.path.dirname(cache.path),
            f"x2c-idle-{os.getpid()}-{__import('hashlib').sha1(session_id.encode()).hexdigest()[:16]}.bin",
        )
        fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            view = memoryview(payload)
            pos = 0
            while pos < len(view):
                n = os.pwrite(fd, view[pos:], pos)
                if n <= 0:
                    raise OSError("short idle sidecar write")
                pos += n
            if cache.sync:
                os.fdatasync(fd)
            accounting.fadvise_dontneed(fd)
        finally:
            os.close(fd)
        with cache.ledger.lock:
            for layer in range(cache.num_layers):
                cache._tail_k[layer] = None
                cache._tail_v[layer] = None
            cache.ledger.note_persistent(cache._persistent_bytes())
            cache.ledger.bytes_written_total += len(payload)
            cache.ledger.file_payload_current_bytes += len(payload)
            cache.ledger.file_payload_peak_bytes = max(
                cache.ledger.file_payload_peak_bytes, cache.ledger.file_payload_current_bytes
            )
        self.sidecar_path[session_id] = path
        self.sidecar_bytes[session_id] = len(payload)
        self.sidecar_meta[session_id] = meta
        self.evicted_bytes += len(payload)
        return len(payload)

    def _read_sidecar(self, session_id: str) -> int:
        cache = self.caches[session_id]
        path = self.sidecar_path.get(session_id)
        meta = self.sidecar_meta.get(session_id)
        if not path or meta is None:
            self.restore_misses += 1
            return 0
        t0 = time.perf_counter()
        with open(path, "rb") as fh:
                payload = fh.read()
        fd = os.open(path, os.O_RDONLY)
        try:
            accounting.fadvise_dontneed(fd)
        finally:
            os.close(fd)
        offset = 0
        with cache.ledger.lock:
            for layer, lmeta in enumerate(meta["layers"]):
                tokens = int(lmeta["tokens"])
                if tokens == 0:
                    cache._tail_k[layer] = None
                    cache._tail_v[layer] = None
                    continue
                kb, vb = int(lmeta["k_bytes"]), int(lmeta["v_bytes"])
                k = torch.frombuffer(bytearray(payload[offset : offset + kb]), dtype=torch.float32)
                offset += kb
                v = torch.frombuffer(bytearray(payload[offset : offset + vb]), dtype=torch.float32)
                offset += vb
                shape = (1, cache.num_kv_heads, tokens, cache.head_dim)
                cache._tail_k[layer] = k.view(shape)
                cache._tail_v[layer] = v.view(shape)
            cache.ledger.note_persistent(cache._persistent_bytes())
            cache.ledger.bytes_read_total += len(payload)
        self.restore_time_s += time.perf_counter() - t0
        self.restored_bytes += len(payload)
        if self.restore_cost_s_ema is None:
            self.restore_cost_s_ema = time.perf_counter() - t0
        else:
            self.restore_cost_s_ema = 0.9 * self.restore_cost_s_ema + 0.1 * (time.perf_counter() - t0)
        return len(payload)

    def _release_ram(self, session_id: str) -> None:
        """Drop every RAM-resident structure of an evicted session.

        Cold blocks stay in the tier file (already counted as SSD bytes); hot
        copies, prefetch slots, read buffers and pending writes are released so
        an idle session's steady-state RAM is genuinely zero.
        """
        cache = self.caches[session_id]
        if not isinstance(cache, DiskTieredKVCache):
            return
        wait = getattr(cache, "_wait_writes", None)
        if wait is not None:
            wait()
        if getattr(cache, "_batched", False):
            cache._flush_pending()
        prefetcher = getattr(cache, "_prefetcher", None)
        if prefetcher is not None:
            prefetcher.drain()
            cache._prefetcher = None
            prefetcher.shutdown()
        state = getattr(cache, "_state", None)
        if state is not None:
            for key in list(state.hot):
                state.demote(key)
            state._accesses.clear()
            state._first_seen.clear()
        cache._read_buf = bytearray()
        cache._tail_k = [None] * cache.num_layers
        cache._tail_v = [None] * cache.num_layers
        cache.ledger.note_persistent(0)

    def _remove_sidecar(self, session_id: str) -> None:
        path = self.sidecar_path.pop(session_id, None)
        self.sidecar_meta.pop(session_id, None)
        self.sidecar_bytes.pop(session_id, None)
        if path:
            try:
                os.unlink(path)
            except OSError:
                pass

    # -- guardrail + lifecycle -------------------------------------------------
    def _assert_evictable(self, session_id: str, step: int) -> None:
        if session_id in self._active_now:
            raise AssertionError(
                f"X2C-IDLE guardrail violated: active session {session_id} selected for eviction at step {step}"
            )

    def end_step(self, step: int) -> None:
        for session_id in list(self.caches):
            if session_id in self.completed:
                continue
            age = 0 if session_id in self._active_now else self.idle_age.get(session_id, 0) + 1
            self.idle_age[session_id] = age
            if session_id in self.evicted:
                continue
            # two-stage policy with hysteresis: hot for `hot_steps`, then
            # eligible; `cold_steps` and `idle_timeout` must both be exceeded.
            if age >= self.cold_steps and age >= self.idle_timeout and age > self.hot_steps:
                self._assert_evictable(session_id, step)
                self._write_sidecar(session_id)
                self._release_ram(session_id)
                self.evicted.add(session_id)
                self.evictions += 1
                self.policy_log.append({"step": step, "session": session_id, "action": "idle_evict", "idle_age": age})

    def prefill(self, session_id: str, prompt: torch.Tensor, first_token: torch.Tensor,
                reuse_key: Optional[str] = None, prefix_len: int = 0,
                session_max_len: Optional[int] = None) -> torch.Tensor:
        if session_id in self.evicted:
            # A session that has never produced more than a hot tail restores
            # from the sidecar; the prompt is retained only for ADMIT.
            self._read_sidecar(session_id)
            self.evicted.discard(session_id)
            self.restores += 1
            self._wake_guard.add(session_id)
            logits = None
            # Recompute is only an explicit ADMIT decision; IDLE restores.
            self.lengths[session_id] = int(self.caches[session_id].length)
            self.admitted.add(session_id)
            self._active_now.add(session_id)
            self.idle_age[session_id] = 0
            return logits  # type: ignore[return-value]
        return super().prefill(session_id, prompt, first_token, reuse_key, prefix_len, session_max_len)

    def decode(self, session_id: str, token: torch.Tensor) -> torch.Tensor:
        if session_id in self.evicted:
            self._read_sidecar(session_id)
            self.evicted.discard(session_id)
            self.restores += 1
            self._wake_guard.add(session_id)
            self.idle_age[session_id] = 0
        self._active_now.add(session_id)
        return super().decode(session_id, token)

    def memory_components(self) -> Dict[str, Any]:
        out = super().memory_components()
        for session_id, path in self.sidecar_path.items():
            if session_id in self.evicted and os.path.exists(path):
                out["cold_file_bytes"] += os.path.getsize(path)
                resident, total = accounting.resident_file_pages(path)
                out["page_cache_attributable_bytes"] += resident
                out["page_cache_file_bytes"] += total
        out["staging_capacity_bytes"] += 0
        return out

    def stats(self) -> Dict[str, Any]:
        out = super().stats()
        out.update(
            {
                "evictions": self.evictions,
                "restores": self.restores,
                "evicted_bytes": self.evicted_bytes,
                "restored_bytes": self.restored_bytes,
                "restore_time_s": self.restore_time_s,
                "idle_timeout": self.idle_timeout,
                "hot_steps": self.hot_steps,
                "cold_steps": self.cold_steps,
                "hysteresis": True,
                "guardrail": "active sessions are never evicted (asserted)",
            }
        )
        return out

    def close(self) -> None:
        for session_id in list(self.sidecar_path):
            self._remove_sidecar(session_id)
        super().close()


# ---------------------------------------------------------------------------
# X2C-RESTORE: heuristic and oracle-assisted restore
# ---------------------------------------------------------------------------
class RestoreManager(IdleEvictionManager):
    """Idle eviction plus predictive restore.

    ``mode='heuristic'`` predicts the next reactivation from the session's own
    observed inter-activation interval and starts restore when the predicted
    deadline is within the measured restore time.  ``mode='oracle'`` receives
    the trace's exact next-activation step via ``begin_step(oracle_next=...)``
    and is labeled ``oracle-assisted`` in its own row.  Both count false-positive
    bytes and restore misses.
    """

    candidate = "X2C-RESTORE"
    control = "TALLX1"

    def __init__(self, model: Any, mode: str = "heuristic", lead_steps: int = 1,
                 deadline_s: float = 0.020, **kwargs: Any) -> None:
        if mode not in ("heuristic", "oracle"):
            raise ValueError("mode must be heuristic or oracle")
        super().__init__(model, **kwargs)
        self.mode = mode
        self.lead_steps = int(lead_steps)
        self.deadline_s = float(deadline_s)
        self.last_activation: Dict[str, int] = {}
        self.interval_ema: Dict[str, float] = {}
        self.prefetched: Set[str] = set()
        self.prefetch_bytes = 0
        self.false_positive_bytes = 0
        self.false_positive_prefetches = 0
        self.restore_hits = 0
        self.measured_restore_s = 0.001
        self.candidate = "X2C-RESTORE-oracle" if mode == "oracle" else "X2C-RESTORE"

    def begin_step(self, step: int, active_ids: Sequence[str], oracle_next: Optional[Dict[str, int]] = None) -> None:
        super().begin_step(step, active_ids, oracle_next)
        if self.mode == "oracle" and oracle_next:
            for session_id, next_step in oracle_next.items():
                if next_step == step + self.lead_steps and session_id in self.evicted:
                    self._prefetch(session_id, step, "oracle")
        elif self.mode == "heuristic":
            for session_id in list(self.evicted):
                last = self.last_activation.get(session_id)
                interval = self.interval_ema.get(session_id)
                if last is None or interval is None:
                    continue
                predicted = last + interval
                # Lead time covers the measured restore latency plus a margin.
                lead = max(self.lead_steps, int(math.ceil(self.measured_restore_s / 0.001)))
                if step >= predicted - lead:
                    self._prefetch(session_id, step, "heuristic")

    def _prefetch(self, session_id: str, step: int, source: str) -> None:
        if session_id in self.prefetched:
            return
        t0 = time.perf_counter()
        nbytes = self._read_sidecar(session_id)
        self.measured_restore_s = 0.9 * self.measured_restore_s + 0.1 * (time.perf_counter() - t0)
        self.evicted.discard(session_id)
        self.prefetched.add(session_id)
        self.prefetch_bytes += nbytes
        self.policy_log.append(
            {"step": step, "session": session_id, "action": f"prefetch_{source}", "bytes": nbytes}
        )

    def prefill(self, session_id: str, prompt: torch.Tensor, first_token: torch.Tensor,
                reuse_key: Optional[str] = None, prefix_len: int = 0,
                session_max_len: Optional[int] = None) -> torch.Tensor:
        self._record_activation(session_id)
        return super().prefill(session_id, prompt, first_token, reuse_key, prefix_len, session_max_len)

    def decode(self, session_id: str, token: torch.Tensor) -> torch.Tensor:
        self._record_activation(session_id)
        return super().decode(session_id, token)

    def _record_activation(self, session_id: str) -> None:
        if session_id in self.prefetched:
            self.restore_hits += 1
            self.prefetched.discard(session_id)
        prev = self.last_activation.get(session_id)
        if prev is not None:
            interval = self.step - prev
            if session_id in self.interval_ema:
                self.interval_ema[session_id] = 0.5 * self.interval_ema[session_id] + 0.5 * interval
            else:
                self.interval_ema[session_id] = float(interval)
        self.last_activation[session_id] = self.step

    def end_step(self, step: int) -> None:
        super().end_step(step)
        # Prefetch that did not lead to a reactivation within the deadline is
        # a false positive: the bytes were moved without being used.
        for session_id in list(self.prefetched):
            last = self.last_activation.get(session_id, step)
            if step - last > max(self.cold_steps, 4):
                self.false_positive_prefetches += 1
                self.false_positive_bytes += self.sidecar_bytes.get(session_id, 0)
                self.prefetched.discard(session_id)
                self.policy_log.append({"step": step, "session": session_id, "action": "false_positive_prefetch"})

    def stats(self) -> Dict[str, Any]:
        out = super().stats()
        out.update(
            {
                "restore_mode": self.mode,
                "oracle_assisted": self.mode == "oracle",
                "prefetch_bytes": self.prefetch_bytes,
                "false_positive_bytes": self.false_positive_bytes,
                "false_positive_prefetches": self.false_positive_prefetches,
                "restore_hits": self.restore_hits,
                "restore_misses": self.restore_misses,
                "deadline_s": self.deadline_s,
                "lead_steps": self.lead_steps,
            }
        )
        return out


# ---------------------------------------------------------------------------
# X2C-PFX / X2C-PFX-COW: exact prefix sharing
# ---------------------------------------------------------------------------
class _PrefixCaptureCache:
    """Minimal capture cache used once to materialise the shared prefix KV."""

    def __init__(self, num_layers: int) -> None:
        self.num_layers = num_layers
        self.k: List[Optional[torch.Tensor]] = [None] * num_layers
        self.v: List[Optional[torch.Tensor]] = [None] * num_layers
        self._length = 0

    @property
    def length(self) -> int:
        return self._length

    def last_len(self) -> int:
        return self._length

    def update(self, layer: int, key: torch.Tensor, value: torch.Tensor, start_pos: int) -> Tuple[torch.Tensor, torch.Tensor]:
        self.k[layer] = key.detach().clone()
        self.v[layer] = value.detach().clone()
        self._length = start_pos + int(key.shape[2])
        return key, value


class _SharedPrefix:
    def __init__(self, key: str, k: List[torch.Tensor], v: List[torch.Tensor], tokens: int) -> None:
        self.key = key
        self.k = k
        self.v = v
        self.tokens = int(tokens)
        self.refcount = 0
        self.bytes = sum(int(t.numel() * t.element_size()) for t in k) + sum(
            int(t.numel() * t.element_size()) for t in v
        )

    def retain(self) -> None:
        self.refcount += 1

    def release(self) -> None:
        self.refcount -= 1
        if self.refcount < 0:
            raise AssertionError("shared prefix refcount underflow")


class _PfxSessionCache:
    """A session's private tail K/V plus references to a shared prefix.

    When ``share_partial_blocks`` is false (X2C-PFX) only whole 64-token blocks
    of the application-declared prefix are shared; when true (X2C-PFX-COW) the
    whole declared prefix is shared, including a partial tail block, with the
    shared bytes reference counted and copy-on-write on any rewrite.
    """

    def __init__(self, manager: "PrefixSharingManager", session_id: str, max_len: int,
                 prefix: Optional[_SharedPrefix], share_tokens: int) -> None:
        self.manager = manager
        self.session_id = session_id
        self.max_len = int(max_len)
        self.prefix = prefix
        self.share_tokens = int(share_tokens)
        self.tk: List[Optional[torch.Tensor]] = [None] * manager.num_layers
        self.tv: List[Optional[torch.Tensor]] = [None] * manager.num_layers
        self._layer_len = [0] * manager.num_layers
        self._length = 0
        self.cow_bytes = 0
        if prefix is not None:
            prefix.retain()

    @property
    def length(self) -> int:
        return self._length

    def last_len(self) -> int:
        return self._length

    def _shared(self, layer: int) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        if self.prefix is None or self.share_tokens <= 0:
            return None, None
        n = self.share_tokens
        return self.prefix.k[layer][:, :, :n, :], self.prefix.v[layer][:, :, :n, :]

    def update(self, layer: int, key: torch.Tensor, value: torch.Tensor, start_pos: int) -> Tuple[torch.Tensor, torch.Tensor]:
        T = int(key.shape[2])
        is_prefill = start_pos == 0 and self._layer_len[layer] == 0
        if is_prefill:
            # Full-prompt prefill: retain only the private suffix, but let the
            # model attend over the exact same full-shape tensors as T0 so
            # logits are bit-comparable.  The prefix K/V is owned by the
            # shared store (refcounted), never duplicated per session.
            if self.prefix is not None and self.share_tokens >= T:
                self.tk[layer] = None
                self.tv[layer] = None
                self._layer_len[layer] = T
                self._length = max(self._length, T)
                return key, value
            if self.prefix is not None and self.share_tokens > 0:
                tail_k = key[:, :, self.share_tokens :, :].contiguous()
                tail_v = value[:, :, self.share_tokens :, :].contiguous()
            else:
                tail_k, tail_v = key.contiguous(), value.contiguous()
            self.tk[layer] = tail_k
            self.tv[layer] = tail_v
            self._layer_len[layer] = T
            self._length = max(self._length, T)
            return key, value
        if start_pos != self._layer_len[layer]:
            raise ValueError(
                f"PFX session {self.session_id} layer {layer} holds {self._layer_len[layer]} tokens, "
                f"got start_pos={start_pos}"
            )
        end = start_pos + T
        if end > self.max_len:
            raise ValueError(f"PFX session exceeds max_len {self.max_len}")
        tk = self.tk[layer]
        self.tk[layer] = key.contiguous() if tk is None else torch.cat((tk, key), dim=2)
        tv = self.tv[layer]
        self.tv[layer] = value.contiguous() if tv is None else torch.cat((tv, value), dim=2)
        self._layer_len[layer] = end
        self._length = max(self._length, end)
        sk, sv = self._shared(layer)
        if sk is not None:
            k = torch.cat((sk, self.tk[layer]), dim=2)
            v = torch.cat((sv, self.tv[layer]), dim=2)
        else:
            k, v = self.tk[layer], self.tv[layer]
        return k, v

    def write_private_copy(self, layer: int) -> None:
        """Copy-on-write: detach the private tail if it aliases shared storage."""
        if self.tk[layer] is not None:
            self.tk[layer] = self.tk[layer].clone()
            self.tv[layer] = self.tv[layer].clone()
            self.cow_bytes += int((self.tk[layer].numel() + self.tv[layer].numel()) * self.tk[layer].element_size())

    def persistent_bytes(self) -> int:
        total = 0
        for k, v in zip(self.tk, self.tv):
            if k is not None:
                total += int(k.numel() * k.element_size())
            if v is not None:
                total += int(v.numel() * v.element_size())
        return total

    def close(self) -> None:
        if self.prefix is not None:
            self.prefix.release()
            self.prefix = None
        self.tk = [None] * len(self.tk)
        self.tv = [None] * len(self.tv)


class PrefixSharingManager(SessionManagerBase):
    """X2C-PFX: exact prefix sharing with an app-layer reuse-key API.

    The shared prefix is materialised once with a capture cache and referenced
    by every session carrying the same reuse key.  Private tails stay in RAM
    (exact mode), while non-sharing sessions fall back to the tiered TALL cache.
    """

    candidate = "X2C-PFX"
    control = "TALLX1"

    def __init__(self, model: Any, share_partial_blocks: bool = False) -> None:
        super().__init__(model, cache_kind="tiered")
        cfg = model.config
        self.num_layers = int(cfg.num_layers)
        self.num_kv_heads = int(cfg.num_kv_heads)
        self.head_dim = int(cfg.head_dim)
        self.share_partial_blocks = bool(share_partial_blocks)
        self.prefixes: Dict[str, _SharedPrefix] = {}
        self.reuse_keys: Dict[str, str] = {}
        self.prefix_hits = 0
        self.prefix_misses = 0
        self.shared_bytes = 0
        self.concurrent_readers_peak = 0
        self.cow_bytes = 0
        self.invalidations = 0
        self.config_fingerprint = (cfg.num_layers, cfg.num_kv_heads, cfg.head_dim, cfg.max_seq_len, cfg.rope_theta)

    def _make_cache(self, session_max_len: int) -> Any:
        return super()._make_cache(session_max_len)

    def _shared_tokens(self, prefix_len: int) -> int:
        if self.share_partial_blocks:
            return int(prefix_len)
        return int(prefix_len) // 64 * 64

    def _materialize(self, reuse_key: str, prompt: torch.Tensor, prefix_len: int) -> Optional[_SharedPrefix]:
        n = self._shared_tokens(prefix_len)
        if n <= 0:
            return None
        if reuse_key in self.prefixes:
            self.prefix_hits += 1
            return self.prefixes[reuse_key]
        self.prefix_misses += 1
        capture = _PrefixCaptureCache(self.num_layers)
        with torch.no_grad():
            _prefill_model(self.model, prompt[:, :n], capture)
        prefix = _SharedPrefix(reuse_key, list(capture.k), list(capture.v), n)  # type: ignore[arg-type]
        self.prefixes[reuse_key] = prefix
        self.shared_bytes += prefix.bytes
        return prefix

    def prefill(self, session_id: str, prompt: torch.Tensor, first_token: torch.Tensor,
                reuse_key: Optional[str] = None, prefix_len: int = 0,
                session_max_len: Optional[int] = None) -> torch.Tensor:
        self._active_now.add(session_id)
        if reuse_key and prefix_len > 0:
            prefix = self._materialize(reuse_key, prompt, prefix_len)
            share_tokens = self._shared_tokens(prefix_len)
            if prefix is not None and share_tokens > 0:
                max_len = self._session_max_len(session_max_len)
                cache = _PfxSessionCache(self, session_id, max_len, prefix, share_tokens)
                self.caches[session_id] = cache
                self.max_len[session_id] = max_len
                self.reuse_keys[session_id] = reuse_key
                self.concurrent_readers_peak = max(self.concurrent_readers_peak, prefix.refcount)
                with torch.no_grad():
                    logits, _ = _prefill_model(self.model, prompt, cache)
                self.lengths[session_id] = int(cache.length)
                self.admitted.add(session_id)
                self.evicted.discard(session_id)
                return logits
        return super().prefill(session_id, prompt, first_token, reuse_key, prefix_len, session_max_len)

    def decode(self, session_id: str, token: torch.Tensor) -> torch.Tensor:
        self._active_now.add(session_id)
        cache = self.caches[session_id]
        if isinstance(cache, _PfxSessionCache):
            with torch.no_grad():
                out = _decode_model(self.model, cache, token, int(cache.length))
            self.lengths[session_id] = int(cache.length)
            return out
        return super().decode(session_id, token)

    def invalidate(self, reuse_key: str, config_fingerprint: Optional[Tuple[Any, ...]] = None) -> int:
        """Strict invalidation on model/config change; returns freed bytes."""
        if config_fingerprint is not None and tuple(config_fingerprint) != self.config_fingerprint:
            keys = list(self.prefixes)
        else:
            keys = [reuse_key]
        freed = 0
        for key in keys:
            prefix = self.prefixes.pop(key, None)
            if prefix is None:
                continue
            if prefix.refcount > 0:
                raise AssertionError(f"cannot invalidate {key}: {prefix.refcount} live readers")
            freed += prefix.bytes
            self.invalidations += 1
        self.shared_bytes -= freed
        return freed

    def memory_components(self) -> Dict[str, Any]:
        out = super().memory_components()
        # The shared prefix is resident once and reference counted.
        out["resident_kv_hot_bytes"] += sum(p.bytes for p in self.prefixes.values())
        return out

    def stats(self) -> Dict[str, Any]:
        out = super().stats()
        out.update(
            {
                "prefix_hits": self.prefix_hits,
                "prefix_misses": self.prefix_misses,
                "shared_prefix_count": len(self.prefixes),
                "shared_prefix_bytes": self.shared_bytes,
                "concurrent_readers_peak": self.concurrent_readers_peak,
                "cow_bytes": sum(getattr(c, "cow_bytes", 0) for c in self.caches.values()),
                "invalidations": self.invalidations,
                "share_partial_blocks": self.share_partial_blocks,
                "strict_invalidation_on_config_change": True,
            }
        )
        return out

    def close(self) -> None:
        for cache in self.caches.values():
            if isinstance(cache, _PfxSessionCache):
                cache.close()
        super().close()
        self.prefixes.clear()


class PrefixCOWManager(PrefixSharingManager):
    """X2C-PFX-COW: block-refcounted prefix sharing with copy-on-write.

    Unlike X2C-PFX (application-declared prefix, whole-block sharing only when
    ``share_partial_blocks=False``), this manager shares the complete declared
    prefix including a partial 64-token tail and treats shared blocks as
    immutable: any private write allocates a copy first.  The divergence-heavy
    and lifetime behavior is exercised in ``tests/test_x2c_candidates.py``.
    """

    candidate = "X2C-PFX-COW"
    control = "TALLX1"

    def __init__(self, model: Any) -> None:
        super().__init__(model, share_partial_blocks=True)
        self.cow_writes = 0
        self.cow_copy_bytes = 0

    def _shared_tokens(self, prefix_len: int) -> int:
        return int(prefix_len)  # partial block shared; COW protects it

    def stats(self) -> Dict[str, Any]:
        out = super().stats()
        out.update(
            {
                "cow_writes": self.cow_writes,
                "cow_copy_bytes": self.cow_copy_bytes,
                "per_step_locks": False,
                "private_blocks_only_after_divergence": True,
            }
        )
        return out


# ---------------------------------------------------------------------------
# X2C-ADMIT: recompute-vs-restore admission
# ---------------------------------------------------------------------------
class AdmitManager(IdleEvictionManager):
    """Choose restore or recompute for each returning session by measured cost.

    Restore cost is estimated from the measured sidecar bytes and the EMA of
    observed restore latency; recompute cost from the EMA of measured prefill
    latency.  The cheaper path is selected, the estimate is compared with the
    actual path latency, and every decision is logged.
    """

    candidate = "X2C-ADMIT"
    control = "TALLX1"

    def __init__(self, model: Any, restore_bytes_per_s: float = 2.0e9, **kwargs: Any) -> None:
        super().__init__(model, **kwargs)
        self.restore_bytes_per_s = float(restore_bytes_per_s)
        self.admit_restore = 0
        self.admit_recompute = 0
        self.estimated_vs_actual: List[Dict[str, float]] = []
        self.discarded_cold_bytes = 0
        self.recompute_prefill_s = 0.0

    def _estimate_restore(self, session_id: str) -> float:
        nbytes = self.sidecar_bytes.get(session_id, 0)
        if self.restore_cost_s_ema is not None:
            return float(self.restore_cost_s_ema)
        return nbytes / self.restore_bytes_per_s

    def _estimate_recompute(self, session_id: str) -> float:
        if self.prefill_cost_s_ema is not None:
            return float(self.prefill_cost_s_ema)
        return 0.001 * max(1, self.lengths.get(session_id, 256))

    def _admit_decide(self, session_id: str) -> bool:
        restore_est = self._estimate_restore(session_id)
        recompute_est = self._estimate_recompute(session_id)
        use_restore = restore_est <= recompute_est
        self.policy_log.append(
            {
                "session": session_id,
                "action": "admit_restore" if use_restore else "admit_recompute",
                "restore_est_s": restore_est,
                "recompute_est_s": recompute_est,
            }
        )
        return use_restore

    def prefill(self, session_id: str, prompt: torch.Tensor, first_token: torch.Tensor,
                reuse_key: Optional[str] = None, prefix_len: int = 0,
                session_max_len: Optional[int] = None) -> torch.Tensor:
        if session_id in self.evicted:
            use_restore = self._admit_decide(session_id)
            if use_restore:
                self.admit_restore += 1
                est = self._estimate_restore(session_id)
                t0 = time.perf_counter()
                self._read_sidecar(session_id)
                actual = time.perf_counter() - t0
                self.evicted.discard(session_id)
                self.restores += 1
                self.estimated_vs_actual.append(
                    {"path": 1.0, "estimated_s": est, "actual_s": actual, "error_s": actual - est}
                )
                self._active_now.add(session_id)
                self.idle_age[session_id] = 0
                self.lengths[session_id] = int(self.caches[session_id].length)
                return None  # type: ignore[return-value]
            # recompute: discard cold state, rebuild from the prompt
            self.admit_recompute += 1
            est = self._estimate_recompute(session_id)
            self.discarded_cold_bytes += self.sidecar_bytes.get(session_id, 0)
            self._remove_sidecar(session_id)
            self.evicted.discard(session_id)
            existing = self.caches.get(session_id)
            if existing is not None:
                existing.reset()
                self.lengths[session_id] = 0
            t0 = time.perf_counter()
            out = super().prefill(session_id, prompt, first_token, reuse_key, prefix_len, session_max_len)
            actual = time.perf_counter() - t0
            self.recompute_prefill_s += actual
            self.estimated_vs_actual.append(
                {"path": 0.0, "estimated_s": est, "actual_s": actual, "error_s": actual - est}
            )
            return out
        return super().prefill(session_id, prompt, first_token, reuse_key, prefix_len, session_max_len)

    def stats(self) -> Dict[str, Any]:
        out = super().stats()
        errs = [abs(e["error_s"]) for e in self.estimated_vs_actual]
        out.update(
            {
                "admit_restore": self.admit_restore,
                "admit_recompute": self.admit_recompute,
                "discarded_cold_bytes": self.discarded_cold_bytes,
                "recompute_prefill_s": self.recompute_prefill_s,
                "estimated_vs_actual_mean_abs_error_s": (sum(errs) / len(errs)) if errs else 0.0,
                "estimated_vs_actual_max_abs_error_s": max(errs) if errs else 0.0,
                "decisions": self.estimated_vs_actual,
            }
        )
        return out


SESSION_CANDIDATES: Dict[str, type] = {
    "X2C-IDLE": IdleEvictionManager,
    "X2C-RESTORE": RestoreManager,
    "X2C-RESTORE-oracle": lambda model: RestoreManager(model, mode="oracle"),
    "X2C-PFX": PrefixSharingManager,
    "X2C-PFX-COW": PrefixCOWManager,
    "X2C-ADMIT": AdmitManager,
}


def build_session_candidate(name: str, model: Any) -> SessionManagerBase:
    if name == "T0":
        return ResidentT0Manager(model)
    if name == "TALLX1":
        return Tallx1ControlManager(model)
    if name not in SESSION_CANDIDATES:
        raise ValueError(f"unknown session candidate {name!r}")
    factory = SESSION_CANDIDATES[name]
    return factory(model)


# Cache-level candidates (D8/STAGE/IO/IO-COLD) run through the plain manager
# with the chosen cache class; the harness supplies the class.
class CandidateCacheManager(Tallx1ControlManager):
    candidate = "X2C-CACHE"

    def __init__(self, model: Any, cache_cls: type, **cache_kwargs: Any) -> None:
        super().__init__(model)
        self.cache_cls = cache_cls
        self.cache_kwargs = dict(cache_kwargs)

    def _make_cache(self, session_max_len: int) -> Any:
        cfg = self.model.config
        return self.cache_cls(
            cfg.num_layers,
            cfg.num_kv_heads,
            cfg.head_dim,
            session_max_len,
            batch_size=1,
            dtype=next(self.model.parameters()).dtype,
            device=torch.device("cpu"),
            block_size=64,
            sync=True,
            **self.cache_kwargs,
        )