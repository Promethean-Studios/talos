"""TALLX2 (PFX-COW): exact, in-memory prefix storage for Talos inference.

One pool per fixed eval model, serialized calls, batch size one. Torch is only
needed for inference, not for the block ownership and admission logic.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from torch import Tensor
    from model import KVCache, TalosGPT

__all__ = ["Tallx2Pool", "Tallx2KVCache"]


def _positive(value: int) -> bool:
    return type(value) is int and value > 0


@dataclass(eq=False)
class _Block:
    # Shape: [K/V, layers, batch, KV heads, capacity, head dim]. Only the
    # final, single-owner, unsealed block may accept writes beyond `used`.
    data: Any
    used: int
    capacity: int
    digest: bytes | None = None
    sealed: bool = False
    refs: int = 1


class _Store:
    """Strong references until explicit release; no free-list of stale tensors."""

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self.index: dict[bytes, _Block] = {}
        self.live: set[_Block] = set()
        self.shared = self.freed = self.hits = 0

    def reserve(self, count: int) -> None:
        if self.shared + count > self.limit:
            raise MemoryError("max_shared_blocks exceeded; release sessions or raise the limit")

    def add(self, block: _Block) -> None:
        if block.digest is not None:
            self.reserve(1)
            block.sealed = True
            self.index[block.digest] = block
            self.shared += 1
        self.live.add(block)

    def acquire(self, block: _Block) -> None:
        block.refs += 1
        self.hits += 1

    def fork(self, blocks: list[_Block]) -> list[_Block]:
        # Reserve before changing any ownership. Even a partially filled tail
        # is now read-only; neither branch needs to copy its existing tokens.
        self.reserve(sum(not b.sealed for b in blocks))
        child = blocks.copy()
        for block in child:
            if not block.sealed:
                block.sealed = True
                self.shared += 1
            block.refs += 1
        return child

    def release(self, blocks: list[_Block]) -> None:
        for block in blocks:
            block.refs -= 1
            if not block.refs:
                if block.digest is not None:
                    del self.index[block.digest]
                self.shared -= int(block.sealed)
                self.live.remove(block)
                self.freed += 1
        blocks.clear()


class Tallx2Pool:
    """Create exact cache sessions with :meth:`prefill`; release each after use.

    ``prefix_len`` specifies how many leading tokens to key (0 = resident).
    The index uses a cumulative SHA-256 of token IDs. A hit also requires
    byte-identical projected KV: a hash alone cannot authorize a substitution.
    """

    def __init__(self, model: TalosGPT, *, block_size: int = 64, prefix_len: int = 0,
                 max_shared_blocks: int = 1024, exact: bool = True) -> None:
        if exact is not True:
            raise ValueError("TALLX2 supports exact mode only")
        if not _positive(block_size) or not _positive(max_shared_blocks):
            raise ValueError("block_size and max_shared_blocks must be positive integers")
        self.model = model
        self.max_seq_len = model.config.max_seq_len
        if type(prefix_len) is not int or not 0 <= prefix_len <= self.max_seq_len:
            raise ValueError("prefix_len outside model context")
        self.block_size = block_size
        self.prefix_len = prefix_len
        self._store = _Store(max_shared_blocks)
        self._sessions: set[Tallx2KVCache] = set()
        self._transient = self._unkeyed = self._mismatches = 0

    def prefill(self, prompt: Tensor, *, prefix_len: int | None = None) -> tuple[Tensor, Tallx2KVCache]:
        """Return full prompt logits and a cache accepted by inference.decode_step."""
        import torch
        from inference import prefill

        if self.model.training:
            raise ValueError("call model.eval() before inference")
        if prompt.ndim != 2 or prompt.size(0) != 1 or not 0 < prompt.size(1) <= self.max_seq_len:
            raise ValueError("expected one nonempty prompt within model context")
        n = self.prefix_len if prefix_len is None else prefix_len
        if type(n) is not int or not 0 <= n <= prompt.size(1):
            raise ValueError("prefix_len must fit the prompt")
        # Preserve the resident computation shape and every logit, including at
        # unaligned boundaries. Sharing saves retained KV, not prefill FLOPs.
        with torch.no_grad():
            logits, resident = prefill(self.model, prompt)
        session = Tallx2KVCache(self, resident.length)
        if n == 0:
            self._unkeyed += 1
            session._resident = resident
        else:
            self._transient = max(self._transient, _resident_bytes(resident))
            try:
                self._pack(session._blocks, resident, prompt, n)
            except BaseException:
                self._store.release(session._blocks)
                raise
        self._sessions.add(session)
        return logits, session

    def _pack(self, blocks: list[_Block], resident: KVCache, prompt: Tensor, n: int) -> None:
        import torch

        tokens = prompt[0, :n].detach().to(device="cpu", dtype=torch.int64).numpy().tobytes()
        hasher = hashlib.sha256()
        start = 0
        while start < resident.length:
            keyed = start < n
            stop = min(start + self.block_size, n if keyed else resident.length)
            used = stop - start
            pair = (resident.k_cache[..., start:stop, :], resident.v_cache[..., start:stop, :])
            digest = None
            if keyed:
                hasher.update(tokens[8 * start:8 * stop])
                digest = hasher.digest()
                existing = self._store.index.get(digest)
                if existing is not None:
                    if all(torch.equal(src.view(torch.uint8), dst.view(torch.uint8))
                           for src, dst in zip(pair, existing.data)):
                        self._store.acquire(existing)
                        blocks.append(existing)
                        start = stop
                        continue
                    # Different numerical results (e.g. different prompt shapes)
                    # stay private; never replace another session's index entry.
                    self._mismatches += 1
                    digest = None
            block = _Block(torch.stack(pair), used, used, digest)
            self._store.add(block)
            blocks.append(block)
            start = stop

    def stats(self) -> dict[str, int]:
        """Snapshot actual allocations. Freed is cumulative, not a reusable pool."""
        store = self._store
        residents = [s._resident for s in self._sessions if s._resident is not None]
        return dict(
            sessions=len(self._sessions), resident_sessions=len(residents),
            unkeyed_resident=self._unkeyed, live_blocks=len(store.live),
            shared_blocks=store.shared, multi_owner_blocks=sum(b.refs > 1 for b in store.live),
            private_blocks=len(store.live) - store.shared, freed_blocks=store.freed,
            references=sum(b.refs for b in store.live), block_hits=store.hits,
            kv_mismatches=self._mismatches, block_size=self.block_size,
            max_shared_blocks=store.limit, max_seq_len=self.max_seq_len,
            allocated_tokens=sum(b.capacity for b in store.live),
            kv_bytes=sum(b.data.untyped_storage().nbytes() for b in store.live)
                     + sum(_resident_bytes(r) for r in residents),
            transient_peak_bytes=self._transient,
        )


def _resident_bytes(cache: KVCache) -> int:
    return sum(t.untyped_storage().nbytes() for t in cache.buffers())


class Tallx2KVCache:
    """One request. Obtain from Tallx2Pool.prefill() or fork(), not directly."""

    def __init__(self, pool: Tallx2Pool, length: int) -> None:
        self._pool = pool
        self._length = length
        self._next_layer = 0
        self._blocks: list[_Block] = []
        self._resident: KVCache | None = None

    @property
    def length(self) -> int:
        if self not in self._pool._sessions:
            raise RuntimeError("session released")
        return self._length

    def last_len(self) -> int:
        return self.length

    @property
    def is_resident(self) -> bool:
        return self._resident is not None

    def fork(self) -> Tallx2KVCache:
        """Seal this keyed history and return an independently writable branch."""
        if self.is_resident or self._next_layer:
            raise ValueError("fork requires a keyed session between decode steps")
        child = Tallx2KVCache(self._pool, self.length)
        child._blocks = self._pool._store.fork(self._blocks)
        self._pool._sessions.add(child)
        return child

    def release_session(self) -> None:
        """Drop all ownership, including resident storage; safe to call twice."""
        self._pool._sessions.discard(self)
        self._pool._store.release(self._blocks)
        self._resident = None

    def update(self, layer: int, key: Tensor, value: Tensor, start_pos: int) -> tuple[Tensor, Tensor]:
        """Append one decode token in layer order; never expose a shared view."""
        import torch

        pool = self._pool
        cfg = pool.model.config
        if start_pos != self.length or start_pos >= pool.max_seq_len or layer != self._next_layer:
            raise ValueError("expected contiguous decode within context, in layer order")
        if key.shape != (1, cfg.num_kv_heads, 1, cfg.head_dim) or value.shape != key.shape:
            raise ValueError("expected one token with the model's KV dimensions")
        if self._resident is not None:
            result = self._resident.update(layer, key, value, start_pos)
        else:
            tail = self._blocks[-1]
            if layer == 0 and (tail.sealed or tail.used == tail.capacity):
                capacity = min(pool.block_size, pool.max_seq_len - start_pos)
                data = tail.data.new_empty((*tail.data.shape[:-2], capacity, cfg.head_dim))
                tail = _Block(data, 0, capacity)
                pool._store.add(tail)
                self._blocks.append(tail)
            if layer == 0:
                tail.used += 1
            for i, src in enumerate((key, value)):
                tail.data[i, layer, ..., tail.used - 1:tail.used, :].copy_(src.detach())
            # Talos attention consumes dense K,V; joins live only for this layer.
            def join(i: int) -> Tensor:
                return torch.cat([b.data[i, layer, ..., :b.used, :] for b in self._blocks], dim=2)

            result = join(0), join(1)
            pool._transient = max(pool._transient, sum(x.nbytes for x in result))
        self._next_layer = (layer + 1) % cfg.num_layers
        if not self._next_layer:
            self._length += 1
        return result
