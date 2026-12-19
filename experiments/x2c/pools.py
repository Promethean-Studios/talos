"""Torch-free bounded staging primitives for X2C candidates.

The pool owns a fixed number of fixed-size ``bytearray`` slots.  Capacity never
grows with context length, which is the property X2C-STAGE must demonstrate
(TALLX1's per-layer prefetch slots and read buffer grow with the prefix).
"""
from __future__ import annotations

import threading
from typing import Dict, List, Optional


class StagingPool:
    """Fixed-size, thread-safe pool of reusable byte buffers."""

    def __init__(self, slots: int, slot_bytes: int) -> None:
        if slots < 1 or slot_bytes < 1:
            raise ValueError("slots and slot_bytes must be positive")
        self.slots = int(slots)
        self.slot_bytes = int(slot_bytes)
        self._free: List[int] = list(range(self.slots))
        self._buffers: List[bytearray] = [bytearray(self.slot_bytes) for _ in range(self.slots)]
        self._lock = threading.Lock()
        self.acquires = 0
        self.waits = 0
        self.high_water_slots = 0

    @property
    def capacity_bytes(self) -> int:
        return self.slots * self.slot_bytes

    def try_acquire(self) -> Optional[int]:
        with self._lock:
            self.acquires += 1
            if not self._free:
                self.waits += 1
                return None
            slot = self._free.pop(0)
            self.high_water_slots = max(self.high_water_slots, self.slots - len(self._free))
            return slot

    def release(self, slot: int) -> None:
        with self._lock:
            if slot not in self._free:
                self._free.append(slot)
                self._free.sort()

    def view(self, slot: int, nbytes: int) -> memoryview:
        if nbytes > self.slot_bytes:
            raise ValueError(f"request {nbytes} exceeds slot size {self.slot_bytes}")
        return memoryview(self._buffers[slot])[:nbytes]

    def stats(self) -> Dict[str, int]:
        return {
            "slots": self.slots,
            "slot_bytes": self.slot_bytes,
            "capacity_bytes": self.capacity_bytes,
            "acquires": self.acquires,
            "waits": self.waits,
            "high_water_slots": self.high_water_slots,
        }
