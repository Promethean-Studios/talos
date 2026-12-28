"""Focused Phase 1 replay for the public cache, outside the candidate matrix."""
from __future__ import annotations

import json
import platform

import torch

from ddm.tallx2 import Tallx2Pool
from experiments.x2c.sessions import ResidentT0Manager
from inference import decode_step


class PublicCacheManager(ResidentT0Manager):
    candidate = "TALLX2-PFX-COW"

    def __init__(self, model):
        super().__init__(model)
        self.pool = Tallx2Pool(model)

    def prefill(self, sid, ids, meta):
        n = meta['prefix_len'] if meta.get('reuse_key') else 0
        logits, self.caches[sid] = self.pool.prefill(ids, prefix_len=n)
        return int(logits[0, -1].argmax())

    def decode(self, sid, ids):
        session = self.caches[sid]
        logits = decode_step(self.model, session, ids, session.length)
        return int(logits[0, -1].argmax())

    def release(self, sid):
        self.caches.pop(sid).release_session()

    def memory(self):
        snapshot = self.pool.stats()
        self.transient_peak = snapshot['transient_peak_bytes']
        return snapshot['kv_bytes'], 0, 0, []

    def stats(self):
        return self.pool.stats()


def main() -> None:
    from experiments.x2c.harness import run_cell

    torch.set_num_threads(1)
    results = dict(torch=torch.__version__, python=platform.python_version(), threads=1,
                   cells={cell: run_cell(cell, ['T0', PublicCacheManager.candidate], verbose=False)
                          for cell in ('W3', 'W4')})
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
