"""Opt-in approximation only. Unfused CPU int8 history; native recent KV."""
from __future__ import annotations

from collections import Counter
from time import perf_counter_ns

import torch

from experiments.x2c.sessions import ResidentT0Manager


class Q8Cache:
    def __init__(self, window=64, quantize='kv'):
        if window < 1 or quantize not in ('k', 'v', 'kv'):
            raise ValueError('positive residual window and k/v/kv required')
        self.window, self.quantize = window, quantize
        self.length = self.peak = 0
        self.parts = {}
        self.cost = Counter()

    def last_len(self):
        return self.length

    def buffers(self):
        for old, scale, tail in self.parts.values():
            yield tail
            if old is not None:
                yield old
            if scale is not None:
                yield scale

    def append(self, layer, kind, x, pos):
        key = layer, kind
        old, scale, recent = self.parts.get(key, (None, None, None))
        if pos != (0 if old is None else old.size(2)) + (0 if recent is None else recent.size(2)):
            raise ValueError('non-contiguous Q8 append')
        tail = torch.cat((recent, x), dim=2) if recent is not None else x
        if tail.size(2) > self.window:
            start = perf_counter_ns()
            chunk = tail[:, :, :-self.window].cpu()
            if kind in self.quantize:
                # Dynamic symmetric calibration per head/token, separately for K/V.
                fp = chunk.float()
                factor = fp.abs().amax(-1, keepdim=True).clamp_min_(1e-12) / 127
                chunk = (fp / factor).round_().clamp_(-127, 127).to(torch.int8)
                scale = factor if scale is None else torch.cat((scale, factor), dim=2)
            old = chunk.clone() if old is None else torch.cat((old, chunk), dim=2)
            tail = tail[:, :, -self.window:]
            self.cost['compress_ns'] += perf_counter_ns() - start
        tail = tail.clone()
        self.parts[key] = old, scale, tail
        if old is None or not pos:
            return x if not pos else tail
        start = perf_counter_ns()
        history = old * scale if scale is not None else old
        out = torch.cat((history.to(x), tail), dim=2)
        self.cost['decompress_ns'] += perf_counter_ns() - start
        return out

    def update(self, layer, key, value, start_pos):
        pair = (self.append(layer, 'k', key, start_pos), self.append(layer, 'v', value, start_pos))
        self.length = start_pos + key.size(2)
        # Conservative workspace budget for fp32 calibration, cat and reconstruction.
        self.peak = max(self.peak, 4 * sum(t.nbytes for t in pair))
        return pair

    def stats(self):
        tensors = list(self.buffers())
        return dict(persistent_bytes=sum(t.nbytes for t in tensors),
                    host_bytes=sum(t.nbytes for t in tensors if not t.is_cuda),
                    transient_budget_bytes=self.peak, window=self.window, quantize=self.quantize,
                    compress_ms=self.cost['compress_ns'] / 1e6,
                    decompress_ms=self.cost['decompress_ns'] / 1e6)


class Q8Manager(ResidentT0Manager):
    candidate = 'X2C-Q8'

    def make_cache(self):
        return Q8Cache()

    def release(self, sid):
        self.extra.update(self.caches[sid].cost)
        super().release(sid)

    def memory(self):
        self.transient_peak = max([self.transient_peak] + [c.peak for c in self.caches.values()])
        return super().memory()

    def stats(self):
        costs = self.extra.copy()
        for c in self.caches.values():
            costs.update(c.cost)
        return dict(approximate=True, window=64, quantize='kv', kernel='unfused',
                    compress_ms=costs['compress_ns'] / 1e6, decompress_ms=costs['decompress_ns'] / 1e6)


@torch.no_grad()
def quality_probe(model, trace):
    """Untimed teacher forcing on T0 greedy targets (not validation perplexity)."""
    results = []
    for session in trace['sessions']:
        count = sum(b['tokens'] for b in session['activations'])
        prompt = torch.tensor([session['prompt']])
        targets = []

        def replay(cache, baseline=False):
            loss = matches = 0
            for step in range(count):
                ids = prompt if not step else torch.tensor([[targets[step - 1]]])
                logits = model(ids, use_cache=True, cache=cache)[0][0, -1]
                token = int(logits.argmax())
                if baseline:
                    targets.append(token)
                matches += int(token == targets[step])
                loss -= float(logits.log_softmax(0)[targets[step]])
            return loss / count, matches / count

        base, _ = replay(ResidentT0Manager(model).make_cache(), True)
        for kind, window in [('k', 64), ('v', 64), ('kv', 64), ('kv', 128)]:
            nll, match = replay(Q8Cache(window, kind))
            results.append(dict(session=session['id'], context=prompt.numel(), tokens=count,
                                quantize=kind, window=window, t0_nll=base, nll=nll,
                                delta_nats=nll - base, teacher_forced_match=match))
    return results
