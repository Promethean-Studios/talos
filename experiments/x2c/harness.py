"""X2C Phase 0 qualification harness.

Runs the five fixed traces (W1..W5) for the T0 resident baseline, the TALLX1
control and each X2C arm.  Every arm is executed ``repeats`` times, paired with
a T0 run in the same order-alternating schedule used by the TALLX1 study
(2 warmups excluded).  The harness records:

* full per-arm memory ledgers at the fixed trace measure step,
* useful output tok/s (first submission -> last completion, queue + prefill +
  decode + DDM I/O), prefill/decode tok/s, TTFT and inter-token percentiles,
* exact-greedy continuation equality against the resident baseline on every
  session of every repeat,
* paired TPR with bootstrap 95% CIs and per-cell MR with the denominator
  stated explicitly.
"""
from __future__ import annotations

import json
import os
import tempfile
import random
import gc
import platform
import time
from typing import Any, Dict

import torch

from experiments.x2c import (
    BOOTSTRAP_SAMPLES,
    CELLS,
    EXPERIMENT_NAME,
    MR_MIN,
    PAIRED_REPEATS,
    SCHEMA_VERSION,
    TPR_MIN,
    WARMUP_RUNS,
)
from experiments.x2c import accounting
from experiments.x2c.candidates import PHASE1, PHASE2, PHASE2B, PHASE2C, build_arm
from experiments.x2c.traces import load_trace



def build_model(trace: Dict[str, Any]) -> Any:
    """Deterministic tiny model pinned per trace (weights identical every arm)."""
    from configs.presets import tiny_config
    from model import TalosGPT
    from model.utils import set_seed

    cfg = tiny_config().derive()
    cfg.max_seq_len = int(trace["model"]["max_seq_len"])
    set_seed(20261215)
    model = TalosGPT(cfg)
    model.eval()
    return model


def model_fingerprint(model: Any) -> str:
    import hashlib

    h = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        h.update(name.encode())
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def schedule(trace):
    steps = [[] for _ in range(trace['total_steps'])]
    for meta in trace['sessions']:
        for index, burst in enumerate(meta['activations']):
            for offset in range(burst['tokens']):
                final = index == len(meta['activations']) - 1 and offset == burst['tokens'] - 1
                steps[burst['start'] + offset].append((meta, index, offset, final))
    return steps


@torch.no_grad()
def run_trace_arm(trace, arm, model):
    steps = schedule(trace)
    outputs = {m['id']: [] for m in trace['sessions']}
    ttft, returns, intervals, last = [], [], [], {}
    prefill = decode = 0.
    calls = completed = 0
    expected = sum(len(m['activations']) for m in trace['sessions'])
    gc.collect()
    sampler = accounting.RSSSampler()
    baseline = accounting.process_memory()['rss_bytes']
    manager = build_arm(arm, model)
    try:
        with sampler:
            start = time.perf_counter()
            for step, jobs in enumerate(steps):
                submitted = time.perf_counter()
                active = [m['id'] for m, _, _, _ in jobs]
                signals = [m['id'] for m, i, j, _ in jobs if i and not j]
                oracle = []
                if arm == 'X2C-RESTORE-oracle' and step + 2 < len(steps):
                    oracle = [m['id'] for m, i, j, _ in steps[step + 2] if i and not j]
                manager.begin_step(step, active, signals, oracle)
                for meta, burst, offset, final in jobs:
                    sid = meta['id']
                    t = time.perf_counter()
                    if burst == offset == 0:
                        token = manager.prefill(sid, torch.tensor([meta['prompt']]), meta)
                        prefill += time.perf_counter() - t
                    else:
                        token = manager.decode(sid, torch.tensor([[outputs[sid][-1]]]))
                        decode += time.perf_counter() - t
                        calls += 1
                    now = time.perf_counter()
                    if not offset:
                        ttft.append(1000 * (now - submitted))
                        if burst:
                            returns.append(ttft[-1])
                    else:
                        intervals.append(1000 * (now - last[sid]))
                    last[sid] = now
                    outputs[sid].append(token)
                    completed += int(offset + 1 == meta['activations'][burst]['tokens'])
                manager.end_step()
                if step == trace['measure_step']:
                    ledger = manager.ledger(baseline)
                if step + 1 < len(steps):
                    for meta, _, _, final in jobs:
                        if final:
                            manager.release(meta['id'])
            # Include any outstanding DDM work, even the last speculative read.
            for cache in manager.caches.values():
                if hasattr(cache, 'settle'):
                    cache.settle()
            elapsed = time.perf_counter() - start
        ledger.update(rss_peak_bytes=max(sampler.peak_rss, ledger['rss_bytes']),
                      pss_peak_bytes=max(sampler.peak_pss, ledger['pss_bytes']))
        io = manager.io()
        ledger['copies'] = {k: io.get(k, 0) for k in ledger['copies']}
        ledger['io'] = io
        tokens = sum(map(len, outputs.values()))
        return dict(arm=arm, ledger=ledger, outputs=outputs, elapsed_s=elapsed,
                    output_tokens=tokens, useful_tps=tokens / elapsed,
                    prefill_tps=sum(len(m['prompt']) for m in trace['sessions']) / prefill,
                    decode_tps=calls / decode, completion_rate=completed / expected,
                    dropped=expected - completed, ttft_ms=accounting.summary(ttft),
                    return_ttft_ms=accounting.summary(returns) if returns else None,
                    inter_token_ms=accounting.summary(intervals), stats=manager.stats())
    finally:
        manager.close()


def compare(ref, run, expected):
    truth, got = ref['outputs'], run.pop('outputs')
    matched = sum(a == b for sid, seq in truth.items() for a, b in zip(seq, got.get(sid, [])))
    equal = truth == got and matched == expected
    approximate = not PHASE2.get(run['arm'], {}).get('exact', True)
    run.update(matched=matched, match_rate=matched / expected, approximate=approximate,
               exact=equal and not approximate)
    run['mr'] = accounting.memory_reduction(run['ledger']['host_footprint_bytes'],
                                            ref['ledger']['host_footprint_bytes'])['mr']
    run['tpr'] = run['useful_tps'] / ref['useful_tps']
    if not equal:
        run['mismatch_sessions'] = [k for k in truth if truth[k] != got.get(k)]


def summarize(runs, controls, warm_exact):
    approximate = not PHASE2.get(runs[0]['arm'], {}).get('exact', True)
    exact = not approximate and warm_exact and all(r['exact'] for r in runs)
    honest = all(r['ledger']['honesty_ok'] for r in runs + controls)
    complete = all(not r['dropped'] and not r['ledger']['io'].get('sync_failed')
                   and not r['ledger']['io'].get('advice_failed') for r in runs + controls)
    mr, tpr = [accounting._bootstrap_median_ci([r[k] for r in runs], BOOTSTRAP_SAMPLES)
               for k in ('mr', 'tpr')]
    passed = (exact and honest and complete and mr['point'] >= MR_MIN and tpr['point'] >= TPR_MIN
              and runs[0]['arm'] != 'X2C-RESTORE-oracle')
    return dict(mr=mr, tpr=tpr, approximate=approximate, exact=exact, honest=honest, complete=complete,
                simultaneous_90_90=passed, runs=runs)


def run_cell(cell, arms, verbose=True):
    trace = load_trace(cell)
    model = build_model(trace)
    runs = {a: [] for a in arms}
    warm = dict.fromkeys(arms, True)
    orders = []
    for rep in range(WARMUP_RUNS + PAIRED_REPEATS):
        order = [a for a in arms if a != 'T0']
        random.Random(trace['seed'] + rep).shuffle(order)
        order.insert(len(order) if rep % 2 else 0, 'T0')
        orders.append(order)
        current = {}
        for a in order:
            r = current[a] = run_trace_arm(trace, a, model)
            if verbose:
                print(cell, rep, a, round(r['useful_tps'], 2), json.dumps(r['ledger']), flush=True)
        ref = current['T0'].copy()
        for a, r in current.items():
            compare(ref, r, trace['expected_output_tokens'])
            if rep < WARMUP_RUNS:
                warm[a] &= r['exact']
            else:
                runs[a].append(r)
    rows = {a: summarize(runs[a], runs['T0'], warm[a]) for a in arms}
    if 'X2C-Q8' in arms:
        from experiments.x2c.q8 import quality_probe
        rows['X2C-Q8']['untimed_quality'] = quality_probe(model, trace)
    return dict(trace={k: v for k, v in trace.items() if k not in ('sessions', 'decode_schedule')},
                model_fingerprint=model_fingerprint(model), orders=orders,
                rows=rows)


def run_suite(path, phase=1, *, approximate=False):
    if approximate and phase != 2:
        raise ValueError('approximation is Phase 2 only')
    torch.set_num_threads(1)
    # Some mounts return all-zero mincore even for a freshly written hot file.
    with tempfile.NamedTemporaryFile() as f:
        f.write(b'x' * 16384)
        f.flush()
        os.fdatasync(f.fileno())
        hot, _ = accounting.resident_file_pages(f.name)
        if hot < 16384:
            raise RuntimeError('mincore calibration failed; choose a measurable TMPDIR')
        advised = accounting.fadvise_dontneed(f.fileno())
        after, _ = accounting.resident_file_pages(f.name)
    arms = ['T0', 'TALLX1']
    if phase == 1:
        arms.extend(PHASE1)
    elif phase == 2:
        arms.extend(a for a, spec in PHASE2.items() if spec['exact'] or approximate)
    elif phase == '2b':
        arms.extend(PHASE2B)
    elif phase == '2c':
        arms.extend(PHASE2C)
    experiment = f'talos-x2c-phase{phase}' if phase in (2, '2b', '2c') else EXPERIMENT_NAME
    results = dict(schema=SCHEMA_VERSION, experiment=experiment,
                   phase=phase, approximate_opt_in=approximate,
                   device='CPU tiny only; GPU unverified', torch=torch.__version__,
                   python=platform.python_version(), threads=1, seed=20261215,
                   repeats=PAIRED_REPEATS, warmups_excluded=WARMUP_RUNS,
                   probe=dict(directory=tempfile.gettempdir(), hot=hot, advised=advised,
                              after=after, direct=accounting.probe_o_direct(tempfile.gettempdir())),
                   denominator='T0 full host footprint at the same measure_step, paired repeat',
                   gate=dict(mr=MR_MIN, tpr=TPR_MIN, per_cell=True), cells={})
    if phase == '2c':
        from experiments.x2c.eviction import probe_mechanisms
        results['probe'].update(probe_mechanisms())
    for cell in CELLS:
        results['cells'][cell] = run_cell(cell, arms)
        accounting.atomic_write_json(path, results)
    return results
