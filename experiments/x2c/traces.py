"""The five fixed X2C workload traces (W1..W5).

Traces are generated once with recorded seeds and saved as JSON under
``experiments/x2c/trace_data/`` so every rerun is byte-identical.  A trace is a
list of sessions and an explicit per-step decode schedule; the harness never
randomises at run time.

Session semantics
-----------------
``activations[0]`` begins with a prefill (which also emits the first output
token at ``start_step``).  Later activations are pure decode bursts: one token
is emitted per scheduled step.  All sessions are admitted at their first
activation start and their final completion is the last scheduled emission;
T0 keeps its resident cache until then, which is the baseline's stated
residency policy.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

from experiments.x2c import CELLS

TRACE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "trace_data")
TRACE_VERSION = 1
VOCAB_SIZE = 1024


def _rng(seed: int) -> random.Random:
    return random.Random(seed)


def _tokens(rng: random.Random, n: int) -> List[int]:
    return [rng.randrange(VOCAB_SIZE) for _ in range(n)]


def _activation(start: int, tokens: int) -> Dict[str, int]:
    return {"start": int(start), "tokens": int(tokens)}


def _finalize(cell: str, seed: int, max_seq_len: int, sessions: List[Dict[str, Any]], measure_step: int,
              description: str, prefix_note: str) -> Dict[str, Any]:
    total_steps = 0
    for s in sessions:
        for act in s["activations"]:
            # first activation: prefill at start emits token 0; remaining
            # tokens need decode steps start+1 .. start+tokens-1.
            # later activations: tokens decode steps start .. start+tokens-1.
            last = act["start"] + act["tokens"] - 1
            total_steps = max(total_steps, last + 1)
    trace = {
        "trace_version": TRACE_VERSION,
        "cell": cell,
        "seed": seed,
        "model": {"preset": "tiny", "max_seq_len": max_seq_len, "vocab_size": VOCAB_SIZE},
        "sessions": sessions,
        "measure_step": int(measure_step),
        "total_steps": int(total_steps),
        "description": description,
        "prefix_note": prefix_note,
    }
    trace["decode_schedule"] = decode_schedule(trace)
    trace["expected_output_tokens"] = sum(
        act["tokens"] for s in sessions for act in s["activations"]
    )
    trace["trace_sha256"] = trace_digest(trace)
    return trace


def decode_schedule(trace: Dict[str, Any]) -> Dict[str, List[str]]:
    """Absolute step -> session ids that perform a decode call at that step."""
    sched: Dict[str, List[str]] = {}
    for s in trace["sessions"]:
        for idx, act in enumerate(s["activations"]):
            start, n = act["start"], act["tokens"]
            first_decode = start + 1 if idx == 0 else start
            for step in range(first_decode, start + n):
                sched.setdefault(str(step), []).append(s["id"])
    return {k: sched[k] for k in sorted(sched, key=int)}


def submission_steps(trace: Dict[str, Any]) -> Dict[int, List[str]]:
    out: Dict[int, List[str]] = {}
    for s in trace["sessions"]:
        out.setdefault(s["activations"][0]["start"], []).append(s["id"])
    return out


def trace_digest(trace: Dict[str, Any]) -> str:
    payload = {k: v for k, v in trace.items() if k != "trace_sha256"}
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()


def _w1() -> Dict[str, Any]:
    rng = _rng(1101)
    sessions = []
    start = 0
    for idx, (ctx, dec) in enumerate(((512, 32), (1024, 32), (2048 - 32, 32))):
        sessions.append(
            {
                "id": f"w1-s{idx}",
                "prompt": _tokens(rng, ctx),
                "activations": [_activation(start, dec)],
                "reuse_key": None,
                "prefix_len": 0,
            }
        )
        start += dec + 2
    return _finalize(
        "W1",
        1101,
        2048,
        sessions,
        measure_step=start - 3,
        description="long-context-active: one session at a time, ladder 512 -> 2048 (pipeline cost cell).",
        prefix_note="No prefix reuse; one active session. Exact MR is bounded by the structural floor.",
    )


def _w2() -> Dict[str, Any]:
    rng = _rng(2202)
    sessions: List[Dict[str, Any]] = []
    # 4 active throughout (64-token decode bursts from step 0).
    for i in range(4):
        sessions.append(
            {
                "id": f"w2-active-{i}",
                "prompt": _tokens(rng, 256),
                "activations": [_activation(0, 64)],
                "reuse_key": None,
                "prefix_len": 0,
            }
        )
    # 28 idle-heavy sessions: 4 tokens at admission, then reactivations at
    # steps 30 and 50 (4 tokens each), idle in between.
    for i in range(28):
        sessions.append(
            {
                "id": f"w2-idle-{i}",
                "prompt": _tokens(rng, 256),
                "activations": [_activation(0, 4), _activation(30, 4), _activation(50, 4)],
                "reuse_key": None,
                "prefix_len": 0,
            }
        )
    return _finalize(
        "W2",
        2202,
        512,
        sessions,
        measure_step=20,
        description="idle-heavy fleet: 32 sessions, 4 active throughout, 28 idle with scheduled reactivations.",
        prefix_note="No prefix reuse; MR must come from idle eviction.",
    )


def _w3() -> Dict[str, Any]:
    rng = _rng(3303)
    shared = _tokens(rng, 256)  # 256 / (256 + 64) = 80% prefix reuse
    sessions = []
    for i in range(16):
        tail = _tokens(rng, 64)
        sessions.append(
            {
                "id": f"w3-s{i}",
                "prompt": list(shared) + tail,
                "activations": [_activation(0, 32)],
                "reuse_key": "w3-system-template-v1",
                "prefix_len": 256,
            }
        )
    return _finalize(
        "W3",
        3303,
        512,
        sessions,
        measure_step=16,
        description="prefix-heavy fleet: 16 sessions share a 256-token system prompt, then 64-token tails.",
        prefix_note="80% of prompt tokens are shared prefix; exact prefix reuse key is supplied by the app layer.",
    )


def _w4() -> Dict[str, Any]:
    rng = _rng(4404)
    sessions: List[Dict[str, Any]] = []
    shared = _tokens(rng, 300)  # deliberately not 64-token aligned: exercises COW
    for i in range(16):
        sessions.append(
            {
                "id": f"w4-pfx-{i}",
                "prompt": list(shared) + _tokens(rng, 48),
                "activations": [_activation(0, 24)],
                "reuse_key": "w4-system-template-v1",
                "prefix_len": 300,
            }
        )
    for i in range(4):
        sessions.append(
            {
                "id": f"w4-active-{i}",
                "prompt": _tokens(rng, 256),
                "activations": [_activation(0, 48)],
                "reuse_key": None,
                "prefix_len": 0,
            }
        )
    for i in range(16):
        sessions.append(
            {
                "id": f"w4-idle-{i}",
                "prompt": _tokens(rng, 256),
                "activations": [_activation(0, 4), _activation(28, 4), _activation(44, 4)],
                "reuse_key": None,
                "prefix_len": 0,
            }
        )
    return _finalize(
        "W4",
        4404,
        512,
        sessions,
        measure_step=20,
        description="mixed: W2 idle fleet + W3 shared-prefix fleet in one trace.",
        prefix_note="300-token shared prefix is intentionally off the 64-token block boundary for COW coverage.",
    )


def _w5() -> Dict[str, Any]:
    rng = _rng(5505)
    sessions = []
    for i in range(32):
        sessions.append(
            {
                "id": f"w5-s{i}",
                "prompt": _tokens(rng, 256),
                "activations": [_activation(0, 4), _activation(40, 8)],
                "reuse_key": None,
                "prefix_len": 0,
            }
        )
    return _finalize(
        "W5",
        5505,
        512,
        sessions,
        measure_step=20,
        description="restore storm: 32 sessions idle, then a burst reactivation at step 40.",
        prefix_note="MR measured pre-burst at step 20; TTFT/restore behavior measured at the step-40 burst.",
    )


GENERATORS = {"W1": _w1, "W2": _w2, "W3": _w3, "W4": _w4, "W5": _w5}


def trace_path(cell: str) -> str:
    return os.path.join(TRACE_DIR, f"{cell.lower()}.json")


def generate_all(force: bool = False) -> Dict[str, str]:
    os.makedirs(TRACE_DIR, exist_ok=True)
    paths: Dict[str, str] = {}
    for cell in CELLS:
        path = trace_path(cell)
        if force or not os.path.exists(path):
            trace = GENERATORS[cell]()
            tmp = path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(trace, fh, indent=1, sort_keys=True)
                fh.write("\n")
            os.replace(tmp, path)
        paths[cell] = path
    return paths


def load_trace(cell: str) -> Dict[str, Any]:
    if not os.path.exists(trace_path(cell)):
        generate_all()
    with open(trace_path(cell), "r", encoding="utf-8") as fh:
        trace = json.load(fh)
    if trace["trace_sha256"] != trace_digest(trace):
        raise ValueError(f"trace {cell} failed its digest check")
    return trace


def load_all() -> Dict[str, Dict[str, Any]]:
    return {cell: load_trace(cell) for cell in CELLS}


if __name__ == "__main__":  # pragma: no cover - CLI
    paths = generate_all(force=True)
    for cell, path in paths.items():
        t = load_trace(cell)
        print(f"{cell}: {path} sha={t['trace_sha256'][:16]} sessions={len(t['sessions'])} "
              f"tokens={t['expected_output_tokens']} steps={t['total_steps']} measure={t['measure_step']}")