"""Exact CPU cache, lifetime and rejection tests on tiny inputs."""
from concurrent.futures import ThreadPoolExecutor

import pytest

torch = pytest.importorskip('torch')

from experiments.ddm_kv_tier_opt import CONDITION_FLAGS
from experiments.x2c.candidates import build_arm
from experiments.x2c.harness import build_model, compare, summarize
from experiments.x2c.traces import load_trace


@pytest.fixture(scope='module')
def model():
    return build_model(load_trace('W2'))


@pytest.mark.parametrize('arm', ['TALLX1', 'X2C-D8', 'X2C-STAGE', 'X2C-IO', 'X2C-IO-COLD'])
@torch.no_grad()
def test_cross_block_and_cleanup(model, arm):
    # 127 -> 128 exercises pending records that do not yet exist on disk.
    mgr = build_arm(arm, model)
    ref = build_arm('T0', model)
    control = dict(CONDITION_FLAGS['TALL'])
    try:
        ids = torch.arange(127).view(1, -1)
        tok = ref.prefill('s', ids, {})
        assert mgr.prefill('s', ids, {}) == tok
        cap = mgr.memory()[2]
        for _ in range(3):
            x = torch.tensor([[tok]])
            tok = ref.decode('s', x)
            assert mgr.decode('s', x) == tok
        if arm == 'X2C-STAGE':
            assert cap == mgr.memory()[2] == 262144
        io = mgr.io()
        assert io['read_bytes'] == sum(n * count for n, count in io['read_sizes'].items())
        assert io['copies'] > 0
        if arm == 'X2C-D8':
            assert io['avoided_copy_bytes'] > 0
        if arm == 'X2C-IO-COLD':
            assert io['drop_requests'] >= sum(io['read_sizes'].values()) + 2
        assert control == CONDITION_FLAGS['TALL']
    finally:
        mgr.close()
        ref.close()


@torch.no_grad()
def test_active_never_evicted_and_cold_return_exact(model):
    mgr = build_arm('X2C-IDLE', model)
    ids = torch.arange(17).view(1, -1)
    try:
        mgr.begin_step(0, ['s'], [], [])
        mgr.prefill('s', ids, {})
        mgr.end_step()
        mgr.begin_step(10, ['s'], [], [])
        with pytest.raises(ValueError):
            mgr.evict('s')
        mgr.end_step()
        assert 's' in mgr.caches
        mgr.begin_step(12, [], [], [])
        mgr.end_step()
        assert mgr.memory()[1] > 0 and not mgr.cold
        expected = mgr.caches['s'].k_cache.clone()
        mgr.begin_step(16, [], [], [])
        mgr.end_step()
        assert 's' in mgr.cold and not mgr.caches
        mgr.begin_step(17, ['s'], ['s'], [])
        mgr.restore('s')
        assert torch.equal(expected, mgr.caches['s'].k_cache)
        assert mgr.caches['s'].length == 17 and not mgr.cold
    finally:
        mgr.close()


@torch.no_grad()
def test_oracle_bounded_and_false_positives_counted(model):
    mgr = build_arm('X2C-RESTORE-oracle', model)
    try:
        ids = list('abcdef')
        mgr.begin_step(0, ids, [], [])
        for sid in ids:
            mgr.prefill(sid, torch.tensor([[1, 2]]), {})
        mgr.end_step()
        mgr.begin_step(6, [], [], [])
        mgr.end_step()
        mgr.begin_step(7, [], [], ids)
        assert len(mgr.pending) == mgr.limit
        assert mgr.memory()[2] > 0
        mgr.begin_step(9, [], [], [])
        mgr.end_step()
        assert not mgr.pending and mgr.extra['false_positive_bytes'] == mgr.limit * mgr.cold['a'][2]
    finally:
        mgr.close()


@pytest.mark.parametrize('arm,shared_len', [('X2C-PFX', 64), ('X2C-PFX-COW', 70)])
@torch.no_grad()
def test_concurrent_readers_divergence_lifetime_and_invalidation(model, arm, shared_len):
    mgr = build_arm(arm, model)
    meta = dict(reuse_key='common', prefix_len=70)
    prompt = torch.arange(72).view(1, -1)
    try:
        for sid in 'ab':
            mgr.prefill(sid, prompt, meta)
        block = mgr.caches['a'].shared
        assert block is mgr.caches['b'].shared and block.refs == 2 and block.length == shared_len
        before = [t.clone() for t in block.buffers()]

        @torch.no_grad()
        def read(sid):
            token = ord(sid)
            got = mgr.decode(sid, torch.tensor([[token]]))
            ids = torch.cat([prompt, torch.tensor([[token]])], dim=1)
            return got == int(model(ids)[0][0, -1].argmax())

        with ThreadPoolExecutor(2) as pool:
            assert all(pool.map(read, 'ab'))
        assert all(torch.equal(x, y) for x, y in zip(block.buffers(), before))
        mgr.release('a')
        assert block.refs == 1
        mgr.prefill('c', prompt + 1, meta)
        assert mgr.caches['c'].shared is not block
        old = model.config.rope_theta
        try:
            model.config.rope_theta = old + 1
            mgr.prefill('d', prompt, meta)
            assert mgr.caches['d'].shared is not block
        finally:
            model.config.rope_theta = old
        mgr.release('b')
        assert not block.refs
    finally:
        mgr.close()


@torch.no_grad()
def test_admit_recomputes_with_history(model):
    mgr = build_arm('X2C-ADMIT', model)
    try:
        mgr.begin_step(0, ['s'], [], [])
        mgr.prefill('s', torch.tensor([[1, 2, 3]]), {})
        mgr.decode('s', torch.tensor([[4]]))
        mgr.end_step()
        mgr.begin_step(7, [], [], [])
        mgr.end_step()
        mgr.read_cost['s'] = 1e6  # exercise the slow-read decision deterministically
        mgr.begin_step(8, ['s'], ['s'], [])
        tok = mgr.decode('s', torch.tensor([[5]]))
        assert tok == int(model(torch.tensor([[1, 2, 3, 4, 5]]))[0][0, -1].argmax())
        assert mgr.decisions[0]['recompute'] and mgr.caches['s'].length == 5
    finally:
        mgr.close()


def test_gate_rejects_single_mismatch_or_bad_ledger():
    ledger = dict(host_footprint_bytes=100, honesty_ok=True, io={})
    ref = dict(outputs={'s': [1, 2]}, useful_tps=1, ledger=ledger, dropped=0)
    run = dict(ref, arm='X2C-IDLE', ledger=dict(ledger, host_footprint_bytes=1), outputs={'s': [1, 3]})
    compare(ref, run, 2)
    assert run['matched'] == 1 and not run['exact']
    good = dict(run, exact=True)
    for bad in [run, dict(good, dropped=1), dict(good, ledger=dict(ledger, honesty_ok=False))]:
        assert not summarize([good] * 4 + [bad], [ref] * 5, True)['simultaneous_90_90']
