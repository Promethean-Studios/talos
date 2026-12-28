"""Small CPU guardrails for the opt-in Phase 2 policies."""
import io
from types import SimpleNamespace

import pytest

torch = pytest.importorskip('torch')

from experiments.x2c.candidates import build_arm
from experiments.x2c.cold import ColdCodec
from experiments.x2c.harness import build_model, compare, summarize
from experiments.x2c.policies import BudgetManager, Budgets, PressureManager, UtilityManager
from experiments.x2c.q8 import Q8Cache
from experiments.x2c.traces import load_trace


@pytest.fixture(scope='module')
def model():
    return build_model(load_trace('W2'))


def test_codec_mixed_raw_lossless_and_truncation(model):
    codec, f = ColdCodec(), io.BytesIO()
    ref = build_arm('T0', model)
    cache, restored = ref.make_cache(), ref.make_cache()
    cache.v_cache.view(torch.uint8).random_(256, generator=torch.Generator().manual_seed(12))
    index = codec.write(f, cache, 267)
    assert min(index) < 0 < max(index) and codec.stats()['ratio'] > 1
    assert f.tell() == sum(map(abs, index)) <= codec.counts['input_bytes']
    f.seek(0)
    codec.read(f, restored, 267, index)
    assert restored.length == 267
    for a, b in zip((cache.k_cache, cache.v_cache), (restored.k_cache, restored.v_cache)):
        assert torch.equal(a[..., :267, :].view(torch.uint8), b[..., :267, :].view(torch.uint8))
        assert b[..., 267:, :].count_nonzero() == 0
    with pytest.raises(OSError):
        codec.read(io.BytesIO(f.getvalue()[:-1]), restored, 267, index)


@pytest.mark.parametrize('manager,evicted', [(BudgetManager, 'frequent'), (UtilityManager, 'new')])
@torch.no_grad()
def test_policy_distinguishes_reuse_and_obeys_caps(model, manager, evicted):
    slot = 512 * 512 + 8
    m = manager(model, Budgets(2 * slot, slot, slot))
    try:
        with pytest.raises(MemoryError):
            m.begin_step(0, ['a', 'b', 'c'], [], [])
        m.begin_step(0, ['frequent'], [], [])
        m.prefill('frequent', torch.tensor([[2, 3, 4, 5]]), {})
        m.end_step()
        m.begin_step(1, ['new'], [], [])
        m.prefill('new', torch.tensor([[7]]), {})
        m.end_step()
        m.begin_step(2, [], [], [])
        assert list(m.cold) == [evicted]
        assert m.extra['peak_warm_bytes'] <= slot
    finally:
        m.close()


def test_e5_deadband_and_bounds(model, monkeypatch):
    psutil = pytest.importorskip('psutil')
    m = PressureManager(model)
    try:
        for step, percent, tight in [(0, 90, True), (1, 70, True), (2, 60, False), (3, 70, False)]:
            monkeypatch.setattr(psutil, 'virtual_memory', lambda: SimpleNamespace(percent=percent))
            m.begin_step(step, [], [], [])
            assert m.tight is tight and 0 <= m.warm_limit <= m.budgets.warm
        assert m.extra['adjustments'] == 2
    finally:
        m.close()


@pytest.mark.parametrize('arm', ['X2C-A4', 'X2C-D4', 'X2C-COLD-COMP'])
@torch.no_grad()
def test_dispatch_and_restore(model, arm):
    m = build_arm(arm, model)
    ids = list('abc')
    try:
        m.begin_step(0, ids, [], [])
        for sid in ids:
            m.prefill(sid, torch.tensor([[2, 3]]), {})
        m.end_step()
        m.begin_step(9, [], [], [])
        m.end_step()
        assert set(m.cold) == set(ids)
        m.begin_step(10, ids, ids, [])
        if arm == 'X2C-D4':
            assert list(m.pending) == ['a', 'b']
        for sid in ids:
            m.decode(sid, torch.tensor([[4]]))
        m.end_step()
        assert not m.cold and not m.pending
        if arm == 'X2C-A4':
            assert m.until['a'] - m.step == 16
        if arm == 'X2C-D4':
            assert m.extra['prefetched'] == 3 and m.extra['peak_pending'] == 2
    finally:
        m.close()


def test_q8_window_and_gate_even_on_perfect_matches():
    cache = Q8Cache(window=2, quantize='k')
    x = torch.randn(1, 2, 5, 16)
    cache.update(0, x, x, 0)
    k, v = cache.update(0, x[:, :, :1], x[:, :, :1], 5)
    expected = torch.cat([x, x[:, :, :1]], dim=2)
    assert cache.parts[0, 'k'][0].dtype == torch.int8
    assert torch.equal(k[:, :, -2:], expected[:, :, -2:]) and torch.equal(v, expected)
    ledger = dict(host_footprint_bytes=100, honesty_ok=True, io={})
    ref = dict(outputs={'s': [1]}, useful_tps=1, ledger=ledger, dropped=0)
    run = dict(ref, arm='X2C-Q8', ledger=dict(ledger, host_footprint_bytes=1))
    compare(ref, run, 1)
    assert run['match_rate'] == 1 and not run['exact']
    assert not summarize([dict(run, exact=True)] * 5, [ref] * 5, True)['simultaneous_90_90']
