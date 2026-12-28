"""Ownership tests need no torch; the public-path tests use real tiny weights."""
from __future__ import annotations

import hashlib
from types import SimpleNamespace

import pytest

from ddm.tallx2 import Tallx2Pool, _Block, _Store


def test_share_fork_and_last_owner_release():
    store = _Store(2)
    prefix = _Block(b'abc', 3, 3, hashlib.sha256(b'abc').digest())
    tail = _Block(b'd', 1, 4)
    parent = [prefix, tail]
    for b in parent:
        store.add(b)
    other = [store.index[prefix.digest]]
    store.acquire(other[0])
    child = store.fork(parent)
    assert (store.shared, prefix.refs, tail.refs) == (2, 3, 2)
    assert child is not parent and tail.sealed
    store.release(parent)
    store.release(child)
    assert store.live == {prefix} and prefix.refs == 1 and store.freed == 1
    store.release(other)
    assert not store.index and not store.live and store.freed == 2


def test_limit_rejects_fork_atomically():
    store = _Store(1)
    blocks = [_Block(b'a', 1, 1, b'key'), _Block(b'b', 1, 4)]
    for b in blocks:
        store.add(b)
    with pytest.raises(MemoryError, match='max_shared_blocks'):
        store.fork(blocks)
    assert [b.refs for b in blocks] == [1, 1] and not blocks[1].sealed
    store.release(blocks)
    assert store.shared == 0


@pytest.mark.parametrize('options', [dict(block_size=0), dict(prefix_len=-1),
                                     dict(max_shared_blocks=0), dict(exact=False)])
def test_config_bounds(options):
    with pytest.raises(ValueError):
        Tallx2Pool(SimpleNamespace(config=SimpleNamespace(max_seq_len=512)), **options)


@pytest.fixture
def tiny():
    torch = pytest.importorskip('torch')
    from configs.presets import tiny_config
    from model import TalosGPT

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model = TalosGPT(tiny_config().derive()).eval()
    assert model.num_parameters() == 254272
    with torch.no_grad():
        yield torch, model


def test_public_multisession_exact_greedy(tiny):
    torch, model = tiny
    from inference import decode_step, prefill

    pool = Tallx2Pool(model, block_size=3, prefix_len=5)
    sessions = []
    for suffix in (6, 7, 8):
        prompt = torch.tensor([[1, 2, 3, 4, 5, suffix]])
        expected, baseline = prefill(model, prompt)
        actual, session = pool.prefill(prompt)
        sessions.append(session)
        for _ in range(6):
            assert actual.numpy().tobytes() == expected.numpy().tobytes()
            ref = expected[:, -1].argmax(-1, keepdim=True)
            token = actual[:, -1].argmax(-1, keepdim=True)
            assert token.numpy().tobytes() == ref.numpy().tobytes()
            expected = decode_step(model, baseline, ref, baseline.length)
            actual = decode_step(model, session, token, session.length)
    assert pool.stats()['multi_owner_blocks'] == 2
    assert pool.stats()['block_hits'] == 4
    for session in sessions:
        session.release_session()
    assert pool.stats()['kv_bytes'] == 0


def test_partial_tail_fork_isolation_and_cleanup(tiny):
    torch, model = tiny
    from inference import decode_step, prefill

    pool = Tallx2Pool(model, block_size=4, prefix_len=3)
    prompt = torch.tensor([[9, 8, 7, 6]])
    _, parent = pool.prefill(prompt)
    _, other = pool.prefill(prompt)
    _, baseline = prefill(model, prompt)
    token = torch.tensor([[10]])
    decode_step(model, parent, token, parent.length)
    decode_step(model, baseline, token, baseline.length)
    child = parent.fork()
    assert pool.stats()['references'] == 8
    assert pool.stats()['multi_owner_blocks'] == 3
    shared = tuple(parent._blocks)

    def fingerprint():
        return [hashlib.sha256(b.data[..., :b.used, :].numpy().tobytes()).digest() for b in shared]

    before = fingerprint()
    decode_step(model, parent, torch.tensor([[11]]), parent.length)
    token = torch.tensor([[12]])
    got = decode_step(model, child, token, child.length)
    assert torch.equal(got, decode_step(model, baseline, token, baseline.length))
    assert fingerprint() == before
    assert parent._blocks[-1] is not child._blocks[-1]
    assert pool.stats()['private_blocks'] == 3
    parent.release_session()
    parent.release_session()
    other.release_session()
    with pytest.raises(RuntimeError, match='released'):
        decode_step(model, parent, token, 6)
    assert pool.stats()['references'] == 4
    assert torch.equal(decode_step(model, child, token, child.length),
                       decode_step(model, baseline, token, baseline.length))
    child.release_session()
    stats = pool.stats()
    assert stats['live_blocks'] == stats['sessions'] == stats['references'] == 0
    assert stats['freed_blocks'] == 6


def test_unkeyed_is_resident_and_admission_rolls_back(tiny):
    torch, model = tiny
    from inference import decode_step, prefill
    from model import KVCache

    pool = Tallx2Pool(model, block_size=2, max_shared_blocks=1)
    prompt = torch.tensor([[1, 2, 3]])
    _, session = pool.prefill(prompt)
    assert session.is_resident and isinstance(session._resident, KVCache)
    assert pool.stats()['unkeyed_resident'] == 1
    assert pool.stats()['live_blocks'] == 0
    _, ref = prefill(model, prompt)
    token = torch.tensor([[4]])
    assert torch.equal(decode_step(model, session, token, 3), decode_step(model, ref, token, 3))
    session.release_session()
    with pytest.raises(MemoryError):
        pool.prefill(prompt, prefix_len=3)
    assert pool.stats()['kv_bytes'] == pool.stats()['sessions'] == 0
    _, session = pool.prefill(prompt, prefix_len=2)
    with pytest.raises(ValueError, match='contiguous'):
        decode_step(model, session, token, 0)
    with pytest.raises(MemoryError):
        pool.prefill(torch.tensor([[1, 9, 3]]), prefix_len=2)
    session.release_session()
    assert pool.stats()['live_blocks'] == 0
