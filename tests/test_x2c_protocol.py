"""Protocol guardrails that run without torch or psutil."""
import os

import pytest

from experiments.x2c import CELLS, accounting
from experiments.x2c.candidates import PHASE1, candidate_names
from experiments.x2c.pools import StagingPool
from experiments.x2c.traces import GENERATORS, load_trace


@pytest.mark.parametrize('cell', CELLS)
def test_fixed_schedule(cell):
    trace = load_trace(cell)
    assert trace == GENERATORS[cell]()
    assert 0 <= trace['measure_step'] < trace['total_steps']
    assert len(trace['sessions']) + sum(map(len, trace['decode_schedule'].values())) == trace['expected_output_tokens']
    for session in trace['sessions']:
        assert len(session['prompt']) + sum(a['tokens'] for a in session['activations']) - 1 <= trace['model']['max_seq_len']
    if cell == 'W1':
        assert all(len(ids) == 1 for ids in trace['decode_schedule'].values())
    if cell == 'W5':
        assert len(trace['decode_schedule']['40']) == 32


def test_paired_bootstrap_and_oracle_identification():
    ratio = accounting.paired_ratio([1, 10, 30], [2, 20, 60])['median_ratio']
    assert ratio['point'] == ratio['ci95_lower'] == ratio['ci95_upper'] == .5
    assert set(PHASE1) - set(candidate_names(False)) == {'X2C-RESTORE-oracle'}
    assert len(candidate_names()) == 10


def test_full_host_footprint_does_not_hide_rss_in_page_cache():
    ledger = accounting.MemoryLedger('test')
    ledger.resident_kv_hot_bytes = 20
    ledger.resident_kv_warm_bytes = 10
    ledger.staging_capacity_bytes = 40
    ledger.metadata_bytes = 30
    ledger.cold_file_bytes = 5000
    ledger.page_cache_attributable_bytes = 4096
    ledger.finalize_slack(100, 50, {'rss_bytes': 300, 'pss_bytes': 280})
    assert not ledger.honesty_ok
    assert ledger.allocator_slack_bytes == 100
    assert ledger.host_footprint_bytes == 4296
    assert accounting.memory_reduction(4296, 2148)['mr'] == -1


def test_missing_file_is_not_zero_cache(tmp_path):
    with pytest.raises(FileNotFoundError):
        accounting.resident_file_pages(tmp_path / 'missing')
    path = tmp_path / 'kv'
    path.write_bytes(b'k' * 13)
    resident, logical = accounting.resident_file_pages(path)
    assert logical == 13 and resident in (0, os.sysconf('SC_PAGE_SIZE'))


def test_pool_cannot_grow():
    pool = StagingPool(1, 512)
    slot = pool.try_acquire()
    assert pool.try_acquire() is None
    assert len(pool.view(slot, 512)) == 512
    with pytest.raises(ValueError):
        pool.view(slot, 513)
    pool.release(slot)
    assert pool.try_acquire() == slot and pool.capacity_bytes == 512
