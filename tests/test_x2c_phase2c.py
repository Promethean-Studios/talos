"""Verified spill reclamation and its restoration cost on the frozen traces."""
import json
import mmap
import os
from pathlib import Path

import pytest

torch = pytest.importorskip('torch')

from experiments.x2c import CELLS, accounting
from experiments.x2c.candidates import PHASE2C, build_arm
from experiments.x2c.eviction import truncate_range
from experiments.x2c.harness import build_model, run_suite
from experiments.x2c.sessions import views
from experiments.x2c.traces import load_trace


def test_mincore_on_same_nonempty_unaligned_range(tmp_path):
    path = tmp_path / 'controlled'
    size = 3 * mmap.PAGESIZE + 1
    with path.open('w+b', buffering=0) as f:
        f.write(b'x' * size)
        os.fdatasync(f.fileno())
        reading = truncate_range(path, f.fileno())
        assert reading == dict(offset=0, length=size, before_bytes=4 * mmap.PAGESIZE,
                               after_bytes=0, verified=True)
        assert os.fstat(f.fileno()).st_size == size
        assert os.pread(f.fileno(), size, 0) == bytes(size)  # destroyed, not restorable


@pytest.mark.parametrize('before,after', [(0, 0), (4096, 4096), (8192, 4096)])
def test_success_alone_is_not_verification(tmp_path, monkeypatch, before, after):
    path = tmp_path / 'spill'
    readings = iter([(before, 8192), (after, 8192)])
    monkeypatch.setattr(accounting, 'resident_file_pages', lambda _: next(readings))
    with path.open('w+b') as f:
        f.truncate(8192)
        assert not truncate_range(path, f.fileno())['verified']


@pytest.mark.parametrize('name', ['X2C-A4+TRUNC', 'X2C-D4+A4+TRUNC'])
@torch.no_grad()
def test_repeated_spill_and_byte_exact_replay(name):
    m = build_arm(name, build_model(load_trace('W5')))
    try:
        m.begin_step(0, ['a'], [], [])
        m.prefill('a', torch.tensor([[2, 3, 4]]), {})
        m.end_step()
        for step in (8, 25):
            cache = m.caches['a']
            expected = [bytes(v) for v in views(cache, cache.length)]
            m.begin_step(step, [], [], [])
            m.end_step()
            path, length, stored = m.cold['a']
            assert stored == 0 and not m.caches
            assert m.ranges[-1]['verified']
            m.begin_step(step + 1, ['a'], ['a'], [])
            assert bool(m.pending) == ('D4' in name)
            m.decode('a', torch.tensor([[5]]))
            m.end_step()
            assert [bytes(v) for v in views(m.caches['a'], length)] == expected
            assert not os.path.exists(path)
        assert m.extra['read_bytes'] == 0 and m.extra['replayed_tokens'] == 7
        m.release('a')
        assert not m.history
    finally:
        m.close()


def test_archived_eviction_pairs(tmp_path):
    with pytest.raises(ValueError, match='approximation'):
        run_suite(str(tmp_path / 'bad.json'), '2c', approximate=True)
    bench = Path(__file__).resolve().parents[1] / 'benchmarks'
    report = json.loads((bench / 'x2c-phase2c.json').read_text())
    prior = json.loads((bench / 'x2c-phase2b.json').read_text())
    assert report['phase'] == '2c' and tuple(report['cells']) == CELLS
    assert (report['threads'], report['warmups_excluded'], report['repeats']) == (1, 2, 5)
    page = report['probe']['page_bytes']
    for cell, data in report['cells'].items():
        trace = load_trace(cell)
        assert data['trace']['trace_sha256'] == trace['trace_sha256']
        assert data['model_fingerprint'] == prior['cells'][cell]['model_fingerprint']
        rows = data['rows']
        assert set(rows) == {'T0', 'TALLX1', *PHASE2C}
        assert len(data['orders']) == 7 and all(sorted(o) == sorted(rows) for o in data['orders'])
        for name, row in rows.items():
            assert len(row['runs']) == 5
            for run, ref in zip(row['runs'], rows['T0']['runs']):
                led = run['ledger']
                host = sum(led[k] for k in ('resident_kv_total_bytes', 'metadata_bytes',
                           'page_cache_attributable_bytes', 'staging_capacity_bytes',
                           'compression_scratch_bytes', 'allocator_slack_bytes'))
                assert host == led['host_footprint_bytes']
                assert run['mr'] == pytest.approx(1 - host / ref['ledger']['host_footprint_bytes'])
                assert run['tpr'] == pytest.approx(run['useful_tps'] / ref['useful_tps'])
                assert run['exact'] and run['matched'] == trace['expected_output_tokens']
                if name.endswith('+TRUNC'):
                    stats = run['stats']
                    ranges = stats['mincore_ranges']
                    assert len(ranges) == stats['evictions'] == stats['restores']
                    assert len({(r['session'], r['step']) for r in ranges}) == len(ranges)
                    assert sum(r['length'] for r in ranges) == stats['written_bytes']
                    assert stats['read_bytes'] == 0
                    assert led['metadata_bytes'] >= led['extra']['history_payload_in_metadata_bytes']
                    for r in ranges:
                        assert r['offset'] == 0 and r['length'] > 0
                        assert r['before_bytes'] == (r['length'] + page - 1) // page * page
                        assert r['after_bytes'] == 0 and r['verified']
                    if cell == 'W5':
                        assert len(ranges) == 32 and led['page_cache_attributable_bytes'] == 0
                        assert all(r['step'] <= trace['measure_step'] for r in ranges)
                        assert stats['written_bytes'] == led['page_cache_file_bytes']
            eligible = row['honest'] and row['complete'] and row['exact']
            assert row['simultaneous_90_90'] == (eligible and min(row[k]['point'] for k in ('mr', 'tpr')) >= .9)
