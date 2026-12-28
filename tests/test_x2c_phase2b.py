"""Guard the D4 × A4 ablation and the archived paired measurements."""
import json
from pathlib import Path

import pytest

torch = pytest.importorskip('torch')

from experiments.x2c import CELLS
from experiments.x2c.candidates import PHASE2, PHASE2B, build_arm
from experiments.x2c.harness import build_model, run_suite, schedule
from experiments.x2c.traces import load_trace


def test_exact_only_ablation(tmp_path):
    assert set(PHASE2B) == {'X2C-D4', 'X2C-D4+A4', 'X2C-A4'}
    assert all(spec['exact'] for spec in PHASE2B.values())
    assert 'X2C-D4+A4' not in PHASE2
    with pytest.raises(ValueError, match='approximation'):
        run_suite(str(tmp_path / 'invalid.json'), '2b', approximate=True)


@torch.no_grad()
def test_lookahead_keeps_a4_expiry_restore_and_backoff():
    model = build_model(load_trace('W2'))
    bare, combo = (build_arm(name, model) for name in ('X2C-A4', 'X2C-D4+A4'))
    ids = ['a', 'b', 'c']
    try:
        for m in (bare, combo):
            m.begin_step(0, ids, [], [])
            for sid in ids:
                m.prefill(sid, torch.tensor([[2, 3, 4]]), {})
            m.end_step()
            slot = sum(b.nbytes for b in m.caches['a'].buffers())
            for step in (7, 8):
                m.begin_step(step, [], [], [])
                m.end_step()
                assert len(m.cold) == (0 if step == 7 else 3)
            m.begin_step(9, ids, ids, [])
        assert not bare.pending and list(combo.pending) == ids[:2]
        assert combo.memory()[2] == 2 * slot  # both inflight allocations charged
        with pytest.raises(RuntimeError, match='unfinished'):
            combo.end_step()
        for sid in ids:
            token = torch.tensor([[5]])
            assert combo.decode(sid, token) == bare.decode(sid, token)
            if sid == 'a':
                assert list(combo.pending) == ids[1:]
        for m in (bare, combo):
            m.end_step()
            assert not m.pending and not m.cold and m.memory()[:3] == (3 * slot, 0, 0)
            assert m.until == dict.fromkeys(ids, 25)
            assert m.extra['read_bytes'] == m.extra['written_bytes'] == 3 * 3 * 512
            assert m.extra['false_positive_bytes'] == 0
            m.begin_step(17, [], [], [])
            m.end_step()
            assert m.extra['protected_steps'] == 3
        assert combo.extra['peak_pending'] == 2
        assert combo.extra['prefetched'] == 3 and bare.extra['prefetched'] == 0
    finally:
        combo.close()
        bare.close()


def test_recorded_pairs_and_full_host_floor():
    bench = Path(__file__).resolve().parents[1] / 'benchmarks'
    report = json.loads((bench / 'x2c-phase2b.json').read_text())
    baseline = json.loads((bench / 'x2c-phase2.json').read_text())
    assert report['phase'] == '2b' and tuple(report['cells']) == CELLS
    assert (report['threads'], report['warmups_excluded'], report['repeats']) == (1, 2, 5)
    for cell, data in report['cells'].items():
        trace = load_trace(cell)
        assert data['trace']['trace_sha256'] == trace['trace_sha256']
        assert data['model_fingerprint'] == baseline['cells'][cell]['model_fingerprint']
        rows = data['rows']
        assert set(rows) == {'T0', 'TALLX1', *PHASE2B}
        assert len(data['orders']) == 7
        assert all(sorted(order) == sorted(rows) for order in data['orders'])
        active = len(schedule(trace)[trace['measure_step']])
        floor = active * (512 * trace['model']['max_seq_len'] + 8)
        for name, row in rows.items():
            assert len(row['runs']) == 5
            for run, ref in zip(row['runs'], rows['T0']['runs']):
                led = run['ledger']
                if name in PHASE2B:
                    assert led['resident_kv_total_bytes'] >= floor
                host = sum(led[k] for k in ('resident_kv_total_bytes', 'metadata_bytes',
                           'page_cache_attributable_bytes', 'staging_capacity_bytes',
                           'compression_scratch_bytes', 'allocator_slack_bytes'))
                assert host == led['host_footprint_bytes']
                assert run['mr'] == pytest.approx(1 - host / ref['ledger']['host_footprint_bytes'])
                assert run['tpr'] == pytest.approx(run['useful_tps'] / ref['useful_tps'])
                assert run['exact'] and run['matched'] == trace['expected_output_tokens']
            eligible = row['honest'] and row['complete'] and row['exact']
            assert row['simultaneous_90_90'] == (eligible and min(row[k]['point'] for k in ('mr', 'tpr')) >= .9)
