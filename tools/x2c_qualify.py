"""CPU-only qualification: TMPDIR=/tmp python tools/x2c_qualify.py [--controls]."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.x2c.harness import run_suite  # noqa: E402

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--controls', action='store_true', help='only paired T0/TALLX1')
    args = parser.parse_args()
    phase = int(not args.controls)
    run_suite(str(ROOT / f'benchmarks/x2c-phase{phase}.json'), phase)
