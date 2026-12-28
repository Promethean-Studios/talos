"""CPU-only qualification: TMPDIR=/tmp python tools/x2c_qualify.py [--controls | --phase2c | --phase2b | --phase2 [--approximate]]."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.x2c.harness import run_suite  # noqa: E402

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--phase2', action='store_true')
    modes.add_argument('--phase2b', action='store_true', help='paired D4, D4+A4 and A4 study')
    modes.add_argument('--phase2c', action='store_true', help='paired spill reclamation and replay study')
    parser.add_argument('--approximate', action='store_true', help='include ineligible Q8 in Phase 2')
    modes.add_argument('--controls', action='store_true', help='only paired T0/TALLX1')
    args = parser.parse_args()
    phase = '2c' if args.phase2c else '2b' if args.phase2b else 2 if args.phase2 else int(not args.controls)
    run_suite(str(ROOT / f'benchmarks/x2c-phase{phase}.json'), phase, approximate=args.approximate)
