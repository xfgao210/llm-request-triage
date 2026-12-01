"""Container runner; outputs are unique and never overwrite an earlier replay."""
import argparse
import datetime as dt
import os
from pathlib import Path
import subprocess
import sys
import uuid

from verify import verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['smoke', 'evaluate', 'train'])
    parser.add_argument('--multipliers', type=int, nargs='+', choices=[1, 8], default=[8])
    parser.add_argument('--max-hours', type=float, default=None)
    parser.add_argument('--complete', action='store_true', help='Use the complete three-seed artifact set')
    parser.add_argument('--seed', type=int, choices=[7,17,27], default=7,
                        help='Checkpoint seed for smoke/evaluate; training uses all seeds in the plan')
    parser.add_argument('--output-root', type=Path, default=Path('/output'))
    parser.add_argument('--base-url', default=os.getenv('TRIAGE_BASE_URL', 'http://127.0.0.1:8000'))
    args = parser.parse_args()
    if not args.complete and args.seed != 7:
        parser.error('Seeds 17/27 require --complete')
    if args.mode == 'train' and args.seed != 7:
        parser.error('--seed selects an evaluation checkpoint; training uses the plan seeds')
    verify()
    default_hours = (10. if args.complete else 4.) if args.mode == 'train' else 1.
    hours = args.max_hours if args.max_hours is not None else default_hours
    if not 0 < hours <= 10:
        parser.error('--max-hours must be in (0, 10]')
    stamp = dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    output = args.output_root / f'{args.mode}-{stamp}-{uuid.uuid4().hex[:6]}'
    output.parent.mkdir(parents=True, exist_ok=True)
    artifacts = Path(__file__).resolve().parent/'artifacts'
    if args.complete:
        artifacts = artifacts/'complete'
    common = ['--plan', str(artifacts/'plan.json'), '--output', str(output),
              '--base-url', args.base_url]
    if args.mode == 'train':
        deadline = (dt.datetime.now(dt.timezone.utc)+dt.timedelta(hours=hours)).isoformat()
        cmd = [sys.executable, '-m', 'experiments.train_real_backend', *common,
               '--deadline', deadline]
    else:
        cmd = [sys.executable, '-m', 'experiments.evaluate_real_backend', *common,
               '--checkpoints', str(artifacts), '--max-hours', str(hours),
               '--seed', str(args.seed),
               '--multipliers', *map(str, args.multipliers)]
        if args.mode == 'smoke':
            cmd.append('--smoke-only')
    print('Results:', output, flush=True)
    raise SystemExit(subprocess.call(cmd))


if __name__ == '__main__':
    main()
