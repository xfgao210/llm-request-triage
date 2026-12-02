"""Container runner; outputs are unique and never overwrite an earlier replay."""
import argparse
import datetime as dt
import json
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
    sets = parser.add_mutually_exclusive_group()
    sets.add_argument('--complete', action='store_true', help='Use the historical three-seed artifact set')
    sets.add_argument('--six-seeds', action='store_true', help='Use the final six-seed artifact set')
    parser.add_argument('--seed', type=int, choices=[7,17,27,37,47,57], default=7,
                        help='Checkpoint seed for smoke/evaluate; training uses all seeds in the plan')
    parser.add_argument('--train-seed', type=int, choices=[7,17,27,37,47,57],
                        help='Train one seed from the six-seed plan within the per-run runtime limit')
    parser.add_argument('--output-root', type=Path, default=Path('/output'))
    parser.add_argument('--base-url', default=os.getenv('TRIAGE_BASE_URL', 'http://127.0.0.1:8000'))
    args = parser.parse_args()
    if not (args.complete or args.six_seeds) and args.seed != 7:
        parser.error('Additional seeds require --complete or --six-seeds')
    if args.seed in (37,47,57) and not args.six_seeds:
        parser.error('Seeds 37/47/57 require --six-seeds')
    if args.train_seed is not None and not (args.mode == 'train' and args.six_seeds):
        parser.error('--train-seed requires train --six-seeds')
    if args.mode == 'train' and args.six_seeds and args.train_seed is None:
        parser.error('Use --train-seed to train one seed per run; all six exceed the 10-hour limit')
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
    elif args.six_seeds:
        artifacts = artifacts/'six-seeds'
    plan = artifacts/'plan.json'
    if args.train_seed is not None:
        subset = json.loads(plan.read_text())
        subset['seeds'] = [args.train_seed]
        plan = output.with_name(output.name+'-plan.json')
        plan.write_text(json.dumps(subset, separators=(',', ':'))+'\n', encoding='utf8')
    common = ['--plan', str(plan), '--output', str(output),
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
