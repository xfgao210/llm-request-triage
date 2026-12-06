"""Build the dashboard's small offline dataset from retained experiment evidence."""
from bisect import bisect_right
import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent/'data.json'


def read_csv(path):
    with path.open(encoding='utf8', newline='') as f:
        rows = list(csv.DictReader(f))
    def value(key, raw):
        if raw == '':
            return None
        if raw in ('True', 'False'):
            return raw == 'True'
        return raw if key in ('policy', 'direction') else float(raw)
    return [{k: value(k, v) for k, v in row.items()} for row in rows]


def build():
    study = json.loads((ROOT/'results/real-training-six-seeds-20261130/summary.json').read_text())
    diagnostic_root = ROOT/'results/real-switching-diagnostics-20261202'
    provenance = json.loads((diagnostic_root/'provenance.json').read_text())
    traces = {}
    for source in provenance['sources']:
        path = ROOT/source['path']
        if not path.exists():
            raise FileNotFoundError('Full local archive is needed to regenerate traces: '+str(path))
        raw = path.read_bytes()
        assert hashlib.sha256(raw).hexdigest() == source['sha256'], path
        r = json.loads(raw)
        arrivals = sorted(row['arrival_s'] for row in r['rows'])
        finished = sorted(row['completion_s'] for row in r['rows'] if not row['dropped'])
        ontime = sorted(row['completion_s'] for row in r['rows'] if row['on_time'])
        decisions = r['decisions']
        times = [d['time_s'] for d in decisions]
        counts = [0, 0, 0]
        modes, changes, prefix = [], [], []
        mode = 0
        for d in decisions:
            selected = d['learning_action'] if r['policy'] in ('burst', 'learned') else int(r['policy'] == 'dqn')
            if selected != mode:
                changes.append([round(d['time_s'], 4), selected])
            mode = selected
            counts[d['action']] += 1
            prefix.append(counts.copy())
            modes.append(mode)
        samples = []
        for t in range(math.ceil(r['elapsed_s'])+1):
            i = bisect_right(times, t)-1
            admit, defer, drop = prefix[i] if i >= 0 else [0, 0, 0]
            arrived = bisect_right(arrivals, t)
            complete = bisect_right(finished, t)
            # Offered requests awaiting admission. The admission loop may have
            # observed arrivals slightly later than their recorded trace time.
            samples.append([t, max(0, arrived-admit-drop), arrived, admit, complete,
                            bisect_right(ontime, t), drop, defer, modes[i] if i >= 0 else 0])
        key = f"{r['seed']}-{r['policy']}"
        assert samples[-1][3]+samples[-1][6] == r['arrivals']
        assert samples[-1][4] == r['completed']
        traces[key] = dict(samples=samples, changes=changes, horizon=112.5,
                           elapsed=r['elapsed_s'], source_sha256=source['sha256'])
    result = dict(meta=dict(title='LLM Triage / Experiment Observatory', snapshot='2026-12-02',
        source_branch='codex/real-llm-backend', source_commit='71d8676b4713ac243b48233f11497c50afaae598',
        repository='https://github.com/xfgao210/llm-request-triage',
        model='Qwen2.5-0.5B-Instruct', gpu='V100-SXM2 · 16 GB', backend='vLLM 0.8.5',
        trace_columns=['time_s','waiting','arrived','admitted','completed','on_time','dropped','defer_decisions','mode'],
        trace_note='1-second reconstruction from real decision and completion logs. Waiting includes offered arrivals not yet admitted; it is not the internal GPU queue. DEFER includes capacity backoff. No live inference is performed.'),
        seeds=study['seeds'], summary=study['summary'], records=study['per_seed'],
        diagnostics=read_csv(diagnostic_root/'policy-diagnostics.csv'),
        switches=read_csv(diagnostic_root/'switch-windows.csv'), traces=traces)
    OUT.write_bytes(json.dumps(result, separators=(',', ':')).encode())
    print(f'Built {OUT.name}: {len(traces)} traces, {len(study["per_seed"])} test records, {OUT.stat().st_size:,} bytes')


if __name__ == '__main__':
    build()
