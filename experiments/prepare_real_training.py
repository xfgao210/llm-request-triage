"""Create a compact, hashed real-backend replay plan from existing chronological splits."""
import argparse
import csv
import hashlib
import json
from pathlib import Path


def prepare(processed, output):
    manifest_path = processed/'manifest.json'
    source = processed/'burstgpt_windows.csv'
    manifest = json.loads(manifest_path.read_text())
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if digest != manifest['selected_sha256']:
        raise ValueError('Prepared trace differs from its manifest')
    windows = manifest['windows']
    def choose(split, count):
        values = sorted((w for w in windows if w['split'] == split and w['requests'] > 0),
                        key=lambda w:w['start_timestamp_s'])
        return [values[round(i*(len(values)-1)/(count-1))] for i in range(count)]
    chosen = choose('train', 18)+choose('validation', 3)
    # This is the documented, previously inspected peak-heavy test cohort.
    chosen.append(dict(split='test', window='peak-heavy', start_timestamp_s=23442330.,
                       end_timestamp_s=23443230., requests=10435))
    collected = [[] for _ in chosen]
    for row in csv.DictReader(source.open(newline='')):
        stamp = float(row['timestamp_s'])
        for i, window in enumerate(chosen):
            if (row['split'] == window['split'] and
                window['start_timestamp_s'] <= stamp < window['end_timestamp_s']):
                collected[i].append(dict(request_id=row['source_row'],
                    arrival_s=stamp-window['start_timestamp_s'], input_tokens=int(row['input_tokens']),
                    output_tokens=int(row['true_output_tokens'])))
    cases = []
    for window, rows in zip(chosen, collected):
        rows.sort(key=lambda r:(r['arrival_s'], int(r['request_id'])))
        if len(rows) != window['requests']:
            raise ValueError('A selected window lost requests')
        if any(r['input_tokens']+r['output_tokens'] > 24576 for r in rows):
            raise ValueError('Trace exceeds the configured backend context')
        cases.append(dict(split=window['split'], window=window['window'],
                          source_start_s=window['start_timestamp_s'],
                          horizon_s=window['end_timestamp_s']-window['start_timestamp_s'], requests=rows))
    plan = dict(schema_version=1, source_sha256=manifest['source_sha256'],
                processed_sha256=digest, manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                test_previously_used=True, seeds=[7,17,27], train_multipliers=[1,4,8],
                evaluation_multipliers=[1,8], slo_s=5., max_inflight=32,
                max_model_len=24576, dqn_episodes=18, selector_episodes=12, cases=cases)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    output.write_text(json.dumps(plan, separators=(',',':'))+'\n', encoding='utf8')
    print(json.dumps(dict(cases=len(cases), requests=sum(len(c['requests']) for c in cases),
                         bytes=output.stat().st_size)))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--processed', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args(); prepare(a.processed, a.output)
