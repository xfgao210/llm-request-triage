"""Maintainer-only export of compact simulator evidence from completed local runs.

Normal reviewers need render_submission_results.py, not the original run folders.
Never upload raw traces, request/decision logs, machine paths or cloud state.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def contains_private_path(text):
    # JSON doubles Windows separators. Normalize without assuming escape depth.
    normalized = text.replace('\\', '/')
    return any(prefix in normalized for prefix in ('/Users/', '/home/', '/content/drive/'))


def export(runs, output):
    source = runs / 'colab_burstgpt3_stress/length_aware_drop02_full'
    native = source / 'stress_comparison'
    hour = runs / 'burstgpt3_proxy_switching/queue_guard_calm_surge_1h_8x_q8_v1'
    day = runs / 'burstgpt3_continuous/continuous_mixed_8x_busy_24h_adapting_v1'
    longer = runs / 'burstgpt3_continuous/continuous_mixed_8x_remaining_adapting_v1'
    records = {}
    for name, folder in [('native', native), ('switching_1h', hour),
                         ('continuous_24h', day / 'evaluation'), ('continuous_longer', longer / 'evaluation')]:
        record = json.loads((folder / 'run.json').read_text())
        if record['status'] != 'completed':
            raise ValueError('Incomplete source run: ' + name)
        for filename, expected in record['files'].items():
            if digest(folder / filename) != expected:
                raise ValueError('Changed source artifact: ' + str(folder / filename))
        records[name] = record
    training = source / 'training_run/training'
    train = json.loads((training / 'run.json').read_text())
    selected = next(c for c in train['checkpoints'] if c['seed'] == 7)
    if digest(training / 'dqn_seed7.npz') != selected['sha256']:
        raise ValueError('Changed source checkpoint')
    output.mkdir(parents=True, exist_ok=False)
    receipts = []

    def copy(path, name):
        destination = output / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, destination)
        receipts.append(dict(source=path.relative_to(runs).as_posix(), sha256=digest(path)))

    def write(name, data):
        (output / name).write_text(json.dumps(data, indent=2) + '\n')

    with (native / 'summary.csv').open(newline='') as stream:
        reader = csv.DictReader(stream)
        rows = [r for r in reader if r['group'] == 'peak_heavy' and r['multiplier'] == '1']
        if len(rows) != 5:
            raise ValueError('Expected all five native controls')
        with (output / 'native_summary.csv').open('w', newline='') as target:
            writer = csv.DictWriter(target, fieldnames=reader.fieldnames)
            writer.writeheader(); writer.writerows(rows)
    receipts.append(dict(source=(native / 'summary.csv').relative_to(runs).as_posix(),
                         sha256=digest(native / 'summary.csv'),
                         transform='Select group=peak_heavy and multiplier=1; retain all five policies'))
    for path, name in [(hour / 'summary.csv', 'switching_1h_summary.csv'),
                       (day / 'evaluation/summary.csv', 'continuous_24h_summary.csv'),
                       (day / 'stability.csv', 'continuous_24h_stability.csv'),
                       (day / 'timeline_15min.csv', 'continuous_24h_timeline_15min.csv'),
                       (day / 'continuous_plan.json', 'continuous_24h_plan.json'),
                       (longer / 'evaluation/summary.csv', 'continuous_longer_summary.csv'),
                       (longer / 'continuous_plan.json', 'continuous_longer_plan.json'),
                       (training / 'run.json', 'training_record.json'),
                       (training / 'dqn_seed7.npz', 'dqn_seed7.npz')]:
        copy(path, name)
    manifest = json.loads((source / 'data/processed/manifest.json').read_text())
    write('ranges.json', manifest['range_config'])
    # Keep recorded code hashes and settings, replacing private absolute input paths
    # by their checksums. This is an explicit derivative, not the original run.json.
    identities = {}
    for name, record in records.items():
        identity = dict(record['identity'])
        if 'inputs' in identity:
            identity['input_sha256'] = sorted(identity.pop('inputs').values())
        identities[name] = dict(identity=identity, original_run_record_sha256=digest({
            'native': native, 'switching_1h': hour, 'continuous_24h': day / 'evaluation',
            'continuous_longer': longer / 'evaluation'}[name] / 'run.json'))
    write('provenance.json', dict(
        protocol='compact_presentation_simulator_evidence_v1', source_receipts=receipts,
        recorded_runs=identities, checkpoint=selected,
        source_csv_sha256=manifest['source_sha256'],
        original_manifest_sha256=train['manifest_sha256'],
        selected_trace_sha256=manifest['selected_sha256'],
        scope='Historical simulator results, seed 7, exploratory reused test data. '
              'No new simulation, training, GPU execution or semantic-ranker evaluation.',
        reproduction_limit='Charts and tables regenerate offline. Exact historical replay '
                           'also requires original prepared data/run provenance; it is not bundled.'))
    for path in output.rglob('*.json'):
        text = path.read_text()
        if contains_private_path(text):
            raise ValueError('Private machine path in exported artifact: ' + str(path))
    write('artifacts.sha256.json', {p.relative_to(output).as_posix(): digest(p)
                                 for p in sorted(output.rglob('*')) if p.is_file()})
    print('Exported verified compact evidence:', output)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs', type=Path, default=Path('results/runs'))
    p.add_argument('--output', type=Path, required=True, help='New folder; never overwrites a previous export')
    args = p.parse_args()
    export(args.runs, args.output)
