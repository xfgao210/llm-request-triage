"""Verify and chart shipped simulator evidence without training, raw data or GPU.

No original local run folders or private archives are required. Outputs are
derived charts/tables only; the source evidence is never modified.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics

DEFAULT_EVIDENCE = Path(__file__).resolve().parents[1] / 'results/presentation-simulator'
LABELS = {'fcfs': 'FCFS', 'length_aware': 'Length-aware', 'static_slo_aware': 'Static SLO',
          'frozen': 'Frozen DQN', 'adapting': 'Adapting DQN',
          'frozen_seed7': 'Frozen DQN', 'adapting_seed7': 'Adapting DQN',
          'input_length': 'Input-length only', 'input_length_dqn': 'DQN',
          'proxy_burst_switch': 'Original switch', 'proxy_queue_guard_switch': 'Guarded switch'}


def read_csv(folder, name):
    with (folder / name).open(newline='') as stream:
        return list(csv.DictReader(stream))


def verify(folder):
    manifest = json.loads((folder / 'artifacts.sha256.json').read_text())
    for name, expected in manifest.items():
        path = (folder / name).resolve()
        if not path.is_relative_to(folder.resolve()):
            raise ValueError('Unsafe evidence path')
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError('Evidence checksum mismatch: ' + name)
    datasets = {}
    for name, count in [('native', 10435), ('switching_1h', 13328), ('continuous_24h', 60274),
                        ('continuous_longer', 152125)]:
        rows = read_csv(folder, name + '_summary.csv')
        if len(rows) != 5 or len({r['policy'] for r in rows}) != 5:
            raise ValueError('Expected five independent policies: ' + name)
        for row in rows:
            n, met, dropped, completed, unfinished = (int(row[k]) for k in (
                'arrivals', 'slo_met', 'dropped', 'completed', 'unfinished'))
            if (n != count or completed + dropped + unfinished != n or not 0 <= met <= completed
                    or not math.isclose(met/n, float(row['slo_attainment']), abs_tol=1e-12)
                    or not math.isclose(dropped/n, float(row['drop_rate']), abs_tol=1e-12)):
                raise ValueError('Invalid outcome accounting: ' + name)
        datasets[name] = rows
    timeline = read_csv(folder, 'continuous_24h_timeline_15min.csv')
    stability = read_csv(folder, 'continuous_24h_stability.csv')
    for summary in datasets['continuous_24h']:
        rows = [r for r in timeline if r['policy'] == summary['policy']]
        if len(rows) != 96:
            raise ValueError('Expected 96 fifteen-minute bins per policy')
        for k in ('arrivals', 'slo_met', 'dropped'):
            if sum(int(r[k]) for r in rows) != int(summary[k]):
                raise ValueError('Timeline totals differ from summary')
        stat = next(r for r in stability if r['policy'] == summary['policy'] and r['cadence_minutes'] == '15')
        rates = [float(r['slo_attainment']) for r in rows if int(r['arrivals']) >= int(stat['min_arrivals'])]
        if (int(stat['eligible_bins']) != len(rates)
                or not math.isclose(statistics.pstdev(rates), float(stat['std_bin_attainment']), abs_tol=1e-12)):
            raise ValueError('Stability SD does not match the retained timeline')
    return datasets, timeline


def render(evidence, output):
    datasets, timeline = verify(evidence)
    if output.resolve() == evidence.resolve() or output.resolve() in evidence.resolve().parents:
        raise ValueError('Use a separate output folder or an evidence/figures subfolder')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    output.mkdir(parents=True, exist_ok=True)
    for name in ('native', 'switching_1h', 'continuous_24h', 'continuous_longer'):
        rows = datasets[name]
        fig, ax = plt.subplots(figsize=(10, 5), layout='constrained')
        x = list(range(len(rows)))
        ax.bar([i-.18 for i in x], [float(r['slo_attainment']) for r in rows], .36, label='SLO attainment', color='#087f80')
        ax.bar([i+.18 for i in x], [float(r['drop_rate']) for r in rows], .36, label='Drop rate', color='#b65c00')
        ax.set_xticks(x, [LABELS[r['policy']] for r in rows], rotation=12)
        ax.yaxis.set_major_formatter(PercentFormatter(1)); ax.set_ylim(0, 1.07)
        for container in ax.containers:
            ax.bar_label(container, fmt=lambda value: f'{value:.1%}', fontsize=9)
        ax.set_title({'native': 'Native-rate peak window: 10,435 arrivals',
                      'switching_1h': 'One source hour at 8x: all five controls, 13,328 arrivals',
                      'continuous_24h': 'Continuous 24 source hours at 8x: 60,274 arrivals',
                      'continuous_longer': 'Longer 91h25m interval at 8x: 152,125 arrivals'}[name])
        ax.set_ylabel('Fraction of all arrivals'); ax.legend(loc='upper right')
        fig.text(.5, .005, 'Historical simulator evidence, seed 7; reused exploratory test data. Drops count as misses.',
                 ha='center', fontsize=8)
        fig.savefig(output / (name + '.png'), dpi=150); plt.close(fig)
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True, layout='constrained')
    origin = min(int(r['source_start_s']) for r in timeline)
    for summary in datasets['continuous_24h']:
        rows = sorted((r for r in timeline if r['policy'] == summary['policy']), key=lambda r:int(r['source_start_s']))
        x = [(int(r['source_start_s'])-origin)/3600 for r in rows]
        for ax, metric in zip(axes, ('slo_attainment', 'drop_rate')):
            ax.plot(x, [float(r[metric]) if r[metric] else float('nan') for r in rows], label=LABELS[summary['policy']])
            ax.yaxis.set_major_formatter(PercentFormatter(1)); ax.set_ylim(0, 1.03)
    axes[0].set_title('15-minute arrival cohorts, continuous 24-hour replay; no queue resets')
    axes[0].set_ylabel('SLO attainment'); axes[1].set_ylabel('Drop rate')
    axes[1].set_xlabel('Source hours since timestamp 21826530'); axes[0].legend(fontsize=9, ncol=3)
    fig.savefig(output / 'continuous_24h_timeline.png', dpi=150); plt.close(fig)
    with (output / 'comparison.csv').open('w', newline='') as stream:
        fields = ['experiment', 'policy', 'arrivals', 'slo_met', 'slo_attainment', 'drop_rate', 'p95_ttft_s', 'first_token_coverage']
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader()
        for name, rows in datasets.items():
            for r in rows:
                writer.writerow(dict(experiment=name, **{k:r[k] for k in fields if k != 'experiment'}))
    print('Verified evidence, outcome accounting and 15-minute SD; wrote five charts and comparison.csv to', output)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--evidence', type=Path, default=DEFAULT_EVIDENCE)
    p.add_argument('--output', type=Path, default=Path('results/runs/submission-report'))
    args = p.parse_args()
    render(args.evidence, args.output)
