"""Export the original 8x comparison (requires matplotlib; no GPU needed)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


if __name__ == '__main__':
    root = Path(__file__).resolve().parent
    rows = [json.loads(x) for x in (root/'artifacts/episodes.jsonl').read_text().splitlines()]
    rows = {r['policy']: r for r in rows if r['stage'] == 'frozen_test' and r['multiplier'] == 8}
    order = ['fcfs', 'dqn', 'burst', 'learned']
    labels = ['FCFS', 'Admission DQN', 'Burst switching', 'Learned switching']
    fig, ax = plt.subplots(figsize=(9, 5.3))
    bars = ax.bar(labels, [100*rows[p]['attainment'] for p in order],
                  color=['#64748b', '#5b8bd9', '#139c83', '#8b74be'], width=.62)
    ax.bar_label(bars, fmt='%.2f%%', padding=6, fontsize=12)
    ax.set(ylim=(0, 75), ylabel='Requests meeting the 5-second SLO (%)',
           title='Real vLLM backend: peak-heavy replay at 8x')
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis='y', alpha=.18)
    fig.text(.5, .02, 'Seed 7 only | 10,435 requests per policy | V100 + Qwen2.5-0.5B\n'
             'One replay per policy; previously inspected test cohort; no confidence intervals.',
             ha='center', fontsize=9, color='#475569')
    fig.tight_layout(rect=(0, .13, 1, 1))
    for suffix in ('png', 'pdf'):
        fig.savefig(root/f'expected-results.{suffix}', dpi=170, bbox_inches='tight')
    print('Saved expected-results.png and expected-results.pdf')
