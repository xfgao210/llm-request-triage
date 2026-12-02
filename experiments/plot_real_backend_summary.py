"""Plot per-seed attainment with means and sample-SD labels."""
import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--summary',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    report=json.loads(args.summary.read_text())
    policies=['fcfs','dqn','burst','learned']
    labels=['FCFS','Admission DQN','Burst switching','Learned switching']
    colors=['#64748b','#5b8bd9','#139c83','#8b74be']
    summary={r['policy']:r for r in report['summary'] if r['multiplier']==8}
    highest=max(100*r['attainment'] for r in report['per_seed'] if r['multiplier']==8)
    upper=min(105.,max(40.,5*math.ceil((highest+8)/5)))
    fig,ax=plt.subplots(figsize=(9,5.6))
    for i,policy in enumerate(policies):
        rows=sorted((r for r in report['per_seed'] if r['policy']==policy and r['multiplier']==8),
                    key=lambda r:r['seed'])
        values=[100*r['attainment'] for r in rows]
        offsets=[(j-(len(rows)-1)/2)*.12 for j in range(len(rows))]
        ax.scatter([i+x for x in offsets],values,color=colors[i],s=65,zorder=3)
        mean=summary[policy]['attainment_mean_pct']
        sd=summary[policy]['attainment_sample_std_pct'] or 0.
        ax.plot(i,mean,marker='_',markersize=24,color='black',zorder=4)
        ax.text(i,max(values)+4,f'{mean:.2f}% ± {sd:.2f}',ha='center',fontsize=11)
    ax.set(xticks=range(4),xticklabels=labels,ylim=(0,upper),xlim=(-.5,3.5),
           ylabel='Requests meeting the 5-second SLO (%)',
           title='Real vLLM backend: 8x peak-heavy replay')
    ax.spines[['top','right']].set_visible(False)
    ax.grid(axis='y',alpha=.18)
    seed_names=', '.join(map(str,report['seeds']))
    fig.text(.5,.02,f'Seeds, left to right: {seed_names} | Black marks: means | Labels: mean ± sample SD\n'
             '10,435 requests per policy replay; one previously inspected test cohort.',
             ha='center',fontsize=9,color='#475569')
    fig.tight_layout(rect=(0,.12,1,1))
    args.output.mkdir(parents=True,exist_ok=True)
    for suffix in ('png','pdf'):
        fig.savefig(args.output/f'comparison-8x.{suffix}',dpi=170,bbox_inches='tight')
