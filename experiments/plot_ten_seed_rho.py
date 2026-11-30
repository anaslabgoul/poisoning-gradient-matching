"""Plot the recorded rho prefix; never fill unmeasured later training steps."""
import csv
import json
import math
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'artifacts/figures'
OUT.mkdir(parents=True,exist_ok=True)
os.environ.setdefault('MPLCONFIGDIR',str(OUT/'mplconfig'))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import LogFormatterMathtext, LogLocator, NullLocator


def main():
    source=ROOT/'artifacts/ten-seed-target-7171/rho-recorded-traces.json'
    data=json.loads(source.read_text(encoding='utf-8-sig'))
    assert data['target_id']==7171 and data['lambda_weight']==1e-7 and data['update_cap']==.1
    assert [run['seed'] for run in data['runs']]==list(range(18001,18011))
    rows=[];series=[]
    for run in data['runs']:
        measured=run['measurements']
        assert run['total_updates']==15640 and run['rho_measurements']==32
        assert [row['global_step'] for row in measured]==list(range(1,33))
        for row in measured:
            assert row['epoch']==1 and row['batch']==row['global_step']
            assert all(math.isfinite(row[key]) and row[key]>0 for key in
                       ('rho','ce_gradient_norm','weighted_gc_gradient_norm'))
            assert math.isclose(row['rho'],row['weighted_gc_gradient_norm']/row['ce_gradient_norm'],rel_tol=1e-12)
        series.append([row['rho'] for row in measured]);rows.extend(measured)
    values=np.array(series);steps=np.arange(1,33)
    lower,median,upper=np.percentile(values,[25,50,75],axis=0)
    with (OUT/'ten_seed_gc_rho_recorded_data.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    with (OUT/'ten_seed_gc_rho_step_summary.csv').open('w',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(['optimizer_update','rho_q25','rho_median','rho_q75'])
        writer.writerows(zip(steps,lower,median,upper))

    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,
        'axes.labelsize':10.5,'axes.titlesize':12,'xtick.labelsize':9,'ytick.labelsize':9,
        'svg.fonttype':'none','savefig.facecolor':'white','path.simplify':False})
    fig,ax=plt.subplots(figsize=(8.4,4.9))
    fig.subplots_adjust(left=.12,right=.98,bottom=.22,top=.78)
    blue='#17628F';gray='#808080'
    ax.fill_between(steps,lower,upper,color=blue,alpha=.14,linewidth=0,zorder=1)
    for line in values:
        ax.plot(steps,line,color=gray,linewidth=.8,alpha=.5,zorder=2)
    ax.plot(steps,median,color=blue,linewidth=2,marker='o',markersize=2.6,zorder=4)
    ax.set_yscale('log')
    ax.set_xlim(1,32)
    ax.set_ylim(float(values.min())/1.5,float(values.max())*1.8)
    ax.set_xticks([1,4,8,12,16,20,24,28,32])
    ax.yaxis.set_major_locator(LogLocator(base=10))
    ax.yaxis.set_major_formatter(LogFormatterMathtext())
    ax.yaxis.set_minor_locator(NullLocator())
    ax.grid(axis='y',color='.89',linewidth=.6)
    ax.spines[['top','right']].set_visible(False)
    ax.set_xlabel('Optimizer update (recorded prefix of epoch 1)',labelpad=8)
    ax.set_ylabel(r'Recorded gradient ratio $\rho_t$ (log scale)',labelpad=8)
    legend=[Line2D([0],[0],color=gray,alpha=.6,linewidth=1,label='Individual seeds (18001–18010)'),
            Line2D([0],[0],color=blue,linewidth=2,label='Across-seed median'),
            Patch(facecolor=blue,alpha=.14,edgecolor='none',label='25th–75th percentile across seeds')]
    ax.legend(handles=legend,loc='upper left',frameon=False,fontsize=8.5)
    fig.suptitle(r'Recorded $\rho$ during capped gradient-consistency training',y=.98,fontsize=13)
    fig.text(.12,.90,r'$\rho_t\approx\|\lambda\nabla_\theta R_t\|_2\,/\,\|\nabla_\theta L_{\mathrm{CE},t}\|_2$'
             '    (before momentum and the full-update cap)',fontsize=10)
    fig.text(.12,.835,'Only updates 1–32 were logged for rho: about 0.082 of 40 training epochs.',fontsize=10)
    fig.text(.12,.085,'Source: ten-seed study, target 7171 (bird → airplane); CIFAR-10 / ResNet18.',fontsize=8.5,color='.3')
    fig.text(.12,.045,r'$\lambda=10^{-7}$; full-update cap = 0.1. No rho measurements exist after update 32.',
             fontsize=8.5,color='.3')
    for extension in ('png','svg'):
        fig.savefig(OUT/('ten_seed_gc_rho_recorded.'+extension),dpi=300)
    plt.close(fig)
    audit=dict(source=str(source),metric=data['metric'],seeds=list(range(18001,18011)),
        measurements=320,measurements_per_seed=32,total_updates_per_seed=15640,
        logged_epoch_progress=32/391,logged_training_fraction=32/15640,
        aggregation='Individual trajectories and pointwise median / 25th–75th percentiles; no smoothing.',
        missing='No rho observations after update 32. Later values are not inferred from scalar losses or update scales.',
        minimum_recorded_rho=float(values.min()),maximum_recorded_rho=float(values.max()),
        final_recorded_median=float(median[-1]),sources=[dict(seed=run['seed'],path=run['source'],
        sha256=run['source_sha256']) for run in data['runs']])
    (OUT/'ten_seed_gc_rho_recorded_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(json.dumps({key:value for key,value in audit.items() if key not in ('sources',)},indent=2))


if __name__=='__main__':
    main()
