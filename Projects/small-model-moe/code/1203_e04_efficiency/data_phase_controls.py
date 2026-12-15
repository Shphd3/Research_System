"""Rebuild phase criteria from update loss, gradients, held documents and consumer subspaces."""
from collections import defaultdict
import csv

import numpy as np

from data_control_sources import RUN, OUTPUT, write_rows, write_json


def table(path):
    with path.open() as handle:
        return list(csv.DictReader(handle))


def run():
    results = []
    totals = []
    metrics = ('behavior','k_event','qo_diverging','classic','all_geometry','historical_classic','historical_all')
    for cohort in ('micro','micro_pilot'):
        base=RUN/'results'/cohort
        records = table(base/'analysis/phase_windows.csv')
        partitions=defaultdict(list)
        for record in records:
            partitions[record['arm'], int(record['seed'])].append(record)
        for (arm,seed),data in sorted(partitions.items()):
            directory=base/f"{arm}{'bind' if cohort=='micro_pilot' else ''}_{seed}"
            updates=table(directory/'updates.csv')
            lm=np.r_[np.nan,[float(t['lm']) for t in updates]]
            grad=np.r_[np.nan,[float(t['grad_norm']) for t in updates]]
            assert list(range(1,len(updates)+1))==[int(t['step']) for t in updates]
            energy=defaultdict(list); overlap=defaultdict(list); cross=defaultdict(list)
            for t in table(directory/'monitor/cache.csv'):
                if t['layer']=='5' and t['op']=='K' and t['centered']=='False':
                    k=int(t['step']);energy[k].append(float(t['top1']))
                    if t['overlap8_previous']:
                        overlap[k].append(float(t['overlap8_previous']))
            for t in table(directory/'monitor/across_layers.csv'):
                if int(t['la'])>=6: cross[int(t['step']),t['op']].append(float(t['overlap16']))
            out=dict.fromkeys(metrics,0)
            for r in data:
                k=int(r['step']);d_loss=np.median(lm[k-25:k])-np.median(lm[k:k+25])
                accel=d_loss-(np.median(lm[k-50:k-25])-np.median(lm[k-25:k]))
                grad_r=np.quantile(grad[k:k+25],.9)/np.median(grad[k-50:k])
                d_top1=np.mean(energy[k])-np.mean(energy[k-25]);ov=np.mean(overlap[k])
                dQ,dO=(np.mean(cross[k,t])-np.mean(cross[k-25,t]) for t in ('Q','O'))
                assert np.allclose([d_loss,accel,grad_r,d_top1,ov,dQ,dO],
                    [float(r[t]) for t in ('decline','acceleration','grad_ratio','dk_top1','overlap8','dq','do')],atol=1e-12,rtol=1e-12)
                b=(d_loss>=.10) and (accel>=.05) and (grad_r>=1.5)
                g=(d_top1<=-.05) and (ov<.85)
                q=(dQ<0) and (dO<0)
                event=dict(behavior=b,k_event=g,qo_diverging=q,classic=b and g,all_geometry=b and g and q)
                for name,hit in event.items():
                    assert bool(hit)==(r[name]=='True')
                    out[name]+=int(hit)
                if 550<=k<=650:
                    out['historical_classic']+=int(event['classic'])
                    out['historical_all']+=int(event['all_geometry'])
            results.append(dict(cohort=cohort,arm=arm,seed=seed,windows=len(data),**out))
        group=[r for r in results if r['cohort']==cohort]
        totals.append(dict(cohort=cohort,training_runs=len(group),windows=sum(r['windows'] for r in group),
                     **{m:sum(r[m] for r in group) for m in metrics}))
    write_rows(OUTPUT/'phase_window_counts_independent.csv',results)
    write_json(OUTPUT/'phase_dynamics_control_certificate.json',dict(source='native uncentered per-document L5 K, all consumer pairs, gradient and LM loss by update',
        computations=totals,unit='25-update windows, individual runs for each seed and architecture',
        thresholds=dict(absolute_loss_decline=.10,extra_loss_decline=.05,grad_ratio=1.5,top1_drop=.05,top8_overlap_below=.85)))
    print(totals,flush=True)


if __name__=='__main__':run()
