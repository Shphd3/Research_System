"""Summarize matched attention perturbations, preserving separate training shards and seed denominators."""
import argparse
import csv
from io import StringIO
import json
from pathlib import Path

import numpy as np

from interference import ROOT, GROUPS, RADII, read, save


def summarize(folder):
    plan=read(folder/'samples.json')
    use=plan['splits']['validation'];lookup={v:i for i,v in enumerate(use['absolute_rows'])}
    pos={g:np.array([lookup[r[0]] for r in use['ids_and_positions'][g]['records']]) for g in GROUPS}
    rng=np.random.default_rng(88271);nrows=len(lookup);slots=rng.integers(0,nrows,(4000,nrows))
    metrics=[]
    for f in sorted(folder.glob('*_s*.json')):
        a=read(f)
        for kg,d in a['directions'].items():
            for radius in RADII:
                val=d['radii'][str(radius)]
                for g in GROUPS:
                    dt=val['descent'][g];values=np.asarray(dt['delta_nll_by_selected_position'])
                    ids=pos[g];assert len(ids)==len(values) and abs(float(values.mean())-dt['mean_delta_nll'])<1e-10
                    totals=np.bincount(ids,weights=values,minlength=nrows);n=np.bincount(ids,minlength=nrows)
                    low,hi=np.quantile(totals[slots].sum(1)/n[slots].sum(1),[.025,.975]);deriv=val['central_derivative'][g]
                    metrics.append(dict(arm=a['arm'],seed=a['seed'],radius=radius,gradient_group=kg,test_group=g,
                        delta_nll=dt['mean_delta_nll'],ascent_delta_nll=val['ascent'][g]['mean_delta_nll'],
                        window_resample_95_low=float(low),window_resample_95_hi=float(hi),
                        predicted_derivative=d['validation_predicted_derivative_along_descent'][g],
                        central_derivative=deriv,gradient_cos=d['validation_cosine_with_train_gradient'][g],
                        val_count=dt['n'],train_count=plan['splits']['gradient']['ids_and_positions'][kg]['selected']))
    s=StringIO();writer=csv.DictWriter(s,fieldnames=list(metrics[0]));writer.writeheader();writer.writerows(metrics)
    (folder/'summary.csv').write_text(s.getvalue())
    checks={};arms={}
    for radius in RADII:
        rows=[v for v in metrics if v['radius']==radius]
        by_model={}
        for v in rows:
            by_model.setdefault((v['arm'],v['seed']),{})[(v['gradient_group'],v['test_group'])]=v['delta_nll']
        estimated=[abs(v['central_derivative']-v['predicted_derivative']) for v in rows]
        checks[str(radius)]={'n':len(by_model),'head_improves_head_worsens_tail':sum(
            x['head','head']<0 and x['head','tail']>0 for x in by_model.values()),
            'tail_improves_tail_worsens_head':sum(x['tail','tail']<0 and x['tail','head']>0 for x in by_model.values()),
            'all_gradient_direction_signs_match_centered_slope':all(v['predicted_derivative']*v['central_derivative']>0 for v in rows),
            'median_abs_gradient_minus_centered_derivative':float(np.median(estimated)),
            'max_abs_gradient_minus_centered_derivative':max(estimated)}
        arms[str(radius)]={}
        for arm in sorted({r['arm'] for r in rows}):
            d={};arms[str(radius)][arm]=d
            for tg in GROUPS:
                for gg in GROUPS:
                    values=[r['delta_nll'] for r in rows if r['arm']==arm and r['gradient_group']==gg and r['test_group']==tg]
                    d[gg+'_to_'+tg]={'mean':float(np.mean(values)), 'min':min(values), 'max':max(values),'seeds':len(values)}
    save(folder/'summary.json',dict(definition='Fixed gradient, same absolute parameter Euclidean displacement; sign increases worsen held-out NLL.',
        bootstrap='Post hoc descriptive 4000 resamples of 48 held-out windows, weighted by number of retained positions within selected windows; common resamples across models; this conditions on the estimated training gradient.',
        checks=checks,arm_effects=arms,paired_seed_rows='summary.csv'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('folder',type=Path);args=p.parse_args();summarize(args.folder)
