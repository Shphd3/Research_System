"""Summarize same-world contrasts. No confirm inference from development data."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from data import DEV, CONFIRM, write

def read(p):
    return json.loads(p.read_text())

def time_bounds(tp,tc):
    if tp is None and tc is None:
        return (-np.inf,np.inf)
    if tc is None:
        return (67584-tp,np.inf)
    if tp is None:
        return (-np.inf,tc-67584)
    return (tc-tp,tc-tp)

def interval(bounds,threshold):
    assert len(bounds)==12
    l,h=map(sorted,zip(*bounds))
    low,high=l[1],h[10]
    finite=lambda x: float(x) if np.isfinite(x) else None
    return dict(lower=finite(low),upper=finite(high),median_bounds=[finite(np.median(l)),finite(np.median(h))],
                null_endpoint_means='unbounded',threshold=threshold,meets=bool(low>=threshold),
                direction='positive' if low>0 else 'negative' if high<0 else 'unresolved',
                small=bool(-threshold<low<=high<threshold),benefit_excluded=bool(high<threshold))

def row(base,seed,arm):
    work=base/str(seed)/arm
    train=read(work/'completed.json')
    assert train['tokens']==65536 and train['step']==train['tb_events_per_tag']==1024
    r=dict(seed=seed,arm=arm,tokens=train['tokens'],T=train['cross']['80'],elapsed=train['elapsed'])
    if arm in 'UD':
        metrics=read(work/'readout.json')
        frame=pd.read_parquet(work/'retrieval.parquet')
        for tag in ('regular','rare'):
            group=frame[frame.panel==tag]
            m=metrics[tag]
            assert len(group)==m['n']==(4096 if tag=='rare' else 6144)
            for a in ('G','F','O','M','S','raw'):
                assert int((group[a+'_row']==group.target).sum())==m[a]['n']
                for field in ('R','hit','ce','answer','both'):
                    r[f'{tag}_{a}_{field}']=m[a][field]
            assert m['d2']==(m['G']['n']-m['F']['n'])/len(group)
        rare=metrics['rare']
        r.update(d2=rare['d2'],win=rare['win'],lost=rare['lost'],delta_ce=rare['ce_gain'],
                 alias0=rare['alias_deltas'][0],alias1=rare['alias_deltas'][1])
        if (work/'swap.json').is_file():
            sw=read(work/'swap.json')
            r.update(d3=sw['d3'],eligible=sw['qualified'],pref_delta=sw['pref_delta'])
    return r

def summarize(root):
    gate=read(root/'dev.json')
    confirm=(root/'confirmed.json').exists()
    assert not confirm or gate['ready']
    base=root/('confirm' if confirm else 'dev')
    seeds=list(CONFIRM if confirm else DEV)
    rows=[row(base,k,a) for k in seeds for a in 'UPCD' if (base/str(k)/a/'completed.json').exists()]
    df=pd.DataFrame(rows)
    df.to_csv(base/'worlds.csv',index=False)
    main=df[df.arm=='U']
    assert main.seed.tolist()==seeds
    if not confirm:
        assert gate['ready']==bool(((main.regular_raw_hit>=.5)&(main.regular_raw_answer>=.7)).all())
        result=dict(stage='DEV_ONLY',gates=gate,confirm=False,worlds=seeds,
                    action='stop_before_confirmation' if not gate['ready'] else 'see_stage_eligibility',
                    hypotheses='not adjudicated')
    else:
        assert df[df.arm=='D'].seed.tolist()==seeds
        result=dict(stage='CONFIRM',worlds=seeds)
        result['H2']=interval([(x,x) for x in main.d2],.02)
        med=lambda x:float(x.median())
        result['guards']=dict(G_over_M=med(main.rare_G_hit-main.rare_M_hit)>0,
             G_over_S=med(main.rare_G_hit-main.rare_S_hit)>0,
             aliases=min(med(main.alias0),med(main.alias1))>0,answer=med(main.delta_ce)>=.01,
             regular_F=med(main.regular_G_ce-main.regular_F_ce)<=.01,
             regular_raw=med(main.regular_G_ce-main.regular_raw_ce)<=.01)
        if gate['H1']:
            results={}
            for q in ('70','80','90'):
                bounds=[]
                for seed in seeds:
                    times=[read(base/str(seed)/a/'train.json')['cross'][q] for a in 'PC']
                    bounds.append(time_bounds(*times))
                results[q]=interval(bounds,4096)
            result['H1']=results
        if gate['H3']:
            s=interval([(x,x) for x in main.d3],.05)
            s.update(qualified=bool(main.eligible.eq(True).all()),positive_preference=med(main.pref_delta)>0)
            if not s['qualified']:
                s.update(meets=False,direction='diagnostic_only')
            result['H3']=s
        result['routing_candidate']=bool(result['H2']['meets'] and all(result['guards'].values()) and
                 gate['H3'] and result['H3']['meets'] and result['H3']['positive_preference'])
    write(base/'decision.json',result)
    print(result,flush=True)

