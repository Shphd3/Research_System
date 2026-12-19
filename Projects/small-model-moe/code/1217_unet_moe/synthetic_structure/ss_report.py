"""Recompute paired outcomes from per-example predictions, not logged averages."""
import argparse
import itertools
import shutil
from pathlib import Path

from ss_tasks import *
import pandas as pd
import torch

METRICS = ('auc','seen','seen_nll','zero','zero_base','zero_modify','zero_nll',
           'zero_base_nll','zero_modify_nll','old','old_risk','after','after_zero','drop','after_risk')


def collect(selector):
    tag,_,keep = selector.partition(':')
    m = verify(tag)
    if keep:
        wanted = set(keep.split(','))
        assert wanted<=set(r['mode'] for r in m['records'])
        m['records'] = [r for r in m['records'] if r['mode'] in wanted]
    src = ROOT/tag
    meta = read(src/'config.json')
    slug = meta['data']
    data = verify('inputs/'+slug)
    assert sha(ROOT/'inputs'/slug/'manifest.json')==meta['digest']
    rows,history = [],[]
    for record in data['records']:
        w = record['w']
        v = np.load(ROOT/'inputs'/slug/f'w{w}.npz')
        a,x = v['test_plan'],v['test_raw']
        old = a<4
        given = v['allowed'][a-4,x]
        for arm in m['records']:
            if arm['w']!=w: continue
            q = src/'train'/arm['name']
            cell = arm['cell']
            info = read(q/'metrics.json')
            assert arm['sha']==info['sha']==sha(q/'final.pt')
            ck = torch.load(q/'final.pt',map_location='cpu',weights_only=False)
            assert (ck['step'],ck['tokens'])==(END,BATCH*END)
            assert np.array_equal(ck['history'],np.load(q/'updates.npz')['rows'])
            assert ck['config']['target']==record['targets'][cell]
            y = v[cell][a,x]
            split = (v['role_'+cell][a,x] if 'role_'+cell in v else v['split'][x])
            masks = dict(old=old,seen=(~old)&given,zero=(~old)&~given)
            for name in ('seen','zero'):
                for b,k in enumerate(('base','modify')):
                    masks[name+'_'+k] = masks[name]&(split==b)
            raw = ck['outputs']
            important = dict(source=tag,w=w,reader=record['lector'],cell=cell,mode=arm['mode'])
            score = {}
            for step,name in GRID.items():
                out = raw[name]
                right = out['pred']==y
                arow = {}
                for label,ix in masks.items():
                    arow[label] = float(right[ix].mean())
                    arow[label+'_nll'] = float(out['nll'][ix].mean())
                    arow[label+'_n'] = int(ix.sum())
                if 'hard_pred' in out:
                    for label,ix in masks.items():
                        arow['hard_'+label] = float((out['hard_pred'][ix]==y[ix]).mean())
                        arow['hard_'+label+'_nll'] = float(out['hard_nll'][ix].mean())
                    arow['direct_old'] = float(out['direct'][old].astype('f4').mean())
                    arow['direct_new'] = float(out['direct'][~old].astype('f4').mean())
                for g,ref in [('old','old'),('seen','x16'),('zero','x16')]:
                    if name!='review' and g!='old':continue
                    ok = masks[g]&(raw[ref]['pred']==y)
                    arow[g+'_was_right'] = int(ok.sum())
                    arow[g+'_lost'] = int((ok&~right).sum())
                    if ok.any(): arow[g+'_risk'] = arow[g+'_lost']/arow[g+'_was_right']
                for key,value in arow.items():
                    if not key.startswith(('hard_','direct_')):
                        assert abs(info['eval'][name][key]-value)<1.e-6
                history.append(dict(**important,**arow,step=step,targets=step*BATCH,stage=name))
                score[name] = arow
            rev = score['review']
            row = dict(**important,**score['x16'],warm=score['old']['old'],
                       auc=np.mean([score[f'x{i}']['seen'] for i in EXPOSURES]),
                       auc_nll=np.mean([score[f'x{i}']['seen_nll'] for i in EXPOSURES]),
                       after=rev['seen'],after_zero=rev['zero'],after_old=rev['old'],
                       drop=score['x16']['seen']-rev['seen'],after_risk=rev['seen_risk'],
                       after_lost=rev['seen_lost'],after_was_right=rev['seen_was_right'],
                       params=info['budget']['total'],trainable=info['budget']['trainable'],
                       mac=info['budget']['linear_mac_executed'],time=info['updates'],wall=info['wall'])
            if 'hard_pred' in raw['x16']:
                row.update(hard_auc=np.mean([score[f'x{i}']['hard_seen'] for i in EXPOSURES]),
                           hard_after=rev['hard_seen'],hard_after_zero=rev['hard_zero'],hard_warm=score['old']['hard_old'])
            rows.append(row)
    assert len(rows)==len(m['records'])
    print('verified',tag,len(rows),'warm minimum',min(z['warm'] for z in rows),flush=True)
    return pd.DataFrame(rows),pd.DataFrame(history),slug


def statistics(d):
    n = len(d)
    samples = np.random.default_rng(771001).integers(0,n,(20000,n))
    vals = d[samples].mean(1)
    lo,hi = np.quantile(vals,[.025,.975])
    return dict(delta=d.mean(),low=lo,high=hi,wins=int((d>0).sum()),losses=int((d<0).sum()),n=n)


def compare(df,baselines=('flat0','flat')):
    items = []
    idx = df.set_index(['mode','cell','w']).sort_index()
    methods = sorted(set(df['mode']))
    for ref in baselines:
        if ref not in methods: continue
        for m in methods:
            if m==ref: continue
            cols = list(METRICS)
            a,b = idx.loc[m,cols],idx.loc[ref,cols]
            assert a.index.equals(b.index)
            u = a-b
            slices = {c:u.loc[c] for c in sorted(set(u.index.get_level_values('cell')))}
            if set(slices)==set(CELLS):
                slices['N'] = .5*(slices['c1n1']-slices['c1n0']+slices['c0n1']-slices['c0n0'])
                slices['C'] = .5*(slices['c1n1']-slices['c0n1']+slices['c1n0']-slices['c0n0'])
                slices['CN'] = (slices['c1n1']-slices['c0n1']-slices['c1n0']+slices['c0n0'])
            for cell,sub in slices.items():
                for key in cols:
                    items.append(dict(mode=m,ref=ref,cell=cell,key=key,**statistics(sub[key].to_numpy())))
    return pd.DataFrame(items)


def report(name,tags,baselines):
    torch.set_num_threads(1)
    root = ROOT/'analysis'/name
    root.mkdir(parents=True)
    ids = [t.split(':')[0] for t in tags]
    strict(['um1217_'+t for t in ids],root/'access.json')
    rows,hist,slugs = zip(*(collect(t) for t in tags))
    assert len(set(slugs))==1
    df = pd.concat(rows,ignore_index=True)
    assert not df.duplicated(['mode','cell','w']).any()
    df.to_csv(root/'arms.csv',index=False)
    pd.concat(hist,ignore_index=True).to_csv(root/'trajectory.csv',index=False)
    g = df.groupby(['cell','mode'])
    g.mean(numeric_only=True).to_csv(root/'means.csv')
    counts = ['old_was_right','old_lost','after_was_right','after_lost']
    g[counts].sum().to_csv(root/'counts.csv')
    compare(df,baselines).to_csv(root/'paired.csv',index=False)
    shutil.copyfile(HERE/'ss_report.py',root/'ss_report.py')
    seal(root,dict(tags=tags,sha={tag:sha(ROOT/tag/'manifest.json') for tag in ids},
                   controls=baselines,draws=20000,seed=771001,worlds=sorted(df.w.unique().tolist())))


if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('name')
    a.add_argument('tags',nargs='+')
    a.add_argument('--against',nargs='+',default=['flat0','flat'])
    o=a.parse_args()
    report(o.name,o.tags,o.against)

