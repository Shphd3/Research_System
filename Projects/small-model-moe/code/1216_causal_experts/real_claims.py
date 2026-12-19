"""Enforce locked superiority rules table by table, rerunning arithmetic from raw document totals."""
import csv
import json
import shutil
import sys

import numpy as np

from real_results import verify,dump
from util import HERE,ROOT,sha,save,seal

GATES=('all','tail','tail_new','novel_choice')
SLICES=('freq','all','tail','tail_seen','tail_new','novel_choice','last5_new','word_0_10','word_0_10_new','cloze_all')


def contrast(left,right,ci_left,ci_right):
    x=np.asarray(left,dtype='float64')
    y=np.asarray(right,dtype='float64')
    assert 1<x.size==y.size and x.ndim==y.ndim==1
    diff=x-y
    lo,hi=np.quantile(ci_left-ci_right,[.025,.975])
    assert np.isfinite(diff).all() and np.isfinite([lo,hi]).all()
    return dict(left_mean=float(x.mean()),right_mean=float(y.mean()),delta=float(diff.mean()),
                lo=float(lo),hi=float(hi),negative=int((diff<0).sum()),positive=int((diff>0).sum()),
                seeds=len(x),sd=float(diff.std(ddof=1)))


def is_win(point,group,needed):
    return bool(point['delta']<0 and (group not in ('all','tail_new') or
                  (point['hi']<0 and point['negative']>=needed)))


def records(path,arms,seeds):
    for group in ['text','cloze']:
        with np.load(path/(group+'_documents.npz')) as data:
            assert data['modes'][0]=='raw' and data['metrics'][0]=='nll'
            assert set(arms)==set(data['models']) and data['seeds'].tolist()==seeds
            idx=[data['models'].tolist().index(a)for a in arms]
            names=data['labels'].tolist()
            count=data['counts'].sum(axis=1)
            sums=data['sums'][:,:,0,0,:,:].sum(axis=-1,dtype='float64')
        draws=np.load(path/(group+'_paired_bootstrap.npy'),mmap_mode='r')[:,0,0]
        assert draws.shape==(len(arms),len(names),2000)
        for j,k in enumerate(names):
            if k in SLICES:yield k,(int(count[j]),sums[idx,:,j]/count[j],draws[idx,j])


def recompute(path,plan,needed):
    idx=json.load(open(path/'index.json'))
    seeds=idx['seeds'];arms=plan['arms']
    assert 2<=needed<=len(seeds) and set(arms)==set(idx['arms'])
    vals=dict(records(path,arms,seeds))
    assert set(vals)==set(SLICES)
    assert all(np.isfinite(v).all() and np.isfinite(z).all() for n,v,z in vals.values())
    assert vals['tail_new'][0]==vals['novel_choice'][0]
    counts={}
    for row in csv.DictReader(open(path/'seeds.csv')):
        k=row['group']
        if k not in SLICES or row['mode']!='raw' or row['metric']!='nll':continue
        i,s=arms.index(row['arm']),seeds.index(int(row['seed']))
        assert (k,i,s) not in counts
        counts[k,i,s]=1
        assert int(row['n'])==vals[k][0]==idx['groups'][k]
        assert abs(float(row['value'])-vals[k][1][i,s])<1.e-10
    assert len(counts)==len(vals)*len(arms)*len(seeds)
    pairs={}
    grouped=[]
    contrast_rows=[]
    for name,i,refs in plan['groups']:
        assert refs and i not in refs and len(set(refs))==len(refs)
        flags={}
        for j in refs:
            gates=[]
            for k,(n,s,d) in vals.items():
                v=contrast(s[i],s[j],d[i],d[j])
                if k in GATES and not is_win(v,k,needed):gates.append(k)
                pairs[i,j,k]=v
            # For first occurrences the within-candidate NLL can be removed exactly.
            for k in SLICES:
                v=pairs[i,j,k]
                contrast_rows.append(dict(family=name,left=i,right=j,metric=k,n=vals[k][0],
                     ok=int(is_win(v,k,needed)) if k in GATES else '',**v))
            flags[j]=','.join(gates)
        grouped.append(dict(family=name,left=i,primary=int(name in plan['primary']),
                        required=len(flags),success=sum(not v for v in flags.values()),
                        passed=int(not any(flags.values())),failures=json.dumps({k:v for k,v in flags.items() if v})))
    # Cross-check every independent locked comparison against the corresponding general table.
    verified=set(); position={a:i for i,a in enumerate(arms)}
    for row in csv.DictReader(open(path/'paired.csv')):
        if row['mode']!='raw' or row['vs_mode']!='raw' or row['metric']!='nll':continue
        key=(position[row['arm']],position[row['vs']],row['group'])
        if key not in pairs:continue
        assert key not in verified
        for k in ('delta','negative','positive','lo','hi','sd','seeds'):
            assert abs(float(row[k])-pairs[key][k])<1.e-9,(key,k,row[k],pairs[key][k])
        verified.add(key)
    assert verified==set(pairs)
    means=[]
    for i,a in enumerate(arms):
        r=dict(id=i,arm=a)
        for k,(n,s,_) in vals.items():
            r[k]=float(s[i].mean())
        r['probability_mass_nll']=r['tail_new']-r['novel_choice']
        means.append(r)
    return means,grouped,contrast_rows


def run(stage,needed=None):
    root=ROOT/(stage+'_summary')
    verify(root)
    f=HERE/'recipes'/(stage+'_comparisons.json')
    p=json.load(open(f))
    spec=json.load(open(ROOT/'remote'/stage/'release'/(stage+'.json')))
    assert p['tag']==stage and spec['contrast_keys']==p['arms']
    if needed is None:
        assert len(spec['seeds'])==5
        needed=4
    a,b,c=recompute(root,p,needed)
    d=ROOT/(stage+'_claims')
    d.mkdir()
    shutil.copy(f,d);shutil.copy(__file__,d)
    for name,rows in [('means',a),('verdicts',b),('comparisons',c)]:dump(d/(name+'.csv'),rows)
    seal(d,dict(stage=stage,summary=sha(root/'manifest.json'),required=needed,criteria=list(GATES),
                version='all raw, paired runs and aligned documents, lower NLL is better'))
    for r in b:
        print(r['family'],r['left'],r['success'],'/',r['required'])


if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else None)

