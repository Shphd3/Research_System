"""Confirm earliest eligible windows directly from every saved loss and independent max-filter."""
from pathlib import Path
import sys,json,csv,itertools
from collections import defaultdict
import numpy as np
from scipy.ndimage import maximum_filter1d
from natural_stream import WORK,dump,sha,fcsv
def read(f):return list(csv.DictReader(open(f)))
def q(a):return np.quantile(a,[.025,.5,.975])
def run(path):
    d=WORK/'finite2';initial=WORK/'finite1'
    out=WORK/path;out.mkdir()
    dt=np.dtype([('loss','f8'),('public','f8'),('id','i4'),('clips','i4')])
    sets=read(d/'arms.csv');arms=[z['arm'] for z in sets]
    ttable=[];dist=[];manifest=[]
    for seed in range(121301,121333):
        tab=read(d/f'{seed}_thresholds.csv')
        count=read(d/f'{seed}_counts.csv')
        assert int(count[0]['c'])+sum(int(o['tail']) for o in count)==8192*int(count[0]['t'])
        dist+=count
        for a in arms:
            p=d/f'{seed}_{a}.trace'
            hash2=sha(p);assert hash2==sha(initial/p.name)
            data=np.fromfile(p,dt)
            base=data['loss']
            assert np.isfinite(base).all() and np.isfinite(data['public']).all()
            n=len(data);good=np.maximum.accumulate(data['public'])<=.001
            above=maximum_filter1d(base,size=100,origin=49)[99:]
            above=np.where(good[99:],above,np.inf)
            one=np.minimum.accumulate(np.where(good,base,np.inf))
            hundred=np.minimum.accumulate(above)
            windows=[z for z in tab if z['arm']==a]
            assert len(windows)==14
            for r in windows:
                e=float(r['eps'])
                w1=int(np.searchsorted(-one,-e))
                w2=int(np.searchsorted(-hundred,-e))
                i=w1+1 if w1<len(one) else 0
                j=w2+1 if w2<len(hundred) else 0
                assert int(r['first'])==i and int(r['start'])==j and int(r['final'])==n,(seed,a,e,i,j,r)
                if j:assert base[w2:w2+100].max()<=e and int(r['confirm'])==j+99
                if i:r.update(bottleneck=int(data['id'][i-1]),first_C=data['public'][i-1])
                else:r.update(bottleneck='',first_C='')
                ttable.append(r)
            manifest.append(dict(seed=seed,arm=a,steps=n,sha256=hash2,rcmax=data['public'].max(),min_loss=base.min(),min100=hundred[-1]))
            if seed==121301 and a in ('M','QKhalf','Vhalf','D'):
                saved=np.unique(np.r_[np.arange(min(20000,n)),np.arange(0,n,50)])
                np.savez_compressed(out/f'example_{a}.npz',steps=saved+1,curve=data[saved])
    assert len(ttable)==32*12*14
    fcsv(out/'per_seed.csv',ttable);fcsv(out/'counts.csv',dist);fcsv(out/'trace_audit.csv',manifest)
    vals=defaultdict(dict)
    for r in ttable:
        key=r['arm'],float(r['eps'])
        vals[key][int(r['seed'])]=r
    summ=[]
    compare=[('D',a) for a in arms]+[('isolate','groups'),('groups','rates'),('rates','M'),('QKonly','M'),('D_event','M'),('D_proxy','M'),('M','Vhalf'),('isolate','M')]
    for (a,b),e,mode in itertools.product(compare,sorted(set(m[1] for m in vals),reverse=True),['first','start','confirm']):
        def col(k,j):return np.array([int(z[j]) for _,z in sorted(vals[k,e].items())])
        x,y=col(a,mode),col(b,mode)
        record=dict(control=a,arm=b,eps=e,measure=mode,control_n=(x>0).sum(),pass_n=(y>0).sum(),both=((x>0)&(y>0)).sum(),n=len(x),
             ta=np.median(x) if all(x) else '',tb=np.median(y) if all(y) else '',faster=(x>y).sum() if all(x) and all(y) else '')
        for k in ['ratio','q025','q975','median_upper','ci_med_lo','ci_med_hi']:record[k]=''
        if all(x):
            if all(y):
                ratio=x/y
                record['q025'],record['ratio'],record['q975']=q(ratio)
                rr=np.random.default_rng(2098).choice(ratio,(3000,len(x)))
                record['ci_med_lo'],_,record['ci_med_hi']=q(np.median(rr,axis=1))
            bound=col(b,'final')+(-98 if mode=='start' else 1)
            record['median_upper']=np.median(x/np.where(y,y,bound))
        summ.append(record)
    fcsv(out/'summary.csv',summ)
    dump(out/'complete.json',dict(trajectory_count=len(manifest),cells=len(ttable),verified=True,max_public=max(r['rcmax'] for r in manifest),checks=sha(Path(__file__))))
    for r in summ:
        if r['control']=='D' and r['eps'] in (.01,.006,.005) and r['arm'] in ('M','Vhalf','QKhalf','Vonly','QKonly') and r['measure']=='start':
            print(r['arm'],r['eps'],r['pass_n'],round(r['ratio'] or 0,3))
if __name__=='__main__':run(sys.argv[1])
