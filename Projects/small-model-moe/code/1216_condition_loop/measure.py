"""Shared, deterministic summaries. Worlds, not prompts/items, are independent."""
import csv,json,os,sys,hashlib,itertools
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path('/data/250010109/MoE_Router/experiments/1216_condition_loop')
OUT=ROOT/'analysis'
def load(p):return json.loads(Path(p).read_text())
def immutable(p,obj):
    t=json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False,default=lambda v:v.item())+'\n'
    if p.exists():assert json.loads(p.read_text())==json.loads(t)
    else:p.write_text(t)
def bootstrap(a,seed=121612):
    v=np.array(a,dtype=float)
    assert len(v)>0 and np.isfinite(v).all()
    n=len(v)
    m=np.random.default_rng(seed).integers(n,size=(20000,n))
    alpha=0.05/(2 if seed==121608 else 3)
    lo,hi=np.quantile(v[m].mean(1),[alpha/2,1-alpha/2])
    return dict(n=n,mean=float(v.mean()),sd=float(v.std(ddof=1)) if n>1 else 0.,pos=int((v>0).sum()),neg=int((v<0).sum()),zero=int((v==0).sum()),low=float(lo),high=float(hi),min=float(v.min()),max=float(v.max()))
def effect(a,seed=121612,threshold=2):
    h=bootstrap(a,seed)
    h['positive']=h['n']==12 and h['mean']>=threshold and h['pos']>=10 and h['low']>0
    h['negative']=h['n']==12 and h['mean']<=-threshold and h['neg']>=10 and h['high']<0
    return h
def verified(root):
    cert=load(root.parent/'release'/root.name/'certificate.json')
    assert cert['platform']['state']=='SUCCEEDED'
    members=load(ROOT/'registry'/(cert['outputs'][-1]+'.json'))['members']
    for d in members:
        if Path(d['path']).suffix in ('.npz','.csv','.json'):
            h=hashlib.sha256(Path(d['path']).read_bytes()).hexdigest()
            assert h==d['sha256'],d['path']
    return cert
def store(base,label,d):
    data=d if isinstance(d,pd.DataFrame) else pd.DataFrame(d)
    assert len(data)
    file=base/(label+'.csv')
    data.to_csv(file,index=False,lineterminator='\n')
    return data
