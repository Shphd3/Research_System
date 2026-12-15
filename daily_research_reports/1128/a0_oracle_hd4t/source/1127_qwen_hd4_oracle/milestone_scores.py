import csv,json,numpy as np
from pathlib import Path
from evaluate import EVAL,BINS,EVAL_SHA
from score import bins
def compare(out,step,tokens):
    num=1024;targets=np.load(EVAL,mmap_mode='r')[1:].reshape(num,-1)
    weights=[np.ones_like(targets,dtype=bool),bins()[targets]==3,np.load(BINS,mmap_mode='r')[:,:3].sum(1).reshape(num,-1)]
    denom=np.stack([w.sum(1) for w in weights]);refs=Path(__file__).resolve().parent.parent/'1125_sd_moe/runs-14-2x2';scores={}
    for name,folder in [(out.name,out),('A0',refs/'A0'),('R005',refs/'R005')]:
        for rec in sorted(folder.glob('eval_*.json')) + sorted((Path(__file__).resolve().parent/'references'/name).glob('eval_*.json')):
            meta=json.load(rec.open());f=rec.parent/rec.name.replace('eval','positions').replace('json','npz')
            if meta.get('tokens')!=tokens or meta.get('eval_token_sha256')!=EVAL_SHA or not f.exists():continue
            z=np.load(f);loss=z['loss'].reshape(1024,-1).astype('float64')
            scores[name]=np.stack([(loss*w).sum(1) for w in weights]);break
    rows=[];draw=np.random.default_rng(17).integers(1024,size=(1000,1024))
    for name in [out.name,'A0','R005']:
        if name not in scores:
            rows.append(dict(model=name,status='no measured checkpoint at this exact token count'));continue
        values=scores[name].sum(1)/denom.sum(1)
        row=dict(model=name,status='measured',nll=values[0],rare_ppl=np.exp(values[1]),sae_low=values[2])
        if name!=out.name:
            delta=scores[out.name]-scores[name]
            for i,k in enumerate(['overall','rare','sae_low']):
                row[k+'_delta']=delta[i].sum()/denom[i].sum();lo,hi=np.quantile(delta[i,draw].sum(1)/denom[i,draw].sum(1),[.025,.975]);row[k+'_lo']=lo;row[k+'_hi']=hi
        rows.append(row)
    fn=out/f'paired_{tokens}.csv';tmp=fn.with_suffix('.tmp')
    with tmp.open('w') as f:
        w=csv.DictWriter(f,fieldnames=sorted(set().union(*(r.keys() for r in rows))));w.writeheader();w.writerows(rows)
    tmp.replace(fn)
