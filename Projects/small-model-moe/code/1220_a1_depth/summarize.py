"""Article-paired summaries, fixed quartile groups and half-sample checks."""
import csv,json,os
from pathlib import Path
import numpy as np
A=Path(os.environ['A'])/'results'
STEPS=[1000,50000,1422500]
arms=['A256','A528','A768','B','C']
def ci_table(d,rng):
    vals=np.array(list(d.values()),dtype=np.float64).T
    n=len(vals)
    idx=rng.integers(n,size=(4000,n))
    w=np.array([np.bincount(ix,minlength=n) for ix in idx])/n
    m=vals.mean(0)
    lo,hi=np.percentile(w@vals,[2.5,97.5],axis=0)
    return {k:dict(mean=u,lo=a,hi=b) for k,u,a,b in zip(d.keys(),m,lo,hi)}
def contrast(groups,measure,rng):
    i=np.argsort(groups,kind='stable')
    h=len(i)//4
    a,b=measure[i[-h:]],measure[i[:h]]
    delta=a[rng.integers(h,size=(4000,h))].mean(1)-b[rng.integers(h,size=(4000,h))].mean(1)
    lo,hi=np.percentile(delta,[2.5,97.5])
    return dict(top=a.mean(),bottom=b.mean(),gap=a.mean()-b.mean(),lo=lo,hi=hi)
def splitdiff(groups,measure):
    i=np.argsort(groups)
    h=len(i)//4
    return (measure[i[-h:]].mean()-measure[i[:h]].mean())
def process(step):
    d=np.load(A/f'{step}.npz')
    m=json.loads((A/f'{step}.json').read_text())
    assert len(set(map(tuple,m['starts'])))==1280
    rng=np.random.default_rng(1220)
    rows=[]
    detail={'base':d['base'].mean(),'step':step,'rounds':[]}
    cond=[]
    for r in range(1,5):
        name=f'r{r}_'
        raw={k[len(name):]:d[k] for k in d.files if k.startswith(name)}
        for t in ['delta','v','read','kl','first16']:
            raw['G_'+t]=raw['A528_'+t]-raw['B_'+t]
            raw['L_'+t]=raw['C_'+t]-raw['B_'+t]
        # The common excess is the C minus B reconstruction gap before FP16 rounding.
        assert np.max(abs(raw['xt']-raw['L_v']))<1e-5
        cond.append(raw)
        vals=ci_table(raw,rng)
        q={}
        for x in ['x','xt','pr']:
            for y in ['G_delta','L_delta','A528_delta','L_kl']:
                t=contrast(raw[x],raw[y],rng)
                t['halves']=[splitdiff(raw[x][h:h+512],raw[y][h:h+512]) for h in [0,512]]
                q[x+'_'+y]=t
        detail['rounds'].append({'r':r,'metrics':vals,'groups':q})
        row={'step':step,'round':r,'base':d['base'].mean()}
        row.update({k:v['mean'] for k,v in vals.items()})
        row.update({'pooled_'+k:v for k,v in m['eval'][r-1].items() if k!='spectrum'})
        rows.append(row)
    detail['4minus1']=ci_table({k:cond[3][k]-cond[0][k] for k in cond[3]},rng)
    detail['adjacent']=[ci_table({k:cond[j+1][k]-cond[j][k] for k in ['pr','x','A528_delta','B_delta','G_delta','L_delta']},rng) for j in range(3)]
    (A/f'stats_{step}.json').write_text(json.dumps(detail,indent=1))
    print('step',step,'base',detail['base'])
    for row in rows:
        print(row['round'],*(f'{row[k]:.6f}' for k in ['pr','pooled_pr','pooled_d90','x','A256_delta','A528_delta','A768_delta','B_delta','C_delta','G_delta','L_delta']))
    return rows
if __name__=='__main__':
    rows=[]
    for step in STEPS:
        if (A/f'{step}.npz').is_file():rows+=process(step)
    if rows:
        with open(A/'rounds.csv','w') as f:
            w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

