"""Loss identities and crossed availability of new keys/values. Positive = current rule better."""
from pathlib import Path
import numpy as np, csv, json, hashlib
from scipy.stats import t
from measure import OUT
REPORT=Path(__file__).resolve().parents[4]/'daily_research_reports/1216/loop_literature'
raw=json.loads((OUT/'mass.json').read_text())
refs={}
for file in ('pooled','token'):
    for row in csv.DictReader((REPORT/(file+'.csv')).open(encoding='utf-8-sig')):
        if row['condition']=='cum-instant':
            refs[row['panel'],row['group']]=row
a=[]
for i,s in enumerate((5,11)):
    f=OUT/f'mass{s}.npz'
    assert hashlib.sha256(f.read_bytes()).hexdigest()==raw['panels'][i]['sha']
    a.append(dict(np.load(f)))
out=[]
def factors(arr):
    ii,ic,ci,cc=[arr[tag] for tag in ['ii','ic','ci','cc']]
    k=.5*((ci-ii)+(cc-ic))
    v=.5*((ic-ii)+(cc-ci))
    assert np.allclose(k+v,cc-ii,atol=1e-10)
    return {'total':cc-ii,'K':k,'V':v,'V-K':v-k,'interaction':cc-ic-ci+ii,
            'K_given_Vi':ci-ii,'K_given_Vc':cc-ic,'V_given_Ki':ic-ii,'V_given_Kc':cc-ci}
for p,z in zip(('C','D','CD'),[*a,{k:np.concatenate([m[k] for m in a]) for k in a[0]}]):
    low=z['low'];seen=z['seen']
    cols={k:v.astype('float64') for k,v in z.items() if k not in ['low','seen']}
    n=len(low)
    full=factors(cols)
    for group,mask in [('all',np.ones_like(low)),('low',low),('low_seen',low&seen),('low_new',low&~seen)]:
        def add(part,k,x):
            mu=x[mask].mean()
            u=((x-mu)*mask).sum(1)/mask.sum()
            w=t.ppf(.975,n-1)*np.linalg.norm(u)*np.sqrt(n/(n-1))
            if part=='nll' and k=='total':
                ref=refs[p,group]
                assert int(ref['n'])==mask.sum()
                assert all(abs(float(ref[t])-v)<1e-10 for t,v in [('mean',mu),('lo',mu-w),('hi',mu+w)])
            out.append(dict(panel=p,group=group,n=mask.sum(),component=part,contrast=k,mean=mu,lo=mu-w,hi=mu+w))
        for k,x in full.items():add('nll',k,x)
        if group=='all':continue
        for subset in ['low','new']:
            if subset=='new' and group!='low_new':continue
            mass=factors({k:cols[k+'_'+subset] for k in ('ii','ic','ci','cc')})
            for k in full:
                add('mass_'+subset,k,mass[k])
                add('within_'+subset,k,full[k]-mass[k])
with (REPORT/'decomposition.csv').open('w',encoding='utf-8-sig') as f:
    w=csv.DictWriter(f,list(out[0]));w.writeheader();w.writerows(out)
for z in out:
    if z['group'] not in ('all','low','low_new'):continue
    if z['contrast']!='total' and (z['component']!='nll' or z['contrast'] not in ('K','V','V-K','interaction')):continue
    print(z['panel'],z['group'],z['component'],z['contrast'],' '.join('%+.6f'%z[k] for k in ('mean','lo','hi')))
