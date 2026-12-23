from policy import *
from functools import lru_cache
o,l=map(Path,sys.argv[1:3])
assert len(sys.argv[3:])==8 and len(set(sys.argv[3:]))==8,"expected 8 cases, source cases.sh"
main=sys.argv[3:]
design=json.load(open(l/'structure.json'));plan=json.load(open(l/'policy.json'))
@lru_cache
def wt(n):return weights(n)
def pack(x):
    return batch(x).mean((1,2,3))
def loadp(s,case,what):
    f=o/f'{what}_{s}_{case}.npz'
    if not f.exists():return
    d={k:v.astype('f8') for k,v in np.load(f).items()}
    d={k:v.reshape(2,len(v)//2,*v.shape[1:]) for k,v in d.items()}
    return d
def record(rows,risks,cost,raw,case,s):
    n=cost['F'].shape[1];meta=dict(case=case,split=s,documents=2*n,positions=32*n)
    cols={k:pack(v) for k,v in cost.items()}
    pairs=[(k,'F') for k in ['H','V','G','W0','W16','Light','Q','Power','B8','src8','short0','short16','noOld0','noOld16']]
    pairs+=[(k,'src8') for k in ['zero8','raw8','B8','both','src9']]
    pairs+=[('raw9','src9'),('zero9','src9'),('noM8','noS8'),('noM9','noS9'),('B9','B8'),('skip9','skip8'),('raw8','B8')]
    pairs+=[(k,'H') for k in ['Light','Q','F']]
    pairs+=[('short0','noOld0'),('short16','noOld16'),('Light','short0'),('Light','short16')]
    for a,b in pairs:
        if a in cols and b in cols:cols[a+'_minus_'+b]=cols[a]-cols[b]
    rows+=ci(cols,wt(n//32),**meta,batches=n//32)
    for k,v in cost.items():
        extra={}
        if 'kl_'+k in raw:extra['kl']=raw['kl_'+k].mean()
        if 'flip_'+k in raw:extra['flip']=raw['flip_'+k].mean()
        risks.append(dict(**meta,code=k,mean=v.mean(),web=v[0].mean(),news=v[1].mean(),win=(v<0).mean(),tail_01=(v>.1).mean(),tail_1=(v>1).mean(),
                          quantile_99=np.quantile(v,.99),**extra))
def struct(case,s):
    v=loadp(s,case,'str')
    if v is None:return
    z=design[family(case)]
    x=arr(o,case,s)
    assert np.abs(x['A']-v['A']).mean()<.0001
    d={'B8':'B','src8':'source','raw8':'V0','zero8':'drop0','perp':'perp','parallel':'parallel','W0':'W0','W16':'W16'}
    d.update({k:z[k] for k in ['F','G','H','V']})
    cost={k:v[t] for k,t in d.items()}
    stats={'kl_'+k:v['kl_'+t] for k,t in d.items()}
    for k,m in np.load(o/f'choose_{s}_{case}.npz').items():
        name={'qangle':'Q','power':'Power',plan['candidate']:'Light','random':'Random'}.get(k)
        if name:
            cost[name]=(1-m)*cost['B8']
            stats['kl_'+name]=(1-m)*stats['kl_B8']
    return cost,stats
def confirm(case,s):
    v=loadp(s,case,'confirm')
    if v is None:return
    names='B8 raw8 src8 zero8 noS8 noM8 skip8 B9 raw9 src9 zero9 noS9 noM9 skip9 both F H G V W0 W16 short0 short16 noOld0 noOld16'.split()
    cost={k:v[k] for k in names}
    params=plan['params'][family(case)][plan['candidate']]
    light=features(o,v,'light')@np.array(params['slope'])+params['intercept']
    choices={}
    for name,score in [('Q',v['qangle']),('Light',light),('Power',v['power']),('Random',v['power']*0)]:
        mask=allocate(score,.5)
        cost[name]=(1-mask)*cost['B8']
        v['kl_'+name]=(1-mask)*v['kl_B8']
        v['flip_'+name]=(1-mask)*v['flip_B8']
        choices[name]=mask.astype('f4')
    np.savez(o/f'masks_{s}_{case}.npz',**choices)
    return cost,v
def main_stats():
    for cases,splits,fn,file in [(SCENARIOS,['test','long'],struct,'structure'),(main,['extra','far'],confirm,'confirm')]:
        rows=[];risks=[];ok=True
        for case in cases:
            for s in splits:
                r=fn(case,s)
                if r is None:ok=False;continue
                cost,raw=r
                record(rows,risks,cost,raw,case,s)
                print(s,case,' '.join(k+':%.5f'%cost[k].mean() for k in ['F','H','Light','W0','src8','zero8','short0','short16','src9','both','B9'] if k in cost),flush=True)
        if rows:
            write((l if ok else o)/(file+'_effects.csv'),rows)
            write((l if ok else o)/(file+'_risks.csv'),risks)
if __name__=='__main__':main_stats()
