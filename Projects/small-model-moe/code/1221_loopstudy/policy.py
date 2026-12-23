"""Frozen lightweight query scoring rules. 'test' is never opened during the fit phase."""
from stats import *
from tokenizers import Tokenizer
from functools import lru_cache
DOM=['web','news']
FITS=['base-6000','full-6000']
def family(case):
    return 'base-6000' if case.split('-')[0] in ['base','unet2','nomix'] else 'full-6000'
def arr(o,case,split):
    data=[]
    for d in DOM:
        raw=dict(np.load(o/f'raw_{split}_{d}_{case}.npz'))
        ids=np.load(o/f'data_{split}_{d}.npz')['ids']
        assert np.array_equal(ids[:,-16:],raw['target'])
        raw['context']=ids[:,:-1]
        data.append(raw)
    return {k:np.stack([r[k] for r in data]) for k in data[0]}
@lru_cache
def tables(o):
    tk=Tokenizer.from_file(str(o.parent/'1219_loop/hrj/gpt2-tokenizer.json'))
    t=np.load(o.parent/'1219_v6_long/input/tok_bucket.npy')
    def style(i):
        s=tk.decode([i]);z=s.strip()
        return 5*int(s.startswith(' '))+(0 if z.isascii() and z.islower() and z.isalpha() else 1 if z.isalpha() else 2 if z.isdigit() else 3 if not any(c.isalnum() for c in z) else 4)
    return t,np.array([style(i) for i in range(50257)])
def lexical(o,inputs):
    # No target. Query is the last visible token at each position.
    ids=inputs[:,:,-16:]
    a,b=tables(o)
    ts=[]
    for k in [1,2,3]:
        seq=np.lib.stride_tricks.sliding_window_view(inputs,k,axis=-1)
        rep=np.stack([(seq[:,:,:t,:]==seq[:,:,t:t+1,:]).all(-1).sum(-1) for t in range(seq.shape[2]-16,seq.shape[2])],-1)
        ts.extend([np.log1p(rep)[...,None],(rep>0)[...,None]])
    return np.concatenate([np.eye(5)[a[ids]],np.eye(10)[b[ids]]]+ts,-1)
def features(o,x,what):
    if what=='lex':return lexical(o,x['context'])
    features={'scalar':['qangle','power'],'heads':['head_ang'],'light':['head_ang','head_own','head_gate','head_raw','head_fused','zmag','zin','rnorm'],'extended':['head_ang','head_own','head_gate','head_raw','head_fused','zmag','zin','rnorm','power','oldcos']}
    parts=[x[k][...,None] if x[k].ndim==3 else x[k] for k in features[what]]
    return np.concatenate(parts,-1).astype(np.float64)
def learn(x,y):
    X=x.reshape(-1,x.shape[-1])
    u=X.mean(0);s=X.std(0).clip(.00001)
    X=(X-u)/s
    b=y.ravel().astype('f8')
    coef=np.linalg.solve(X.T@X+.01*len(X)*np.eye(X.shape[1]),X.T@(b-b.mean()))
    return {'slope':(coef/s).tolist(),'intercept':float(b.mean()-u@(coef/s))}
def fit(o,x):
    gain=x['B']-x['A']
    params={'domain':gain.mean((1,2)).tolist()}
    for name in ['lex','scalar','heads','light','extended']:
        raw=features(o,x,name)
        for target,y in [('gain',gain),('kl',x['kl_B']),('log',np.log(x['kl_B'].clip(1e-7)))]:
            params[name+'_'+target]=learn(raw,y)
    return params
def scores(o,x,pars):
    q=x['qangle']; p=x['power']
    res=dict(qangle=q,power=p,product=q*p,delta=x['delta'],rnorm=x['rnorm'],
             domain=np.broadcast_to(np.asarray(pars['domain'])[:,None,None],q.shape),random=np.zeros_like(q))
    used={}
    for name,coef in pars.items():
        if name=='domain':continue
        prefix=name.split('_')[0]
        if prefix not in used:used[prefix]=features(o,x,prefix)
        res[name]=used[prefix]@np.array(coef['slope'])+coef['intercept']
    assert all(np.isfinite(a).all() and a.shape==q.shape for a in res.values())
    return res
def batch(x):
    assert x.ndim==3 and x.shape[1]%32==0
    return x.reshape(2,-1,32,16).transpose(1,3,0,2)
def unbatch(x):
    return x.transpose(2,0,3,1).reshape(2,-1,16)
def allocate(score,budget,within=False):
    # Fractional ties are exact expectations under random tie-breaking.
    s=batch(score)
    z=s.reshape(*s.shape[:2],2 if within else 1,32 if within else 64)
    k=round(z.shape[-1]*budget)
    if k==0 or k==z.shape[-1]:return np.full_like(score,budget,dtype=float)
    thr=np.partition(z,-k,axis=-1)[...,-k,None]
    hot=z>thr
    tie=z==thr
    frac=(k-hot.sum(-1,keepdims=True))/tie.sum(-1,keepdims=True)
    mask=(hot+tie*frac)
    assert np.max(np.abs(mask.sum(-1)-k))<1e-6
    return unbatch(mask.reshape(s.shape))
def costs(x,score,budget,within=False):
    fresh=allocate(score,budget,within)
    return (x['B']-x['A'])*(1-fresh)
def train(o,l):
    records=[];params={};perf={}
    for case in FITS:
        p=fit(o,arr(o,case,'fit'));params[case]=p
        dev=arr(o,case,'dev')
        for name,s in scores(o,dev,p).items():
            cost=costs(dev,s,.5)
            records.append(dict(case=case,policy=name,delta=cost.mean(),web=cost[0].mean(),news=cost[1].mean()))
            perf.setdefault(name,[]).append(cost.mean())
    write(l/'dev.csv',records)
    ranks={k:np.mean(v) for k,v in perf.items()}
    print('mean dev',sorted(ranks.items(),key=lambda z:z[1]))
    choices={k:v for k,v in ranks.items() if k not in ('domain','random') and not k.startswith('lex_')}
    chosen=min(choices,key=choices.get)
    input_name=min((k for k in ranks if k.startswith('lex_')),key=ranks.get)
    p=dict(params=params,candidate=chosen,lexical=input_name,ranks=ranks)
    (l/'policy.json').write_text(json.dumps(p,indent=2))
if __name__=='__main__':train(*map(Path,sys.argv[1:3]))
