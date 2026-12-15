"""Generate Chinese roster examples with NumPy. Output includes the intended supervision index.
Use Python 3.10+ and NumPy 1.22+. Example usage is in README.md. The optional CUDA mode
uses PyTorch CUDA. Bit streams may vary with GPU type. The verified first training batch is supplied.
Evaluation integrates independent codes analytically.
"""
from pathlib import Path
from types import SimpleNamespace
import json, argparse
import numpy as np

def bank():
    return json.loads(Path(__file__).with_name('roster-bank.json').read_text(encoding='utf8'))

def draw(tab,key,t,n,prob=.05,counts=None):
    # Each (key, t) addresses a self-contained stream. Reload never needs skipped draws.
    rng=np.random.default_rng([key,t])
    if counts is None:
        k=np.where(rng.random(n)<prob,rng.integers(1,3,n),0)
        w=1/np.arange(1,13);p=rng.choice(12,n,p=w/w.sum())
        s=rng.integers(0,4,n)
    else:
        nc,each=counts
        k=np.repeat([0,1,2],[nc,each*12,each*12])
        p=np.r_[rng.integers(0,12,nc),np.tile(np.repeat(np.arange(12),each),2)]
        n=len(k);s=np.arange(n)%4
    i1=k==1;i2=k==2;c=k==0
    a=rng.integers(0,3,(n,32));a+=a>=s[:,None]
    a[~i1,0]=s[~i1];a[i1,1:5]=s[i1,None];a[i2,1:4]=s[i2,None]
    b=rng.integers(0,11,(n,32));b+=b>=p[:,None]
    b[c]=rng.integers(0,12,(c.sum(),32));b[~c,0]=p[~c];b[i2,4:7]=p[i2,None]
    perm=rng.permuted(np.broadcast_to(np.arange(32),(n,32)),axis=1)
    a,b=[np.take_along_axis(d,perm,1) for d in (a,b)]
    y=(perm==0).argmax(1)
    rid=tab.rid[a,b,rng.integers(0,4,(n,32))]
    qid=tab.qid[k,s,p,rng.integers(0,4,n)]
    # Exact target positions checked against visible filters. No synthetic ID is exposed to Q, K or V.
    sel=(c[:,None]|(b==p[:,None]))&(i1[:,None]|(a==s[:,None]))
    assert np.all(sel.sum(1)==1) and np.array_equal(y,sel.argmax(1))
    assert np.all((a[~c]==s[~c,None]).sum(1)==4)
    assert np.all((b[i2]==p[i2,None]).sum(1)==4) and np.all((b[i1]==p[i1,None]).sum(1)==1)
    assert np.all((a[i1]==s[i1,None])[np.arange(i1.sum()),y[i1]]==0)

    return rid,qid,y,k,p

def examples(split='test',seed=17240,step=0,n=256,codes='none'):
    data=bank()
    side=data['partitions'].index(split)
    tab=SimpleNamespace(rid=np.asarray(data['record'][side]),qid=np.asarray(data['query'][side]))
    assert step>=0 and (step==0 or split=='train')
    ri,qi,y,k,p=draw(tab,seed,step,n,counts=(1024,64) if step==0 else None)
    bits=None
    if step>0 and codes=='cuda':
        import torch
        g=torch.Generator(device='cuda')
        g.manual_seed((seed<<28)+step)
        bits=torch.randint(0,2,(n,32,32),device='cuda',generator=g,dtype=torch.float32).to(torch.int32).cpu().numpy()
    elif step>0 and codes=='numpy':
        bits=np.random.default_rng([seed,step,99]).integers(2,size=(n,32,32))
    for i in range(len(y)):
        query=data['entries'][768+qi[i]]
        lines=[data['entries'][j] for j in ri[i]]
        assert all(x['split']==split for x in lines) and query['split']==split and query['rule']==k[i]
        weight=.95 if k[i]==0 else .025/(p[i]+1)/sum(1/j for j in range(1,13))
        row=dict(id=i,query=query['text'],records=[v['text'] for v in lines],correct_index=int(y[i])+1,
                 task=['只看姓氏','只看职业','两个条件'][k[i]],job=query['job'],
                 cluster=int(0 if k[i]==0 else 1+(k[i]-1)*12+p[i]),group_probability=weight)
        if bits is not None:
            row['codes']=[''.join(map(str,v)) for v in bits[i]]
            row['answer_code']=row['codes'][y[i]]
        yield row

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--split',choices=['train','dev','test','paraphrase'],default='test')
    p.add_argument('--seed',type=int,default=17240)
    p.add_argument('--step',type=int,default=0,help='0 for balanced evaluation. Positive step for --split train.')
    p.add_argument('--n',type=int,default=256)
    p.add_argument('--codes',choices=['none','numpy','cuda'],default='none')
    for example in examples(**vars(p.parse_args())):
        print(json.dumps(example,ensure_ascii=False,separators=(',',':')))
