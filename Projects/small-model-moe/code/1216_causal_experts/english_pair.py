"""Offline illustration of the actual frozen mixtures. Never use this selection to claim prevalence."""
import csv
from pathlib import Path
import json
import re
import sys
import numpy as np
import torch
from tokenizers import Tokenizer
from assoc_exchange import BS, SIZE, plans
from confirm import restore
from real_results import verify
from util import ROOT,sha,save


def inputs(index):
    text=ROOT/'text'
    stage,seed,j,key=plans('pilot')[index]
    pilot=ROOT/'a16_pilot'
    check=verify(pilot)
    assert check['docs']==2048
    tok=Tokenizer.from_file(str(text/'tokenizer.json'))
    train=ROOT/'remote'/stage/'results/train'/f's{seed}_{key}'
    ref=json.load(open(pilot/f'id{j}_seed{seed}.json'))
    assert ref['weights']==sha(train/'final.pt')
    assert json.load(open(train/'config.json'))['dataset_sha256']==sha(text/'manifest.json')
    batch=np.load(text/'dev.npy')[SIZE:]
    with np.load(pilot/f'id{j}_seed{seed}.npz') as z:
        data={a[2:]:z[a] for a in z if a.startswith('x_')}
    return batch,tok,data,train


def choose(index):
    docs,tok,z,_=inputs(index)
    p,a=z['pos'],z['donor']
    partner=np.searchsorted(p,a)
    assert np.array_equal(p[partner],a)
    valid=z['rare']&z['new']
    diff=z['loss'][:,2]-z['loss'][:,1]
    buf=[]
    get=lambda j:tok.decode([int(j)])
    for i in np.flatnonzero((p<a)&valid&valid[partner]):
        pair=[]
        for h in (i,partner[i]):
            d,t=divmod(int(p[h]),256)
            x=docs[d]
            y=get(x[t+1])
            if t<12 or not re.fullmatch(r' [a-z]{3,}',y):break
            if t<255 and not re.match(r'[ .,;?!:)]',get(x[t+2])):break
            if not re.fullmatch(' [a-zA-Z]+',get(x[t])):break
            ctx=tok.decode(x[max(0,t-28):t+1].tolist())
            if not re.fullmatch(r"""[A-Za-z '"’.,!?:;()–—-]+""",ctx):break
            if not 1.<z['loss'][h,1]<11.5:break
            pair.append(dict(prefix=ctx[-122:],target=y,delta=float(diff[h])))
        if len(pair)==2 and pair[0]['target']!=pair[1]['target']:
            u,v=[r['delta'] for r in pair]
            kind='both' if min(u,v)>.08 else ('reverse' if max(u,v)<-.03 else ('mixed' if u*v<0 and min(abs(u),abs(v))>.04 else 'minor'))
            buf.append((kind,i,pair))
    for k in ('both','reverse','mixed','minor'):
        show=[r for r in buf if r[0]==k]
        print(index,k,len(show))
        for _,i,q in show[:8]:print(i,' / '.join(f"{r['prefix']} [{r['target'].strip()}] {r['delta']:+.2f}" for r in q))


@torch.inference_mode()
def calculate(index,indices):
    docs,tok,z,train=inputs(index)
    m=restore(train).eval()
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.deterministic=True
    results=[]
    for i in indices:
        j=np.searchsorted(z['pos'],z['donor'][i])
        ab=[i,j]
        pos=z['pos'][ab]
        block,s=divmod(pos,BS*256)
        assert block[0]==block[1]
        x=torch.tensor(docs[block[0]*BS:(block[0]+1)*BS,:-1].astype(np.int64),device='cuda')
        with torch.autocast('cuda',torch.bfloat16):
            public,full,d=m.traces(x)
        loc=torch.tensor(s,device='cuda')
        idx=torch.arange(2,device='cuda')
        sel=lambda t:t.flatten(0,1)[loc].float()
        p0,gate,att=public
        q,r,v,u=(sel(d[k]) for k in ('queries','r','values','u'))
        assert np.array_equal(q.argmax(-1).cpu().numpy(),z['dom'][ab])
        d0,t0=divmod(pos,256)
        y=torch.tensor(docs[d0,t0+1].astype('int64'),device='cuda')
        assert all(z['rare'][ab]) and all(z['new'][ab])
        assert all(y[h].item() not in docs[d0[h],:t0[h]+1].tolist() for h in [0,1])
        assert docs[d0[0],t0[0]]==docs[d0[1],t0[1]]
        common=sel(p0)
        Ug=m.study_u.float()
        blend=torch.linspace(0.,1.,21,device='cuda')[:,None,None]
        ratio=q[None]*(1.-blend)+q.flip(0)[None]*blend
        mat=(ratio[...,None]*v[None]).sum(-2)
        def width(a):return (a@Ug.T).std(-1,correction=0,keepdim=True)
        normalized=mat*width(mat[:1])/width(mat)
        modes=torch.cat([mat,normalized,torch.zeros_like(mat[:1]),v.mean(1,keepdim=True).transpose(0,1)],0)
        delta=r[None]*(u[None]+m.assoc_beta.float()*modes)
        scores=(common[None]+delta@Ug.T).log_softmax(-1)
        cross=-scores[:,idx,y]-sel(gate)[None,:,0].log()
        np.testing.assert_allclose(cross[[0,20,41]].T.cpu().numpy(),z['loss'][ab,1:4],atol=1.e-4,rtol=0.)
        np.testing.assert_allclose(cross[[42,43]].T.cpu().numpy(),z['loss'][ab][:,[6,5]],atol=1.e-4,rtol=0.)
        native=-sel(full[0])[idx,y]-sel(gate)[:,0].log()
        np.testing.assert_allclose(native.cpu().numpy(),z['loss'][ab,0],atol=1.e-4,rtol=0.)
        pair=[]
        for k in [0,1]:
            doc=docs[d0[k]]
            t=int(t0[k])
            ctx=tok.decode(doc[max(0,t-28):t+1].tolist())
            pair.append(dict(doc=int(d0[k])+SIZE,position=t,context=ctx,
                answer=tok.decode([int(y[k])]),last=tok.decode([int(doc[t])]),
                q=q[k].tolist(),r=r[k].item(),public=sel(gate)[k,0].item(),
                nll=cross[:21,k].tolist(),aligned=cross[21:42,k].tolist(),
                parent=cross[42,k].item(),uniform=cross[43,k].item(),deployed=native[k].item()))
        results.append(dict(index=int(i),model=train.name,items=pair))
    return results


if __name__=='__main__':
    if len(sys.argv)==1:
        for j in range(2):choose(j)
    else:
        items=[]
        for index,selection in enumerate(json.loads(sys.argv[1])):
            if selection:items.extend(calculate(index,selection))
        save(Path(sys.argv[2]),items)

