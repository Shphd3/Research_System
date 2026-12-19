"""Read-only, matched-pair repair measured at genuine word prediction outputs."""
import json
import shutil
import sys
import numpy as np
import torch
import torch.nn.functional as F
from read_sae import restore_frozen, SEEDS
from sae_fit import dense_codes
from sae_real import load_one
from repair_queries import centered_svd, repair_path
from real_results import verify, dump
from util import HERE, ROOT, save, seal, sha

COUNTS=[1,2,4,7]
RUNS=8
BLOCKS=64
BLOCK=32


def project(bases,dictionaries,w,ha,hb,block):
    path={}
    x=torch.cat([ha,hb])
    for name,D in bases.items():
        f,g=(x@D.T).chunk(2)
        steps,idx=repair_path(ha,hb,f,g,D,w,COUNTS,'effect')
        for k,r in zip(COUNTS,steps):path[name+'_'+str(k)]=r
    for (variant,seed),a in dictionaries.items():
        f,g=dense_codes(a,x).chunk(2)
        name=f'{variant}_{seed}'
        for strategy in ['effect','magnitude']:
            steps,idx=repair_path(ha,hb,f,g,a.decoder,w,COUNTS,strategy)
            for k,r in zip(COUNTS,steps):path[f'{name}_{strategy}_{k}']=r
        for rep in range(RUNS):
            r,idx=repair_path(ha,hb,f,g,a.decoder,w,[4],'random',
                             seed=177002+800*block+rep*13+seed)
            path[f'{name}_random{rep}_4']=r[0]
    return path


@torch.no_grad()
def block_repair(model,docs,record,bases,dictionaries,block,num):
    mask=(record['pos']//(256*BLOCK)==block)&record['rare']&record['new']
    a=record['pos'][mask]
    b=record['donor'][mask]
    assert len(a)>0 and np.array_equal(a//(BLOCK*256),b//(BLOCK*256))
    assert (docs[a//256,a%256]==docs[b//256,b%256]).all()
    assert (a//256!=b//256).all()
    ix=lambda at:torch.as_tensor(at%(256*BLOCK),device='cuda',dtype=torch.long)
    x=torch.from_numpy(docs[block*BLOCK:(block+1)*BLOCK,:-1].astype('int64')).cuda()
    ia,ib=map(ix,[a,b])
    y=torch.as_tensor(docs[a//256,a%256+1].astype('int64'),device='cuda')
    assert all(docs[i//256,i%256+1] not in docs[i//256,:i%256+1] for i in a)
    observed=[]
    def save_input(module,args,output):observed.append(args[0].float())
    handle=model.assoc_qnet.register_forward_hook(save_input)
    try:
        with torch.autocast('cuda',torch.bfloat16):
            public,_,meta=model.traces(x)
    finally:
        handle.remove()
    assert len(observed)==1
    def read(t,j=ia):return t.flatten(0,1)[j].float()
    ha,hb=read(observed[0]),read(observed[0],ib)
    W=model.assoc_qnet.weight
    source=model.assoc_qnet(ha)
    donor=model.assoc_qnet(hb)
    paths=project(bases,dictionaries,W,ha,hb,block)
    truth=source-source.mean(-1,keepdim=True)
    change=truth-(donor-donor.mean(-1,keepdim=True))
    torch.testing.assert_close(paths['svd_7'],change,atol=2e-5,rtol=1.e-5)
    base,gate,_=public
    c=read(base)
    mass=read(gate)[:,0].log()
    r,u,v=map(read,[meta['r'],meta['u'],meta['values']])
    reading=dict(native=source.softmax(-1),swap=donor.softmax(-1),
                 a16_native=read(meta['queries']),a16_swap=read(meta['queries'],ib))
    reading.update({name:(donor+up).softmax(-1) for name,up in paths.items()})
    qs=torch.stack(list(reading.values()))
    losses=[]
    for q in qs.split(4):
        s=(q[...,None]*v[None]).sum(-2)
        delta=r[None]*(u[None]+model.assoc_beta.float()*s)
        scores=(c[None]+delta@model.study_u.T).log_softmax(-1)
        loss=-scores.gather(-1,y[None,:,None].expand(len(q),-1,-1)).squeeze(-1)-mass[None]
        losses.append(loss)
    nll=torch.cat(losses).cpu().numpy().astype('float64')
    assert nll.shape==(len(reading),len(a)) and np.isfinite(nll).all()
    old=record['loss'][mask,1:3].T
    np.testing.assert_allclose(old,nll[2:4],rtol=0,atol=1.e-4)
    np.testing.assert_allclose(nll[0],nll[list(reading).index('svd_7')],rtol=0,atol=1.e-4)
    dist=(qs-qs[0:1]).abs().sum(-1).mul(.5).cpu().numpy().astype('float64')
    same=(qs.argmax(-1)==qs[0:1].argmax(-1)).cpu().numpy().astype('float64')
    return dict(sites=a,donors=b,labels=np.asarray(list(reading)),loss=nll,tv=dist,dominant=same,
                model_index=num,block=block)


def run(i):
    src=ROOT/f'a17_fit_{i}'
    meta=verify(src)
    docs,_,z,train,model=restore_frozen(i)
    assert meta['lm']==sha(train/'final.pt')
    dest=ROOT/f'a17_blocks_{i}'
    dest.mkdir(exist_ok=True)
    assert not (dest/'manifest.json').exists()
    sources={f:sha(HERE/f) for f in ['repair_queries.py','repair_frozen.py','read_sae.py']}
    start=dict(sources=sources,sae=sha(src/'manifest.json'),model=meta['lm'],
               a16=sha(ROOT/'a16_pilot/manifest.json'),seed=SEEDS[0],seeds=list(SEEDS))
    if (dest/'origin.json').exists():assert start==json.load(open(dest/'origin.json'))
    else:
        for f in sources:shutil.copy(HERE/f,dest)
        save(dest/'origin.json',start)
    pre=torch.load(src/'bases.pt',map_location='cuda',weights_only=False)
    bases={'raw':torch.eye(256,device='cuda'),'pca':pre['components'],'ortho':pre['random'],
           'svd':centered_svd(model.assoc_qnet.weight)}
    for mat in bases.values():
        torch.testing.assert_close(mat@mat.T,torch.eye(len(mat),device='cuda'),atol=3.e-6,rtol=1.e-5)
    dictionaries={(mode,seed):load_one(src/f'{mode}_{seed}') for mode in ('mse','score') for seed in SEEDS}
    already=[]
    for block in range(BLOCKS):
        f=dest/f'b{block:02d}.npz'
        if not f.exists():
            result=block_repair(model,docs,z,bases,dictionaries,block,i)
            with open(f.with_suffix('.partial'),'wb') as fd:np.savez(fd,**result)
            f.with_suffix('.partial').rename(f)
        with np.load(f) as fz:
            assert int(fz['block'])==block and int(fz['model_index'])==i
            already.extend(fz['sites'].tolist())
        if block%8==0:print('A17',i,block,len(already),flush=True)
    assert np.array_equal(already,z['pos'][z['rare']&z['new']])
    assert len(already)==(34943 if i==0 else 33512)
    seal(dest,dict(origin=start,blocks=BLOCKS,n=len(already),seeds=list(SEEDS)))


if __name__=='__main__':
    for i in sys.argv[1:]:run(int(i))

