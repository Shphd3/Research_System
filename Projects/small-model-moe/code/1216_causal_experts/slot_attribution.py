"""A27. Separate other observed words and the subtracted expectation in the slot term."""
import json,sys,shutil
import numpy as np
import torch
from diagonal_intervention import (get_slots, GROUPS, EXPERIMENTS, PLAN, COLS, restore, verify, dump,
                                   sha, ROOT, seal, save, HERE)

METHODS=['no_other','no_expectation','same_only','no_slots','no_self',
         'observed','previous','running','opposite','obs75','obs125','exp75','exp125']
CHECKS=['write_max','linear_max','orig_nll_mean','orig_nll_max','notsame_max','no_self_max']


def grouped(v,keys,mean):
    return (keys[...,None]*v[:,:,None]).cumsum(1)-mean[...,None]*v.cumsum(1)[:,:,None]


def inv_rms(x):
    return (x.square().mean((-1,-2),True)+1.e-5).rsqrt()


@torch.inference_mode()
def score(m,x,y,bucket,checks=False):
    with torch.autocast('cuda',torch.bfloat16):
        public,parts,d=m.traces(x)
        expected=(public[0][:,:-1,:].detach().exp().to(m.study_u.dtype)@m.study_u).float()
        before=-m.target(parts,x,y)
    seq=torch.arange(1,x.size(1)+1,device=x.device,dtype=torch.float32)[None,:,None]
    U=m.study_u.float()
    key=d['keys']
    km=key.cumsum(1)/seq
    def state(v):return grouped(v,key,km)
    w=torch.cat([d['gamma'][:,:1,None],d['gamma'][:,1:,None]*d['strength']],1)
    obs=U[x]
    zero=torch.zeros_like(obs[:,:1])
    F=torch.cat([zero,expected],1)
    actual=d['D']
    write_err=((obs-F)*w-actual).abs().amax()
    hist=state(actual)
    inv=inv_rms(hist)
    q=d['queries']
    C=d['r']*m.assoc_beta.float()
    def read(T,norm):
        V=torch.bmm((T*norm).flatten(0,1).transpose(0,1),m.assoc_b.transpose(1,2)).transpose(0,1).reshape_as(T)
        return (V*q[...,None]).sum(-2)*C
    def normalize(z):
        T=state(z)
        return read(T,inv_rms(T))
    A=read(state(obs*w),inv)
    L=read(hist,inv)
    M=L-A
    # Hold common and BF16 gates fixed. Use a single FP32 projection of the
    # analytically recomputed latent state, keeping a common zero point.
    common=d['u']*d['r']
    def nll(v,diag=None):
        logits=public[0]+(common+v)@U.T
        if diag is not None:
            logits.scatter_add_(2,x[:,None,:].expand_as(diag),diag)
        return -m.target((logits.log_softmax(-1),*parts[1:]),x,y)
    base=nll(L)
    diag,*_=get_slots(m,x,d)
    previous=torch.cat([zero,F[:,:-1]],1)
    running=previous.cumsum(1)/(seq-2).clamp_min(1.)
    # A is the contribution of all observed tokens, M is minus the expected
    # observation. 'no_other' keeps M and only the diagonal term of A.
    outcomes=[nll(M,diag),nll(A),nll(torch.zeros_like(L),diag),nll(torch.zeros_like(L)),
              nll(L,-diag)]
    for replacement in (torch.zeros_like(F),previous,running,-F):
        outcomes.append(nll(normalize((obs-replacement)*w)))
    for delta in (-.25*A,.25*A,-.25*M,.25*M):
        outcomes.append(nll(L+delta))
    vs=torch.stack(outcomes,-1)-base[...,None]
    assert vs.shape==(*x.shape,len(METHODS))
    low=bucket[y]>=2
    fresh=~(x[:,None,:]==y[:,:,None]).tril().any(-1)
    masks=torch.stack([torch.ones_like(low),low,low&fresh,low&~fresh,~low],-1)
    proof=[]
    if checks:
        checkM=-read(state(F*w),inv)
        lin=(A+checkM-L).abs().amax()
        torch.testing.assert_close(checkM,M,rtol=4.e-4,atol=1.e-4)
        torch.testing.assert_close((obs-F)*w,actual,rtol=1.e-5,atol=4.e-6)
        # Re-evaluate using the exact mixed precision decoding from A26,
        # including its original prefix-conditioned softmax and copy path.
        orig=(d['values']*q[...,None]).sum(-2)*C
        def original(diff,side):
            z=parts[0]+diff@U.T
            z.scatter_add_(2,x[:,None,:].expand_as(side),side)
            return -m.target((z.log_softmax(-1),*parts[1:]),x,y)-before
        a=original(-orig,diag)
        b=original(torch.zeros_like(orig),-diag)
        proof=[[write_err,lin,(base-before).abs().mean(),(base-before).abs().amax(),
                (a-vs[...,2]).abs().amax(),(b-vs[...,4]).abs().amax()]]
    return vs,masks,before,base,proof

def run(stage,seed,i,j):
    name=f'{stage}_{j}'
    prior=ROOT/('a26_'+name)
    verify(prior)
    data=ROOT/'text'
    src=ROOT/'remote'/stage/'results/train'
    folder=src/f's{seed}_{PLAN[i][j]}'
    d=ROOT/('a27_'+name)
    trace=json.load(open(prior/'source.json'))
    assert sha(folder/'final.pt')==trace['final']==json.load(open(src/'manifest.json'))['files'][folder.name+'/final.pt']
    assert sha(data/'manifest.json')==trace['data']
    assert trace['operator']==sha(HERE/'diagonal_slots.py') and trace['code']==sha(HERE/'diagonal_intervention.py')
    origin=dict(source=sha(prior/'manifest.json'),data=trace['data'],arm=trace['arm'],final=trace['final'],
                code=sha(__file__),methods=METHODS,groups=GROUPS)
    if (d/'manifest.json').exists():
        verify(d); assert json.load(open(d/'source.json'))==origin
        return
    d.mkdir(exist_ok=True)
    if (d/'source.json').exists():assert json.load(open(d/'source.json'))==origin
    else:save(d/'source.json',origin)
    shutil.copy(__file__,d)
    tok=torch.from_numpy(np.load(data/'dev.npy').astype('int64')).cuda()
    bucket=torch.from_numpy(np.load(data/'groups.npy').astype('int64')).cuda()
    given=np.load(ROOT/'a15'/(name+'.npy'),mmap_mode='r')
    m=restore(folder).eval().requires_grad_(False)
    for start in range(0,4096,128):
        path=d/f'docs{start:04}.npz'
        if path.exists():continue
        arrays=[];weights=[];raw=[];base=[];proofs=[]
        step=8 if torch.cuda.mem_get_info()[0]>5.5e9 else 4
        for k,z in enumerate(tok[start:start+128].split(step)):
            out,w,b,c,proof=score(m,z[:,:-1],z[:,1:],bucket,k==0 and start%512==0)
            arrays.append(out.cpu().numpy());weights.append(w.cpu().numpy())
            raw.append(b.cpu().numpy());base.append(c.cpu().numpy())
            if proof:proofs.append([t.item() for t in proof[0]])
        raw=np.concatenate(raw)
        base=np.concatenate(base)
        mat=np.concatenate(arrays)
        masks=np.concatenate(weights)
        assert np.isfinite(mat).all() and np.isfinite(base).all()
        ref=given[start:start+128]
        np.testing.assert_allclose(raw,ref[...,COLS.index('native')],atol=3.e-5,rtol=1.e-5)
        np.testing.assert_array_equal(masks[...,1],ref[...,COLS.index('low')])
        np.testing.assert_array_equal(masks[...,2],masks[...,1]&ref[...,COLS.index('fresh')].astype(bool))
        totals=np.einsum('btm,btg->bmg',mat.astype('float64'),masks.astype('float64'))
        stats=np.einsum('btm,btg->bmg',np.stack([raw,base],-1).astype('float64'),masks.astype('float64'))
        with np.load(prior/path.name) as z:
            n=masks.sum(1)
            np.testing.assert_array_equal(n,z['n'])
            np.testing.assert_allclose(stats[:,0],z['loss'][:,0],atol=.0001,rtol=1.e-6)
            before=z['loss'][:,[10,11,2]]
        with path.with_suffix('.partial').open('wb') as f:
            np.savez(f,loss=totals,n=n,raw=stats,before=before,proof=np.array(proofs).reshape(-1,len(CHECKS)))
        path.with_suffix('.partial').rename(path)
        if start%512==0:print(name,start,proofs,flush=True)
    seal(d,dict(source=origin,comparisons=CHECKS))


def summary():
    path=ROOT/'a27_summary'
    if (path/'manifest.json').exists():return verify(path)
    path.mkdir(exist_ok=True)
    rows=[];checks=[];audit=[];sources={}
    for stage,seed,i,j in EXPERIMENTS[:2]:
        name=f'{stage}_{j}'
        d=ROOT/('a27_'+name)
        verify(d)
        sources[name]=sha(d/'manifest.json')
        pools={}
        for f in sorted(d.glob('docs*.npz')):
            with np.load(f) as z:
                for key in z.files:pools.setdefault(key,[]).append(z[key])
        z={k:np.concatenate(v) for k,v in pools.items()}
        assert len(z['loss'])==4096 and z['proof'].shape==(8,len(CHECKS))
        checks.append(dict(model=name,**dict(zip(CHECKS,z['proof'].max(0)))))
        for split,sl in [('A',slice(0,2048)),('B',slice(2048,4096)),('full',slice(None))]:
            v,n=z['loss'][sl],z['n'][sl]
            rng=np.random.default_rng(271217)
            w=rng.multinomial(len(v),np.full(len(v),1/len(v)),size=2000).astype('float64')
            point=v.sum(0)/n.sum(0)
            boost=(w@v.reshape(len(v),-1)).reshape(len(w),*point.shape)/(w@n)[:,None,:]
            lo,hi=np.quantile(boost,[.025,.975],axis=0)
            for ix,key in enumerate(METHODS):
                for k,group in enumerate(GROUPS):
                    rows.append(dict(model=name,split=split,method=key,group=group,n=n[:,k].sum(),
                                     delta=point[ix,k],lo=lo[ix,k],hi=hi[ix,k],win=(boost[:,ix,k]<0.).mean()))
            old=z['before'][sl].sum(0)/n.sum(0)
            baselines=z['raw'][sl].sum(0)/n.sum(0)
            for k,g in enumerate(GROUPS):
                audit.append(dict(model=name,split=split,group=g,n=n[:,k].sum(),bf16=baselines[0,k],fp32=baselines[1,k],
                                  **{METHODS[ix+2]:point[ix+2,k]-old[ix,k] for ix in range(3)}))
    dump(path/'summary.csv',rows);dump(path/'checks.csv',checks);dump(path/'bf16.csv',audit)
    shutil.copy(__file__,path)
    seal(path,sources)


if __name__=='__main__':
    verify(ROOT/'text');verify(ROOT/'a15')
    for spec in EXPERIMENTS[:2]:
        if sys.argv[1]=='all' or spec[0] in sys.argv[1:]:run(*spec)
    if sys.argv[1] in ('all','summary'):summary()
