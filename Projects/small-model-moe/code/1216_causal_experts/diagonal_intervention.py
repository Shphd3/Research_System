"""A26. Remove only the diagonal observed-token term in the conditional slot branch."""
from __future__ import annotations

import json
import shutil
import sys

import numpy as np
import torch

from identity_credit import (EXPERIMENTS, PLAN, COLS, restore, algebra,
                             observation_credit, change, verify, dump, sha, ROOT, seal, save, HERE)
from diagonal_slots import diagonal_slots

METHODS=['native','direct','no_self','uniform','roll','half','boost25','boost50','boost100',
         'no_either','no_other','no_slots']
GROUPS=['all','tail','new','seen','common']
CHECKS=['vocab_max','direct_max','short_max','roundtrip_mean','roundtrip_max','cross_max','copy_max']


def get_slots(m,x,d,check=False):
    D,k,r,q=d['D'],d['keys'],d['r'],d['queries']
    assert m.assoc_pool=='center' and m.assoc_write=='select'
    L=x.shape[-1]
    w=torch.cat([d['gamma'][:,:1],d['gamma'][:,1:]*d['strength'].squeeze(-1)],-1)
    S=D.cumsum(1)
    avg=k.cumsum(1)/torch.arange(1,L+1,device=x.device,dtype=k.dtype)[None,:,None]
    T=(k[...,None]*D[:,:,None]).cumsum(1)-avg[...,None]*S[:,:,None]
    inv=(T.square().mean((-1,-2))+1.e-5).rsqrt()
    scale=r[...,0]*m.assoc_beta*inv
    U=m.study_u.float()[x]
    A=m.assoc_b.float()
    def g(read):
        return diagonal_slots(x,U,w,k,read,scale,A)
    diag=g(q)
    flat=g(torch.ones_like(q)/q.size(-1))
    roll=g(q.roll(1,-1))
    proof={}
    if check:
        with torch.autocast('cuda',torch.bfloat16):
            norm=T*inv[...,None,None]
            proj=torch.bmm(norm.flatten(0,1).transpose(0,1),A.transpose(-2,-1)).float()
        torch.testing.assert_close(proj.transpose(0,1).reshape_as(T),d['values'],atol=.0001,rtol=0.)
        # Pick a few prefixes. For each token recompute the contribution at that query
        # as a sum of slot vectors before taking the output dot product.
        short=17
        cut=diagonal_slots(x[:,:short],U[:,:short],w[:,:short],k[:,:short],q[:,:short],scale[:,:short],A)
        torch.testing.assert_close(cut,diag[:,:short,:short],atol=4.e-5,rtol=1.e-4)
        proof['short_max']=(cut-diag[:,:short,:short]).abs().amax().item()
        errs=[]
        for b in (0,1):
            for t in (0,13,61,126,255):
                same=x[b,None,:t+1]==x[b,:t+1,None]
                ini=~same.tril(-1).any(-1)
                coeff=(k[b,:t+1]-avg[b,t])*w[b,:t+1,None]
                per=(coeff[:,:,None]*U[b,:t+1,None,:])
                cumulative=torch.einsum('ji,iek->jek',(same*ini[:,None]).float(),per)
                z=torch.einsum('euv,jev,e->ju',A,cumulative,q[b,t])*scale[b,t]
                ref=(z*U[b,:t+1]).sum(-1)
                torch.testing.assert_close(ref,diag[b,t,:t+1],atol=5.e-5,rtol=1.e-4)
                errs.append((ref-diag[b,t,:t+1]).abs().max().item())
        proof['direct_max']=max(errs)
    return diag,flat,roll,proof


@torch.inference_mode()
def score(m,x,y,bucket,check=False):
    with torch.autocast('cuda',torch.bfloat16):
        common,parts,d=m.traces(x)
        raw,res,_=m.target(parts,x,y,details=True)
    post=res[...,0]
    gain,unit=observation_credit(m.study_u,x,d)
    direct,p,gy,fresh=algebra(x,y,parts[0],unit,gain)
    g,flat,roll,proof=get_slots(m,x,d,check)
    indices=x[:,None,:].expand_as(g)
    hit=y[:,:,None].eq(indices)
    def at_target(values):return (hit*values).sum(-1)
    torch.testing.assert_close(at_target(direct),gy,atol=5.e-5,rtol=1.e-4)
    def credit(values):
        return change(values,p,at_target(values),post,1.)
    def dense(values):
        return torch.zeros_like(parts[0]).scatter_add_(2,indices,values)
    def loss(lp):
        return -m.target((lp,*parts[1:]),x,y)
    adj=[direct,g,g-flat,g-roll,.5*g,-.25*g,-.5*g,-g,direct+g]
    diffs=[credit(a) for a in adj]
    # Keep the exact BF16 forward logits as the reference. Subtract the
    # conditional contribution computed with the recorded BF16 slot values
    # and FP32 final dot product. Neither attention nor the prefix is changed.
    v=(d['queries'][...,None]*d['values']).sum(-2)*m.assoc_beta*d['r']
    all_slots=v@m.study_u.float().T
    only_common=parts[0]-all_slots
    self_read=only_common+ dense(g)
    other=loss(self_read.log_softmax(-1))+raw
    no_slots=loss(only_common.log_softmax(-1))+raw
    if check:
        rec=(common[0]+(v+d['u']*d['r'])@m.study_u.float().T).log_softmax(-1)
        gap=(rec-parts[0]).abs()
        proof.update(roundtrip_mean=gap.mean().item(),roundtrip_max=gap.max().item())
        # Independent probability check for each candidate-side intervention.
        err=[]
        for a,b in zip(adj,diffs):
            new_loss=loss((parts[0]-dense(a)).log_softmax(-1))+raw
            torch.testing.assert_close(b,new_loss,atol=4.e-4,rtol=1.e-4)
            err.append((b-new_loss).abs().max().item())
        proof['vocab_max']=max(err)
        proof['cross_max']=(all_slots.abs().amax()).item()
        proof['copy_max']=g.abs().amax().item()
    M=torch.stack([-raw,*diffs,other,no_slots],-1)
    assert len(METHODS)==M.size(-1)
    low=bucket[y]>=2
    masks=torch.stack([torch.ones_like(low),low,low&fresh,low&~fresh,~low],-1)
    condition=torch.stack([fresh,low],-1)
    aux=torch.stack([gy,at_target(g),g.amax(-1),g.amin(-1)],-1)
    return M,masks,condition,aux,proof


def run(stage,seed,i,j):
    data=ROOT/'text'
    name=f'{stage}_{j}'
    src=ROOT/'remote'/stage/'results/train'
    old=ROOT/'a15'
    directory=src/f's{seed}_{PLAN[i][j]}'
    final=sha(directory/'final.pt')
    metrics=json.load(open(directory/'metrics.json'))
    assert final==metrics['checkpoint']['sha256']==json.load(open(src/'manifest.json'))['files'][directory.name+'/final.pt']
    assert metrics['budget']==metrics['tensorboard']['last_token']==52650496
    assert json.load(open(directory/'config.json'))['dataset_sha256']==sha(data/'manifest.json')
    d=ROOT/('a26_'+name)
    origin=dict(data=sha(data/'manifest.json'),final=final,parent=sha(old/'manifest.json'),arm=PLAN[i][j],
                code=sha(__file__),operator=sha(HERE/'diagonal_slots.py'),methods=METHODS,groups=GROUPS)
    if (d/'manifest.json').is_file():
        verify(d)
        assert json.load(open(d/'source.json'))==origin
        return
    d.mkdir(exist_ok=True)
    if (d/'source.json').exists():
        assert json.load(open(d/'source.json'))==origin
    else:
        save(d/'source.json',origin)
    shutil.copy(__file__,d)
    shutil.copy(HERE/'diagonal_slots.py',d)
    tok=torch.from_numpy(np.load(data/'dev.npy').astype('int64')).cuda()
    bucket=torch.from_numpy(np.load(data/'groups.npy').astype('int64')).cuda()
    assert tok.shape==(4096,257)
    ref=np.load(old/(name+'.npy'),mmap_mode='r')
    m=restore(directory).eval().requires_grad_(False)
    for start in range(0,4096,128):
        target=d/f'docs{start:04}.npz'
        if target.exists():continue
        proofs=[];vs=[];ms=[];cs=[];aux=[]
        step=8 if torch.cuda.mem_get_info()[0]>4.5e9 else 4
        for k,b in enumerate(tok[start:start+128].split(step)):
            M,mask,cond,extra,proof=score(m,b[:,:-1],b[:,1:],bucket,k==0 and start%512==0)
            vs.append(M.cpu().numpy());ms.append(mask.cpu().numpy());cs.append(cond.cpu().numpy())
            aux.append(extra.cpu().numpy())
            if proof:proofs.append(proof)
        values=np.concatenate(vs)
        masks=np.concatenate(ms)
        given=ref[start:start+128]
        assert np.isfinite(values).all()
        np.testing.assert_allclose(values[...,0],given[...,COLS.index('native')],rtol=1.e-5,atol=3.e-5)
        np.testing.assert_allclose(values[...,1],given[...,COLS.index('delta_1.0')],rtol=1.e-5,atol=4.e-5)
        np.testing.assert_array_equal(np.concatenate(cs),given[...,[COLS.index('fresh'),COLS.index('low')]])
        doc=np.einsum('btm,btg->bmg',values.astype('float64'),masks.astype('float64'))
        with target.with_suffix('.partial').open('wb') as f:
            np.savez(f,loss=doc,n=masks.sum(1),proof=np.asarray([[p[k] for k in CHECKS] for p in proofs]).reshape(-1,len(CHECKS)),
                     observed=np.concatenate(aux),seen=~np.concatenate(cs)[...,0],low=np.concatenate(cs)[...,1])
        target.with_suffix('.partial').rename(target)
        if start%512==0:print(name,start,proofs,flush=True)
    seal(d,dict(source=origin,tests=CHECKS,extras=['shared_self','slot_self','max_self','min_self']))


def summary():
    path=ROOT/'a26_summary'
    if (path/'manifest.json').exists():return verify(path)
    path.mkdir(exist_ok=True)
    rows=[];checks=[];descriptions=[]
    sources={}
    for stage,seed,i,j in EXPERIMENTS[:2]:
        name=f'{stage}_{j}'
        d=ROOT/('a26_'+name);verify(d)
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
            rng=np.random.default_rng(17260917)
            w=rng.multinomial(len(v),np.full(len(v),1/len(v)),size=2000).astype('float64')
            assert n[:,0].sum()==len(v)*256
            point=v.sum(0)/n.sum(0)
            boost=(w@v.reshape(len(v),-1)).reshape(len(w),*point.shape)/(w@n)[:,None,:]
            lo,hi=np.quantile(boost,[.025,.975],axis=0)
            for ix,key in enumerate(METHODS):
                for k,group in enumerate(GROUPS):
                    rows.append(dict(model=name,split=split,method=key,group=group,n=n[:,k].sum(),
                                     delta=point[ix,k],lo=lo[ix,k],hi=hi[ix,k],win=(boost[:,ix,k]<0.).mean()))
            for group,mask in [('seen',z['seen'][sl]),('low_seen',z['seen'][sl]&z['low'][sl])]:
                o=z['observed'][sl][mask]
                descriptions.append(dict(model=name,split=split,group=group,n=len(o),direct=o[:,0].mean(),
                                         self=o[:,1].mean(),negative=(o[:,1]<0).mean(),strong=(o[:,1]<-o[:,0]).mean()))
    dump(path/'summary.csv',rows);dump(path/'checks.csv',checks);dump(path/'obs.csv',descriptions)
    shutil.copy(__file__,path)
    seal(path,sources)


if __name__=='__main__':
    verify(ROOT/'text');verify(ROOT/'a15')
    for spec in EXPERIMENTS[:2]:
        if sys.argv[1]=='all' or spec[0] in sys.argv[1:]:run(*spec)
    if sys.argv[1] in ('all','summary'):summary()

