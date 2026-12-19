"""A16. Match real English contexts and intervene only on the eight associative read proportions.

No reference to held-out labels enters the x-only matching rule. The stricter xy diagnostic
requires matching the label as well and is never used to make a deployable prediction.
"""
from __future__ import annotations
from pathlib import Path
import json
import shutil
import sys

import numpy as np
import torch
from torch.nn import functional as F

from allocation_capture import PLAN
from confirm import restore
from relative_gate import pairs
from real_results import verify, previous, dump
from util import ROOT, HERE, sha, save, seal

BS = 32
SIZE = 2048
SWAP = ('actual','native','swap','swap_scale','r_only','uniform','parent','own','other','own_scale','other_scale')
METRICS = ('baseline','mae','swap','swap_scale','r_only','uniform','parent','forced','forced_scale')


def plans(test):
    if test=='pilot':
        return [('f10',2803,3,PLAN[0][3]),('f5b',2785,4,PLAN[1][4])]
    if test=='r16':
        cfg=json.load(open(ROOT/'remote/r16/release/r16.json'))
        assert cfg['eval_source']=='corpus_fourth' and cfg['seeds']==[2811,2812,2813,2814,2815]
        assert json.load(open(ROOT/'remote/r16/execution_certificate.json'))['job']['state']=='SUCCEEDED'
        return [('r16',seed,i,cfg['contrast_keys'][i]) for i in [40,42,43] for seed in cfg['seeds']]
    raise ValueError(test)


def matched(docs,dom,kind,vocab,i):
    assert kind in ('x','xy')
    indices=pairs(docs,dom,vocab,kind=='xy',seed=197771+i)
    take=indices!=np.arange(dom.size).reshape(dom.shape)
    a=np.flatnonzero(take)
    b=indices.ravel()[a]
    assert len(a)==len(set(b))
    assert np.array_equal(indices.ravel()[b],a)
    assert np.all(a//dom.shape[1]!=b//dom.shape[1])
    assert np.all(dom.ravel()[a]!=dom.ravel()[b])
    for arr in ([docs[:,:-1],docs[:,1:]] if kind=='xy' else [docs[:,:-1]]):
        assert np.array_equal(arr.ravel()[a],arr.ravel()[b])
    return a,b


def queries(m,x):
    return m.assoc_qnet(m.encode(x)).float().softmax(-1)


@torch.inference_mode()
def discover(m,docs):
    assert len(docs)==SIZE
    count=np.zeros((m.assoc_experts,)*2,dtype='int64')
    for i,block in enumerate(np.split(docs,SIZE//BS)):
        x=torch.as_tensor(block[:,:-1].astype(np.int64), device=m.study_u.device)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            q=queries(m,x)
        d=q.argmax(-1).cpu().numpy()
        a,b=matched(block,d,'xy',m.vocab,i)
        np.add.at(count,(d.ravel()[a],d.ravel()[b]),1)
    assert np.array_equal(count,count.T)
    j,k=np.unravel_index(np.triu(count,k=1).argmax(),count.shape)
    assert count[j,k]>0
    return dict(a=int(j),b=int(k),pairs=int(count[j,k]),cross=count.tolist())


def directions(U, u, r, q, values, beta, qd, rd):
    """Normalize only the *conditional* branch's centered vocabulary standard deviation."""
    raw=(q[...,None]*values).sum(-2)
    donor=(qd[...,None]*values).sum(-2)
    rows=torch.arange(len(q),device=q.device)
    own=values[rows,q.argmax(-1)]
    other=values[rows,qd.argmax(-1)]
    def width(v):
        scores=v@U.T
        return scores.std(-1,correction=0,keepdim=True)
    norm=width(raw)
    def scale(v):
        den=width(v)
        new=v*(norm/den.clamp_min(1.e-15))
        # If all terms are zero the intervened branch cannot carry information.
        assert torch.all((den>1.e-15)|(norm<1.e-12))
        torch.testing.assert_close(width(new),norm,rtol=2.e-4,atol=1.e-6)
        return new
    out=[raw,donor,scale(donor),raw,values.mean(-2),torch.zeros_like(raw),own,other,scale(own),scale(other)]
    return [(rd if i==3 else r)*(u+beta*v) for i,v in enumerate(out)]


def losses(m,x,y,public,rev,d,recv,other):
    """Common scores, pointer, strength and memory stay on the recipient."""
    def get(t,at=recv):return t.flatten(0,1)[at].float()
    q,r,v,u=(get(d[k]) for k in ('queries','r','values','u'))
    qd,rd=(get(d[k],other) for k in ('queries','r'))
    assert torch.all(q.argmax(-1)!=qd.argmax(-1))
    U=m.study_u.float()
    labels=y.flatten()[recv]
    p0,g,a=public
    assert g is rev[1] and a is rev[2]
    frozen=p0.flatten(0,1)[recv].float()
    gate=get(g)
    # Only indices with a valid match enter the copy probability.
    match=y[:,:,None]==x[:,None,:]
    pm=(a*match[:,None]).sum(-1).transpose(1,2)
    mem=(get(pm)*gate[:,1:]).sum(-1).log()
    wt=gate[:,0].log()
    def score(lp):
        return -torch.logaddexp(lp.gather(1,labels[:,None]).squeeze(-1)+wt,mem)
    act=score(get(rev[0]))
    torch.testing.assert_close(act,-m.target(rev,x,y).flatten()[recv],rtol=1.e-5,atol=1.e-5)
    ops=directions(U,u,r,q,v,m.assoc_beta.float(),qd,rd)
    values=[act]+[score((frozen+t@U.T).log_softmax(-1)) for t in ops]
    assert len(values)==len(SWAP)
    return torch.stack(values,-1).cpu().numpy()


@torch.inference_mode()
def block_scores(m,arr,block_id,groups,check=False):
    batch=torch.as_tensor(arr.astype(np.int64),device=m.study_u.device)
    x,y=batch[:,:-1],batch[:,1:]
    with torch.autocast('cuda',dtype=torch.bfloat16):
        public,rev,d=m.traces(x)
        if check:
            torch.testing.assert_close(d['queries'],queries(m,x),rtol=0.,atol=0.)
    dom=d['queries'].argmax(-1).cpu().numpy()
    seen=previous(arr,m.vocab)
    bucket=groups[arr[:,1:]]
    result={}
    for kind in ('x','xy'):
        a,b=matched(arr,dom,kind,m.vocab,block_id)
        # Modest chunks keep vocabulary projections small on a shared device.
        score=[]
        for start in range(0,len(a),1024):
            i,j=(torch.as_tensor(k[start:start+1024],device=x.device) for k in (a,b))
            score.append(losses(m,x,y,public,rev,d,i,j))
        values=np.concatenate(score) if score else np.empty((0,len(SWAP)),dtype='float32')
        assert np.isfinite(values).all()
        offset=block_id*x.numel()
        out=dict(pos=a+offset,donor=b+offset,dom=dom.ravel()[a],other=dom.ravel()[b],
                 rare=bucket.ravel()[a]>=2,new=~seen.ravel()[a],donor_new=~seen.ravel()[b],loss=values)
        for name,t in out.items():result[kind+'_'+name]=t
    return result


def summarize(trace,chosen):
    pred={}
    for kind in ('x','xy'):
        labels={k[len(kind)+1:]:trace[k] for k in trace if k.startswith(kind+'_')}
        loss=labels['loss'].astype('float64')
        raw,base=loss[:,0],loss[:,1]
        cols=[raw,abs(base-raw),*(loss[:,i]-base for i in range(2,7)),loss[:,8]-loss[:,7],loss[:,10]-loss[:,9]]
        assert len(cols)==len(METRICS)
        idx=labels['pos']//(BS*256)
        subset={'all':np.ones(len(idx),bool),'first_tail':labels['new']&labels['rare']}
        if kind=='xy':
            subset['both_first_tail']=labels['rare']&labels['new']&labels['donor_new']
            for side in ('a','b'):
                pick=(labels['dom']==chosen[side])&(labels['other']==chosen['b' if side=='a' else 'a'])
                subset[side]=pick
                subset[side+'_first_tail']=pick&subset['both_first_tail']
        for name,mask in subset.items():
            receiver=labels['pos'][mask]
            donor=labels['donor'][mask]
            assert (receiver//(BS*256)==donor//(BS*256)).all()
            count=np.bincount(idx[mask],minlength=SIZE//BS)
            credited=np.unique(np.minimum(receiver,donor))
            pairs_n=np.bincount(credited//(BS*256),minlength=SIZE//BS)
            vals=[np.bincount(idx[mask],weights=x[mask],minlength=SIZE//BS) for x in cols]
            pred[kind+'_'+name]=np.stack([count,pairs_n]+vals,1)
    return pred


def gather(test, restrict=None):
    dest=ROOT/('a16_'+test)
    dest.mkdir(exist_ok=True)
    data=ROOT/'text'
    source=ROOT/'corpus_fourth' if test=='r16' else data
    for d in set((source,data)):verify(d)
    origin=dict(code=sha(__file__),matcher=sha(HERE/'relative_gate.py'),
                dev=sha(data/'manifest.json'),source=sha(source/'manifest.json'),test=test)
    if (dest/'input.json').exists():assert json.load(open(dest/'input.json'))==origin
    else:
        save(dest/'input.json',origin)
        for s in [Path(__file__),HERE/'relative_gate.py']:shutil.copy(s,dest)
    # Disable TF32 outside autocast when comparing branch norms in projected vocabulary space.
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.deterministic=True
    dev=np.load(data/'dev.npy')[:SIZE]
    groups=np.load(data/'groups.npy')
    todo=plans(test)
    def trained(stage,seed,j,arm):
        t=ROOT/'remote'/stage/'results/train'
        p=t/f's{seed}_{arm}'
        met=json.load(open(p/'metrics.json'))
        assert met['budget']==met['tensorboard']['last_token']==52650496
        assert met['checkpoint']['sha256']==json.load(open(t/'manifest.json'))['files'][p.name+'/final.pt']
        assert json.load(open(p/'config.json'))['dataset_sha256']==origin['dev']
        return p,met['checkpoint']['sha256']
    picks={}
    for spec in todo:
        p,ck=trained(*spec)
        z=f'id{spec[2]}_seed{spec[1]}'
        path=dest/(z+'.json')
        if not path.exists():
            pick=discover(restore(p),dev)
            save(path,dict(model=p.name,weights=ck,select=pick))
            print(z,'DEV',pick['a'],pick['b'],pick['pairs'],flush=True)
        v=json.load(open(path))
        assert v['model']==p.name and v['weights']==ck
        picks[z]=v
    docs=np.load(source/'eval.npy')[:SIZE] if test=='r16' else np.load(source/'dev.npy')[SIZE:]
    assert docs.shape==(SIZE,257)
    records=[]
    for spec in todo:
        p,ck=trained(*spec)
        z=f'id{spec[2]}_seed{spec[1]}'
        if restrict is not None and spec[2] not in restrict:continue
        path=dest/(z+'.npz')
        if not path.exists():
            m=restore(p)
            blocks=[]
            for i,block in enumerate(np.split(docs,SIZE//BS)):
                blocks.append(block_scores(m,block,i,groups,i==0))
                if i%16==0:print(z,'batch',i,flush=True)
            del m
            with path.with_suffix('.part').open('wb') as w:
                np.savez(w,**{key:np.concatenate([q[key] for q in blocks]) for key in blocks[0]})
            path.with_suffix('.part').rename(path)
        with np.load(path) as trace:states=summarize(trace,picks[z]['select'])
        for label,rows in states.items():
            for block,v in enumerate(rows):
                records.append(dict(model=z,arm=spec[3],id=spec[2],seed=spec[1],group=label,block=block,
                       **dict(zip(['n','pairs',*METRICS],v))))
        print('verified',z,flush=True)
    if restrict is not None:return
    dump(dest/'blocks.csv',records)
    seal(dest,dict(test=test,models=picks,metrics=METRICS,loss_cols=SWAP,docs=SIZE,block_size=BS))


if __name__=='__main__':
    gather(sys.argv[1],set(map(int,sys.argv[2:])) or None)

