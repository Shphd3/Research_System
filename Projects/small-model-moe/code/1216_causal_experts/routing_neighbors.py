"""Study final FFN route transfer between exactly matched prefix positions.

All donor lookups see the causal input token, position, learned activations and
model parameters. Outcomes and frequency groups are used only after routing.
"""
from util import *
from confirm import restore
from sae_fit import fit,check,dense_codes
from topk_sae import TopKSAE
from real_results import dump,previous
from torch.nn import functional as F
import torch,sys

MODELS=["risk_all_10_grouped_32_top_plain_bal_soft_study_post_4_128_gridpast1","risk_all_10_fair_top_plain_bal_study_post_4_128_gridpast1"]
STEPS=np.arange(15,256,16)
BATCH=32
FIT=dict(width=2048,k=32,epochs=3,batch=2048,lr=.002)

def donors(x,steps=STEPS,seed=411,k=8):
    n=len(x)
    rng=np.random.default_rng(seed)
    out=np.full((len(steps),n,k),-1,dtype=np.int32)
    shifts=np.arange(1,k+1)[None,:]
    ids=np.arange(n)
    for i,t in enumerate(steps):
        words=x[:,t]
        order=np.lexsort((rng.random(n),words))
        _,start,cnt=np.unique(words[order],return_index=True,return_counts=True)
        first,size=np.repeat(start,cnt),np.repeat(cnt,cnt)
        chosen=order[first[:,None]+(ids[:,None]+shifts-first[:,None])%size[:,None]]
        sel=size>k
        assert np.all(words[order[sel],None]==words[chosen[sel]])
        assert not np.any(order[sel,None]==chosen[sel])
        out[i,order[sel]]=chosen[sel]
    return out

@torch.no_grad()
def trace(m,docs,steps=None):
    keys=[];gates=[]
    m.fair_watch=True
    assert not m.training and m.intra_layers[-1]==3
    try:
        for s in range(0,len(docs),BATCH):
            ids=torch.as_tensor(docs[s:s+BATCH,:-1].astype(np.int64),device='cuda')
            with torch.autocast('cuda',torch.bfloat16):m.encode(ids)
            z=m.fair_trace[-1]
            assert torch.equal(z['key'],z['x'])
            # Detach from the transient activation record.
            if steps is not None:
                gates.append(z['gate'][:,steps].float().clone())
                keys.append(z['key'][:,steps].float().clone())
            else:keys.append(z['key'].float().clone())
    finally:
        m.fair_watch=False;m.fair_trace=[]
    key=torch.cat(keys)
    if steps is None:return key.flatten(0,1)
    return key.transpose(0,1).contiguous(),torch.cat(gates).transpose(0,1).contiguous()

@torch.no_grad()
def neighbors(h,gates,graphs,base_center,codebooks):
    """For each token choose among *the same eight* other-document donors."""
    choice={'random':graphs[...,0].clone()}
    audit={}
    for t in range(len(h)):
        x=h[t]
        p=graphs[t]
        valid=p[:,0]>=0
        def one(name,key):
            keys=F.normalize(key.flatten(1).float(),dim=1)
            store=choice.setdefault(name,torch.full_like(choice['random'],-1))
            for a in range(0,len(p),512):
                ok=valid[a:a+512]
                v=p[a:a+512][ok]
                s=(keys[a:a+512][ok,None,:]*keys[v]).sum(-1)
                if len(v):store[t,a:a+512][ok]=v.gather(1,s.argmax(1,keepdim=True))[:,0]
            assert torch.equal(valid,store[t]>=0)
        one('hidden',x)
        one('centered',x-base_center)
        one('gate',gates[t])
        for k,c in codebooks.items():one(k,dense_codes(c,x))
    active=gates>0.
    for k,v in choice.items():
        mask=v>=0
        ii=torch.arange(len(h),device=v.device)[:,None]
        overlap=(active[ii,v]&active).flatten(2).sum(-1)/active.flatten(2).sum(-1)
        dist=(gates-gates[ii,v]).flatten(2).square().sum(-1)
        audit[k]=dict(active_overlap=float(overlap[mask].mean()),mean_squared_distance=float(dist[mask].mean()))
    return choice,audit

@torch.no_grad()
def evaluate(m,docs,h,gates,choice,dst):
    device=gates.device
    doc=torch.as_tensor(docs.astype(np.int64),device=device)
    labels=doc[:,1:]
    v=np.load(ROOT/'text/groups.npy')
    tail=(v[docs[:,1:]]>=2)[:,STEPS].T
    unseen=~previous(docs,len(v))[:,STEPS].T
    res={}
    for label,neighbors_idx in [('actual',None),*choice.items()]:
        path=dst/(label+'.npz')
        more=[];count=0
        for it,t in enumerate(STEPS):
            now=torch.full((len(doc),),int(t),device=device,dtype=torch.long)
            losses=[]
            def override(idx,key,logits,gate):
                nonlocal count
                if idx!=len(m.intra_layers)-1:return gate
                count+=1
                if a==0:
                    assert torch.equal(key[:,t],h[it,a:a+BATCH])
                    assert torch.equal(gate[:,t],gates[it,a:a+BATCH])
                q=neighbors_idx[it,a:a+BATCH]
                out=gate.clone();ok=q>=0
                out[ok,t]=gates[it,q[ok]]
                return out
            m.fair_override=None if neighbors_idx is None else override
            # The unchanged forecast is computed for all positions in one pass.
            if neighbors_idx is None and it>0:break
            try:
                for a in range(0,len(doc),BATCH):
                    x=doc[a:a+BATCH,:-1];y=labels[a:a+BATCH]
                    with torch.autocast('cuda',torch.bfloat16):
                        parts=m.predict(x)
                        ll=-m.target(parts,x,y)
                    if a==0:
                        ans=m.distribution(parts,x,now[a:a+BATCH])[:,0]
                        assert torch.allclose(ans.gather(1,y[:,t,None])[:,0],ll[:,t].neg().exp(),atol=2.e-5)
                    if neighbors_idx is None:losses.append(ll[:,STEPS].T)
                    else:losses.append(ll[:,t])
            finally:m.fair_override=None
            if neighbors_idx is None:
                main=torch.cat(losses,dim=-1)
                more=main
            else:
                v1=torch.cat(losses)
                if it>0 and a==0:assert len(v1)==len(doc)
                good_mask=neighbors_idx[it]>=0
                torch.testing.assert_close(v1[~good_mask],main[it,~good_mask],atol=2.e-5,rtol=1.e-5)
                more.append(v1)
            if neighbors_idx is not None and (it+1)%4==0:print(label,it+1,'of',len(STEPS),flush=True)
        if neighbors_idx is not None:
            assert count==len(STEPS)*((len(doc)+BATCH-1)//BATCH)
            more=torch.stack(more)
        arr=more.cpu().numpy().astype(np.float64)
        assert np.isfinite(arr).all()
        res[label]=arr
        np.savez_compressed(path,loss=arr,positions=STEPS,low=tail,fresh=unseen,
            targets=docs[:,STEPS+1].T,sources=docs[:,STEPS].T)
    return res,tail,unseen

def summarize(res,tail,unseen,valid,docs=2000,seed=6710):
    n=tail.shape[1]
    rng=np.random.default_rng(seed)
    dist=rng.multinomial(n,np.ones(n)/n,size=docs).astype('float64')
    out=[]
    for group,mask in [('all',np.ones_like(tail)),('tail',tail),('first',tail&unseen),('freq',~tail)]:
        m=valid&mask
        denom=m.sum(0).astype('float64')
        q=dist@denom
        assert q.min()>0
        for name,v in res.items():
            for ref,z in res.items():
                if name==ref:continue
                if ref not in ('actual','random','hidden','centered','random_code'):continue
                ctr=((v-z)*m).sum(0)
                lo,hi=np.quantile((dist@ctr)/q,[.025,.975])
                out.append(dict(group=group,matched=int(m.sum()),total=int(mask.sum()),model=name,
                    vs=ref,nll=v[m].mean(),delta=ctr.sum()/denom.sum(),lo=lo,hi=hi))
    return out

def run(which,tag):
    arm=MODELS[which]
    base=ROOT/'remote/f2'
    assert json.load(open(base/'execution_certificate.json'))['job']['state']=='SUCCEEDED'
    folder=base/'results/train'/('s2751_'+arm)
    h0=sha(folder/'final.pt')
    dst=ROOT/tag;dst.mkdir()
    for f in ('routing_neighbors.py','sae_fit.py','topk_sae.py','grouped_layers.py','fair_layers.py','study.py'):
        shutil.copy(HERE/f,dst/f)
    torch.cuda.set_device(0)
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=True
    m=restore(folder).requires_grad_(False)
    provenance=dict(parent=str(folder),weights=h0,arm=arm,hook='layer 4 post norm2 FFN key',width=256,
                    source=sha(ROOT/'text/manifest.json'),documents=8192)
    x=trace(m,np.load(ROOT/'text/train.npy',mmap_mode='r')[:8192])
    assert x.shape==(2097152,256)
    center=x.mean(0)
    print('frozen',arm,len(x),flush=True)
    torch.manual_seed(61)
    dic=dict(random_code=TopKSAE(dim=256,width=2048,k=32,center=center).cuda().eval())
    for seed in (61,62):
        fit(x,dst/f'smoke{seed}',seed,provenance=provenance,smoke=True,**FIT)
        dic['sae'+str(seed)]=fit(x,dst/f'sae{seed}',seed,provenance=provenance,**FIT)
        print('fit',seed,flush=True)
    del x
    torch.cuda.empty_cache()
    docs=np.load(ROOT/'corpus_second/eval.npy')
    h,gates=trace(m,docs,STEPS)
    assert h.shape==(16,8192,256)
    stats={k:check(d,h.flatten(0,1))[0]for k,d in dic.items()}
    graph=donors(docs[:,:-1])
    valid=graph[:,:,0]>=0
    p=torch.as_tensor(graph.astype(np.int64),device=h.device)
    choice,alignment=neighbors(h,gates,p,center,dic)
    save(dst/'selection.json',dict(quality=stats,alignment=alignment,matched=int(valid.sum()),
              positions=STEPS.tolist(),eval_hash=sha(ROOT/'corpus_second/manifest.json')))
    np.savez_compressed(dst/'matches.npz',valid=valid,pool=graph,**{k:v.cpu().numpy() for k,v in choice.items()})
    print('donors',valid.sum(),stats,flush=True)
    values,tail,unseen=evaluate(m,docs,h,gates,choice,dst)
    dump(dst/'scores.csv',summarize(values,tail,unseen,valid))
    seal(dst,dict(**provenance,summary='donor minus reference NLL at same last token and position'))
if __name__=='__main__':run(int(sys.argv[1]),sys.argv[2])
