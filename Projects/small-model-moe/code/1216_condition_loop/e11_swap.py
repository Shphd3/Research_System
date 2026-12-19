"""Frozen prefix swaps. Cross-item transfer and matched perturbations.
All labels enter calibration or scoring only, never the unmodified forward pass.
"""
from common import *
from e11data import inputs,raw
from e11 import tensor,Model
from readout import POS,all_scores

def centers(v,g,n):
    return torch.stack([v[g==k].double().mean(0) for k in range(n)]).float()
def closer(h,c,u,v):
    return ((h-c[u]).square().sum(-1)<(h-c[v]).square().sum(-1)).float()
@torch.no_grad()
def collect(m,d,dev):
    hs=[]
    for x in tensor(d['x'],dev).split(384):
        logit,st=m(x,True)
        hs.append(torch.stack([h[:,-1] for h in st[1:4]],1))
    return torch.cat(hs)
@torch.no_grad()
def step_read(m,h,loop,replacement):
    # Replace only the question endpoint. All earlier tokens retain their own causal computation.
    w=h.clone()
    w[:,-1]=replacement
    for t in range(loop,4):
        block=m.layers()[t]
        if t==3:
            y=block.ln_a(w)
            q=block.w_q(y[:,-1:])
            scores=torch.bmm(q,block.w_k(y[:,POS]).transpose(1,2))[:,0]/math.sqrt(q.shape[-1])
        w=block(w,m.causal)
    return scores,m.head(m.ln_o(w[:,-1]))
@torch.no_grad()
def examine(model,ev,seed,dev,loc,quick=False):
    model.eval()
    c1,c2=ev['c1'],ev['c2']
    tr,te=collect(model,c1,dev),collect(model,c2,dev)
    mu=centers(tr,tensor(c1['branch'],dev),8)
    B=centers(te,tensor(c2['branch'],dev),8)
    I=centers(te,tensor(c2['obj'],dev),16)
    assert torch.isfinite(B).all() and torch.isfinite(I).all()
    rows=[];results=[]
    z=ev['rare']
    n=64 if quick else len(z['x'])
    assert n%16==0
    inp={k:tensor(v[:n],dev) for k,v in z.items()}
    cals=set(zip(c1['branch'].tolist(),c1['obj'].tolist()))
    assert not cals.intersection(zip(z['branch'].tolist(),z['obj'].tolist()))
    tags=['orig','cross','same_table','reverse','alias','random']
    for loop in (1,2,3):
        batch=[]
        rg=torch.Generator(device=dev).manual_seed(10*seed+loop)
        for start in range(0,n,128):
            d={k:v[start:start+128] for k,v in inp.items()}
            logits,states=model(d['x'],True)
            s0=all_scores(model,states)[-1]
            ix=torch.arange(len(logits),device=dev)
            alt=ix^8
            b,i=d['branch'],d['obj']
            assert (b[alt]==(b^1)).all() and (i[alt]==i).all()
            h=states[loop];h0=h[:,-1]
            diff=mu[b^1,loop-1]-mu[b,loop-1]
            deltas=[h0*0,diff,h0[alt]-h0,-diff,h0[ix^4]-h0]
            for j in range(2 if quick else 16):
                v=F.normalize(torch.randn(h0.shape,generator=rg,device=dev),dim=1)
                deltas.append(v*diff.norm(dim=1,keepdim=True))
            trial=[]
            for j,delta in enumerate(deltas):
                # For a direct transplant copy the donor exactly, avoiding cancellation noise.
                r=h0[alt] if j==2 else h0[ix^4] if j==4 else h0+delta
                s,v=step_read(model,h,loop,r)
                if j==0:
                    assert float((v-logits).abs().max())<1e-4 and float((s-s0).abs().max())<1e-4
                # The original question is the source, the counterfactual question is the destination.
                old=d['y'];new=old[alt]
                branch=closer(r,B[:,loop-1],b^1,b)
                item=closer(r,I[:,loop-1],i,i[ix^1])
                new_logit=v[ix,new]-v[ix,old]
                trial.append(torch.stack([(s.argmax(1)==d['target'][alt]).float(),(v.argmax(1)==new).float(),
                    (s.argmax(1)==d['target']).float(),(v.argmax(1)==old).float(),
                    branch,item,new_logit,delta.norm(dim=1),
                    (v.argmax(1)==old[ix^1]).float(),(v.argmax(1)==old[alt^1]).float(),
                    ((s.argmax(1)==d['target'][alt])&(s0.argmax(1)==d['target'])).float(),
                    ((v.argmax(1)==new)&(logits.argmax(1)==old)).float(),
                    closer(r,B[:,loop-1],b,b^1)],1))
            batch.append(torch.stack([*trial[:5],torch.stack(trial[5:]).mean(0)],1))
        arr=torch.cat(batch).cpu().numpy()
        assert np.isfinite(arr).all()
        names=['new_evidence','new_answer','old_evidence','old_answer','decode_dest','decode_item','new_old_logit','delta_norm','other_obj','both_changed','correct_to_new_evidence','correct_to_new_answer','decode_source']
        assert np.allclose(arr[:,1,7],arr[:,5,7],atol=1e-5)
        for j,k in enumerate(tags):
            rows.append(dict(seed=seed,loop=loop,kind=k,n=n,**dict(zip(names,arr[:,j].astype(float).mean(0).tolist()))))
        results.append(arr)
    csvfile(loc/'paired.csv',rows)
    np.savez_compressed(loc/'paired.npz',fields=names,arm=tags,trial=np.stack(results),table=z['table'][:n],branch=z['branch'][:n],obj=z['obj'][:n])
    print('SWAP',seed,n,'L3 original decode',rows[-6]['decode_source'],'L3 branch transplant',rows[-5]['decode_dest'],'evidence lift',rows[-5]['new_evidence']-rows[-1]['new_evidence'],flush=True)
    from e11_paths import paths
    paths(model,ev,seed,dev,loc,mu,quick)
    return rows
def run():
    dev=setup()
    root=Path(os.environ['OUT'])
    rank=int(os.environ['GPU_ID'])
    gate=jload(Path(__file__).with_name('gate.json'))
    for group in gate['sources']:
        parent=Path(group['src'])
        for seed in group['seeds'][rank::4]:
            mat=raw(seed,group['stage'])
            for arm in group['arms']:
                dr=parent/group['stage']/str(seed)/arm
                loc=root/group['stage']/str(seed)/arm
                loc.mkdir(parents=True)
                tr,ev,sha0=inputs(mat,arm,seed)
                m=Model(seed,arm)
                ck=dr/'s8192.pt'
                assert sha(ck)==group['sha'][str(seed)+'/'+arm]
                s=torch.load(ck,map_location='cpu',weights_only=False)
                assert s['input_sha']==sha0
                m.load_state_dict(s['model'])
                assert m.digest()==jload(dr/'done.json')['final']
                examine(m.to(dev),ev,seed,dev,loc)
                from e11_rounds import transfer
                transfer(m,ev,tr,seed,dev,loc)
    print('DONE swap',rank,flush=True)
if __name__=='__main__':run()
