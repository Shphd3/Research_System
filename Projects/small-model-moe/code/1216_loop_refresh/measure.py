"""Exact one-entry-per-position counterfactuals on the last application of a frozen shared block."""
import itertools, json, math, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).resolve().parent.parent/'1215_rank_function'))
from loop import (R, OLD, panel, getmodel, TokenSequences, CONTEXT, document_ids_and_positions,
                  build_attention_mask, token_nll, sha)

OUT=R/'1216_loop_refresh'
WINS=(1,4,16,64)
SEED=1216003
def choose(scores,visible):
    indices=scores.masked_fill(~visible,-torch.inf).topk(16,-1).indices
    return torch.zeros_like(visible).scatter_(-1,indices,True) & visible

@torch.inference_mode()
def run(model,ref,alt,smoke):
    ix,pos=panel(alt)
    if smoke:ix,pos=ix[:2],pos[:2]
    tag=('check' if smoke else 'panel')+str(alt)
    assert not (OUT/(tag+'.npz')).exists()
    torch.manual_seed(SEED+alt)
    s=time.monotonic()
    l=model.layer
    data=TokenSequences(str(OLD/'input/bins'),'heldout',CONTEXT).get(ix.tolist())
    assert model.cfg.document_mask
    metrics,weights={},{}
    distances=[]
    check=[]
    for start in range(0,len(ix),2):
        x=data[start:start+2].cuda()
        inp=x[:,:-1]
        doc,p=document_ids_and_positions(inp,model.cfg.eot_token)
        mask=build_attention_mask(doc,True)
        b=torch.arange(len(x),device='cuda')[:,None]
        j=torch.tensor(pos[start:start+2],dtype=torch.long,device='cuda')
        y=x[b,j+1]
        visible=mask[:,0][b,j]
        dist=j.unsqueeze(-1)-torch.arange(inp.shape[1],device='cuda')
        counts=p[b,j]+1
        distances.append(counts.cpu().numpy())
        assert torch.equal(visible.sum(-1),counts) and not (visible & (dist<0)).any()
        with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
            h=model.tok_emb(inp)+model.pos_emb(p)
            q,k,v={},{},{}
            for t in (1,2,3,4):
                if t>=3:
                    u=l.ln_a(h)
                    q[t]=l.w_q(u)[b,j]
                    k[t]=l.w_k(u)
                    v[t]=l.w_v(u)
                if t==4:
                    res=h[b,j]
                h=l(h,mask)
            if start==0:
                torch.testing.assert_close(h,model.states(inp,4),atol=0,rtol=0)
            def read(qq,kk,vv,valid):
                return F.scaled_dot_product_attention(qq[:,None],kk[:,None],vv[:,None],
                    attn_mask=valid[:,None])[:,0]
            def score(name,a):
                if name=='reference':
                    last=h[b,j]
                else:
                    m=res+l.w_o(a)
                    last=m+l.w_2(F.gelu(l.w_1(l.ln_m(m))))
                logits=model.head(model.ln_o(last))
                loss=token_nll(logits,y)
                if name=='reference' and start==0:
                    torch.testing.assert_close(loss[:,:12].flatten(),
                       F.cross_entropy(logits[:,:12].flatten(0,1).float(),y[:,:12].flatten(),reduction='none'),
                       atol=5e-6,rtol=2e-6)
                metrics.setdefault(name,[]).append(loss.cpu().numpy())
            score('reference',None)
            for a,c,d in itertools.product((4,3),repeat=3):
                score(f'{a}{c}{d}',read(q[a],k[c],v[d],visible))
            # Each query sees exactly one version of each valid source. Keys in V-only case are identical.
            pairv=torch.cat([v[4],v[3]],dim=1)
            pairk={mode:torch.cat([k[4],k[3 if mode=='kv' else 4]],dim=1) for mode in ('v','kv')}
            with torch.autocast('cuda',enabled=False):
                scores={t:torch.bmm(q[t].float(),k[t].float().transpose(-2,-1))/math.sqrt(k[t].shape[-1]) for t in [3,4]}
                attention=scores[4].masked_fill(~visible,-torch.inf).softmax(-1)
            def replace(name,fresh,n,mode='v'):
                assert torch.equal(fresh.sum(-1),counts.clamp_max(n))
                assert not (fresh&~visible).any()
                newmask=torch.cat([fresh,visible&~fresh],-1)
                a=read(q[4],pairk[mode],pairv,newmask)
                score(name,a)
                if mode=='v':weights.setdefault(name,[]).append((attention*fresh).sum(-1).cpu().numpy())
                if start==0 and (name in ['v16','kv16','top3','top4']):
                    # Independently gather a single KV for every visible source at six queries.
                    with torch.autocast('cuda',enabled=False):
                        for z in (0,1):
                            for slot in (0,127,1800):
                                take=fresh[z,slot,:,None]
                                k1=torch.where(take,k[4][z],k[3 if mode=='kv' else 4][z]).float()
                                v1=torch.where(take,v[4][z],v[3][z]).float()
                                prob=(k1@q[4][z,slot].float()/math.sqrt(k1.shape[-1])).masked_fill(~visible[z,slot],-torch.inf).softmax(-1)
                                out=prob@v1
                                rel=(out-a[z,slot].float()).norm()/out.norm().clamp_min(1e-6)
                                check.append(float(rel))
                                assert rel<.025
            for width in WINS:
                for mode in ('v','kv'):
                    replace(mode+str(width),visible&(dist<width),width,mode)
            replace('earliest', visible&(p[:,None,:]<16),16)
            for t in [3,4]:replace('top'+str(t),choose(scores[t],visible),16)
            for r in range(4):
                rnd=torch.rand(visible.shape,device='cuda')
                replace('rand'+str(r),choose(rnd,visible),16)
                replace('selfrand'+str(r),choose(rnd.masked_fill(dist==0,2.),visible),16)
            # Both banks contain the same values under the same split mask.
            both=torch.cat([visible&(dist<16),visible&(dist>=16)],-1)
            score('noop', read(q[4],pairk['v'],torch.cat([v[4],v[4]],1),both))
        if start%12==0:print(tag,start+2,'elapsed',round(time.monotonic()-s,1),flush=True)
    arr={k:np.concatenate(a) for k,a in metrics.items()}
    assert all(np.isfinite(a).all() for a in arr.values())
    prev=np.load(ref/'nll.npy',mmap_mode='r')[ix[:,None],pos]
    checks={}
    for name,base in [('reference',prev),('444',arr['reference']),('noop',arr['444'])]:
        difference=arr[name]-base
        checks[name]=[float(a) for a in [np.mean(abs(difference)),difference.mean(),abs(difference).max()]]
        assert checks[name][0]<.03 and abs(checks[name][1])<.003
    print(tag,checks,max(check),'peak',torch.cuda.max_memory_allocated(),flush=True)
    np.savez(OUT/(tag+'.npz'),idx=ix,pos=pos,nvis=np.concatenate(distances),**arr,
             **{'mass_'+k:np.concatenate(v) for k,v in weights.items()})
    return dict(id=tag,elapsed=time.monotonic()-s,checks=checks,sha=sha(OUT/(tag+'.npz')),max_rel_fp32=max(check))

if __name__=='__main__':
    smoke=sys.argv[1]=='smoke'
    assert len(np.intersect1d(panel(0)[0],panel(1)[0]))==0
    net,ref,checksum=getmodel(4)
    info=dict(device=str(torch.cuda.get_device_properties(0)),torch=torch.__version__,
              weights=checksum,parameters=net.num_weights(),config=vars(net.cfg),code=sha(Path(__file__)),seed=SEED)
    print(info,flush=True)
    info['panels']=[run(net,ref,t,smoke) for t in ([0] if smoke else [0,1])]
    (OUT/('smoke.json' if smoke else 'full.json')).write_text(json.dumps(info,indent=2,default=str))
