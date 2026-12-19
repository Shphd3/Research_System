"""E11 P1: all subsets of rounds for paired prefix interventions.
The last position always recomputes its own query, keys, value and residual.
"""
from common import *
from readout import POS
from data import table_keys
KINDS=['branch','item','alias','code_branch','code_item']
def permute_codes(x,bit):
    branch=x[:,2:33:8]
    item=x[:,4:33:8]
    b=branch[:,:,None]==branch[:,None,:]
    i=item[:,:,None]==item[:,None,:]
    pairs=((~b)&i) if bit==8 else (b&(~i))
    assert (pairs.sum(2)==1).all()
    y=x.clone()
    y[:,POS]=x[:,POS].gather(1,pairs.long().argmax(2))
    assert ((x!=y).sum(1)==4).all()
    assert (x[:,POS].sort(1).values==y[:,POS].sort(1).values).all()
    return y
def caches(m,hs):
    return [h[:,:-1] for h in hs[:4]]
def schedule(dev,extra):
    mask=torch.zeros((4,32 if extra else 16,2,44),dtype=torch.bool,device=dev)
    code=torch.zeros((44,),dtype=torch.bool,device=dev)
    code[POS]=True
    for t in range(4):
        sel=((torch.arange(16,device=dev)>>t)&1).bool()
        mask[t,:16]=sel[:,None,None]
        if extra:
            mask[t,16+t,1]=code       # only value at the four code positions
            mask[t,20+t,0]=code       # only key
            mask[t,24+t]=code         # both
            mask[t,28+t]=~code        # context except code words
    return mask
@torch.no_grad()
def blended(m,h0,A,B,rules):
    # Preserve the native 45-token shapes, precision and fused attention kernel.
    # A and B are cached states for 44 causal prefix tokens, never the donor endpoint.
    outs=[]
    for idx in range(rules.shape[1]):
        h=h0[:,None]
        for j,layer in enumerate(m.layers()):
            maskk,maskv=rules[j,idx]
            kk=torch.where(maskk[None,:,None],B[j],A[j])
            vv=torch.where(maskv[None,:,None],B[j],A[j])
            # Per-token normalization commutes with an exact-prefix substitution.
            x=torch.cat((kk,h),dim=1)
            u=layer.ln_a(x)
            y=layer.ln_a(torch.cat((vv,h),dim=1))
            q=layer.w_q(u).unsqueeze(1)
            k=layer.w_k(u).unsqueeze(1)
            v=layer.w_v(y).unsqueeze(1)
            a=F.scaled_dot_product_attention(q,k,v,attn_mask=m.mask_at(j) if hasattr(m,"mask_at") else m.causal).squeeze(1)
            t=x+layer.w_o(a)
            h=(t+layer.w_2(F.gelu(layer.w_1(layer.ln_m(t)))))[:,-1:]
        outs.append(m.head(m.ln_o(h[:,0])))
    return torch.stack(outs,1)
def slow(m,h,A,B,index):
    # Direct reference invokes the actual block unmodified.
    for j,layer in enumerate(m.layers()):
        prefix=B[j] if (index>>j)&1 else A[j]
        h=layer(torch.cat((prefix,h),1),m.mask_at(j) if hasattr(m,"mask_at") else m.causal)[:,-1:]
    return m.head(m.ln_o(h[:,0]))
@torch.no_grad()
def transfer(m,ev,tr,seed,dev,loc,quick=False):
    d=ev['rare'];n=64 if quick else len(d['x'])
    inp={k:torch.as_tensor(v[:n],device=dev,dtype=torch.long) for k,v in d.items()}
    r1=schedule(dev,False);r2=schedule(dev,True)
    store={k:[] for k in KINDS}
    errors=[];nmis=[];slow_error=0.
    seen=set(table_keys(tr))
    for base in range(0,n,256):
        x=inp['x'][base:base+256];gold=inp['y'][base:base+256];target=inp['target'][base:base+256]
        ix=torch.arange(len(x),device=dev)
        ref,hs=m(x,True);A=caches(m,hs)
        for key,bit in zip(KINDS,[8,1,4,8,1]):
            j=ix^bit
            extra=key.startswith('code')
            if extra:
                y=permute_codes(x,bit)
                assert (y[ix,torch.as_tensor(POS,device=dev)[target]]==gold[j]).all()
                out,st=m(y,True);B=caches(m,st)
                skip=np.array([k in seen for k in table_keys({'x':y[::16].cpu().numpy()})]).repeat(16)
            else:
                assert ((x!=x[j]).sum(1)==1).all()
                out=ref[j];B=[h[j] for h in A]
                skip=np.zeros(len(x),dtype=bool)
            v=blended(m,hs[0][:,-1],A,B,r2 if extra else r1)
            assert torch.isfinite(v).all()
            for tag,a,b in [('base',v[:,0],ref),('full',v[:,15],out),*([('early_other',v[:,28],ref)] if extra else [])]:
                err=float((a-b).abs().max())
                assert err<1e-4,(seed,key,base,tag,err)
                errors.append(err);nmis.append(int((a.argmax(1)!=b.argmax(1)).sum()))
            if base==0:
                for idx in (1,2,6,8,13):
                    hand=slow(m,hs[0][:,-1:],A,B,idx)
                    bias=float((hand-v[:,idx]).abs().max())
                    slow_error=max(slow_error,bias)
                    assert bias<1e-4,(seed,key,idx,bias)
            dst=gold[j]
            pred=v.argmax(-1)
            vals=v.gather(2,dst[:,None,None].expand(-1,v.shape[1],1))[:,:,0]
            vals-=v.gather(2,gold[:,None,None].expand(-1,v.shape[1],1))[:,:,0]
            store[key].append((pred.cpu().numpy().astype('i2'),dst.cpu().numpy().astype('i2'),skip,vals.cpu().numpy(),out.argmax(1).cpu().numpy().astype('i2'),ref.argmax(1).cpu().numpy().astype('i2')))
    save=dict(table=d['table'][:n],gold=d['y'][:n],kinds=KINDS)
    hits={}
    for key in KINDS:
        a,b,c,diff,u,v=[np.concatenate(l) for l in zip(*store[key])]
        save.update({key+'_pred':a,key+'_dst':b,key+'_overlap':c,key+'_gap':diff,key+'_new':u,key+'_old':v})
        hits[key]=[float(u.mean()) for u in [(a[:,j]==b) for j in (0,1,2,4,8,15)]]
    np.savez_compressed(loc/'rounds.npz',**save)
    write(loc/'rounds.json',dict(world=seed,n=n,maximum_endpoint_error=max(errors),argmax_mismatch=int(sum(nmis)),slow_max_error=slow_error,reference=hits))
    print('ROUND',seed,max(errors),sum(nmis),slow_error,flush=True)
