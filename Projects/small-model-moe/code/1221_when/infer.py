"""Frozen L8 counterfactual and pre-read signals. Never use a target to compute a signal."""
import sys,json,time,types
from pathlib import Path
import torch, numpy as np
import probe as pp
from model import unit_rms, native_sdpa,causal_mask
O=Path(sys.argv[1])
old=O.parent/'1221_read8v7'
def run(net,f,x,p,choose=None,patch=None):
    # Capture Q7 and Q8 before each corresponding softmax.
    pp.P=p
    f.__globals__["P"]=p
    queries={}
    raw=net._proj_q
    def query(xn,c,s,w,t,j):
        q=raw(xn,c,s,w,t,j)
        if t in (7,8):queries[t]=q[:,:,p:]
        return q
    net._proj_q=query
    try:z,s,k,v,r7,r8,_,ref=f(net,x)
    finally:net._proj_q=raw
    assert z.size(1)==x.size(1)-p>0 and r7.size(2)==r8.size(2)==z.size(1)
    def stage(h,hist,t,read):
        j=net.body_layer_map[t-1]
        xn=net.n1[t](h+net.tokmix_alpha_attn[t]*net.tok_mixer_attn(t,hist))
        if read is None:
            q=net._proj_q(xn,net.cos[:,:,p:x.size(1)],net.sin[:,:,p:x.size(1)],net.body_wq[j],t,j)
            read=native_sdpa(q,k,v,causal_mask(x.size(1),x.device)[p:])
        g=net.q_gates[t-1](xn).sigmoid().transpose(1,2).unsqueeze(-1)
        a,b=read.chunk(2,-1)
        flat=lambda y:y.transpose(1,2).flatten(2)
        u=net.body_wo[j](flat(g*net.yn_raw(a))*net.raw_scale[t-1]+flat((1-g)*net.yn_src(b))*net.og_body[j](xn))
        y=h+u
        ff=net.n2[t](y+net.tokmix_alpha_ffn[t]*net.tok_mixer_ffn(t,hist))
        return y+net.ffn(ff,t,net.shared_stage_map[t]),u
    def final(r):
        h,u=stage(z,s,8,r)
        new,_=stage(h,s+[unit_rms(h)],9,None)
        return new,u
    b,u=final(r7)
    features={'qangle':1-torch.nn.functional.cosine_similarity(queries[7],queries[8],dim=-1).mean(1),
        'power':u.norm(dim=-1)/z.norm(dim=-1),'rnorm':r7.transpose(1,2).flatten(2).norm(dim=-1)}
    if patch is not None:
        from model import expand_kv
        K,V=expand_kv(queries[7],k,v)
        scores=[(queries[t] @ K.mT / net.dh**.5).masked_fill(~causal_mask(k.size(2),k.device)[p:],-torch.inf) for t in (7,8)]
        wt=[sc.softmax(-1) for sc in scores]
        features['native']=final(wt[1]@V)[0]
        for off,name in [(-1,'left'),(0,'same'),(1,'right')]:
            pos=(patch+off)[:,None,:,None]
            hot=torch.arange(k.size(2),device=k.device)==pos
            mass=(wt[0]*hot).sum(-1,keepdim=True)
            rest=scores[1].masked_fill(hot,-torch.inf).softmax(-1)
            alt=mass*hot+(1-mass)*rest
            features[name]=final(alt@V)[0]
            features[name+'_size']=((wt[1]-wt[0])*hot).sum(-1).abs().mean(1)
    if choose is not None:
        mixed,_=final(torch.where(choose[:,None,:,None],r8,r7))
        features['mixed']=mixed
    return ref,b,features

def logp(net,h):
    return net.head(net.nf(h)).double().log_softmax(-1)
def natural(case,net,f,d):
    ids=torch.tensor(np.load(old/f'data_{d}.npz')['ids'],device='cuda').long()
    ref=np.load(old/f'{case}_{d}.npz')
    parts=[]
    for batch in ids.split(32):
        choose=torch.rand(batch.shape[0],16,device='cuda')<.5
        a,b,feats=run(net,f,batch[:,:144],128,choose)
        def nll(h):return -logp(net,h).gather(-1,batch[:,129:,None]).squeeze(-1)
        na,nb=nll(a),nll(b)
        err=(torch.where(choose,na,nb)-nll(feats.pop('mixed'))).abs()
        parts.append({k:v.cpu().numpy() for k,v in dict(feats,A=na,B=nb,err=err).items()})
    data={k:np.concatenate([v[k] for v in parts]) for k in parts[0]}
    gap=max(abs(data[k]-ref[k]).mean() for k in 'AB')
    print(case,d,'MAE versus old, mixed MAE/max',gap,data['err'].mean(),data['err'].max())
    assert gap<.0001 and data['err'].mean()<.0001
    np.savez(O/f'{case}_{d}.npz',**data)
def relation(case,net,f):
    rows=[r for r in map(json.loads,open(O.parent/'1221_link/relations.jsonl')) if r['g']>=192]
    for style in [0,1]:
        sub=[r for r in rows if r['style']==style]
        assert len(sub)==4096
        for key in ['single','ids']:
            sample=sub if key=='ids' else [r for r in sub if r['k']==1]
            assert len(set(len(r[key]) for r in sample))==1
            for j,r in enumerate(sample):
                assert r['ans']!=sample[j^2]['ans']
                if r['k']==2:assert r['ans']!=sample[j^4]['ans']
            x=torch.tensor([r[key] for r in sample],device='cuda')
            y=torch.tensor([r['labels'][r['ans']]+0 for r in sample],device='cuda')
            wrong=torch.tensor([r['labels'][1-r['ans']] for r in sample],device='cuda')
            ys=torch.stack((y,wrong),1)
            result=[]
            for batch,labels in zip(x.split(64),ys.split(64)):
                a,b,_=run(net,f,batch,x.size(1)-1)
                if not result: torch.testing.assert_close(net.head(net.nf(a)),net(batch)[:,-1:],atol=.001,rtol=.0001)
                result.append(torch.stack([logp(net,h[:,0]).gather(1,labels) for h in (a,b)],1).cpu().numpy())
            np.save(O/f'{case}_{style}_{key}.npy',np.concatenate(result))
            print(case,style,key,len(sample),x.shape)
@torch.inference_mode()
def main():
    torch.backends.cuda.matmul.allow_tf32=False
    torch.manual_seed(122121);torch.use_deterministic_algorithms(True)
    for case in ['base','full30']:
        net,f=pp.load(case)
        for d in ('dclm','news','wiki','math'):
            if not (O/f'{case}_{d}.npz').exists():natural(case,net,f,d)
        relation(case,net,f)
        del net,f
if __name__=='__main__':main()
