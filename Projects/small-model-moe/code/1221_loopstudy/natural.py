"""S3. Reference frozen forward; evaluate separate, tokenwise suffix counterfactuals."""
from engine import *
from model import expand_kv
def mkpanel(net,f,batch,verify):
    nb,t=batch.shape
    idx=torch.arange(t-17,t-1,device=batch.device).expand(nb,-1)
    return Replay(net,f,batch[:,:-1],idx,verify),batch[:,-16:]
def features(p):
    # Pre-read information only. Mean displacement and a per-head feature set.
    q7,q8=p.q[7],p.q[8]
    ang=1-cos(q7,q8)
    n=p.n
    ks=p.k.transpose(1,2)[p.i,p.idx].transpose(1,2).repeat_interleave(2,1)
    own=((q8-q7)*ks).sum(-1)/n.dh**.5
    g=n.q_gates[7](p.xn).sigmoid().transpose(1,2)
    a,b=p.r7.chunk(2,-1)
    power=p.ao.norm(dim=-1)/p.z.norm(dim=-1)
    length=p.r7.norm(dim=-1)
    res=dict(qangle=ang.mean(1),power=power,rnorm=length.norm(dim=1),delta=(q8-q7).square().mean((1,3)),
             zmag=p.z.norm(dim=-1),zin=1-cos(p.z,p.xn),oldcos=cos(p.ao,p.z))
    for name,v in [('ang',ang),('own',own),('gate',g),('raw',a.norm(dim=-1)),('fused',b.norm(dim=-1))]:
        res['head_'+name]=v.transpose(1,2)
    return res
def ce(logp,y):return -logp.gather(-1,y[:,:,None]).squeeze(2)
def report(p,y,post,kl=True):
    base=p.logits(p.h9).log_softmax(-1)
    probs=base.exp()
    res={'target':y,'A':ce(base,y),'maxtok':base.argmax(-1),'entropy':-(base*probs).sum(-1)}
    for k,h in post.items():
        if k=='A':continue
        z=p.logits(h).log_softmax(-1)
        res[k]=ce(z,y)
        if kl:res['kl_'+k]=((base-z)*probs).sum(-1)
        if k in ['B','D','E','C','S','R','W']:
            res['top_'+k]=z.argmax(-1)
    return res
def batch_run(net,f,batch,verify):
    p,y=mkpanel(net,f,batch,verify)
    feats=features(p)
    hs=p.states()
    # C has no attn update. S / R keeps only shared / routed expert increment
    hs['C']=p.z+p.ffn(8,p.z,p.s)
    so=p.shared(8,p.d,p.s)
    hs['S']=p.d+so
    hs['R']=p.h8-so
    if batch.shape[1]>256:
        raw=native_sdpa(p.q[7],p.k,p.v,p.m8)
        hs['W']=p.after_read(raw)
    post=p.finish_many(hs)
    if verify:
        assert (post['A']-p.h9).abs().mean()<1e-4
        mixed=torch.arange(16,device='cuda')%2==0
        h8=p.after_read(torch.where(mixed[None,None,:,None],p.r8,p.r7))
        true=torch.where(mixed[None,:,None],p.h9,post['B'])
        alt=p.finish(h8)
        err=(ce(p.logits(alt).log_softmax(-1),y)-ce(p.logits(true).log_softmax(-1),y)).abs()
        print('verify',p.err,float(err.mean()),float(err.max()),flush=True)
        assert err.mean()<.0001
        assert net.swa_loops and 8 in net.swa_loops and 7 not in net.swa_loops and 9 not in net.swa_loops
        if batch.shape[1]<=256:
            assert (native_sdpa(p.q[7],p.k,p.v,p.m8)-p.r7).abs().mean()<1e-4
    for k in 'BDEC':post['fixed_'+k]=hs[k]+p.r9
    out=report(p,y,post)
    out.update(feats)
    return npdict(out)
@torch.inference_mode()
def run():
    setup()
    o=Path(sys.argv[1])
    for case in sys.argv[3:]:
        starttime=time.time()
        todo=[(s,d,o/f'raw_{s}_{d}_{case}.npz') for s in sys.argv[2].split(',') for d in ['web','news']]
        if all(r[2].exists() for r in todo):continue
        net,f=start(case)
        print(case,net.h,net.hkv,net.dh,net.ffn.E,net.ffn.k,net.body_layer_map,net.swa_loops,flush=True)
        for split,dom,dest in todo:
            if dest.exists():continue
            data=gpu(np.load(o/f'data_{split}_{dom}.npz')['ids'])
            chunks=[]
            for i,b in enumerate(data.split(16 if split=='long' else 64)):
                chunks.append(batch_run(net,f,b,i==0))
            z=merge(dest,chunks)
            print(case,split,dom,z['A'].shape,round(time.time()-starttime,1),round(torch.cuda.max_memory_allocated()/1e9,1),flush=True)
        del net,f
if __name__=='__main__':run()
