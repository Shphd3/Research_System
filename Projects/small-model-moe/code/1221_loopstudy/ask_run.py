"""S5. Same facts, two questions. At a single expanded layer, patch only the final Q."""
from engine import *
from model import expand_kv
from innovation import parts,transform
def patch_one(p,f,t0):
    n=p.n
    orig=n._proj_q
    jj=torch.arange(len(p.x),device='cuda')^1
    def replace(xn,c,s,w,t,j):
        q=orig(xn,c,s,w,t,j)
        if t==t0:
            q=q.clone()
            q[torch.arange(len(q),device=q.device),:,p.idx[:,0]]=p.q[t][jj,:,0,:]
        return q
    n._proj_q=replace
    try:
        observed=f(n,p.x)
    finally:n._proj_q=orig
    return observed[-2][p.i,p.idx]
def chunk(net,f,part,labels,verify=False):
    p=from_part(net,f,part,verify)
    jj=torch.arange(len(part),device='cuda')^1
    hs=p.states();post=p.finish_many(hs)
    for k in 'EBDF':post['fixed_'+k]=hs[k]+p.r9
    post.update(transform(p,{k:v for k,v in parts(p).items() if k in ['V0','source']}))
    out={}
    mask=torch.zeros((len(part),2,p.x.shape[-1]),device='cuda')
    for i,z in enumerate(part):
        for c,(a,b) in enumerate(z['sp']):mask[i,c,a:b]=1
    K,V=expand_kv(p.q[7],p.k,p.v)
    for t in [7,8,9]:
        wt=(p.q[t]@K.mT/(p.n.dh**.5)).masked_fill(~p.m9,-torch.inf).softmax(-1)
        out['att'+str(t)]=torch.einsum('bhqk,bck->bhc',wt,mask)
        post['q'+str(t)]=patch_one(p,f,t)
        if t==8 and verify:
            swapped=native_sdpa(p.q[8][jj],p.k,p.v,p.m8)
            alt=p.finish(p.after_read(swapped))
            e=(p.logits(post['q8'])-p.logits(alt)).abs().mean()
            assert e<1e-4
            print('checks',p.err,float(e),flush=True)
    old,new=[native_sdpa(p.q[t][jj],p.k,p.v,p.m8) for t in [7,8]]
    before=p.project(8,p.xn,old)
    after=p.project(8,p.xn,new)
    post.update(transform(p,{'qdelta':after-before}))
    for k,h in post.items():
        logits=p.logits(h)[:,0]
        out[k]=logits[:,labels]-logits.logsumexp(-1)[:,None,None]
    return npdict(out)
@torch.inference_mode()
def run():
    o=Path(sys.argv[1])
    panel=json.loads((o/'questions.json').read_text())
    labels=gpu(json.load(open(o/'labels.json'))['labels'])
    setup()
    for case in sys.argv[2:]:
        dest=o/f'ask_{case}.npz'
        if dest.exists():continue
        clock=time.time();net,f=start(case)
        chunks=[chunk(net,f,panel[i:i+128],labels,i==0) for i in range(0,len(panel),128)]
        res=merge(dest,chunks)
        print(case,res['A'].shape,round(time.time()-clock,1),flush=True)
        del net,f
if __name__=='__main__':run()
