"""New data: compare actual L8 narrow attention and actual L9 reuse, not just scalar approximations."""
from engine import *
from model import expand_kv
from structure import visible,delta,pieces,parts
from natural import mkpanel,features,ce
from policy import family
def window75(p,m):
    t=p.k.shape[2]; age=p.idx[:,:,None]-torch.arange(t,device='cuda')
    n=(p.idx+1).clamp_max(256)[:,:,None]
    keep=(3*n+1)//4+(((n%4)==2)&((n//4)%2==0)).long()
    z=p.m8&((age>=n-m)|(age<keep-m))[:,None]
    assert z.sum()*4==p.m8.sum()*3
    return z
def partial(p,tag):
    # Actually issue only selected queries and requested 128-d V. L7 tensors are reused before L8 projection.
    heads=gpu([int(c) for c in tag[1:]])
    kv=heads//2
    v=p.v
    if tag[0]=='F':v=v[...,128:]
    if tag[0]=='V':v=v[...,:128]
    r=p.r7.clone()
    z=native_sdpa(p.q[8].index_select(1,heads),p.k.index_select(1,kv),v.index_select(1,kv),p.m8)
    if tag[0]=='H':r.index_copy_(1,heads,z)
    elif tag[0]=='F':r[...,128:].index_copy_(1,heads,z)
    else:r[...,:128].index_copy_(1,heads,z)
    return r
def final9(p,state,force0=None):
    s=p.s+[unit_rms(state)]
    xn=p.an(9,state,s)
    q=p.project_q(9,xn)
    if force0 is not None:
        y=native_sdpa(q,p.k,p.v[...,128:],p.m9)
        r=torch.cat((force0,y),-1)
    else:r=native_sdpa(q,p.k,p.v,p.m9)
    att=state+p.project(9,xn,r)
    return att,s,xn,r
def all9(p,h8,hs,verify):
    d,s,xn,r=final9(p,h8)
    old0,old1=p.r8.chunk(2,-1);v0,v1=r.chunk(2,-1)
    rows={'skip9':h8,'noM9':d,'noS9':p.h9-p.shared(9,d,s)}
    if verify:assert (p.h9-d-p.ffn(9,d,s)).abs().mean()<1e-4
    y={'B9':p.r8,'src9':torch.cat([old0,v1],-1),'raw9':torch.cat([v0,old1],-1),'zero9':torch.cat([torch.zeros_like(v0),v1],-1)}
    for k,u in y.items():
        h=h8+p.project(9,xn,u)
        rows[k]=h+p.ffn(9,h,s)
    a9,s9,_,_=final9(p,hs['src8'],p.r7[...,:128])
    rows['both']=a9+p.ffn(9,a9,s9)
    return rows
def execute(net,f,xx,sel,verify):
    p,y=mkpanel(net,f,xx,verify)
    r0,r1=p.r8.chunk(2,-1);a,b=p.r7.chunk(2,-1)
    rlook=native_sdpa(p.q[8],p.k,p.v[...,128:],p.m8)
    if verify:assert (rlook-r1).abs().mean()<1e-4
    reads=dict(src8=torch.cat([a,rlook],-1),raw8=torch.cat([r0,b],-1),zero8=torch.cat([torch.zeros_like(r0),r1],-1),B8=p.r7)
    for tag in ['H','F','V','G']:
        reads[tag]=partial(p,sel[tag])
    for cut in [0,16]:
        reads['W'+str(cut)]=native_sdpa(p.q[8],p.k,p.v,visible(p,'W'+str(cut)))
        narrow=native_sdpa(p.q[8],p.k,p.v[...,128:],window75(p,cut))
        reads['short'+str(cut)]=torch.cat((a,narrow),-1)
        reads['noOld'+str(cut)]=torch.cat((torch.zeros_like(a),narrow),-1)
    if verify:
        xyz=pieces(p);bs=parts(p)
        for tag in ['H','F','V','G']:
            err=(delta(p,sel[tag],xyz,bs)-(p.project(8,p.xn,reads[tag])-p.ao)).abs().mean()
            assert err<1.e-4
        print('checks',p.err,float(err),flush=True)
    keys=list(reads)
    hs={}
    for i in range(0,len(keys),6):
        z=keys[i:i+6]
        out=torch.cat([p.z+p.project(8,p.xn,reads[k]) for k in z])
        h8=out+p.ffn(8,out,[u.repeat(len(z),1,1) for u in p.s])
        hs.update(zip(z,h8.chunk(len(z))))
    hs.update(skip8=p.z,noM8=p.d,noS8=p.h8-p.shared(8,p.d,p.s))
    post=p.finish_many(hs)
    post.update(all9(p,p.h8,hs,verify))
    logp=p.logits(p.h9).log_softmax(-1);probs=logp.exp();ref=ce(logp,y)
    out=dict(A=ref,target=y,**features(p))
    for name,h in post.items():
        z=p.logits(h).log_softmax(-1)
        out[name]=ce(z,y)-ref
        out['kl_'+name]=((logp-z)*probs).sum(-1)
        out['flip_'+name]=(logp.argmax(-1)!=z.argmax(-1)).float()
    return npdict(out)
@torch.inference_mode()
def main():
    setup()
    o,l=map(Path,sys.argv[1:3]);selections=json.loads((l/'structure.json').read_text())
    for case in sys.argv[3:]:
        if all((o/f'confirm_{s}_{case}.npz').exists() for s in ['extra','far']):continue
        clock=time.time();net,f=start(case);sel=selections[family(case)]
        for s in ['extra','far']:
            dest=o/f'confirm_{s}_{case}.npz'
            if dest.exists():continue
            doc=gpu(np.concatenate([np.load(o/f'data_{s}_{d}.npz')['ids'] for d in ['web','news']]))
            chunks=[]
            for i,b in enumerate(doc.split(16 if s=='far' else 48)):
                chunks.append(execute(net,f,b,sel,i==0))
                if (i+1)%16==0:print('batch',i+1,round(time.time()-clock,2),flush=True)
            z=merge(dest,chunks);print('saved',case,s,z['A'].shape,round(time.time()-clock,2),round(torch.cuda.max_memory_allocated()/1e9,1),flush=True)
        del net,f
if __name__=='__main__':main()
