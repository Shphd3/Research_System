"""S2r. Replace only the increment due to rereading. Recompute the responding expert and L9."""
from engine import *
def transform(p,changes):
    out={}
    keys=list(changes)
    for start in range(0,len(keys),6):
        kk=keys[start:start+6]
        stack=torch.cat([p.fo+changes[k] for k in kk])
        h8=stack+p.ffn(8,stack,[a.repeat(len(kk),1,1) for a in p.s])
        out.update(p.finish_many(dict(zip(kk,h8.chunk(len(kk))))))
    return out
def parts(p):
    # Two paths, with a shared Q and K bank. RMSNorm is within head and within path.
    d=p.ar-p.ao
    flat=((d*p.ao).sum(-1,keepdim=True)/p.ao.square().sum(-1,keepdim=True).clamp_min(1e-9))*p.ao
    r0,r1=[r.chunk(2,-1) for r in (p.r7,p.r8)]
    z0=p.project(8,p.xn,torch.cat([r1[0],r0[1]],-1))-p.ao
    z1=p.project(8,p.xn,torch.cat([r0[0],r1[1]],-1))-p.ao
    return dict(A=d,B=torch.zeros_like(d),parallel=flat,perp=d-flat,V0=z0,source=z1)
def one(net,f,part,labels,verify):
    rec=[]
    hook=net.n1[7].register_forward_hook(lambda mod,args,v:rec.append(v))
    try:p=from_part(net,f,part,verify)
    finally:hook.remove()
    assert len(rec)==1
    xq={7:rec[0][p.i,p.idx],8:p.xn}
    r={7:p.r7,8:p.r8}
    ix=torch.arange(len(part),device='cuda')
    changes=parts(p)
    d=changes['A']
    if verify:
        assert (changes['V0']+changes['source']-d).abs().max()<1e-4
        assert (p.project_q(7,xq[7])-p.q[7]).abs().mean()<1e-5
    # When moving Q to another history, rotate it at that history's final position.
    for name,k in [('syn',4),('opp',5),('date',2),('fact',1)]+([('self',0)] if verify else []):
        jj=ix^k
        for mode in ['delta','query','bank']:
            if name in ('fact','date') and mode!='delta':continue
            def get(t):
                if mode=='delta':return r[t][jj]
                q=p.project_q(t,xq[t][jj])
                read=native_sdpa(q,p.k,p.v,p.m8)
                return read if mode=='query' else read[jj]
            dd=p.project(8,p.xn,get(8))-p.project(8,p.xn,get(7))
            if name=='self':
                assert (dd-d).abs().mean()<1.e-5
                continue
            changes[mode+'_'+name]=dd
            if name=='opp':
                changes[mode+'_rnd']=d+F.normalize(torch.randn_like(d),dim=-1)*(dd-d).norm(dim=-1,keepdim=True)
    post=transform(p,changes)
    out={'length':d.norm(dim=-1),'energy':(changes['parallel'].square().sum(-1)/d.square().sum(-1).clamp_min(1e-12)),
         'rel_norm':d.norm(dim=-1)/p.ao.norm(dim=-1)}
    if verify:
        for label,state in [('A',p.h9),('B',p.finish(p.states()['B']))]:
            err=(p.logits(post[label])-p.logits(state)).abs().mean()
            assert err<.001,err
            print(label,'check',float(err))
    for k,v in post.items():
        t=p.logits(v)[:,0]
        out[k]=t[:,labels]-t.logsumexp(-1)[:,None,None]
    return npdict(out)
@torch.inference_mode()
def run():
    setup()
    o=Path(sys.argv[1])
    panel=[r for r in json.loads((o/'facts.json').read_text()) if r['task']=='one']
    labels=gpu(json.loads((o/'labels.json').read_text())['labels'])
    for case in sys.argv[2:]:
        dest=o/f'delta_{case}.npz'
        if dest.exists():continue
        clock=time.time();net,f=start(case)
        torch.manual_seed(219)
        chunks=[one(net,f,panel[i:i+128],labels,i==0) for i in range(0,len(panel),128)]
        out=merge(dest,chunks)
        old=np.load(o/f'{case}_one.npz')
        err=max(abs(out[k]-old[k]).mean() for k in 'AB')
        print(case,round(time.time()-clock,1),'primary drift',err,flush=True)
        assert err<1e-4
        del net,f
if __name__=='__main__':run()
