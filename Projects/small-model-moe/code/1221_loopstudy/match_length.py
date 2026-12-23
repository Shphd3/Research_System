"""S9. Same target tokens, two context ranges. Frozen actions and norm-matched controls."""
from engine import *
from stats import write
from confirm import partial,window75
from natural import mkpanel
from innovation import parts,transform
from policy import family
def select_docs(o,l):
    data=np.load(R/'1219_v6_long/input/val.npy')
    assert data.shape==(4096,1024)
    d=data==50256
    group=(d.sum(1).cumsum()-d.sum(1))
    avail=np.where(~d[:,:529].any(1))[0]
    def key(a):return hashlib.sha256(np.array(a[:128],dtype='<i4').tobytes()).hexdigest()
    seen={key(x) for p in [o,R/'1221_read8v7'] for file in p.glob('data_*.npz') for x in np.load(file)['ids']}
    used=set();idx=[];meta=[]
    for i in np.random.default_rng(930).permutation(avail):
        long=key(data[i]);short=key(data[i,384:])
        if long in seen or short in seen or group[i] in used:continue
        idx.append(i);used.add(group[i]);seen.update([long,short])
        meta.append(dict(slot=len(idx)-1,val_row=i,segment=group[i],first=long,last=short))
        if len(idx)==1024:break
    assert len(idx)==1024
    write(l/'matched_documents.csv',meta)
    save(o/'matched.npz',dict(ids=data[idx,:529],idx=np.array(idx)))
def before(p):
    n=p.n;j=n.body_layer_map[7]
    angle=1-cos(p.q[7],p.q[8])
    g=n.q_gates[7](p.xn).sigmoid().transpose(1,2).unsqueeze(-1)
    ow=n.og_body[j](p.xn).unflatten(-1,(8,128)).transpose(1,2)
    late=(1-g)*ow*n.yn_src(p.r7[...,128:])
    contribution=torch.einsum('bhqd,ehd->bhqe',late,n.body_wo[j].weight.unflatten(1,(8,128)))
    size=contribution.square().sum(-1)
    return torch.stack([angle,size,angle*size]).mean((1,3))
def lookup(net,f,o,case):
    x=gpu(np.concatenate([np.load(o/f'data_fit_{d}.npz')['ids'][:128] for d in ('web','news')]))
    scores=torch.stack([before(mkpanel(net,f,u,False)[0]) for u in x.split(32)]).mean(0).cpu().numpy()
    assert scores.shape==(3,8) and np.isfinite(scores).all()
    return [dict(case=case,name=k,chosen='F'+''.join(str(x) for x in sorted(np.argsort(-v)[:6])),**{'head'+str(j):t for j,t in enumerate(v)}) for k,v in zip(['angle','energy','product'],scores)]
def runone(net,f,batch,chosen,verify):
    p,y=mkpanel(net,f,batch,verify)
    inc=parts(p)
    d0,df=inc['V0'],inc['source']
    d=inc['A']
    u0=p.project(8,p.xn,torch.cat([p.r8[...,:128],torch.zeros_like(p.r8[...,128:])],-1))
    uf=p.ar-u0
    n0=d0.norm(dim=-1);nf=df.norm(dim=-1)
    common=torch.minimum(n0,nf)
    norms=p.z.norm(dim=-1)
    if verify:
        assert (d0+df-d).abs().max()<.0002
        print('replay',p.err,flush=True)
    def rel(a):return a.norm(dim=-1)/norms
    sig=dict(dir0=(1-cos(p.r7[...,:128],p.r8[...,:128])).mean(1),
             dirF=(1-cos(p.r7[...,128:],p.r8[...,128:])).mean(1),
             delta0=rel(d0),deltaF=rel(df),write0=rel(u0),writeF=rel(uf),scale0=n0/u0.norm(dim=-1),scaleF=nf/uf.norm(dim=-1),
             small=(n0<nf).float(),parallel=cos(d0,df),min_norm=common/norms)
    r0,r1=p.r7.chunk(2,-1);s0,s1=p.r8.chunk(2,-1)
    g=net.q_gates[7](p.xn).sigmoid().transpose(1,2).unsqueeze(-1)
    j=net.body_layer_map[7]
    for tag,prev,now,scale,op in [('0',r0,s0,g*net.raw_scale[7].reshape(1,8,1,128),net.yn_raw),
            ('F',r1,s1,(1-g)*net.og_body[j](p.xn).unflatten(-1,(8,128)).transpose(1,2),net.yn_src)]:
        a=op(now)-op(prev)
        sig['before'+tag]=a.square().mean((1,3)).sqrt()
        sig['after'+tag]=(a*scale).square().mean((1,3)).sqrt()
    scaled={k:F.normalize(v,dim=-1)*common[...,None] for k,v in [('m0',d0),('mF',df),('rnd',torch.randn_like(d))]}
    for v in scaled.values():assert (v.norm(dim=-1)-common).abs().max()<.0001
    short=torch.cat([r0,native_sdpa(p.q[8],p.k,p.v[...,128:],window75(p,0))],-1)
    allinc=dict(B=inc['B'],src8=df,raw8=d0,short=p.project(8,p.xn,short)-p.ao)
    allinc.update({k:d-v for k,v in scaled.items()})
    for k in set(chosen.values()):allinc[k]=p.project(8,p.xn,partial(p,k))-p.ao
    post=transform(p,allinc)
    # float64 reductions to distinguish small perturbations after local scaling
    ref=p.logits(p.h9).double().log_softmax(-1);prob=ref.exp()
    out=dict(A=-ref.gather(-1,y[...,None]).squeeze(-1),target=y,**sig)
    for name,h in post.items():
        logp=p.logits(h).double().log_softmax(-1)
        out[name]=-logp.gather(-1,y[...,None]).squeeze(-1)-out['A']
        out['kl_'+name]=((ref-logp)*prob).sum(-1)
        assert out['kl_'+name].min()>-1e-8
    return npdict(out)
@torch.inference_mode()
def run():
    setup()
    o,l=map(Path,sys.argv[1:3]);sel=json.load(open(l/'structure.json'))
    if len(sys.argv)==3:select_docs(o,l);return
    data=gpu(np.load(o/'matched.npz')['ids'])
    for case in sys.argv[3:]:
        clock=time.time()
        if all((o/f'match_{s}_{case}.npz').exists() for s in ['short','long']):continue
        net,f=start(case)
        lookupfile=o/f'match_scores_{case}.json'
        if lookupfile.exists():rank=json.load(open(lookupfile))
        else:
            rank=lookup(net,f,o,case)
            lookupfile.write_text(json.dumps(rank,default=float,indent=2))
        chosen={u['name']:u['chosen'] for u in rank};chosen['F']=sel[family(case)]['F']
        print('fit',case,chosen,flush=True)
        for s,begin in [('short',384),('long',0)]:
            dest=o/f'match_{s}_{case}.npz'
            if dest.exists():continue
            torch.manual_seed(921)
            chunks=[runone(net,f,u,chosen,i==0) for i,u in enumerate(data[:,begin:].split(16))]
            out=merge(dest,chunks)
            assert np.array_equal(out['target'],data[:,-16:].cpu().numpy())
            print(case,s,round(time.time()-clock,1),out['A'].shape,flush=True)
        del net,f
if __name__=='__main__':run()
