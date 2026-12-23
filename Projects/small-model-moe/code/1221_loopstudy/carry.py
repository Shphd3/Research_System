"""S10. Factor the question-specific read at L8 into the old read and the change in read.
The recipient supplies history, projection, gates, experts and all subsequent computations.
"""
from engine import *
from innovation import parts,transform

METHODS=('base-15259','nomix-15259','unet2-15259','full-15259','base-6000')
def decomposition(p, labels, n, verify):
    a=parts(p)
    d=a['A'];D=d.norm(dim=-1,keepdim=True)
    assert D.min()>1e-6
    e=d/D
    mode={'A':d,'B':a['B']}
    err={};diag={'norm':D[:,0,0]}
    def check(label,delta):
        vals=delta.abs().flatten(1).max(-1).values
        assert vals.max()<2e-4,(label,vals.max())
        err[label]=vals
    check('part',a['source']+a['V0']-d)
    # Use the same random direction for the two matched controls, randomized per example.
    random=[]
    for k in range(4):
        u=torch.randn_like(e)
        u=F.normalize(u-(u*e).sum(-1,keepdim=True)*e,dim=-1)
        random.append(u)
    for name,bit in [('o',1),('s',8)]:
        j=torch.arange(n,device='cuda')^bit
        assert torch.equal(p.idx[j],p.idx) and torch.equal(p.m8,p.m9)
        r,t=[native_sdpa(p.q[layer][j],p.k,p.v,p.m8) for layer in (7,8)]
        def T(x): return p.project(8,p.xn,x)
        old,new=T(r),T(t)
        db=old-p.ao
        dd=new-old
        # identify the change along each route holding the other at its previous value
        d0=T(torch.cat((t[...,:128],r[...,128:]),-1))-old
        dF=T(torch.cat((r[...,:128],t[...,128:]),-1))-old
        check(name+'_parts',d0+dF-dd)
        N=dd.norm(dim=-1,keepdim=True)
        assert N.min()>1e-6
        v=dd/N
        mult=(v*e).sum(-1,keepdim=True).clamp(-1,1)
        current={'b':db+d, 'd':dd, 'both':db+dd, 'old':db,
                 'angle':D*v,'size':N*e,'direct':d0+a['source'],'late':dF+a['V0']}
        check(name+'_joint',current['both']-(new-p.ao))
        check(name+'_norm',current['angle'].norm(dim=-1,keepdim=True)-D)
        for k,u in enumerate(random):
            z=D*(mult*e+(1-mult.square()).clamp_min(0).sqrt()*u)
            check(name+'_random_size'+str(k),z.norm(dim=-1,keepdim=True)-D)
            check(name+'_random_turn'+str(k),cos(z,d)-mult[...,0])
            current['rnd'+str(k)]=z
        diag[name+'_cos']=mult[:,0,0]
        diag[name+'_scale']=(N/D)[:,0,0]
        diag[name+'_db']=db.norm(dim=-1)[:,0]
        diag[name+'_dd']=(dd-d).norm(dim=-1)[:,0]
        mode.update({name+'_'+k:x for k,x in current.items()})
    post=transform(p,mode)
    scores={}
    for k,h in post.items():
        scores[k]=p.logits(h)[:,0].log_softmax(-1)[:,labels]
    if verify:print('native_error',p.err,flush=True)
    return npdict(dict(**scores,**{'aux_'+k:v for k,v in {**err,**diag}.items()}))

@torch.inference_mode()
def run(o):
    setup()
    data=json.load(open(o/'vocab.json'))
    panel=data['rows'];labels=gpu(data['labels'])
    assert len(panel)==3072 and len(labels)==16
    for i,z in enumerate(panel):
        for bit in (1,8):
            x=panel[i^bit]
            assert x['g']==z['g'] and x['both']==z['both'] and int(x['q']!=z['q'])==(bit==1)
            assert len(x['ids'])==len(z['ids']) and sum(a!=b for a,b in zip(x['ids'],z['ids']))==1
    for case in METHODS:
        file=o/('carry_'+case+'.npz')
        if file.exists():continue
        net,f=start(case);torch.manual_seed(21010)
        clock=time.time()
        batches=[]
        for i in range(0,len(panel),128):
            p=from_part(net,f,panel[i:i+128],i==0)
            batches.append(decomposition(p,labels,128,i==0))
        x={k:np.concatenate([b[k] for b in batches]) for k in batches[0]}
        ref=np.load(o/('wide_'+case+'.npz'))
        for k,old in [('A','A'),('B','B'),('o_both','W8'),('o_old','W7')]:
            z=abs(x[k]-ref[old][:,0])
            assert z.shape==(3072,16) and z.mean()<1e-4,(k,z.mean(),z.max())
            print(case,k,'MAE',z.mean(),'max',z.max(),flush=True)
        save(file,x)
        print(case,round(time.time()-clock,1),len(x),'variables',flush=True)
        del net,f,p
if __name__=='__main__':run(Path(sys.argv[1]))
