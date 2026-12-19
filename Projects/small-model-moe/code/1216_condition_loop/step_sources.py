"""Private validation on four verified one-step snapshots. All token sources use the full denominator."""
from common import *
from measure import verified,OUT,store
from e09_audit import CASES,ALL,load_world,root,init,t,VERSIONS,Writes,VOCAB
from e09model import KEY
def run(at):
    torch.set_num_threads(3)
    src=ROOT/f'e09/audit/{at}';cert=verified(src)
    pointers={m['path']:m['sha256'] for m in jload(ROOT/'registry'/(cert['outputs'][0]+'.json'))['members']}
    dst=OUT/f'e09_steps_confirm_{at}'
    records=[];checks=[]
    for seed,rule,arm,start,end in CASES:
        d=src/'audit'/str(seed)
        log=jload(d/'done.json');arr=np.load(d/'step.npz')
        key=dict(world=seed,rule=rule,arm=arm,epoch=end,step=log['step'])
        w,z=load_world(seed,'cpu');i=ALL.index(arm)
        def state(name):
            f=d/(name+'.pt')
            assert pointers[str(f)]==sha(f)
            s=torch.load(f,map_location='cpu',weights_only=False)
            assert s['world']==seed and s['variant']==rule and s['names']==ALL
            return s
        a,b=state('before'),state('after')
        p=Writes.restore(w,z,init(seed,'cpu'),a)
        ids=t(arr['batch'],w);held=t(z['bank'][VERSIONS.index(rule),:,3],w)
        eta=.22/(13 if len(ids)==1 else 1)
        params=p.p;train=list(params.values())
        for q in train:q.requires_grad_(True)
        logits,out,c,gate=p.forward(ids[:,:-1])
        target=ids[None,:,1:].expand(p.n,-1,-1)
        loss=F.cross_entropy(logits.flatten(0,2),target.reshape(-1),reduction='none').reshape(p.n,len(ids),14)
        def derivative(positions):
            # The selected arm is independent of all others. Backpropagate through attention and the active D.
            obj=loss[i,:,positions].sum()/(14*len(ids))
            ds=torch.autograd.grad(obj,[*train,out],retain_graph=True)
            with torch.no_grad():
                g={name:y[i].clone() for name,y in zip(params,ds)}
                dy=ds[-1][i,:,11];ctx=c[i,:,11];u=p.u[i-1];v=p.v[i-1]
                phi=ctx@v;projected=dy-(dy@u)@u.T
                x=projected.T@phi
                g[KEY]-=x@v.T
                if 11 not in positions:assert torch.count_nonzero(dy)==0
                return g
        def move(g):
            return {k:v[i].detach().add(g[k],alpha=-eta) for k,v in params.items()}
        def diff(x,y):return max((x[k]-y[k]).abs().max().item() for k in x)
        def add(x,y,mult=1):return {k:x[k]+mult*y[k] for k in x}
        def score(label,g,pos=0):
            updates=move(g)
            p.p={k:v.detach().clone() for k,v in params.items()}
            with torch.no_grad():
                for k,q in p.p.items():q[i].copy_(updates[k])
                res=p.evaluate(held)[0][i].numpy()
            p.p=params
            d=arr['mix'][0]
            note=dict(key,source=label,position=pos,n=len(ids),lr=eta,
                     old=int(res[w.reg,1].sum()),rare=int(res[w.rare,1].sum()),
                     old_ce=res[w.reg,0].mean(dtype=float),rare_ce=res[w.rare,0].mean(dtype=float),
                     change=(res[w.reg,0].astype(float)-d[w.reg,0]).mean(),
                     update_norm=eta*math.sqrt(sum(g[k].double().square().sum().item() for k in g)))
            records.append(note)
            return res
        g=derivative(list(range(14)));tgt=derivative([11]);rest=derivative([x for x in range(14) if x!=11])
        saved={k:y[i] for k,y in b['model'].items()}
        err=diff(move(g),saved);err2=diff(move(add(tgt,rest)),saved)
        assert max(err,err2)<1e-4,(err,err2)
        score('fixed',{k:v*0 for k,v in g.items()})
        post=score('all',g)
        gap=float(np.abs((post[w.reg,0].astype(float)-arr['mix'][14,w.reg,0]).mean()))
        assert gap<.002,gap
        score('object',tgt);score('other',rest)
        v0=None
        for j in range(14):
            h=derivative([j])
            v0=h if v0 is None else add(v0,h)
            score('only',h,j+1);score('omit',add(g,h,-1),j+1)
        err3=diff(move(v0),saved)
        assert err3<1e-4
        checks.append(dict(key,weight_error=err,pair_error=err2,sum14_error=err3,ce_error=gap,
                    changed=int((post[:,2]!=arr['mix'][14,:,2]).sum())))
        print('checked',seed,'max difference',err,err2,err3,gap,flush=True)
    store(dst,'token_checks',checks)
    v=store(dst,'tokens',records)
    print(v[v.position==0].pivot(index='world',columns='source',values=['change','old']).round(5).to_string())
if __name__=='__main__':run(sys.argv[1])
