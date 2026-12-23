from depth22 import *
from runner21 import Tasks
from statcommon import margin
def runq(s):
    n,f=load('full',s)
    task=Tasks('questions')
    z=np.load(J/f'h3_full_{s:06}_6_questions_plain.npz')
    maps=torch.load(W/f'depthmap{s}.pt',weights_only=True)
    names={'A':'K4','D':'K5','Fa':'F4','Fb':'F5','KFa':'KF4','KFb':'KF5','insert':'val5','rw':'rew5'}
    for k,v in task.meta().items():assert np.array_equal(v,z[k])
    result=collections.defaultdict(task.empty)
    for i,b in enumerate(task.batches()):
        p=Replay(n,b.x)
        def add(k,h):np.add.at(result[k],b.targets,b.score(n,h))
        if not i:
            guard(n,f,p,b.end)
            for a in (1,4,7):
                j=a+1;v,weights,_ = mixes(p,j)
                g=weights[...,-1:];fa=p.mem[a][1];fb=p.mem[j][1]
                assert (v['old']*(1-g)+g*p.v[j]-fb).abs().max()<1e-4
                prev=mixes(p,a)[1]
                inserted=sum(prev[...,r:r+1]*p.v[r] for r in range(a+1))*(1-g)+p.v[j]*g
                assert (inserted-(fa+g*(p.v[j]-fa))).abs().max()<1e-4
                k1,k2=raw(p,a),raw(p,j);d=k2-k1;u=maps[a][0]
                assert (pj(d-pj(d,u),u)).abs().max()<1e-4
                x=pj(d,u);r=pj(d,maps[a][-1]);e=x.norm(dim=-1);h=r.norm(dim=-1);g=torch.minimum(e,h)
                assert ((x*(g/e.clamp_min(1e-9))[...,None]).norm(dim=-1)-(r*(g/h.clamp_min(1e-9))[...,None]).norm(dim=-1)).abs().max()<1e-4
        add('E',p.true)
        for t,k,kk,v in changes(p,maps,None,collections.defaultdict(list)):
            if k[1:] in ['bSwap','bRw','bOld','bIns']:continue
            if t==6 and k[1:] in names:continue
            add(k,p.suffix({t:(kk,v)}))
        if i%8==0:print('q',s,i,time.monotonic()-starttime,flush=True)
    result={k:v.reshape(-1,2) for k,v in result.items()}
    err=np.max(abs(result['E']-z['ref']));print('E21 check',err,flush=True);assert err<1e-4
    for k,name in names.items():result['4'+k]=z[name]
    save(W/f'question{s}.npz',result)
def results(s):
    out=[];z=np.load(W/f'question{s}.npz')
    for a in (1,4,7):
        m={k[1:] if k!='E' else 'E':margin(z,k) for k in z.files if k=='E' or k[0]==str(a)}
        for g in range(3):
            for k in m:
                val=m[k][...,g];h=m['E'][...,g]-val
                out.append(dict(step=s,stage=a,task=g+1,action=k,hits=(val>0).sum(),m=val.mean(),**stats(h.mean(-1))))
            for u,v in [('A','D'),('A','B'),('A','C'),('Fa','Fb'),('KFa','KFb'),('insert','Fb'),('swap','Fb'),('RM','BM')]:
                x=m[v][...,g]-m[u][...,g]
                out.append(dict(step=s,stage=a,task=g+1,action=u+'-'+v,hits='',m='',**stats(x.mean(-1))))
    csvout('depth_questions'+str(s),out)
if __name__=='__main__':
    init();starttime=time.monotonic()
    for s in [6000,3000]:
        path=W/f'question{s}.npz'
        if not path.exists():runq(s)
        results(s)
