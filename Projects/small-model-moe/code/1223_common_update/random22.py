from eval22 import *
from stat22 import stats
n,f=start();mod=Model()
seq=gpu(np.load(W/'pages.npy'));out=collections.defaultdict(list)
for ix,bs in enumerate(seq.split(32)):
    p=Replay(n,bs[:,:-1]);x,d=pack(p)
    z=mod.z;inp=(x-z['mu'])/z['sd'];pred=torch.stack([m(inp[:,j]) for j,m in enumerate(mod.ms)],1)
    e=d-pred
    cave={'main':pj(e,z['U'][:,:,:8]),**{f'r{i}':pj(e,v[:,:,:8]) for i,v in enumerate(z['rnd'])}}
    l=[v.norm(dim=-1,keepdim=True) for v in (cave['main'],cave['r0'])]
    for j,k in enumerate(['main','r0']):cave['equal_'+k]=cave[k]*(torch.minimum(*l)/l[j].clamp_min(1e-9))
    assert (cave['equal_main'].norm(dim=-1)-cave['equal_r0'].norm(dim=-1)).abs().max()<1e-4
    for key22,corr in cave.items():
        # Match the E22 action exactly where possible to avoid reassociation roundoff.
        if key22=='main':
            u=z['U'][:,:,:8];new=pj(d,u)+(pred-pj(pred,u))
        elif key22.startswith('r'):
            u=z['rnd'][int(key22[1])][:,:,:8];new=pj(d,u)+(pred-pj(pred,u))
        else:new=pred+corr
        assert ((new-pred)-corr).abs().max()<1e-4
        h=p.suffix({3:(rot(p,x[...,:128]+new),p.mem[2][1])})
        losses=-n.head(n.nf(h[:,-32:])).log_softmax(-1).gather(-1,bs[:,-32:,None]).squeeze(-1)
        out[key22].append(losses.cpu().numpy())
    del p
x={k:np.concatenate(a).astype(float) for k,a in out.items()}
save(W/'rand.npz',x)
a=np.load(W/'web.npz');print('dup',np.abs(x['main']-a['mlp']).max())
assert np.max(np.abs(x['main']-a['mlp']))<1e-4
x['avg']=(x['r0']+x['r1']+x['r2'])/3
rows22=[]
for k,v in x.items():
    b=x['equal_main'] if k.startswith('equal') else x['main']
    rows22.append(dict(method=k,extra=(v-a['D']).mean(),**stats((v-b).mean(1))))
csvout('random_check',rows22);print(rows22)
