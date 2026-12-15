from statistics_bridge import *
def readout(name):
    root=WORK/'dclm1'/name
    raw=read(root/'raw.jsonl');rows=raw[:1024]
    lookup={(x['split'],x['doc'],x['role'],x['mode']):x for x in raw}
    assert len(lookup)==3072
    s=[]
    for x in rows:
        y,z=[lookup[x['split'],x['doc'],x['role'],i] for i in ('replace','control')]
        s.append(dict(model=name,split=x['split'],doc=x['doc'],role=x['role'],group=x['group'],distance=x['distance'],
                    first=x['first'],target=x['target_id'],alt=x['alt'],nll=x['nll'],orig_top=x['top']==x['target_id'],swap_top=y['top']==(x['alt'] if x['role']=='rep' else x['target_id']),
                    orig=x['gap'],swap=y['gap'],neutral=z['gap'],delta_swap=y['nll']-x['nll'],delta_ctrl=z['nll']-x['nll'],
                    H=x['gap']>0 and y['gap']<0,strict=x['gap']>0 and y['gap']<0 and z['gap']>0,
                    stable=x['top']==y['top'],correct_stable=x['top']==x['target_id']==y['top']==z['top']))
    full=[];gout=[];bc=[]
    for split in ['train','hold']:
        for j in [-1,0,1,2,3]:
            for role in ('rep','fn'):
                sub=[z for z in s if z['split']==split and (j<0 or z['group']==j) and z['role']==role]
                full.append(dict(model=name,split=split,group=j,role=role,n=len(sub),**{k:np.mean([z[k] for z in sub]) for k in list(sub[0])[9:]}))
    def sel(role,split):return np.array([j for j,x in enumerate(rows) if x['role']==role and x['split']==split])
    c=sel('fn','train');t=sel('rep','hold');fit=sel('rep','train')
    equal=np.eye(4).repeat(64,axis=1)/64
    for k in CONFIG['checkpoints'][name]['layers']:
        for kind in ('nll','margin'):
            with np.load(root/f'{kind}_L{k}.npz') as fd:pars={i:fd[i] for i in 'QKV'}
            for b in BLOCKS:
                g=blockgram(pars,b)
                ident=dict(model=name,layer=k,block=b)
                st=t if kind=='nll' else t//2;sf=fit if kind=='nll' else fit//2
                h=equal@g[np.ix_(st,sf)]@equal.T
                den=np.diag(equal@g[np.ix_(st,st)]@equal.T)
                for i in range(4):
                    for j in range(4):
                        v=equal[i]@g[np.ix_(st,sf[equal[j]>0])]/den[i]
                        bc.append(dict(**ident,kind=kind,target=i,source=j,rho=h[i,j]/den[i],rho2=(v*v).mean(),positive=(v>0).mean()))
                if kind!='nll':continue
                X,ev=proj(g,c,t)
                T=g[np.ix_(t,t)]
                boot=np.random.default_rng(116).multinomial(64,[1/64]*64,(1000,4))
                for r in [2,4,8,16,32,64,len(ev)]:
                    a=X[:,:r]
                    mn=np.diag(equal@T@equal.T)
                    ne=(a**2).sum(1)
                    for key,num,den in [('mean_grad',((equal@a)**2).sum(1),mn),('event',equal@ne,equal@T.diagonal()),('mean_share',equal@(ne/T.diagonal()),np.ones(4))]:
                        for i in range(-1,4):
                            n0=sum(num) if i<0 else num[i]
                            d0=sum(den) if i<0 else den[i]
                            gout.append(dict(**ident,rank=r,mode=key,group=i,kappa=n0/d0,n=n0,d=d0))
    return dict(behavior=full,per_query=s,kappa=gout,transfer=bc)
if __name__=='__main__':
    art=WORK/sys.argv[1];art.mkdir()
    q=[readout(y) for y in sys.argv[2:]]
    for key in q[0]:fcsv(art/f'{key}.csv',sum([e[key] for e in q],[]))
