"""Read locked holdout. Absolute layers and interventions clustered by article; allocation by batch."""
from policy import *
from functools import lru_cache
@lru_cache(None)
def wt(n):
    return weights(n)
def measures(x):
    loss={k:x[k].astype(float)-x['A'] for k in list('BCDEFRS')+['fixed_'+k for k in 'BDEC']+(['W'] if 'W' in x else [])}
    loss.update(full=x['A'],old_vs_none=loss['C']-loss['B'],reread_no_moe=loss['F']-loss['D'],moe_old=loss['F']-loss['B'],
                interaction=loss['B']-(loss['F']-loss['D']),moe_vs_reread=loss['D']-loss['B'],route_vs_shared=loss['S']-loss['R'],
                two_deletes=loss['E']-loss['C']-loss['D'],reread_better=(loss['B']>0).astype(float))
    if 'W' in x:loss['window']=loss['B']-loss['W']
    for k in 'BDEC':
        loss['l9_'+k]=loss[k]-loss['fixed_'+k]
        loss['kl_'+k]=x['kl_'+k]
        loss['change_'+k]=(x['top_'+k]!=x['maxtok']).astype(float)
    return loss
def evalone(o,plan,case,split,ac,pr,ar,dr,qt):
    x=arr(o,case,split)
    y=x['A'];n=y.shape[1]
    score=scores(o,x,plan['params'][family(case)])
    c=plan['candidate']
    meta=dict(case=case,split=split)
    loss=measures(x)
    for d,dom in enumerate(DOM+['mix']):
        if d==2:
            raw={k:v.mean((0,2)) for k,v in loss.items()}
        else:raw={k:v[d].mean(-1) for k,v in loss.items()}
        ac.extend(ci(raw,wt(n),**meta,domain=dom,documents=n if d<2 else 2*n,tokens=n*(16 if d<2 else 32)))
    for within in [False,True]:
        for b in ([.25,.5,.75] if not within else [.5]):
            slist=['random','domain','qangle','power','product','scalar_kl','heads_kl',plan['lexical'],c]
            masks={k:allocate(score[k],b,within) for k in slist}
            costs0={k:(1-m)*(x['B']-y) for k,m in masks.items()}
            labels=dict(**meta,budget=b,within=int(within))
            if b==.5 and not within:
                assert np.all(np.isin(masks[c],[0,1]))
                np.savez(o/f'choose_{split}_{case}.npz',**{k:v.astype(np.float32) for k,v in masks.items()})
                for name,m in masks.items():
                    loss1=costs0[name]
                    excess=(1-m)
                    gain=x['B']-y
                    dr.append(dict(**meta,name=name,n=y.size,web_fraction=m[0].mean(),news_fraction=m[1].mean(),KL=(x['kl_B']*excess).mean(),
                        argmax_change=((x['top_B']!=x['maxtok'])*excess).mean(),extra_gt01=((gain>.1)*excess).mean(),extra_gt1=((gain>1)*excess).mean(),
                        gain_gt01=((gain<-.1)*excess).mean(),benefit_fresh=(m*gain).sum()/m.sum(),benefit_reused=(excess*gain).sum()/excess.sum(),
                        advantage_fraction=(m*(gain>0)).sum()/m.sum(),other_fraction=(excess*(gain>0)).sum()/excess.sum()))
            for di,dom in enumerate(DOM+['mix']):
                numd=1 if di<2 else 2
                def pack(q):
                    v=batch(q)
                    return v[:,:,di,:].mean((1,2)) if di<2 else v.mean((1,2,3))
                if di<2 and not within:continue
                cols={k:pack(v) for k,v in costs0.items()}
                cols.update({'baseline_minus_'+c+'_'+k:v-cols[c] for k,v in list(cols.items()) if k!=c})
                pr.extend(ci(cols,wt(n//32),**labels,domain=dom,documents=n*numd,tokens=n*16*numd,batches=n//32))
    for k in [c,'qangle']:
        for di,dom in enumerate(DOM):
            s=score[k][di];g=loss['B'][di]
            cuts=np.array_split(np.argsort(s.ravel()),10)
            for i,ix in enumerate(cuts):
                v=g.ravel()[ix];kl=x['kl_B'][di].ravel()[ix]
                qt.append(dict(**meta,score=k,domain=dom,decile=i+1,n=len(ix),G=v.mean(),KL=kl.mean(),win=(v>0).mean(),
                               positive_tail=(v>.1).mean(),negative_tail=(v<-.1).mean()))
    print(case,split,' '.join(k+' %.5f'%loss[k].mean() for k in 'BCDEFRS'),' '.join(k+' %.5f'%costs(x,score[k],.5).mean() for k in ['random','qangle','power',c]),flush=True)
def run():
    o,l=map(Path,sys.argv[1:3])
    plan=json.loads((l/'policy.json').read_text())
    ac=[];pr=[];ar=[];dr=[];qt=[];allok=True
    for case in SCENARIOS:
        for s in ['test','long']:
            if all((o/f'raw_{s}_{d}_{case}.npz').exists() for d in DOM):
                evalone(o,plan,case,s,ac,pr,ar,dr,qt)
            else:allok=False
    out=l if allok else o
    for name,rows in [('actions',ac),('allocation',pr),('risks',dr),('deciles',qt)]:
        write(out/(name+'.csv'),rows)
    print(out,flush=True)
if __name__=='__main__':run()
