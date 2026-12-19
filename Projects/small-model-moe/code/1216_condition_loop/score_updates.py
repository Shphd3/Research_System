"""Recompute waits from item-by-epoch raw predictions. Independent of training summaries."""
from measure import *
def wait(s):
    # scalar scan written separately from the vectorized training-side score
    a=[]
    for seq in np.asarray(s,bool):
        n=0
        for r,z in enumerate(seq,1):
            n=n+1 if z else 0
            if n==3:
                a.append(r)
                break
        else:a.append(len(seq)+1)
    return np.array(a)
assert wait([[0,1,1,1],[0,0,1,1],[1,1,1,0]]).tolist()==[4,5,3]
def examine(dst,src,tag,strict=True):
    if strict:verified(src)
    seeds=sorted(p for p in (src/tag).glob('*') if p.is_dir())
    assert len(seeds)=={'dev':4,'confirm':12,'smoke':1}[tag]
    p2=[];p3=[];mini=[];cells=[];curves=[];basis=[];updates=[];meta=[];gates=[]
    short=(tag=='smoke')
    for folder in seeds:
        w=int(folder.name)
        pack=ROOT/'inputs'/('e05_dev' if short else 'e05_'+tag)/f'{w}.npz'
        assert hashlib.sha256(pack.read_bytes()).hexdigest()==load(pack.parent/'manifest.json')[pack.name]
        z=np.load(pack)
        gold=z['bank'].reshape(192,4,15)[:,3,12]
        assert len(gold)==192
        a=z['replay']
        assert np.all(np.sort(a.reshape(3,42,64,39),axis=-1)==np.sort(a[0].reshape(1,42,64,39),axis=-1))
        hit=(a//4%16==z['target'][None,:,None,None,None]%16).sum(-1)
        assert np.all(hit==np.array([[1,1,1],[3,0,0],[0,0,3]])[:,None,None,:])
        # Every rule occurs once per joint round and the novel surface form is held out.
        joint=z['joint'];assert (joint%4!=3).all()
        tar=z['target']
        assert np.all(np.sort(joint[:,:,0]//4,1)==np.sort(tar))
        assert not np.isin(joint[:,:,1:]//4,tar).any()
        warm=load(folder/'warm/warm.json')['scores']
        pp=folder/'P3';info=load(pp/'completed.json')
        f=np.load(pp/'measure.npz')
        R=f['rare'];C=f['reg']
        assert np.array_equal(np.sort(R),np.sort(tar)) and np.array_equal(np.sort(np.r_[C,R]),np.arange(192))
        assert np.isfinite(f['train_ce']).all()
        meta.append(dict(world=w,reg=warm['unseen_old_acc'],novel=warm['unseen_acc'],params=info['params'],main=info['base'],steps=info['updates'],tokens=info['tokens'],elapsed=info['elapsed'],peak_bytes=info['peak_bytes']))
        for g in info['gate_stats']:
            gates.append(dict(world=w,mode=g['mode'],overlap=g['overlap'],**{k+str(i):p for k in ('exception_load','regular_load') for i,p in enumerate(g[k])}))
        # P2
        for path in sorted(folder.glob('P2_*')):
            h=load(path/'summary.json')
            cov=np.load(path/'observations.npz')
            hist=cov['history'].astype(float)
            assert hist.shape==(h['n'],h['end'],10)
            assert np.isfinite(hist).all() and np.isfinite(cov['train_ce']).all()
            ids=cov['target']
            assert np.array_equal(ids,tar[:len(ids)])
            assert np.array_equal(hist[:,:,6]==gold[ids,None],hist[:,:,5].astype(bool))
            assert np.array_equal(hist[:,:,2]==gold[ids,None],hist[:,:,1].astype(bool))
            err=hist[:,:,8]
            fo=cov['final_old']
            assert np.array_equal(fo[:,:,2]==gold[C],fo[:,:,1].astype(bool))
            for i,r in enumerate(ids):
                same=C%16==r%16
                assert same.sum()==cov['counts'][i]
                assert (1-fo[i,same,1]).sum()==err[i,-1]
            joint_ok=(hist[:,:,5]==1)&(err==0)
            wt=wait(joint_ok)
            prem=wait(hist[:,:,5]==1)
            expo=wait(hist[:,:,1]==1)
            stable=joint_ok[:,-3:].all(1)
            init=dict(world=w,task='P2',arm=h['mode'],rate=h['eta'])
            mi=dict(init,wait=wt.mean(),end=len(wt),ever=(wt<=h['end']).mean(),stable=stable.mean(),old=fo[:,:,1].mean(),old_ce=fo[:,:,0].mean(),final=hist[:,-1,5].mean(),target_ce=hist[:,-1,4].mean(),target_only=prem.mean(),instant_only=expo.mean(),p_imm=np.exp(-hist[:,:,0]).mean(),p_end=np.exp(-hist[:,:,4]).mean(),avg_wrong=err.mean(),wrong_end=err[:,-1].mean(),old_per_rule=cov['counts'].mean(),elapsed=h['elapsed'],censored=(wt>h['end']).sum(),false_early=((wt<=h['end'])&~stable).mean(),joint=joint_ok[:,-1].mean())
            for key,field in [('avg','wait'),('stable','stable'),('ever','ever'),('old','old'),('p','p_end')]:
                assert np.isclose(h[key],mi[field],atol=2e-6),(w,key,h[key],mi)
            p2.append(mi)
            for e in range(h['end']):
                mini.append(dict(init,epoch=e+1,imm_p=np.exp(-hist[:,e,0]).mean(),imm_acc=hist[:,e,1].mean(),post_p=np.exp(-hist[:,e,4]).mean(),post_acc=hist[:,e,5].mean(),wrong=err[:,e].mean(),all_old=(err[:,e]==0).mean(),joint=joint_ok[:,e].mean(),ever=(wt<=e+1).mean()))
            for i,j in enumerate(ids):
                cells.append(dict(init,cell=j,wait=wt[i],target_only=prem[i],immediate=expo[i],stable=int(stable[i]),joint=int(joint_ok[i,-1]),old_n=cov['counts'][i],final=hist[i,-1,5],same_errors=err[i,-1]))
        # P3. No old item is replaced by another exception of the same profession.
        hist=f['history'].astype('float64')
        assert hist.shape==(len(info['arms']),info['rounds']+1,192,4)
        assert np.isfinite(hist).all()
        assert np.array_equal(hist[:,:,:,2]==gold,hist[:,:,:,1].astype(bool))
        assert (hist[:,0]==hist[:1,0]).all() or np.abs(hist[:,0]-hist[:1,0]).max()<1e-4
        for r,name in enumerate(info['arms']):
            q=hist[r,1:]
            eta=float(name.split('_')[1]) if name.startswith('Dense_') else float(info['base'])
            init=dict(world=w,task='P3',arm=name,rate=eta)
            old=np.stack([(q[:,C[C%16==v%16],1]==0).sum(1) for v in R])
            good=q[:,R,1].T==1
            combined=good&(old==0)
            tw=wait(combined);solo=wait(good)
            fail=tw>len(q)
            st=combined[:,-3:].all(1)
            mean_all=.975*q[:,C,3].mean(1)+.025*q[:,R,3].mean(1)
            p3.append(dict(init,wait=tw.mean(),ever=(~fail).mean(),early=(tw<=4).mean(),stable=st.mean(),old=q[-1,C,1].mean(),old_ce=q[-1,C,0].mean(),overall=mean_all[-1],final=q[-1,R,1].mean(),target_ce=q[-1,R,0].mean(),target_only=solo.mean(),avg_wrong=old.mean(),wrong_end=old[:,-1].mean(),censored=fail.sum(),false_early=((~fail)&~st).mean(),joint=combined[:,-1].mean(),mean_new_loss=q[:,R,0].mean(),mean_old_loss=q[:,C,0].mean()))
            for i,j in enumerate(R):
                cells.append(dict(init,cell=j,wait=tw[i],target_only=solo[i],immediate='',stable=int(st[i]),joint=int(combined[i,-1]),old_n=(C%16==j%16).sum(),final=q[-1,j,1],same_errors=old[i,-1]))
            for k in range(len(q)):
                curves.append(dict(init,epoch=k+1,rare=q[k,R,1].mean(),old=q[k,C,1].mean(),joint=combined[:,k].mean(),rolling=combined[:,k-2:k+1].all(1).mean() if k>=2 else 0.,ever=(tw<=k+1).mean(),wrong=old[:,k].mean(),old_ce=q[k,C,0].mean(),target_ce=q[k,R,0].mean(),overall=mean_all[k]))
        bmeta=load(pp/'basis.json')
        for kind in ['o','k']:
            b=bmeta[kind];rho=np.array(info['rho'][kind])
            assert np.isfinite(rho).all()
            for ix,con in enumerate(['Select','RandomPart','Match']):
                a=rho[:,ix+1]/rho[:,0]
                rel=np.abs(rho[:,ix+1]/rho[:,1]-1)
                basis.append(dict(world=w,kind=kind,basis=con,cal=b['energy'][ix],cal_error=abs(b['energy'][ix]/b['energy'][0]-1),rare=a[0],regular=a[1],rare_error=rel[0],regular_error=rel[1],shared_axes=b['intersection'][ix],names=' '.join(map(str,b['ids'][ix]))))
            for name,v,h in zip([x for x in info['arms'] if x[:2]==kind+'_'],info['eff'][kind],info['calls']):
                updates.append(dict(world=w,arm=name,total_sq=v[0],projected_sq=v[1],shared_step_sq=v[2],experts_step_sq=v[3],**{s+str(i):n for s,d in zip(('exception','old'),h) for i,n in enumerate(d)}))
        print('rescore',tag,w,len(p2),len(p3),flush=True)
    for k,values in [('p2',p2),('p3',p3),('by_cell',cells),('p2_curves',mini),('p3_curves',curves),('projection',basis),('models',meta),('gates',gates),('updates',updates)]:store(dst,k,values)
    return pd.DataFrame(p2),pd.DataFrame(p3),pd.DataFrame(basis)

def qualify(p3):
    ref=p3[p3.arm.str.startswith('Dense')].groupby('rate')[['wait','old','early','ever']].mean()
    ref['eligible']=(ref.old>=.95)&(ref.early<=.80)&(ref.ever>=.2)
    return ref.reset_index()
def test(dst,p2,p3,proj,gate):
    ref=qualify(p3); eta=gate['rate']
    eligible=bool(ref.loc[ref.rate==eta,'eligible'].iloc[0]) and gate['resolution']
    def get(mat,s):return mat[mat.arm==s].sort_values('world').set_index('world')
    def metrics(a,b):
        assert a.index.equals(b.index)
        raw=a.wait-b.wait
        return dict(effect(raw),old=(b.old-a.old).mean(),overall=(b.overall-a.overall).mean() if 'overall' in b else 0.,
            old_CE=(b.old_ce-a.old_ce).mean(),target=(b.final-a.final).mean(),stable=(b.stable-a.stable).mean(),ever=(b.ever-a.ever).mean(),per_world=raw.to_list())
    out={}
    a=p2[p2.rate==.1]
    last=get(a,'Last');first=get(a,'First')
    diff=metrics(last,first)
    diff['resolution']=max(last.ever.mean(),first.ever.mean())>=.20 and min(last.old.mean(),first.old.mean())>=.95
    out['H4']=diff
    sig=[]
    for eta0 in [.06,.1,.16]:
        a=p2[p2.rate==eta0]
        for ref0,test0 in [('Last','First'),('Spread','First'),('Spread','Last')]:
            t=metrics(get(a,ref0),get(a,test0))
            sig.append(dict(task='P2',eta=eta0,base=ref0,test=test0,**{k:v for k,v in t.items() if k!='per_world'}))
    base=f'Dense_{eta:.2f}'
    for code,k in [('H5','o'),('H6','k')]:
        model=get(p3,k+'_Select')
        d=metrics(get(p3,base),model)
        d.update(resolution=eligible,quality=bool(d['old']>=-.01 and d['overall']<=.01 and d['old_CE']<=.01 and d['target']>=-.01 and d['stable']>=-.01))
        tests={}
        for other in ['Half','RandomGate','Shuffle','RandomPart','Match','Full']:
            e=metrics(get(p3,k+'_'+other),model)
            e.update(ahead=bool(e['mean']>=1 and e['pos']>=9))
            tests[other]=e
            sig.append(dict(task='P3',eta=eta,base=k+'_'+other,test=k+'_Select',**{k0:v for k0,v in e.items() if k0 not in ('per_world','ahead')}))
        q=proj[(proj.kind==k)&(proj.basis=='Match')]
        valid=(q[['cal_error','rare_error','regular_error']]<=.1).all(axis=1)
        d.update(matched=int(valid.sum()),valid_ids=q[valid].world.tolist(),distribution=all(tests[x]['ahead'] for x in ['Half','RandomGate','Shuffle']),
            direction=all(tests[x]['ahead'] for x in ['RandomPart','Match']) and bool(valid.all()),controls=tests)
        out[code]=d
    for name in sorted(p3.arm.unique()):
        t=metrics(get(p3,base),get(p3,name))
        sig.append(dict(task='P3',eta=eta,base=base,test=name,**{k0:v for k0,v in t.items() if k0!='per_world'}))
    store(dst,'comparisons',sig)
    immutable(dst/'decisions.json',out)
    print(json.dumps({label:{k:float(item[k]) for k in ['mean','low','high','pos','resolution']} for label,item in out.items()}))
def run(stage,attempt):
    src=ROOT/'e05'/stage/attempt
    dst=OUT/('e05_'+stage+'_'+attempt)
    dst.mkdir(parents=True,exist_ok=True)
    a,b,c=examine(dst,src,stage)
    q=qualify(b)
    store(dst,'rates',q)
    print(q.to_string(index=False))
    path=ROOT/'registry/e05-confirm-gate.json'
    if stage=='dev':
        eligible=q[q.eligible].sort_values(['wait','rate'])
        eta=.10 if eligible.empty else float(eligible.rate.iloc[0])
        immutable(path,dict(ready=True,rate=eta,resolution=not eligible.empty,source=str(src),report=q.to_dict('records'),criterion='E05 section 9. Average over all four development worlds on shared controls only.'))
    else:
        g=load(path)
        assert b.loc[~b.arm.str.startswith('Dense'),'rate'].eq(g['rate']).all()
        test(dst,a,b,c,g)
    for x,k in [(a,'p2'),(b,'p3')]:
        by=x.groupby(['arm','rate']).mean(numeric_only=True).reset_index()
        store(dst,k+'_mean',by)
        print(by[['arm','rate','wait','old','final','ever','stable','joint']].round(4).to_string(index=False))
if __name__=='__main__':run(*sys.argv[1:])
