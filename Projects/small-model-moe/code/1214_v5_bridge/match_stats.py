"""Common evaluation, fixed-rate 2x2 and exact one-branch serving. All contrasts paired by question and training draw."""
from mixed_stats import *
import pandas as pd
from scipy.stats import binomtest

def get_match(d):
    settings=js(d/'chosen.json');ix=js(d/'index.json')
    names=keyrows(ix);orders=[a[0] for a in settings['settings']]
    assert orders==['shared','QK','V','all','unified','tuned','weighted','tail_only']
    labels=list(range(14301,14309))
    assert js(d/'complete.json')['trials']==8
    seq=defaultdict(list)
    for k in labels:
        r=d/f'trial_{k}';s=js(r/'conditions.json');u=js(r/'transfer.json')
        assert s['settings']==settings['settings'][:7] and s['seed']==k and s['targets']==2560
        for f,v in [('scores',s),('transfer',u)]:assert v['sha']==sha(r/(f+'.npz'))
        assert sha(r/'final.pt')==s['state']
        z=np.load(r/'scores.npz');a=np.load(r/'transfer.npz')
        assert (z['steps']==np.arange(0,161,20)).all()
        for nm in ['public','tail','full','train']:
            raw=z[nm];extra=a['public'][None] if nm=='public' else raw[3:4]
            seq[nm].append(np.concatenate([raw,extra]))
        seq['nat'].append(a['nat'])
    z={k:np.stack(v) for k,v in seq.items()}
    for k in ['public','tail','full','nat']:
        assert np.max(np.abs(z[k][:,:,0]-z[k][0,0,0]))<.0006
    z['strict'],z['base'],z['switch']=judge(z['full'][...,0],'joint')
    n=np.array(ix['full_lengths']['test']).reshape(160,3,2)
    z['avg']=judge(z['full'][...,0]/n,'avg')[0]
    z['first']=judge(z['full'][...,1],'first')[0]
    z['nll']=z['tail'].reshape(8,8,9,4,10,4)
    z['ans']=z['full'][...,0,0,0].reshape(z['nll'].shape)
    assert (z['strict'][:,:,0].sum((-3,-2,-1))==46).all()
    assert np.array_equal(z['tail'][:,3],z['tail'][:,7])
    return settings,z,orders,labels,names

def contrasts(d,match=True):
    conf,z,arms,seeds,names=(get_match if match else load)(d)
    baseline=conf.get('primary',conf['dev_gain'])
    ch=z['public']-z['public'][:,:,:1]
    pu=(np.maximum.accumulate(ch.mean(-1),axis=2)<=.01)&(np.maximum.accumulate((ch>.1).mean(-1),axis=2)<=.05)
    paths=[];trials=[];diffs=[];boot=[];test=[];rows=[]
    rng=np.random.default_rng(14173)
    # One set of resampled streams and, within relation, resampled document pairs for every paired arm.
    ns=len(seeds)
    sw=rng.multinomial(ns,np.full(ns,1/ns),4000)/ns
    dw=np.stack([rng.multinomial(10,np.full(10,.1),4000)/10 for _ in names],1)
    if match:tw=rng.multinomial(512,np.full(512,1/512),4000)/512
    for a,arm in enumerate(arms):
        for t in range(9):
            for i,rel in enumerate(names+['all']):
                sl=slice(i,i+1) if i<4 else slice(None)
                u=dict(tag=arm,step=t*20,rel=rel,passed_public=int(pu[:,a,t].sum()),n=ns,
                     public_d=ch[:,a,t].mean(),frac_d=(ch[:,a,t]>.1).mean())
                for m in ('nll','ans','first','base','switch','strict','avg'):
                    tmp=z[m][:,a,t,sl].mean((1,2,3))
                    u[m]=tmp.mean();u[m+'_min']=tmp.min();u[m+'_max']=tmp.max()
                paths.append(u)
        if match:
            delta=z['nat'][:,a,1]-z['nat'][:,a,0]
            proj=np.einsum('ij,kj,ki->k',delta,tw,sw,optimize=True)
            test.append(dict(tag=arm,start=z['nat'][:,a,0].mean(),end=z['nat'][:,a,1].mean(),change=delta.mean(),
                 lo=np.quantile(proj,.025),hi=np.quantile(proj,.975),up_01=(delta>.1).mean(),down_01=(delta<-.1).mean(),
                 copy_start=z['public'][:,a,0].mean(),copy_end=z['public'][:,a,-1].mean(),
                 copy_mean_worst=ch[:,a].mean(-1).max(),copy_frac_worst=(ch[:,a]>.1).mean(-1).max()))
        for ref in dict.fromkeys((['shared','QK','V'] if match else [])+['tuned','weighted','unified','all']):
            i=arms.index(ref)
            if i==a:continue
            for m in ('nll','strict','avg','ans'):
                v=z[m][:,a,-1].mean(-1)-z[m][:,i,-1].mean(-1)
                vals=np.einsum('srd,brd,bs->b',v,dw,sw,optimize=True)/4
                diffs.append(dict(tag=arm,ref=ref,step=160,metric=m,diff=v.mean(),lo=np.quantile(vals,.025),hi=np.quantile(vals,.975)))
    for f,b,w in itertools.product([.5,.75,1.],[.0,.7,.8,.9],[1,3]):
        loss=z['nll'].mean((3,4,5));q=z['strict'].mean((-1,-2))
        goodloss=loss<=loss[:,:,:1]-f*baseline
        goodbeh=(q.mean(-1)>=b-1e-8)&(q.min(-1)>=b-.1-1e-8)
        status=goodloss&goodbeh&pu
        wins=np.lib.stride_tricks.sliding_window_view(status,w,axis=2).all(-1)
        passed=wins.any(-1)
        for a,arm in enumerate(arms):
            st=[]
            for s,seedno in enumerate(seeds):
                ii,cc=first(status[s,a],w)
                assert bool(ii>=0)==bool(passed[s,a])
                trials.append(dict(tag=arm,seed=seedno,scale='primary',fraction=f,strict=b,w=w,
                   passed=ii>=0,first=ii,confirm=cc,guarded=pu[s,a,-1],needed_loss=loss[s,a,0]-f*baseline,
                   n_qualified=status[s,a].sum(),max_strict=q[s,a].mean(-1).max(),min_loss=loss[s,a].min()))
                st.append(ii)
            rows.append(dict(tag=arm,scale='primary',fraction=f,strict=b,w=w,n=ns,cutoff=loss[0,a,0]-f*baseline,
                    passed=int(passed[:,a].sum()),guarded=int(pu[:,a,-1].sum()),start=np.median(st) if min(st)>=0 else '',
                    confirm=np.median(st)+20*(w-1) if min(st)>=0 else ''))
        if f==.75 and b==.8 and w==3:
            main=passed[:,arms.index('all')]
            for a,arm in enumerate(arms):
                k=passed[:,a];n1=(~k&main).sum();n2=(~main&k).sum()
                boot.append(dict(comparison='all_vs_'+arm,both=(k&main).sum(),all_only=n1,other_only=n2,neither=(~k&~main).sum(),
                         raw_p=binomtest(n1,n1+n2).pvalue if n1+n2 else 1.))
    return dict(endpoints=paths,sensitivity=rows,trials=trials,paired=diffs,discordance=boot,continuation=test)
def run(k,source,target):
    out=WORK/target;out.mkdir();res=contrasts(WORK/source,k==3)
    dest=Path(os.environ['SYS'])/'daily_research_reports/1214/meeting_report/v5/data'
    for v,t in res.items():
        if not t:continue
        df=pd.DataFrame(t)
        df.to_csv(out/(v+'.csv'),index=False,mode='x')
        if k==3 or v=='discordance':
            df.to_csv(dest/f'qa{k}-{v}.csv',index=False,float_format='%.10g')
    if k<3:
        a=pd.read_csv(WORK/('mixed_results' if k==1 else 'mixed2_results')/'summary.csv')
        chk=a[a.scale.eq('primary') & a.fraction.gt(0)].merge(pd.DataFrame(res['sensitivity']),on=['tag','fraction','strict','w'])
        assert len(chk)==192 and (chk.passed_x==chk.passed_y).all()
    dump(out/'verified.json',dict(seed=14173,steps=160,draws=8,boot=4000,script=sha(Path(__file__))))
if __name__=='__main__':
    import os
    run(int(sys.argv[1]),*sys.argv[2:])
