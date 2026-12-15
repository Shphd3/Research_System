"""Read the R5 step grid, N2 collapsed checkpoints and their native sparse equivalents."""
import os,sys
import numpy as np,pandas as pd
from read_real import ROOT,OUT,read
from read_s2 import boot
def save(df,f):df.to_csv(OUT/(f+'.csv'),index=False,encoding='utf-8-sig')
def steps(folder):
    dev=[];tst=[];pairs=[];agg=[];raw=[]
    for b in 'qkvo':
        table=read(folder/f'dev_{b}.json')
        choice=read(folder/f'choice_{b}.json')
        meta=read(folder/f'meta_{b}.json')
        for arm,t in table.items():
            loss=np.array(t['ce'])
            assert loss.shape==(80,4,13)
            rates=t['rates']
            d=np.array(t['start'])[:,:,None]-loss
            assert choice[arm]==rates[d.mean((0,1)).argmax()]
            for i,r in enumerate(rates):dev.append(dict(block=b,arm=arm,eta=r,best=r==choice[arm],gain=d[:,:,i].mean(),mean_norm=r*np.mean(t['norm'])))
        for receiver in ('reverse','other','old'):
            scores={p:read(folder/f'eval_{b}_{receiver}_{p}.json') for p in ('mix','sham','write')}
            for which in ['locked','reference']:
                allgain={}
                for arm in table:
                    gains={}
                    eta=choice[arm] if which=='locked'else .0016
                    for part,v in scores.items():
                        t=v[arm]
                        l=np.array(t['ce'])[:,:,t['rates'].index(eta)]
                        diff=np.array(t['start'])-l
                        assert diff.shape==(80,4) and np.isfinite(l).all()
                        gains[part]=diff
                    gains['net']=gains['mix']-gains['sham']
                    assert len({x['group']for x in meta['eval_w']})==40
                    source=meta['eval_w']
                    assert all(x['group']==y['group']for x,y in zip(source[::2],source[1::2]))
                    for i,row in enumerate(source):
                        raw.append(dict(block=b,arm=arm,receiver=receiver,rate=which,eta=eta,group=row['group'],
                            fact=row['fact'],stratum=row['stratum'],**{k:v[i].mean() for k,v in gains.items()}))
                    allgain[arm]=gains
                    gain=gains['mix']
                    paired=gain.reshape(40,-1).mean(1)
                    v=boot(paired)
                    agg.append(dict(block=b,arm=arm,receiver=receiver,rate=which,eta=eta,
                                start=np.mean(scores['mix'][arm]['start']),gain=gain.mean(),lo=v['lo'],hi=v['hi'],
                                sham=gains['sham'].mean(),net=gains['net'].mean(),solo=gains['write'].mean(),
                                std_draw=np.sqrt(gain.var(axis=1,ddof=1).mean()),
                                mean_norm=eta*np.mean(scores['mix'][arm]['norm'])))
                for arm in ['expert','aligned']:
                    for metric in ['mix','net','sham','write']:
                        delta=allgain[arm][metric]-allgain['shared'][metric]
                        yy=boot(delta.reshape(40,-1).mean(1))
                        yy['wins']=int((delta.reshape(40,-1).mean(1)>0).sum())
                        yy['groups']=yy.pop('worlds')
                        pairs.append(dict(block=b,arm=arm,receiver=receiver,rate=which,metric=metric,**yy))
    save(pd.DataFrame(dev),'steps_grid')
    save(pd.DataFrame(raw),'steps_groups')
    save(pd.DataFrame(pairs),'steps_paired')
    df=pd.DataFrame(agg)
    save(df,'steps')
    print(df[(df.receiver=='reverse')&(df.rate=='locked')][['block','arm','eta','gain','sham','net','solo','std_draw','mean_norm']].round(6).to_string(index=False))
    ps=pd.DataFrame(pairs)
    print(ps[(ps.receiver=='reverse')&(ps.rate=='locked')&(ps.metric=='mix')][['block','arm','delta','lo','hi','wins']].round(6).to_string(index=False))
def collapse(folder):
    out=[];ranked=[]
    for r in range(4):
        p=ROOT/os.environ.get('NT_VERSION','ntp-r3')/f'stream{r}'
        start=np.load(p/'start.npy')
        masks=np.load(p/'mask.npz')
        z=np.load(folder/f'loss{r}.npz')
        for row in read(folder/f'checks{r}.json'):
            stem=row['arm']
            a=stem+'__'
            base=z[a+'original']
            assert np.max(np.abs(base-np.load(p/stem/'eval.npy')))<.0005
            variants=['off','uniform','merged','position','shuffle','sparse']
            for mode in variants:
                t=z[a+mode] if mode!='shuffle'else np.mean([z[a+'shift'+str(j)]for j in (1,3,5,7)],0)
                for panel in masks:
                    m=masks[panel]
                    out.append(dict(rank=r,run=stem,mode=mode,panel=panel,n=int(m.sum()),before=start[m].mean(),native=base[m].mean(),
                              after=t[m].mean(),delta=(t[m]-base[m]).mean(),retained=(start[m]-t[m]).mean(),
                              max_abs=np.abs(t[m]-base[m]).max()))
    df=pd.DataFrame(out)
    save(df,'collapse_detail')
    for (run,mode,panel),a in df.groupby(['run','mode','panel']):
        mean=lambda col:np.average(a[col],weights=a.n)
        v=boot(a.delta)
        ranked.append(dict(run=run,mode=mode,panel=panel,n=a.n.sum(),initial=mean('before'),native=mean('native'),
                       after=mean('after'),extra=mean('delta'),native_gain=mean('before')-mean('native'),
                       retained_gain=mean('retained'),increase=(a.delta>0).sum(),peak=a.max_abs.max(),lo=v['lo'],hi=v['hi']))
    s=pd.DataFrame(ranked)
    save(s,'collapse')
    print(s[s.panel.eq('all')&s['mode'].isin(['off','merged','shuffle'])][['run','mode','native_gain','extra','retained_gain','increase']].round(6).to_string(index=False))
    print('sparse max',s[s['mode']=='sparse'].peak.max())
if __name__=='__main__':
    for stage in sys.argv[1:] or ['steps-r5','collapse-r5']:
        folder=ROOT/stage
        if (folder/'DONE').exists():
            (steps if stage.startswith('steps-')else collapse)(folder)
