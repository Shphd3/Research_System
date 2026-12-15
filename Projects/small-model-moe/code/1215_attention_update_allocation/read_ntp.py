"""Audit native Qwen full-vocabulary evaluation token by token, pairing on stream."""
import json,os,math,itertools
from pathlib import Path
import numpy as np,pandas as pd
from read_real import ROOT,read,ci
SPLIT=['all','unseen','rare','mid','high','repeat']
OUT=ROOT/'ntp_results'
def save(df,p):
    df.to_csv(OUT/(p+'.csv'),encoding='utf-8-sig',index=False)
def boot(x):
    z=np.array(x)
    lo,hi=ci(z)
    return dict(avg=z.mean(),lo=lo,hi=hi,wins=int((z<0).sum()),**{'d'+str(i):z[i] for i in range(len(z))})
def summarize(folder,dev=False):
    assert (folder/'DONE').exists()
    n=64 if dev else 128
    arms=24 if dev else 51
    OUT.mkdir(exist_ok=True)
    runs,qa,tokens,starts,allqa=[],[],[],[],[]
    trainids,testids=set(),set()
    for i in range(4):
        p=folder/f'stream{i}'
        meta=read(p/'manifest.json')
        assert meta['train_count']==n*512
        assert not (set(meta['train']) & trainids) and not (set(meta['validation']) & testids)
        trainids.update(meta['train']);testids.update(meta['validation'])
        if i==0 and not dev:print('chosen',read(p/'choice.json')['selected'])
        base=np.load(p/'start.npy')
        mask=np.load(p/'mask.npz')
        assert len(meta['plans'])==arms and base.shape==(n,64)
        assert (sum(mask[k].astype(int)for k in ['unseen','rare','mid','high'])==1).all()
        for k in SPLIT:
            mm=mask[k]
            assert int(mm.sum())==meta['masks'][k]
            assert abs(base[mm].mean()-meta['start'][k])<1e-6
            starts.append(dict(rank=i,panel=k,tokens=int(mm.sum()),nll=base[mm].mean(),total=base[mm].sum()))
        for f,d,o,lr in meta['plans']:
            key=f+'_'+d+'_'+o+'_'+format(lr,'g')
            q=p/key
            z=read(q/'result.json')
            assert z['arm']==[f,d,o,lr] and z['steps']==n and z['tokens']==n*512
            assert len(z['trace'])==n and (q/'final.pt').stat().st_size>10000 and len(list((q/'tensorboard').glob('events*')))
            trace=pd.DataFrame(z['trace'])
            assert np.isfinite(trace.values).all()
            r=dict(rank=i,run=key,form=f,definition=d,rule=o,lr=lr,steps=n,tokens=z['tokens'],train_s=z['train_s'],
                   seconds=z['time'],params=z['n_parameters'],peak=z['peak'],train_ce=trace.loss.mean(),norm=trace.step_norm.mean(),
                   accum=trace.step_norm.sum(),end_norm=trace.param_norm.iloc[-1])
            if 'load0'in trace:
                loads=trace[['load'+str(j)for j in range(4)]].mean()
                r.update(maxload=loads.max(),minload=loads.min(),selfgate=trace.gate_self.mean(),crossgate=trace.gate_cross.mean())
            if 'relative_grad'in trace:
                gap=(trace.step_norm-trace.proposed).abs()/trace.proposed.clip(lower=1e-12)
                r.update(x_fraction=trace.xenergy.mean(),x_contrast=trace.xcontrast.mean(),grad_err=trace.relative_grad.max(),
                         proposal_err=gap.max())
                assert r['grad_err']<1.e-4 and r['proposal_err']<1.e-4
                if 'alpha'in trace:r['a_end']=trace.alpha.iloc[-1]
            ce=np.load(q/'eval.npy')
            assert np.isfinite(ce).all()and ce.shape==base.shape
            for k in SPLIT:
                mm=mask[k]
                before=base[mm].mean()
                val=ce[mm].mean()
                assert abs(val-z['hist'][-1][k])<1.e-6
                r[k]=val
                r['d_'+k]=val-before
                r['d64_'+k]=z['hist'][0][k]-before
                tokens.append(dict(rank=i,run=key,panel=k,tokens=int(mm.sum()),nll=val,initial=before,delta=val-before,
                              total=(ce[mm]-base[mm]).sum(),improved=int((ce[mm]<base[mm]).sum())))
            if not dev:
                for k in ('common','tail'):
                    ds=[]
                    for order in (0,1):
                        pn=k+'_eval_o'+str(order)
                        a,b=meta['start']['qa'][pn],z['hist'][-1]['qa'][pn]
                        ds.append(b['first']-a['first'])
                        qa.append(dict(rank=i,run=key,panel=k,order=order,items=8,nll=b['first'],start=a['first'],
                            delta=b['first']-a['first'],top0=a['top1'],top=b['top1'],gap=b['gap'],gap0=a['gap']))
                    r['dqa_'+k]=np.mean(ds)
            runs.append(r)
    assert len(trainids)==n*8*4 and len(testids)==n*4 and not (trainids&testids)
    prefix='dev'if dev else 'test'
    df=pd.DataFrame(runs)
    save(df,prefix+'_arms')
    save(pd.DataFrame(tokens),prefix+'_tokens')
    save(pd.DataFrame(starts),prefix+'_start')
    if qa:save(pd.DataFrame(qa),prefix+'_qa')
    # Tokens in each stream are equal only for 'all'. Report weighted rare estimates separately.
    overall=df.groupby(['run','form','rule','definition'],as_index=False).mean(numeric_only=True).drop(columns='rank')
    parts=pd.DataFrame(tokens).groupby(['run','panel'],as_index=False).sum(numeric_only=True)
    for k in SPLIT:
        sub=parts.loc[parts.panel==k].set_index('run')
        overall['weighted_'+k]=overall.run.map(sub.total/sub.tokens)
    save(overall,prefix+'_mean')
    print(prefix,len(df),n,'steps',n*512,'tokens',len(trainids),len(testids))
    if dev:return trainids,testids
    print(pd.DataFrame(starts).groupby('panel')[['total','tokens']].sum().round(5).to_string())
    paired=[]
    for d in ['ALL','F','E','S','T','RND']:
        e=df[(df.form=='split')&(df.definition.isin(['F','E','S','T']if d=='ALL'else[d]))]
        for o in ['a1','equal','shrink','mid','learn','cmatch']:
            for metric in ['d_all','d_rare','d_high','d_repeat','d64_all','dqa_tail','dqa_common','norm']:
                mat=e.groupby(['rank','rule'])[metric].mean().unstack()
                delta=mat[o]-mat.a0
                paired.append(dict(definition=d,rule=o,metric=metric,versus='a0',**boot(delta.values)))
    paired=pd.DataFrame(paired)
    save(paired,'paired')
    print(paired[(paired.definition=='ALL')& (paired.metric=='d_all')].to_string(index=False))
    print(overall[(overall.definition=='S')&(overall.form!='split')][['run','all','d_all','weighted_rare','dqa_common','dqa_tail','norm']].round(7).to_string(index=False))
    print('max errors',df.grad_err.max(),df.proposal_err.max())
    return trainids,testids
if __name__=='__main__':
    dev=summarize(ROOT/('ntpdev-'+os.environ.get('NDEV_VERSION','r3')),True)
    te=summarize(ROOT/('ntp-'+os.environ.get('NT_VERSION','r3')))
    assert all(not a&b for a,b in itertools.product(dev,te))
