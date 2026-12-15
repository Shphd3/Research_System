"""Auditable reductions of E05-E09, including non-bootstrap stability and conditional KL units."""
from statistics_bridge import *
from scipy.special import expit,logit
from scipy.optimize import brentq
import pandas as pd
def table(key):return pd.read_csv(WORK/(key+'.csv'))
def save(out,key,u):u.to_csv(out/(key+'.csv'),index=False,mode='x',float_format='%.12g')
def a0check(out):
    u=table('stats2/overlap')
    u=u[(u['rank']=='8') & (u.relation=='all')]
    if not len(u):raise ValueError('no rank=8')
    base=['model','layer','objective','ref','block']
    keys=['projected','total','kappa']
    T=u[u['mode']=='mean_grad'][base+keys].merge(u[u['mode']=='event'][base+keys],on=base,suffixes=('_avg','_each'),validate='1:1')
    for t in keys:T['retained_'+t]=T[t+'_avg']/T[t+'_each']
    assert np.max(abs(T.retained_projected/T.retained_total-T.retained_kappa))<1.e-8
    save(out,'mean_vs_each',T)
    outrows=[]
    for name in ('a0_05b','a0_19b','a0_37b','qwen06','qwen8'):
        src=WORK/'static2'/name
        rows=read(src/'rows.jsonl')
        t=partition(rows,'qa','tail_eval')
        gs=np.array([rows[i]['group'] for i in t]);labels=np.unique(gs)
        assert len(labels)==40 and np.all(np.unique(gs,return_counts=True)[1]==4)
        for layer in CONFIG['checkpoints'][name]['layers']:
            d=src/('L'+str(layer))
            with np.load(d/'grams.npz') as data:G=sum(data[k] for k in 'QKV')
            Y=G[np.ix_(t,t)]
            for label in ('qa','copy'):
                U=proj(G,partition(rows,label,'common_fit'),t)[0][:,:8]
                prev=groupmatrix(rows,t)
                for drop in ['NONE']+list(labels):
                    M=prev*(gs!=drop)[None,:]
                    M/=M.sum(1,keepdims=True)
                    av=P@((M@U)**2).sum(1)/(P@((M@Y)*M).sum(1))
                    ev=P@(M@(U**2).sum(1))/(P@(M@Y.diagonal()))
                    if drop=='NONE':
                        z=T[(T.model==name)&(T.layer==layer)&(T.objective=='nll')&(T.ref==label)&(T.block=='QKV')].iloc[0]
                        assert abs(av-z.kappa_avg)<1e-6 and abs(ev-z.kappa_each)<1e-6
                    outrows.append(dict(model=name,layer=layer,ref=label,omit=drop,mean_grad=av,event=ev))
    loo=pd.DataFrame(outrows);a=loo[loo.model.str.startswith('a0')].groupby(['ref','omit'])[['mean_grad','event']].mean().reset_index()
    assert len(a)==82
    a['model']='a0_equal';a['layer']=7
    save(out,'leave_one',pd.concat([loo,a]))
    ld=a[a.omit!='NONE']
    M=ld.groupby('ref')[['mean_grad','event']].agg(['min','max']);print('range',M.to_string())
    tab=T[T.model.str.startswith('a0')&(T.ref=='qa')&(T.objective=='nll')&(T.block=='QKV')]
    print('decompose',tab[['model','retained_projected','retained_total','retained_kappa']].round(5).to_string(index=False))
    n=table('stats2/event')
    samples=n[(n.line.isin([241,242]))&(n['ref'].isin(['qa','copy']))].copy()
    save(out,'example_proj',samples)
    r=[]
    for model in ('qwen06','qwen8'):
        x=read(WORK/'static2'/model/'rows.jsonl')
        for row in x:
            if row['line']==241 and row['kind']=='qa':
                r.append({k:row[k] for k in ['prompt','target_id','distractor_id','plain_answer','alt','line','subject','answer','other','query','evidence','distractor']})
    assert len(r)==2 and r[0]==r[1]
    dump(out/'origin.json',r[0])
    c=table('stats2/answer_per_query');c=c[c.line.isin([241,242])].copy()
    for m in ['orig','neutral','swap']:
        c[m+'_preference_jon']=expit((-1 if m=='swap' else 1)*c[m+'_first'])
    save(out,'example_choices',c)
    rr=table('stats2/cross');rr=rr[rr.source!=rr.target]
    g=rr.groupby(['model','layer','objective','block'])
    means=g.agg(n=('rho','size'),min=('rho','min'),max=('rho','max'),mean=('rho','mean'),event_mean=('event_rho','mean'),event_sq=('event_mean_rho2','mean'),
        mean_square=('mean_rho2','mean'),positive=('rho',lambda u:(u>0).sum())).reset_index()
    assert (means.n==12).all()
    save(out,'rho',means)
def textcheck(out):
    u=table('stream_stats/per_query')
    xs=[u[(u.model==m)&(u.role=='rep')&(u.split=='hold')].sort_values(['group','doc']) for m in ['qwen06','qwen8']]
    assert len(xs[0])==256 and xs[0].doc.nunique()==256
    assert np.array_equal(xs[0].doc.values,xs[1].doc.values)
    w=np.random.default_rng(1214).multinomial(256,[1/256]*256,2000)/256
    outrows=[]
    for field in ('nll','strict','orig_top','swap_top'):
        a,b=[x[field].values.astype(float) for x in xs];l,h=np.quantile(w@(b-a),[.025,.975])
        outrows.append(dict(target=field,qwen06=a.mean(),qwen8=b.mean(),difference=(b-a).mean(),lo=l,hi=h))
    print('DCLM',outrows[:2]);fcsv(out/'dclm_behavior.csv',outrows)
    res=[]
    for B in (2048,8192,32768):
        f=table(f'stream_grad2/B{B}/moments')
        f=f[f.target.isin(['d0','d1','d2','d3'])].copy()
        for (b,source),v in f.groupby(['block','source']):
            assert len(v)==4
            res.append(dict(B=B,n=int(v.batches.iloc[0]),block=b,source=source,mean=v['mean'].mean(),var=v['var'].mean(),sd2root=np.sqrt(v['var'].mean()),min_S=v.S.min(),max_S=v.S.max(),
                mean_cov=v.covar_sum.mean(),avg_pos=v.pos.mean()))
    save(out,'dclm_noise',pd.DataFrame(res))
def riskcheck(out):
    res=[]
    for q in [expit(1.),.5,expit(.7),expit(1.3)]:
        for u in [.020,.015,.0125,.010,.008,.007,.006,.005,.004,.003,.002]:
            def fn(x):return q*np.log(q/x)+(1.-q)*np.log((1.-q)/(1.-x))-u
            a=brentq(fn,1.e-9,q);b=brentq(fn,q,1.-1.e-9)
            x_0=np.log(2.)+q*np.log(q)+(1.-q)*np.log(1.-q)
            if x_0>2*u:
                small=logit(brentq(lambda x:fn(x)-u,.5,q))
                large=logit(brentq(lambda x:fn(x)-u,q,1.-1e-9))
                m=np.log((large+small)/(large-small))
            else:m=''
            res.append(dict(q=q,eps=u,one_bin_low=a,one_bin_high=b,pinsker=np.sqrt(u/2),two_equal_m_min=m))
    fcsv(out/'units.csv',res)
    w=table('wordsGeo2/overlap')
    w['sampled']=w.draw>0
    z=w.groupby(['rep','sampled','drop','rank_limit','rank','task','block','mode']).k.agg(['count','mean','min','max']).reset_index()
    save(out,'words_k',z)
    s=table('finite_results/summary')
    x=s[(s.measure=='start') & (s.eps==.01) & (s.control.isin(['D','D_event','D_proxy','isolate','groups','rates']))]
    save(out,'finite_step',x)
if __name__=='__main__':
    out=WORK/sys.argv[1];out.mkdir();a0check(out);textcheck(out);riskcheck(out)
