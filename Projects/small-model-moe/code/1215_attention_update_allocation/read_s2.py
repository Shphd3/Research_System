"""S2 independent-world paired comparisons and diagnostics. No optimizer selection on confirmation sets."""
from read_real import ROOT,read,ci
from read_syn import reduce_run
from pathlib import Path
import sys,os
import numpy as np,pandas as pd
OUT=ROOT/'method_results'
OUT.mkdir(exist_ok=True)
def save(x,name):x.to_csv(OUT/(name+'.csv'),index=False,encoding='utf-8-sig')
def boot(d):
    z=np.array(d,float)
    n=len(z)
    r=np.random.default_rng(121500+n)
    lo,hi=np.quantile(z[r.integers(0,n,(10000,n))].mean(1),[.025,.975])
    return dict(worlds=n,delta=z.mean(),sd=z.std(ddof=1),lo=lo,hi=hi,wins=int((z<0).sum()),min=z.min(),max=z.max())
def scan(path,dev):
    assert (path/'DONE').exists()
    stage=path.name.split('-')[0]
    best=None if dev else read(path/'choice0.json')['rates']
    if not dev:assert all(read(path/f'choice{i}.json')['rates']==best for i in range(4))
    rows=[];series=[];checks=[];items=[]
    for arm in sorted(path.rglob('order.json')):
        place=arm.parent
        meta=read(place/'setting.json')
        seed=meta['seed']
        cond=meta['ordering']
        assert meta['actual_rare_count']==(4096 if cond=='high'else 1024)
        rare=meta['rare']
        assert sum(meta['exposures'][j]for j in rare)==meta['actual_rare_count']
        plans=read(arm)
        if dev:assert len(plans)==68
        for key,rate in plans:
            f=place/(key+'_x'+str(rate))
            r,seq=reduce_run(f/'result.json')
            q=read(f/'result.json')
            m=dict(seed=seed,key=key,rate=rate,condition=cond,primary=dev or best[key]==rate)
            r.update(m)
            r['attained']=float(r['confirm']is not None)
            # Restricted mean time to the second success. Non-attainment contributes the full fixed budget.
            r['restricted']=r['confirm']or r['tokens']
            if dev:r['score']=r['end_tail']+10*r['end_old']
            else:
                detail=read(f/'qual.json')
                assert detail['form']==key and detail['factor']==rate
                diag=detail['diagnostic']
                if diag:
                    for variant in ['swap','off','mean','wording']:
                        for metric in ['tail','old','unseen','general','macro_acc']:
                            r[variant+'_'+metric]=diag[variant][metric]-diag['normal'][metric]
                if 'deployment'in detail:
                    info=detail['deployment']
                    cols={x:y for x,y in info.items() if not isinstance(y,list)}
                    checks.append({**m,**cols})
                for i,cell in enumerate(rare):
                    item={**m,'cell':cell,'index':i,'count':meta['exposures'][cell],'town':meta['towns'][cell//16],
                          'job':meta['roles'][cell%16],'item':meta['tools'][meta['answers'][cell]],'default':meta['tools'][cell%16]}
                    for name,stage_n in [('mix',-3),('end',-1)]:
                        step=q['hist'][stage_n]
                        item.update({name+'_'+k:step['cell_'+k][i]for k in ['nll','acc','new']})
                    items.append(item)
            rows.append(r)
            for t in seq:series.append({**m,**t})
    df=pd.DataFrame(rows)
    assert not df.duplicated(['seed','condition','key','rate']).any()
    print(stage,len(rows),'worlds',df.seed.nunique(),'tokens',df.tokens.sum(),'train_s',round(df.train_s.sum(),1))
    save(df,stage+'_arms')
    save(pd.DataFrame(series),stage+'_curves')
    if items:save(pd.DataFrame(items),stage+'_cells')
    group=['condition','key','rate','primary']
    means=df.groupby(group,as_index=False).mean(numeric_only=True).drop(columns=['seed'])
    save(means,stage+'_mean')
    if dev:
        assert len(rows)==272
        win=means.sort_values(['score','rate']).drop_duplicates('key')
        print(win[['key','rate','end_tail','end_old','score']].to_string(index=False))
        return
    primary=df[df.primary]
    for cond,v in primary.groupby('condition'):
        count=16 if cond=='normal'else 8
        assert v.seed.nunique()==count and v.groupby('key').size().eq(count).all()
    if checks:
        x=pd.DataFrame(checks)
        print('deploy',len(x),'total',x.positions.sum(),x[['sparse_max','max_diff','prefill_max','prefix_diff']].max().to_dict(),
              'diff',x[['sparse_arg','step_arg','prefill_arg']].sum().to_dict())
        save(x,stage+'_deployment')
    pairs=[]
    for cond,a in primary.groupby('condition'):
        for group,sub in [('tuned',a),('common',df[(df.rate==best['prefixC'])&(df.condition==cond)])]:
            if len(sub)==0:continue
            for left in ('prefixC','prefixCA','prefix','value','read','readA','prefixS','prefixA','readC'):
                if left not in set(sub.key):continue
                for right in sub.key.unique():
                    if left==right:continue
                    L=sub[sub.key==left].set_index('seed')
                    R=sub[sub.key==right].set_index('seed')
                    assert len(L)==len(R)
                    for metric in ['end_tail','mix_tail','end_old','end_general','end_macro_acc','end_unseen','end_unseen_acc',
                                   'replay_delta','restricted','attained','end_weighted_tail','end_last10','end_first10','train_s']:
                        d=L[metric]-R[metric]
                        pairs.append(dict(condition=cond,rates=group,left=left,right=right,metric=metric,**boot(d)))
    contrasts=pd.DataFrame(pairs)
    save(contrasts,stage+'_paired')
    print(means[means.primary].sort_values(['condition','end_tail'])[['condition','key','rate','mix_tail','end_tail','end_macro_acc',
          'end_unseen','end_old','end_general','attained','swap_tail','off_tail']].round(4).to_string(index=False))
    cols=['left','right','worlds','delta','lo','hi','wins']
    print(contrasts[(contrasts.left=='prefixC')&(contrasts.right.isin(['read','value','prefixS','plain','readA']))&
            (contrasts.rates=='tuned')&(contrasts.metric=='end_tail')][['condition']+cols].round(4).to_string(index=False))
if __name__=='__main__':
    for name in (sys.argv[1:] or ['newdev','newtest','newcheck']):
        folder=ROOT/(name+'-'+os.environ.get('RDEV_VERSION','r4'))
        if (folder/'DONE').exists():scan(folder,name=='newdev')
