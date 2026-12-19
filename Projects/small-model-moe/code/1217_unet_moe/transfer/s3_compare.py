"""Aggregate SS3 before looking across arms. Four sibling fits are one independent unit."""
from s3_eval import *
import pandas as pd
from math import comb
import itertools,json
CELLS=('c0n0','c0n1','c1n0','c1n1')
KEYS=['pre','old','old_risk','old_review','seen_auc','seen','change','zero','keep','seen_review','seen_risk',
      'change_review','change_risk','zero_review','old_nll','seen_nll','zero_nll','change_nll',
      'hard_old_init','hard_seen_auc','hard_seen','hard_change','hard_zero','hard_keep','hard_seen_review',
      'hard_old_risk','hard_seen_risk','hard_change_review','coarse_change','base_change','base_seen',
      'change_hurt','change_help','train_s','wall','tps','params','mac','hard_mac','metric_mac',
      'seen_x1','seen_x2','seen_x4','seen_x8','zero_x1','zero_x2','zero_x4','zero_x8','change_x1','change_x2','change_x4','change_x8']
KEYS+=['hard_'+k+'_'+e for k in ['seen','zero','change'] for e in TIMES[:-1]]
def family(d):
    q=d.iloc[0]
    assert len(d)==4 and d.sibling.nunique()==4 and d['init'].nunique()==1 and d['old_hash'].nunique()==1
    assert d['stream'].nunique()==1 and d['reader'].nunique()==1
    v={k:q[k] for k in ['archive','arm','mode','cell','family','reader','lr']}
    for k in KEYS:
        if k not in d:continue
        if k+'_num' in d:
            n=d[k+'_den'].sum()
            if n>0:
                v[k]=d[k+'_num'].sum()/n
                v[k+'_num']=int(d[k+'_num'].sum())
                v[k+'_den']=int(n)
        elif k.endswith('_nll'):
            z=d[k[:-4]+'_den']
            if z.sum():v[k]=np.average(d[k].fillna(0),weights=z)
        else:
            v[k]=d[k].mean()
    for k in ['seen','zero','change','hard_seen','hard_zero','hard_change']:
        if k in v:
            v[k+'_auc']=np.mean([v[k+('_'+i if i!='x16' else '')] for i in TIMES])
    return v
def group(d):
    assert d.groupby('world')['target_hash'].nunique().eq(1).all()
    assert d.groupby(['world','cell'])['labels'].nunique().eq(1).all()
    assert d.groupby('family')['stream'].nunique().eq(1).all()
    assert not d.duplicated(['world','cell','arm']).any()
    return pd.DataFrame(family(v) for _,v in d.groupby(['arm','cell','family']))
def intervals(values,index):
    v=np.array(values,dtype='f8')
    assert np.isfinite(v).all()
    x=index@v
    plus=int((v>1e-14).sum());minus=int((v< -1e-14).sum())
    n=plus+minus
    p=min(1.,2*sum(comb(n,i)for i in range(min(plus,minus)+1))/2**n)
    return dict(estimate=v.mean(),lo=np.quantile(x,.025),hi=np.quantile(x,.975),
                positive=plus,negative=minus,tied=len(v)-n,n=len(v),two_sided_sign=p,
                per_family=json.dumps(v.tolist()))
def load(a):
    p=ROOT/'transfer'/('recount_'+a)
    r=read(p/'manifest.json')
    check_files(p,r['files'])
    assert r['manifest']==sha(ROOT/a/'manifest.json')
    v=pd.read_csv(p/'worlds.csv',float_precision='round_trip')
    assert len(v)==r['count']
    assert v['archive'].eq(a).all()
    v['arm']=v['mode']+v['lr'].map(lambda n:'@'+str(n) if n!=.003 else '')
    return v,r

def compare(label,*sources):
    arrays,meta=zip(*(load(z) for z in sources))
    assert len({q['data'] for q in meta})==1
    d=pd.concat(arrays,ignore_index=True)
    f=group(d)
    path=ROOT/'transfer'/label
    path.mkdir()
    f.to_csv(path/'family.csv',index=False)
    d.to_csv(path/'worlds.csv',index=False)
    fam=sorted(d['family'].unique())
    rng=np.random.default_rng(3171217)
    index=rng.multinomial(len(fam),np.full(len(fam),1./len(fam)),size=20000)/len(fam)
    values={}
    overall=[];pairs=[]
    for a,dt in f.groupby('arm'):
        for k in KEYS:
            if k not in dt:continue
            xs={}
            for c,dc in dt.groupby('cell'):
                g=dc.sort_values('family')
                if g[k].isna().any():continue
                assert list(g['family'])==fam
                xs[c]=g[k].values
            if set(xs)==set(CELLS):
                xs['C_by_N']=xs['c1n1']-xs['c1n0']-xs['c0n1']+xs['c0n0']
                xs['benefit_C_given_N']=xs['c1n1']-xs['c0n1']
                xs['benefit_N_given_C']=xs['c1n1']-xs['c1n0']
            for c,v in xs.items():
                values[a,k,c]=v
                overall.append(dict(arm=a,metric=k,cell=c,**intervals(v,index)))
    candidates={'cap_cuv_5','serial_cap','pause_cuv_5'}
    candidates.update([z for z in f.arm.unique() if z.startswith(('relay','row','link','joint','latent','shift','soft','sharex','grad','prior','macro','bridge','change','adapt','new','pass','mix','sep','relu'))])
    for (a,k,c),v in values.items():
        if a not in candidates:continue
        if c!='c1n1' and k not in ('change','zero','seen_auc','change_nll','hard_change','keep'):continue
        for b in f.arm.unique():
            if b==a:continue
            key=(b,k,c)
            if key not in values and k.startswith('hard_') and (b,'hard_change','c1n1') not in values:
                actual='pre' if k=='hard_old_init' else k[5:]
                key=(b,actual,c)
            if key in values:pairs.append(dict(arm=a,ref=b,metric=k,ref_metric=key[1],cell=c,**intervals(v-values[key],index)))
    write(path/'summary.csv',overall)
    if pairs:write(path/'contrasts.csv',pairs)
    for j in ['s3_eval.py','s3_compare.py']:
        shutil.copyfile(Path(__file__).with_name(j),path/j)
    seal(path,dict(data=meta[0]['data'],sources={a:sha(ROOT/'transfer'/('recount_'+a)/'manifest.json') for a in sources},
               families=list(map(int,fam)),counts=len(d),replicates=20000,seed=3171217,
               estimand='pool counts within each four siblings then pair independent families at equal weight'))
    cols=['pre','seen_auc','seen','zero','keep','change','seen_review','seen_risk','old_risk','hard_change','change_review']
    print((100*f[f.cell=='c1n1'].groupby('arm').mean(numeric_only=True).reindex(columns=cols)).round(2).to_string())
if __name__=='__main__':
    compare(*sys.argv[1:])

