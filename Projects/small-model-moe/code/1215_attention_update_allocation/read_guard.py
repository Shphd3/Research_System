"""N9. Rebuild every development choice before computing score contrasts."""
from pathlib import Path
from itertools import product
import os,json
import numpy as np,pandas as pd
from read_real import ROOT,read
from read_s2 import boot
D=ROOT/'reviews'
def save(name,x):
    t=pd.DataFrame(x)
    t.to_csv(D/('guard_'+name+'.csv'),index=False,encoding='utf-8-sig')
    return t
def select(row):
    tied=[(j/24.,j/24.)for j in range(25)]
    cross=list(product([0,.125,.25,.5,1.],repeat=2))
    d={}
    saved=[]
    for (arm,ch)in row['selection'].items():
        costs={(x['s'],x['a']):x for x in row['dev_table']if x['k']==arm}
        for key,ret in ch.items():
            z=tied if key.startswith('tied')else cross
            choices=[p for p in z if key.endswith('_web')or max(costs[p]['tail'],costs[p]['common'])<=.01]
            b=min(choices,key=lambda p:(costs[p]['web'],p[0]+p[1],*p))
            assert tuple(ret)==b and len(z)==25
            d[arm,key]=b
            saved.append(dict(stream=row['rank'],arm=arm,mode=key,n_allowed=len(choices),**{k:v for k,v in costs[b].items()if k!='k'}))
    assert len(d)==14
    return d,saved
def main():
    fold=ROOT/os.environ.get('GUARD_DATA','guard-r11')
    assert (fold/'DONE').exists()
    dev,test,skip=set(),set(),set()
    for name in ['ntp-r3','ntpdev-r3','repair-r8','largedev-r6','serve-r8']:
        for i in range(4):
            r=ROOT/name/f'stream{i}'
            a=read(r/('data.json'if name=='serve-r8'else'manifest.json'))
            for k in ['train','validation','gain','test','discovery']:
                if k in a:skip.update(np.asarray(a[k]).ravel().tolist())
    skip.update(np.load(ROOT/'inputs/pc2_probe.npz')['doc'].ravel())
    tab=pd.read_csv(ROOT/'inputs/documents.csv')
    for _,g in tab[tab.split=='fresh'].sort_values('position').groupby('source'):
        skip.update(g.iloc[:32].doc.tolist())
    devlog=[];tests=[];details=[];raw=[];grids=[]
    for i in range(4):
        p=fold/f'stream{i}'
        o=read(p/'chosen.json')
        d,picked=select(o)
        devlog+=picked
        grids.extend([dict(stream=i,**x)for x in o['dev_table']])
        s=read(p/'results.json')
        assert o['rank']==s['rank']==i and len(s['runs'])==24
        both=[o['dev']['docs'],s['test']['docs']]
        assert len(both[0])==128 and len(both[1])==512
        dev.update(both[0]);test.update(both[1])
        if i:assert panel==s['test']['panels']
        panel=s['test']['panels']
        for k in ('common','tail'):
            assert len(set(panel[k]))==40 and len(set(o['dev']['panels'][k]))==40
        a=np.load(p/'loss.npz');m=np.load(p/'masks.npz')
        assert a['base_web'].shape==(512,64) and np.isfinite(a['base_web']).all()
        for row in s['runs']:
            name,mode=row['arm'],row['mode']
            if (name,mode) in d:assert (row['s'],row['a'])==d[name,mode]
            pref=name+'_'+mode+'_'
            rec=dict(stream=i,**row)
            for k in ('common','tail','web'):
                dif=a[pref+k]-a['base_'+k]
                assert np.isfinite(dif).all() and abs(row[k]-dif.mean())<1.e-8
                rec[k+'_initial']=float(a['base_'+k].mean())
                if k=='web':
                    for target in m:
                        take=m[target]
                        rec['n_'+target]=int(take.sum())
                        rec['delta_'+target]=float(dif[take].mean())
                else:
                    assert dif.size==160
                    x=dif.reshape(10,2,4,2).mean((1,3))
                    for group in range(10):
                        for relation in range(4):
                            details.append(dict(stream=i,arm=name,mode=mode,panel=k,group=group,relation=relation,delta=x[group,relation]))
                    if k=='tail':rec['tail_last']=float(x[8:].mean())
            tests.append(rec)
    assert len(dev)==512 and len(test)==2048 and not dev&test and not (dev|test)&skip
    print('disjoint DCLM',len(dev),len(test),'prior IDs checked',len(skip))
    df=save('runs',tests)
    assert not df.duplicated(['stream','arm','mode']).any()
    save('picks',devlog);save('grid',grids)
    a=save('fact_groups',details)
    rows=[]
    for (arm,mode),v in df.groupby(['arm','mode']):
        assert len(v)==4
        row=dict(arm=arm,mode=mode,shared=','.join(f'{x:g}'for x in v.s),
                 expert='—'if arm=='dense'else','.join(f'{x:g}'for x in v.a))
        for k in ['web','common','tail','tail_last']:
            row[k]=v[k].mean()
        for k in m:
            row['n_'+k]=v['n_'+k].sum()
            row['d_'+k]=np.average(v['delta_'+k],weights=v['n_'+k])
        row['passes_web_guard']=int(max(row['tail'],row['common'])<=.01)
        row['streams_guard']=int((v[['tail','common']].max(axis=1)<=.01).sum())
        rows.append(row)
    g=save('means',rows)
    pairs=[]
    for arm in ['wordCal','prefix','read']:
        for policy in ['web','guard']:
            left=df[(df.arm==arm)&(df['mode']=='split_'+policy)].set_index('stream')
            for rarm in ['dense','read','wordCal','prefix']:
                for mode in ['tied_'+policy,'split_'+policy,'full']:
                    right=df[(df.arm==rarm)&(df['mode']==mode)].set_index('stream')
                    if len(right)==0:continue
                    for k in ['web','delta_rare','common','tail','tail_last']:
                        pairs.append(dict(left=arm,policy=policy,right=rarm,reference=mode,metric=k,**boot(left[k]-right[k])))
    save('paired',pairs)
    # Group by the actual paired passage. Keep the two questions and both orders together.
    qs=[]
    h=a.groupby(['arm','mode','panel','group','relation'],as_index=False).delta.mean()
    for (arm,mode,panel),v in h.groupby(['arm','mode','panel']):
        draws=np.random.default_rng(2215).integers(0,10,(10000,4,10))
        orig=v.pivot(index='relation',columns='group',values='delta').values
        assert orig.shape==(4,10)
        bs=orig[np.arange(4)[None,:,None],draws].mean((1,2))
        l,u=np.quantile(bs,[.025,.975])
        qs.append(dict(arm=arm,mode=mode,panel=panel,evidence_groups=40,delta=orig.mean(),lo=l,hi=u))
    save('qa_intervals',qs)
    print(g[['arm','mode','web','d_rare','common','tail','tail_last','streams_guard']].round(6).to_string(index=False))
if __name__=='__main__':main()
