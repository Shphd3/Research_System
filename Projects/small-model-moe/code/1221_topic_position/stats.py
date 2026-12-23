from pathlib import Path
import csv,numpy as np,itertools
from panel import rows,labels,root,coarse
log=Path('research/small-model-moe/main/explore/1221_topic_position')
g=np.array([x['group'] for x in rows])
y=np.array([x['c']//2 for x in rows])
index=np.arange(len(y))
rng=np.random.default_rng(122104)
w=np.concatenate([rng.multinomial(8,[1/8]*8,10000) for _ in range(2)],axis=1)/16
def ci(z):
    a=np.array([z[g==i].mean() for i in range(16)])
    return [z.mean(),*np.quantile(w@a,[.025,.975]),sum(a>0)]
def dump(file,s):
    with (log/file).open('w') as f:
        wr=csv.DictWriter(f,s[0].keys());wr.writeheader();wr.writerows(s)
scores=[];table=[];classes=[];cases=[]
for arm in ['full','latest']:
    data=np.load(root/(arm+'.npz'))
    assert list(data['labels'])==labels
    sc=data['score'].astype(float)
    assert sc.shape==(512,30,5)
    assert np.max(np.abs(sc[:,1]-sc[:,0]))<.001
    metrics={}
    for i,name in enumerate(data['names']):
        a=sc[:,i]
        b=a[index,y];c=a[index,y^1]
        metrics[name]=dict(gap=b-c,nll=a[:,-1]-b,acc=(a[:,:4].argmax(1)==y).astype(float),target=b,other=c)
        if i<6:
            did=index;d=np.zeros(len(y));e=d
        else:
            pref,scale,relation,pos=name.split('_')
            key=relation+'_'+pos;did=np.array([r[key] for r in rows])
            norm=data['dist'][:,list(data['donors']).index(key)]
            d=np.linalg.norm(norm,axis=1)
            e=d if scale=='raw' else np.linalg.norm(data['dist'].min(axis=1),axis=1)
            assert np.allclose(norm,np.linalg.norm(data['means'][did]-data['means'],axis=-1),atol=1e-5)
        for j,r in enumerate(rows):
            scores.append(dict(arm=arm,row=j,group=r['group'],answer=r['topic'],pos=r['p']+1,condition=name,donor=did[j],raw_dist=d[j],actual_dist=e[j],**dict(zip(coarse,a[j,:4])),logZ=a[j,-1],**{k:v[j] for k,v in metrics[name].items()}))
    for met in ['gap','acc','nll','target','other']:
        values={k:v[met] for k,v in metrics.items()}
        for mode in ['est_raw','est_equal','true_raw','true_equal']:
            def r(n,p):return values[mode+'_'+n+'_'+p]
            s,a='same','away'
            ns,na,os,oa,ss,sa=[r(k,p) for k in ['near','other','sibling'] for p in [s,a]]
            changes={'theme':(ns+na-os-oa)/2,'place':(ns+os-na-oa)/2,'interaction':ns-os-na+oa,'theme_same':ns-os,'theme_away':na-oa,'place_near':ns-na,'place_other':os-oa,'cross':na-os,'sibling':(ss+sa-os-oa)/2,'near_sibling':(ns+na-ss-sa)/2,'sibling_same':ss-os,'sibling_away':sa-oa}
            for k,v in changes.items():
                values[mode+'__'+k]=v
                for t,cat in enumerate(coarse):
                    classes.append(dict(arm=arm,metric=met,mode=mode,contrast=k,topic=cat,mean=v[y==t].mean()))
        for k,v in values.items():
            m,lo,hi,pos=ci(v);table.append(dict(arm=arm,metric=met,condition=k,mean=m,lo=lo,hi=hi,positive_groups=pos))
            if (met=='acc' and k in ['native','F4','S','F1','F128']) or (met=='gap' and ('__' in k and k.split('__')[1] in ('theme','place','cross','sibling','interaction'))):
                print(arm,met,k,round(m,5),round(lo,5),round(hi,5),pos)
dump('summary.csv',table); dump('by_class.csv',classes);dump('scores.csv',scores)
