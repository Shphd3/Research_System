"""Recalculate result panels independently from the three raw archives."""
from pathlib import Path
import csv,json,os
import numpy as np
root=Path(os.environ['OUT'])
l=Path('research/small-model-moe/main/explore/1221_topic_position')
data=[json.loads(t) for t in (root/'panel.jsonl').read_text().splitlines()]
assert len(data)==512 and len(set(i['text'] for i in data))==512
def read(p):return list(csv.DictReader(open(p)))
def save(path,rows):
    with open(l/path,'w') as f:
        wr=csv.DictWriter(f,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
def check(x,y):
    np.testing.assert_allclose(x,y,rtol=0,atol=1e-7)
h1=[]; ids=set()
for test,old in [('1219_value_test','value_test'),('1219_flip','kv_policy')]:
    rr=read('daily_research_reports/1219/'+old+'/tables/heads.csv')
    paths=[Path('.research/runtime')/test/('value_'+str(n)+'.npz') for n in range(1213,1216)]
    arrays=[np.load(p) for p in paths]
    assert not ids.intersection(arrays[0]['doc_ids'].tolist())
    ids.update(arrays[0]['doc_ids'].tolist())
    # document-wise means of excess between-block energy divided by total energy
    raw=np.stack([a['energy'][:,:,:,0,:] for a in arrays]).astype('float64')
    x=100*(raw[...,2]-raw[...,3])/raw[...,0]
    d=x.mean((0,3));assert d.shape==(512,6)
    rng=np.random.default_rng(1219)
    w=rng.multinomial(512,[1/512]*512,10000)/512
    for t in range(6):
        z=d[:,t];check(z.mean(),np.mean([100*float(a['X']) for a in rr if int(a['round'])==t+1 and a['head']!='all']))
        lo,hi=np.percentile(w@z,[2.5,97.5])
        h1.append(dict(batch=old,loop=t+1,mean=z.mean(),lo=lo,hi=hi))
    print('H1',test,len(ids),d.mean(0),np.sum(x[:,:,5].mean(1)>x[:,:,1].mean(1)))
save('h1_recheck.csv',h1)
orig=read(l.parent/'1221_link/locality.csv')
byarm=read(l/'summary.csv');export=[];rawdocs=[]
for arm in ('full','latest'):
    prev=np.load(root.parent/'1221_link'/('local_'+arm+'.npz'))
    nll=dict(zip(prev['names'],prev['nll'].astype(float).mean(-1).T))
    for k,v in nll.items():
        check((v-nll['native']).mean(),float(next(t['mean'] for t in orig if t['arm']==arm and t['contrast']==k)))
    for j in range(256):
        rawdocs.append(dict(arm=arm,doc=j,**{k:v[j] for k,v in nll.items()}))
    z=np.load(root/(arm+'.npz'))
    tab={k:z['score'][:,i].astype(float) for i,k in enumerate(z['names'])}
    names=['sports','music','math','science']
    y=np.array([names.index(r['topic']) for r in data]);ii=np.arange(512)
    for k in z['donors']:
        ix=[r[k] for r in data]
        assert sorted(ix)==list(range(512))
        for r,j in zip(data,ix):
            d=data[j]
            assert d['t']==r['t'] and r['group']==d['group']
            assert (d['topic']==r['topic'])==('other' not in k)
            assert (d['p']==r['p'])==('same' in k)
            assert (d['c']==r['c'])==('near' in k)
            assert (d['clue']!=r['clue']) and set(d['clue'].split()).isdisjoint(r['clue'].split())
            assert d['ids'][128:]==r['ids'][128:]
        assert all(data[r[k.replace('same','away')]]['block']==data[r[k]]['block'] for r in data)
    def lookup(metric,key):
        return float(next(i['mean'] for i in byarm if (i['metric'],i['arm'],i['condition'])==(metric,arm,key)))
    gaps={};hits={};nll={}
    for k,v in tab.items():
        gaps[k]=np.array([q[a]-q[a^1] for q,a in zip(v,y)])
        hits[k]=np.array([np.argmax(q[:4])==a for q,a in zip(v,y)],dtype=int)
        nll[k]=np.array([q[-1]-q[a] for q,a in zip(v,y)])
        for label,vals in zip(['gap','acc','nll'],[gaps,hits,nll]):check(vals[k].mean(),lookup(label,k))
    for mode in ['est_raw','est_equal','true_raw','true_equal']:
        for label,vals in zip(['gap','acc','nll'],[gaps,hits,nll]):
            ns,na,os_,oa,ss,sa=[vals[mode+'_'+i] for i in z['donors']]
            for k,v in [('cross',na-os_),('theme',((na-oa)+(ns-os_))/2),('place',((ns-na)+(os_-oa))/2),('sibling',((sa-oa)+(ss-os_))/2)]:
                check(v.mean(),lookup(label,mode+'__'+k))
            if label=='acc':print(arm,mode,'cross',na.sum(),os_.sum(),'wins/losses',sum(na>os_),sum(na<os_))
    for j,row in enumerate(data):
        a=dict(arm=arm,row=j,topic=row['topic'],position=row['p']+1,source=row['clue'],within=data[row['near_away']]['clue'],sibling=data[row['sibling_away']]['clue'],across=data[row['other_same']]['clue'])
        for k in ['native','F4']+['est_equal_'+q for q in z['donors']]:
            a[k+'_pred']=names[np.argmax(tab[k][j,:4])];a[k+'_margin']=gaps[k][j]
        export.append(a)
save('cases.csv',export);save('previous_docs.csv',rawdocs)
print('passed old 6 energy archives, both fitted V6 archives, all donor permutations, 2 x 30 score tables and 96 paired contrasts')
