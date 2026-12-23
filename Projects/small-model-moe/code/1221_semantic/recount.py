"""Descriptive post hoc recount of frozen scores only. No inference or fitting."""
from pathlib import Path
import numpy as np, sys, csv, json
o,l=map(Path,sys.argv[1:3])
panel=[r for r in json.loads((o/'panel.json').read_text()) if r['task']=='topic']
y=np.array([r['fine'] for r in panel]);g=np.array([r['g'] for r in panel])
assert (np.bincount(y)==64).all() and (np.bincount(g)==32).all()
labels=json.loads((o/'meta.json').read_text())[1]
rng=np.random.default_rng(1847); idx=rng.integers(16,size=(5000,16))
def pair(a,b):
    diff=b.astype(float)-a
    bygroup=np.array([np.mean(diff[g==i]) for i in range(16)])
    lo,hi=np.quantile(bygroup[idx].mean(1)*100,[.025,.975])
    return [a.sum(),b.sum(),(~a&b).sum(),(a&~b).sum(),float(diff.mean()*100),lo,hi]
rows=[]; counts=[]
for c in json.loads((o/'summary.json').read_text()):
    z=np.load(o/(c+'_topic.npz'))
    h=np.load(o/('scores_'+c+'_topic.npz'))
    key={t:z[t][:,4:] for t in 'EDAB'}
    assert all(a.shape==(512,8) and (np.sort(a,axis=1)[:,-1]>np.sort(a,axis=1)[:,-2]).all() for a in key.values())
    pred={t:m.argmax(1) for t,m in key.items()}
    acc={t:p==y for t,p in pred.items()}
    for t in key:
        for j,label in enumerate(labels):
            counts.append([c,t,label,64,(pred[t]==j).sum(),(acc[t]&(y==j)).sum()])
    for a,b in [('E','D'),('D','A'),('B','A'),('E','A')]:
        rows.append([c,a+'->'+b,*pair(acc[a],acc[b])])
    rows.append([c,'probe7->8',*pair(h['hold8.L7']>0,h['hold8.L8']>0)])
    if c=='base-6000':
        for t in ['E','D','B']:
            for m in [t,'A']:
                ok=acc[m]; other=(pred[m]==6)&~ok
                print(m,'right / space errors / other errors',ok.sum(),other.sum(),(~other&~ok).sum())
            print(t,'to A',pair(acc[t],acc['A']), 'new errors to space',sum(acc[t]&~acc['A']&(pred['A']==6)))
with open(l/'recount.csv','w') as f:
    w=csv.writer(f);w.writerow('case comparison before after corrected broken pp lo hi'.split());w.writerows(rows)
with open(l/'word_counts.csv','w') as f:
    w=csv.writer(f);w.writerow('case path word truth chosen correct'.split());w.writerows(counts)
with open(l/'paired_scores.csv','w') as f:
    w=csv.writer(f);w.writerow('case path paired_right pairs mean_gap broken_to_space_vs_A'.split())
    for c in json.loads((o/'summary.json').read_text()):
        d=np.load(o/(c+'_topic.npz'))
        assert np.array_equal(y,np.arange(512)//4%8)
        for k in 'EDAB':
            x=d[k][:,4:].reshape(16,8,4,8).transpose(0,2,1,3)
            a,b=np.triu_indices(8,k=1)
            diff=(x[:,:,a,a]-x[:,:,a,b])-(x[:,:,b,a]-x[:,:,b,b])
            w.writerow([c,k,(diff>0).sum(),diff.size,diff.mean(),sum((d[k][:,4:].argmax(1)==y)&(y!=6)&(d['A'][:,4:].argmax(1)==6))])
# Independent review diagnostic, no additional model evaluations.
style=np.array([r['t'] for r in panel])
with open(l/'centering.csv','w') as f:
    w=csv.writer(f);w.writerow('case path raw centered correct_after_only wrong_after_only'.split())
    for c in json.loads((o/'summary.json').read_text()):
        data=np.load(o/(c+'_topic.npz'))
        matches={}
        for k in 'EDAB':
            logits=data[k][:,4:].astype(float)
            adj=logits.copy()
            for t in range(4):
                for fold in range(4):
                    take=(style==t)&(g%4==fold)
                    fit=(style!=t)&(g%4!=fold)
                    assert fit.sum()==288 and take.sum()==32
                    adj[take]-=logits[fit].mean(0)
            a=logits.argmax(1)==y;b=adj.argmax(1)==y
            matches[k]=b
            w.writerow([c,k,a.sum(),b.sum(),(~a&b).sum(),(a&~b).sum()])

        if c=='base-6000':
            with open(l/'centered_gaps.csv','w') as z:
                wr=csv.writer(z);wr.writerow('case comparison before after corrected broken pp lo hi'.split())
                wr.writerow([c,'centered',*pair(matches['E'],matches['A'])])
