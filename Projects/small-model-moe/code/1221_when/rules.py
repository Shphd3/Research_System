"""Cross-document fixed budget by query step. Equal-score ties use their exact random expectation."""
from textdata import *
import csv
rng=np.random.default_rng(122121)
test=np.zeros(len(rows),bool)
for d in domains:
    ix=rng.permutation(np.flatnonzero(docdom==d))
    test[ix[:2*(len(ix)//4)]]=True
def weights(score,subset):
    val=score[subset]
    cut=np.sort(val,axis=0)[len(val)//2]
    hit=val>cut
    tie=val==cut
    return hit+tie*((len(val)*.5-hit.sum(0))/tie.sum(0))
def select(score,subset):
    out=np.zeros_like(rows[:,129:],dtype=float)
    out[subset]=weights(score,subset)
    assert np.allclose(out.sum(0),subset.sum()/2)
    return out
lex={'count'+str(k):counts(k,0) for k in range(1,5)}
lex['rare']=-np.log1p(ref[rows[:,128:144]])
cw=csv.writer(open(L/'calibration.csv','w'));cw.writerow(['model','signal','calibration_loss'])
w=csv.writer(open(L/'policy.csv','w'))
w.writerow('model rule panel docs tokens read_rate loss lo hi gain_random gl gh gain_domain dl dh'.split())
for m in models:
    if not (O/f'{m}_math.npz').exists() and '--partial' in sys.argv:continue
    olddata=old(m)
    gain=olddata['B']-olddata['A']
    features={**lex,**{k:cat([np.load(O/f'{m}_{d}.npz')[k] for d in domains]) for k in ['power','rnorm','qangle']}}
    scores={('+' if sign==1 else '-')+k:sign*v for k,v in features.items() for sign in [1,-1]}
    losses={}
    for name,s in scores.items():
        losses[name]=((1-select(s,~test))*gain)[~test].mean()
        cw.writerow([m,name,losses[name]])
    best=min(losses,key=losses.get)
    surface=min([k for k in losses if k[1:] in lex],key=losses.get)
    prior=np.zeros_like(gain)
    conditional=np.zeros_like(gain)
    for d in domains:
        sub=docdom==d
        prior[sub]=gain[sub&~test].mean()
        conditional+=select(scores[best],sub&test)
    baseline=select(prior,test)
    policies={'never':np.zeros_like(gain),'random':np.full_like(gain,.5),'domain':baseline,'text:'+surface:select(scores[surface],test),
              'best:'+best:select(scores[best],test),'within:'+best:conditional}
    for name,arr in policies.items():
        for panel in ['all']+domains:
            subset=test if panel=='all' else test&(docdom==panel)
            block=[np.flatnonzero(subset&(docdom==d)) for d in domains if (subset&(docdom==d)).any()]
            loss=(1-arr)*gain
            vals=np.stack([loss.mean(1),(.5*gain-loss).mean(1),((1-baseline)*gain-loss).mean(1)],axis=1)
            boot=np.random.default_rng(1805)
            draws=sum(boot.multinomial(len(b),np.ones(len(b))/len(b),5000)@vals[b] for b in block)/subset.sum()
            stats=np.stack([vals[subset].mean(0),*np.quantile(draws,[.025,.975],axis=0)],1)
            w.writerow([m,name,panel,subset.sum(),subset.sum()*16,arr[subset].mean(),*stats.round(8).flatten()])
    np.savez(O/f'policy_{m}.npz',test=test,best=best,score=scores[best],domain=baseline,chosen=policies['best:'+best],within=conditional)
