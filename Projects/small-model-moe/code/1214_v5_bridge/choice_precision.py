"""Post hoc map from held-out losses to correct evidence use. No filtering or selection of arms."""
from pathlib import Path
import os
from scipy.optimize import brentq
from scipy.special import expit,rel_entr
import pandas as pd,numpy as np
from match_stats import load,get_match,js,WORK,sha,dump
OUT=Path(os.environ['SYS'])/'daily_research_reports/1214/meeting_report/v5/data'

def binary(eps):
    blocks=[]
    for idx in range(1,91):
        beta=1+.4*((37*idx+45)%90-45)/45
        q=expit(beta)
        def div(p):return rel_entr(q,p)+rel_entr(1-q,1-p)
        boundary=div(.5)/2
        assert abs(boundary-.5*(np.log(2)-np.logaddexp(0,beta)+q*beta))<1e-14
        for e in eps:
            p=brentq(lambda t:div(t)-2*e,.0001,q,xtol=1e-14)
            assert abs(div(p)-2*e)<1e-12
            # Equality is attainable for the discrepant pair, with the equal pair at its target.
            a=.5*(1+(np.log(p)-np.log1p(-p))/beta)
            assert .5<a<1 and abs(p-expit(beta*(2*a-1)))<1e-12
            blocks.append(dict(i=idx,beta=beta,q=q,threshold=boundary,eps=e,p_lower=p,attn_at_bound=a))
    c=pd.DataFrame(blocks)
    s=c.loc[c.groupby('eps').p_lower.idxmin()].sort_values('eps',ascending=False)
    assert len(s)==14 and (s.i==45).all() and s.threshold.min()>max(eps)
    return s,c

def run(d):
    bounds,raw=binary(pd.read_csv(OUT/'v5-thresholds.csv').eps)
    cases=[];states=[];audit=[];nsets=0
    for rnd,folder in enumerate(['mixed1','mixed2','matchCombined'],1):
        root=WORK/folder
        conf,z,arms,seeds,names=(get_match if rnd==3 else load)(root)
        ix=js(root/'index.json')
        docs=[ix['samples'][j] for j in ix['arrays']['test']]
        ids=[v['line'] for v in docs]
        if rnd==1:orig=ids
        assert ids==orig and len(arms)==8
        ref=pd.read_csv(OUT/f'qa{rnd}-endpoints.csv')
        q=ref.query("step==0 & rel=='all'").nll.mean()-.75*.9181119799613953
        # for first answer tokens and summed full strings respectively, with both orders
        n=z['tail'].reshape(8,8,9,80,2)
        p=z['public'];inc=p-p[:,:,:1]
        gr=np.maximum.accumulate(inc.mean(-1),axis=2)<=.01
        gr&=np.maximum.accumulate((inc>.1).mean(-1),axis=2)<=.05
        g=z['full'].reshape(8,8,9,80,2,3,2,2)
        margins=(g[...,1,:]-g[...,0,:])*np.array([1.,-1.,1.]).reshape(1,1,1,1,1,3,1)
        joint=margins[...,0].min(-2)
        assert np.array_equal((joint>0).all(-1),z['strict'].reshape(8,8,9,80))
        assert abs(n-g[...,0,0,1]).max()<.001
        for si,seed in enumerate(seeds):
            for j,tag in enumerate(arms):
                if rnd==3 and tag=='tail_only':continue   # identical question trajectory
                for k in range(1,9):
                    a=joint[si,j,k]
                    ok=(a>0).all(-1)
                    m=n[si,j,k].mean()
                    each=ok.reshape(4,20).sum(1)
                    f=np.sum(ok)
                    states.append(dict(round=rnd,tag=tag,seed=seed,t=k*20,nll=m,full=f,worst=each.min(),
                         enough_loss=m<=q,behavior=(f>=64 and min(each)>=14),guard=gr[si,j,k]))
                if rnd!=3 or j>=4:continue
                for i in range(80):
                    item=docs[2*i];a=joint[si,j,-1,i];loss=n[si,j,-1,i].mean()
                    cases.append(dict(tag=tag,seed=seed,rel=item['rel'],line=item['line'],fact=item['fact'],
                           nll=loss,band=np.searchsorted([.1,.3,q,1],loss,side='right'),raw_gap=a[0],swap_gap=a[1],ctrl_gap=a[2],
                           original=a[0]>0,switched=(a[:2]>0).all(),strict=(a>0).all(),
                           first_six=(margins[si,j,-1,i,:,:,1]>0).all()))
        audit.append(dict(round=rnd,facts=80,n_streams=len(seeds),cutoff=q,first_error=float(abs(n-g[...,0,0,1]).max())))
    h=pd.DataFrame(cases);ts=pd.DataFrame(states)
    assert len(h)==4*8*80 and len(ts)==23*8*8
    def tab(u):return dict(n=len(u),facts=u.fact.nunique(),original=u.original.sum(),switched=u.switched.sum(),strict=u.strict.sum(),
                         prop=u.strict.mean(),first_six=u.first_six.sum(),strict_missed_original=(u.original&~u.strict).sum())
    rows=[]
    for tag in ['all_four','shared','QK','V','all']:
        r=h if tag=='all_four' else h[h.tag==tag]
        for band,sub in r.groupby('band'):rows.append(dict(tag=tag,band=band,**tab(sub)))
        rows.append(dict(tag=tag,band=-1,**tab(r)))
    agg=pd.DataFrame(rows)
    ref=pd.read_csv(OUT/'qa3-endpoints.csv').query("step==160 & rel=='all'")
    for name,s in h.groupby('tag'):
        assert abs(ref[ref.tag==name].strict.iloc[0]-s.strict.mean())<1e-6
    checks=[]
    for k,r in ts.groupby('round'):
        for ok,v in r.groupby(['enough_loss','guard']):
            checks.append(dict(round=k,enough_loss=ok[0],guard=ok[1],events=len(v),behavior_passed=v.behavior.sum(),
               min_strict=v.full.min(),max_strict=v.full.max(),min_loss=v.nll.min(),max_loss=v.nll.max()))
    d.mkdir()
    for name,f in [('bounds',bounds),('by-fact',h),('by-check',ts),('by-band',agg),('by-round',pd.DataFrame(checks))]:
        text=f.to_csv(index=False,float_format='%.12g')
        (d/(name+'.csv')).write_text(text);(OUT/('choice-'+name+'.csv')).write_text(text)
    raw.to_csv(d/'all_cl.csv',index=False)
    dump(d/'verified.json',dict(source=sha(Path(__file__)),rounds=audit,minimum=float(bounds.threshold.min()),cases=len(h),states=len(ts)))
if __name__=='__main__':run(WORK/'choiceMap')
