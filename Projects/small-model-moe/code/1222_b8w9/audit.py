"""Second implementation. Read archived probabilities and reconstruct interventions and inference."""
import os, json, csv, hashlib
from pathlib import Path
import numpy as np
root=Path(os.environ['H17_OUT']); log=Path(os.environ['H17_LOG']); old=Path(os.environ['EV_OUT'])
scores={(q['case'],q['material'],q['metric']):q for q in csv.DictReader((log/'effects.csv').open())}
audit=[];check=[]
for p in sorted(root.glob('base-*.npz')):
    run,tag=p.stem.split('_',1)
    meta=json.loads(((root if tag=='fresh_0' else old)/(tag+'.json')).read_text())
    with np.load(p) as data: a={k:v.astype('float64') for k,v in data.items()}
    errs={}
    def same(k,x,y,tol=1e-5):
        error=abs(x-y).max()
        assert error<tol,(p.name,k,error)
        errs[k]=max(errs.get(k,0.),error)
    def cond(w):return w/w.sum(-1,keepdims=True)
    def ent(w):return -(w*np.log(w)).sum(-1)
    mrows=[]
    for i,r in enumerate(meta):
        if r['q']:continue
        j=r['t']; job=r['order']
        s=(97 if 'shift' in tag else 106)
        pos=np.arange(s,s+22)
        J,N=(pos[:11],pos[11:])[::1-2*job]
        T=J[2:10]
        orig=a['a8'][i];new=a['b8'][i]
        same('outside8',np.delete(orig,pos,axis=1),np.delete(new,pos,axis=1))
        def prop(w):return w[:,J].sum(1)/w[:,pos].sum(1)
        same('donor8',prop(new),prop(a['a8'][r['otheridx']]))
        same('mass8',orig[:,pos].sum(1),new[:,pos].sum(1))
        for sl in J,N:same('inner8',cond(orig[:,sl]),cond(new[:,sl]))
        for left,right,donor in [('c','b','a'),('d','a','b')]:
            actual=a[left+'9'][i];recipient=a[right+'9'][i]
            ideal=recipient.copy()
            w=cond(a[donor+'9'][i][:,T])
            ideal[:,T]=w*recipient[:,T].sum(1,keepdims=True)
            same('transplant9',actual,ideal)
            same('within9',cond(actual[:,T]),w)
            recw=cond(recipient[:,T]);ctrl=a['w'+left+'wrong'][i]
            same('wrong_tv',np.abs(recw-ctrl).sum(1),np.abs(recw-w).sum(1))
            heat=a['w'+left+'heat'][i]
            same('heat',ent(heat),ent(w),1e-4)
            assert (np.diff(np.take_along_axis(heat,recw.argsort(axis=1),axis=1),axis=1)>=-1e-6).all()
        def W(k,y):return cond(a[k+'9'][y][:,T])
        alt=r['phraseidx']
        reference=W('a',alt)-W('a',meta[alt]['otheridx'])
        unit=reference/np.maximum(np.sqrt((reference**2).sum(1,keepdims=True)),1e-30)
        def proj(k):return np.einsum('hi,hi->',unit,W('a',i)-W(k,i))/8
        def margin(name):return a[name][i,j]-a[name][i,1-j]
        A,B,C,D=(margin(k) for k in 'ABCD')
        def pp(k):return a[k][i,4+j]
        mrows.append(dict(share_shift=np.mean(prop(orig)-prop(new)),align_coarse=proj('b'),aligned_vs_syn=proj('b')-proj('s'),
           tv_coarse=np.abs(W('a',i)-W('b',i)).sum()/16,total=A-B,repair=C-B,damage=A-D,
           repair_vs_heat=C-margin('Cheat'),damage_vs_heat=margin('Dheat')-D,
           repair_vs_wrong=C-margin('Cwrong'),damage_vs_wrong=margin('Dwrong')-D,
           gain_nll_total=pp('A')-pp('B'),gain_nll_repair=pp('C')-pp('B'),gain_nll_damage=pp('A')-pp('D'),
           m_A=A,acc_A=A>0,both_A=(A>0 and a['A'][r['cf'],1-j]>a['A'][r['cf'],j])))
    ids=np.random.default_rng(122217).integers(0,24,(10000,24))
    for name in mrows[0]:
        val=np.array([r[name] for r in mrows],float).reshape(24,16).mean(1)
        bounds=np.quantile(val[ids].mean(1),[.025,.975])
        prior=scores[(run,tag,name)]
        d=max(abs(v-float(prior[k])) for v,k in zip([val.mean(),*bounds],['est','lo','hi']))
        assert d<1.e-6,d
        audit.append(dict(case=run,tag=tag,metric=name,mean=val.mean(),lo=bounds[0],hi=bounds[1],max_difference=d))
    check.append(dict(case=run,tag=tag,**errs))
    print(run,tag,'384/384 interventions verified',max(errs.values()))
for name,rs in [('audit.csv',audit),('invariants.csv',check)]:
    with (log/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rs[0]);w.writeheader();w.writerows(rs)
print('checked',len(audit),'max statistic difference',max(r['max_difference'] for r in audit))
