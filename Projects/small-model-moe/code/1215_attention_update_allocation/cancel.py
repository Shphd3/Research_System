"""Exact per-question cancellation test and source-stratified variance identity on archived X factors."""
import numpy as np,pandas as pd,itertools
from read_real import ROOT,DEFS,read
from bridge import save
base=ROOT/'transfer-r3'
def decomposition(x,types):
    cols=[]
    for c in np.unique(types):
        v=x[:,types==c,:].astype(float)
        a,p,d=(v-v.mean(1,keepdims=True)).transpose(2,0,1)
        assert np.allclose(p,a/4+d,atol=4.e-4,rtol=1.e-4)
        cols.append(np.stack([a*a,p*p,a*a/16,d*d,a*d/2],2).mean(1))
    return sum(cols)/16
def measure():
    rows=[];detail=[];sens=[]
    for b in 'qkvo':
        data=read(base/f'questions_{b}.json')
        t=np.array([i['stratum']for i in data['high'][::2]])
        for k in DEFS:
            z=np.load(base/(b+'_'+k+'.npz'))
            self=z['write_write'][np.eye(80,dtype=bool)].astype(float)
            a,p,c=self.T
            hits=(p>a*(1+1.e-4))
            overlap=p/a
            ratio=p.mean()/a.mean()
            assert np.max(np.abs(c+a/4-p))/np.max(np.abs(p))<1.e-4
            for j,w in enumerate(data['write']):
                detail.append(dict(block=b,definition=k,question=j,group=w['group'],fact=w['fact'],stratum=w['stratum'],
                       A=a[j],P=p[j],C=c[j],ratio=overlap[j],increased=int(hits[j])))
            g=z['alt_high'].reshape(80,96,2,3).astype(float).mean(2)
            vari=decomposition(g,t)
            A,E,fromA,fromC,cov=vari.mean(0)
            assert abs(E-fromA-fromC-cov)/E<.0001
            # Leave out a paired source group or a paired receiver, keeping one source group per relation.
            drop=[]
            for j in range(96):
                ii=np.arange(96)!=j
                a1,a2=decomposition(g[:,ii],t[ii]).mean(0)[:2]
                drop.append((a2/a1)**.5)
            leave=[]
            for j in range(40):
                a1,a2=vari[np.arange(80)//2!=j].mean(0)[:2]
                leave.append((a2/a1)**.5)
            for i,w in enumerate(data['high'][::2]):
                sens.append(dict(block=b,definition=k,group=w['group'],type=w['stratum'],omit_ratio=drop[i]))
            rows.append(dict(block=b,definition=k,Q=80,increased=int(hits.sum()),groups=int(hits.reshape(40,2).any(1).sum()),
                  shared=a.mean(),expert=p.mean(),ratio=ratio,self_median=np.median(overlap),maximum=overlap.max(),shared_var=A,
                  expert_var=E,mean_term=fromA,center_term=fromC,cross_term=cov,
                  noise_ratio=(E/A)**.5,omit_min=min(drop),omit_max=max(drop),target_min=min(leave),target_max=max(leave)))
    frame=pd.DataFrame(rows)
    save(frame,'cancellation')
    save(pd.DataFrame(detail),'cancellation_examples')
    save(pd.DataFrame(sens),'cancellation_sensitivity')
    print(frame[(frame.block=='k')|(frame.definition=='F')].round(5).to_string(index=False))
if __name__=='__main__':measure()
