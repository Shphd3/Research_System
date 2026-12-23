"""Second numerical check of the two grouping comparisons, no dependency on the geometry runner."""
import csv,os
from pathlib import Path
import numpy as np
G=Path(os.environ['SG']);J=Path(os.environ['SJ'])
def read(n):return list(csv.DictReader((G/(n+'.csv')).open()))
def check_k():
    wd=read('bag_within');cd=read('bag_draws');qa=[]
    for panel,n in [('m32',32),('m24',16)]:
        z=np.load(J/f'bag_base_061036_{panel}_native.npz')
        for rep in range(5):
            rng=np.random.default_rng(1223090+rep)
            rows=np.stack([rng.permutation(n)+n*i for i in range(16)])
            baskets=[rng.permutation(r)for r in rows.reshape(4,-1)]
            mixed=np.concatenate([r.reshape(-1,2)for r in baskets],axis=1)
            for kind,ii in [('subject',rows.reshape(-1,8)),('mixed',mixed)]:
                assert np.array_equal(np.sort(ii.flatten()),np.arange(16*n))
                def project(t):
                    x=z['K'+str(t)][ii].swapaxes(1,2).reshape(len(ii),4,160,128).astype(np.float64)
                    _,_,v=np.linalg.svd(x,full_matrices=False)
                    a=v[:,:,:8]
                    return (a.swapaxes(-1,-2)@a).reshape(len(ii),-1)
                p1=project(1);p2=project(2)
                obs=(p1*p2).sum()/len(ii)/32
                pick=lambda r:(r['panel'],r['order'],int(r['draw']),r['kind'],r['form'],r['group'])==(panel,'native',rep,'K','raw',kind)
                want,=[r for r in cd if pick(r)]
                by=float(want['overlap'])
                qa.append(dict(panel=panel,draw=rep,quantity='cross_'+kind,expected=by,trace=obs,abs_error=abs(obs-by)))
                if kind=='mixed':continue
                w,=[r for r in wd if pick(r)]
                a=p2.reshape(16,n//8,-1)
                # Projector inner product = sum of squared cosines. The same paired half-turn is used across subjects.
                m=sum(a[:,j]@a[:,(j+n//16)%(n//8)].T for j in range(n//8))/(32*(n//8))
                subjects=np.arange(16)//4
                for label,v in [('same',np.trace(m)/16),('other',m[subjects[:,None]!=subjects].mean())]:
                    by=float(w[label]);qa.append(dict(panel=panel,draw=rep,quantity=label,expected=by,trace=v,abs_error=abs(v-by)))
            print(panel,rep,'deviation',max(r['abs_error']for r in qa),flush=True)
    assert len(qa)==40 and max(r['abs_error']for r in qa)<1.e-8
    with (G/'bag_check.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=qa[0].keys());w.writeheader();w.writerows(qa)
if __name__=='__main__':check_k()
