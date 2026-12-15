"""Sensitivity of the independent-coordinate surrogate when using position- and content-specific proxies."""
from analytic import *
import pandas as pd
def run(d):
    d.mkdir()
    L=pd.read_csv(WORK/'local_results/geometry.csv')
    A=pd.read_csv(WORK/'stats2/A.csv')
    X=pd.read_csv(WORK/'stats2/overlap.csv')
    cases=[]
    for ref in ['qa','copy']:
        F=L[L.model.str.startswith('a0')&(L.ref==ref)]
        S=A[A.model.str.startswith('a0')&(A.ref==ref)&(A.relation=='all')]
        a=S['mean'].mean()
        obs=F[F.measure=='local'].groupby('block').kappa.mean()
        cases.extend([('position_'+ref+'_A_old',orig,*obs[['Q','K','V']].tolist()),('position_'+ref+'_A_matched',a,*obs[['Q','K','V']].tolist())])
        f=X[X.model.str.startswith('a0')&(X.ref==ref)&(X.relation=='all')&(X.objective=='nll')&(X.block=='QKV')]
        for mode in ['mean_grad','event']:
            for r in ['2','4','8','16','32','64','span']:
                key=f[(f['mode']==mode)&(f['rank']==r)]
                assert len(key)==3
                cases.append((f'rank_{ref}_{mode}_{r}',a,*[key.kappa.mean()]*3))
    cases.extend([('isolate_Azero',0.,.65,.65,.65),('no_overlap_keep_A',orig,0.,0.,0.),('no_overlap_Azero',0.,0.,0.,0.)])
    dynamic(cases,d)
if __name__=='__main__':run(WORK/sys.argv[1])
