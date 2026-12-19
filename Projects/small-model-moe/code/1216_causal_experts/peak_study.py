"""Independent DEV scan to compare concentration-conditioned operating points."""
import sys
from util import *
from calibrate import shift,stats,masks,load_stats

def trial(stage,seed,arms):
    src=ROOT/'remote'/stage/'results/train'
    ref=load_stats(src/f's{seed}_dense'/'dev.npz')
    result={}
    for arm in arms:
        cand=load_stats(src/f's{seed}_{arm}'/'dev.npz')
        m=masks(cand)
        n=len(cand['loss'])//2
        a=slice(0,n);b=slice(n,None)
        ceiling=stats(ref['loss'],m,a)['tail_new']-.005
        lp=np.log(cand['peak'][...,0].astype(np.float64).clip(min=1e-6))
        L=cand['loss'];g=cand['gate'][...,0].astype(np.float64);s=cand['post'][...,0].astype(np.float64)
        res={}
        for k,grid in (('constant',np.arange(0,-2.5001,-.05)),('peak',np.arange(0,1.5001,.05))):
            scan=[]
            for v in grid:
                bias=(v*lp[a] if k=='peak' else v)
                z=shift(L[a],g[a],s[a],bias)
                q=stats(z,m,a)
                scan.append(dict(value=v,scores=q,feasible=q['tail_new']<=ceiling))
            ok=[r for r in scan if r['feasible']]
            chosen=min(ok,key=lambda r:r['scores']['all']) if ok else scan[0]
            v=chosen['value']
            z=shift(L[b],g[b],s[b],v*lp[b] if k=='peak' else v)
            held=stats(z,{w:q[b] for w,q in m.items()},slice(None))
            res[k]=dict(candidate=chosen,held=held,scan=scan)
        result[arm]=res
        print(stage,arm,*[(k,round(t['candidate']['value'],2),t['candidate']['feasible'],
                           *[round(t['held'][s],4) for s in ('all','tail','tail_new')]) for k,t in res.items()],flush=True)
    out=ROOT/(stage+'_peak_study')
    out.mkdir()
    save(out/'result.json',result)
    shutil.copy(HERE/'peak_study.py',out/'peak_study.py')
    seal(out,dict(seed=seed,stage=stage))
if __name__=='__main__':trial(sys.argv[1],int(sys.argv[2]),sys.argv[3:])

