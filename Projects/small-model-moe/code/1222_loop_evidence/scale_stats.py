"""Group averaging of the 720 six-player orders. Sum of contributions equals full previous-vs-current change."""
from analysis16 import *
from math import comb
def run(path):
    case,tag=path.stem.split('_scale_')
    with np.load(path) as f:z={k:x.astype(float) for k,x in f.items()}
    assert all(np.isfinite(x).all() for x in z.values())
    n,m=z['target'].shape
    t=Table(case,tag,n,n*m)
    add=t.add
    c='RHBGPW'
    a=z['A']
    for key in ['skip8','skip9','both']:add(key,z[key]-a)
    add('both_interact',z['both']-z['8reuse']-z['9reuse']+a)
    val={}
    for j in ['8','9']:
        def L(p):return z[j+(''.join(k for k in c if k in p) or 'z')]
        ksum={}
        for k in c:
            v=0.
            others=c.replace(k,'')
            for x in range(32):
                sub=''.join(ch for i,ch in enumerate(others) if (x>>i)&1)
                v=v+(L(sub)-L(sub+k))/(6*comb(5,len(sub)))
            ksum[k]=v
        assert abs(sum(ksum.values())-L('')+L(c)).max()<1e-7
        vals=ksum.copy()
        vals.update(all=L('')-L(c),inside=ksum['G']+ksum['P']+ksum['W'],pair=ksum['W'],coarse=ksum['H']+ksum['B'],late=L('RHB')-L(c),
                    latePair=L('RHBGP')-L(c),early=L('')-L('GPW'),
                    within8=L('RHBG')-L(c),onlyRecent=L('HBGPW')-L(c),outside=L('R')-L(c))
        vals['innerVsCoarse']=vals['inside']-vals['coarse']
        for k in ['full','reuse','reuseV0','reuseF','avg2','avg8','avg32','avgF2','avgF8','avgF32','use7']:
            if j+k in z:vals[k]=z[j+k]-a
        for k,v in vals.items():add(j+'_'+k,v)
        val[j]=vals
    for k in val['8']:add('diff_'+k,val['9'][k]-val['8'][k])
    rs=t.finish();dump(path.stem+'.csv',rs)
    print(path.stem,' '.join(e['metric']+' %.5f'%e['est'] for e in rs if e['metric'] in ['8_all','9_all','8_inside','9_inside','8_R','9_R','8_W','9_W','8_late','9_late','skip8','skip9','both']))
if __name__=='__main__':
    for path in sorted(out.glob('*_scale_*.npz')):run(path)

