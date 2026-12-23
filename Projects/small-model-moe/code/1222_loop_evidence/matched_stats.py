from analysis16 import *
def run(path):
    case,tag=path.stem.split('_matched_')
    with np.load(path) as f:z={k:x.astype(float) for k,x in f.items()}
    assert all(np.isfinite(x).all() for x in z.values())
    n,m=z['target'].shape;t=Table(case,tag,n,n*m)
    for area in ['all','block','recent','near','far']:
        for r in ['8','9']:
            key=r+area
            a,b,c=[z['ce'+key+k] for k in ['7','8','9']]
            p,q=[z['ce'+key+'eq'+k] for k in ['1','2']]
            t.add(key+'78',a-b)
            t.add(key+'89',b-c)
            t.add(key+'eq78',a-p)
            t.add(key+'eq89',a-q)
            t.add(key+'both',a-c)
            t.add(key+'change',b-c-a+b)
            t.add(key+'eqchange',p-q)
            for i in ('1','2'):t.add(key+'amp'+i,z['amp'+key+i])
        t.add(area+'self',z['ce9'+area+'8']-z['ce9'+area+'9']-z['ce8'+area+'7']+z['ce8'+area+'8'])
        t.add(area+'rec',z['ce9'+area+'7']-z['ce9'+area+'9']-z['ce8'+area+'7']+z['ce8'+area+'9'])
    t.add('gap_near_far',(z['ce9far8']-z['ce9far9']-z['ce8far7']+z['ce8far8'])-(z['ce9near8']-z['ce9near9']-z['ce8near7']+z['ce8near8']))
    rs=t.finish();dump(path.stem+'.csv',rs)
    print(path.stem,' '.join(x['metric']+' %.6f [%.6f,%.6f]'%(x['est'],x['lo'],x['hi']) for x in rs if x['metric'] in ['nearself','farself','blockself','recentself','gap_near_far']))
if __name__=='__main__':
    for p in sorted(out.glob('*_matched_*.npz')):run(p)

