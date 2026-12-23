"""Matched structural recovery and held-out error statistics."""
from analysis16 import *
def stats(case,split):
    with np.load(out/f'{case}_struct_{split}.npz') as f:z={k:v.astype(float) for k,v in f.items()}
    y=z['target'];n=len(y)
    a=Table(case,split,n,y.size)
    a.add('native',z['native'])
    for k,v in z.items():
        if k.startswith(('loss_','KL_','top_','gate','coef','bad')):a.add(k,v)
        if k.startswith(('F_','V7_','V4_','R_')) and not k.endswith('ref'):
            a.add(k,v,z[k.split('_')[0]+'_ref'])
    if 'identitygap' in z:
        a.add('identity',z['identitygap'],z['F_ref'])
        a.add('fp32_fail',z['fp32_fail'])
        a.add('dependence',z['identitygap'],z['F_solve'])
    for name in ['block','joint','crossall','crosssimple','two','twoHalf','unit','wrong','b16','f16','oracle']:
        if 'loss_'+name in z:
            a.add('compare_'+name,z['loss_'+name]-z['loss_solve'])
    a.add('null_abs',abs(z['loss_truth']))
    a.add('solve_abs',abs(z['loss_solve']))
    a.add('solve_ceiling',z['loss_solve']-.001)
    rs=a.finish()
    dump(f'{case}_struct_{split}.csv',rs)
    diagnostics=[]
    for k,v in z.items():
        if k.startswith('sig'):
            for j in range(4):
                x=v[:,:,j]
                diagnostics.append(dict(case=case,split=split,name=k+'_'+str(j),obs=x.size,min=x.min(),p01=np.quantile(x,.01),med=np.median(x),p99=np.quantile(x,.99),max=x.max()))
        if k in ['erridentity','err64','min_beta','max_gain','fp32_fail','coef_abs','gate7err','gate4err','loss_solve','loss_truth','loss_b16','loss_f16']:
            diagnostics.append(dict(case=case,split=split,name=k,obs=v.size,min=v.min(),p01=np.quantile(v,.01),med=np.median(v),p99=np.quantile(v,.99),max=v.max()))
    dump(f'{case}_struct_diag_{split}.csv',diagnostics)
    print(case,split)
    for r in rs:
        if r['metric'] in ['loss_'+s for s in ['joint','block','crossall','solve','oracle','two','unit','b16','wrong','solve4','f16']]+['KL_solve','KL_b16','top_solve','F_solve','F_crossall','V7_solve','V7_b16','dependence']:
            print(r['metric'],*(f"{r[k]:.6g}" for k in ('est','lo','hi')))
if __name__=='__main__':
    for path in sorted(out.glob('*_struct_*.npz')):
        case,split=path.stem.split('_struct_')
        if split!='pilot':stats(case,split)
