"""Complete the within-layer panel in protocol section 11, same five draws as B1."""
from meetdata import *
from geom21 import prior,calc,ov,withindif,get
def run():
    old=prior()
    ag=[];checks=[]
    for p,n in [('m32',32),('m24',16)]:
        for o in ['native','scramble']:
            data=dict(get(p+'_'+o))
            if o=='native':
                for l in [0,1,2,4,7]:
                    path=J.parent/'1223_k_overlap'/f'{p}_K{l}.npy'
                    val=np.load(path)[:,:,:20]
                    assert val.shape==(16*n,4,20,128)
                    if l:
                        dd=np.abs(val-data['K'+str(l)])
                        error=dd.max()
                        assert error<1.e-4,(path,error)
                    else:
                        error='';data['K0']=val.copy()
                    checks.append(dict(panel=p,layer=l,source=str(path),sha256=sha(path),peak=error))
            for rep in range(5):
                assignments=dict(old.assignments(n,20,1223090+rep))
                idx=assignments['subject'][:,::20]//20
                w=idx.reshape(16,-1,8)
                assert (w//n==np.arange(16)[:,None,None]).all()
                assert np.unique(idx).size==n*16
                for layer in ([0] if o=='native' else [])+[1,2,4,7]:
                    raw=data['K'+str(layer)][idx].transpose(0,2,1,3,4).reshape(len(idx),4,160,128)
                    v=calc(raw.astype('d'))
                    for k in ['raw','center']:
                        sig=withindif(v[k])
                        if layer==2:
                            ref=row('bag_within',panel=p,draw=rep,group='subject',form=k,order=o,kind='K')
                            for f in sig:assert abs(num(ref,f)-sig[f])<1.e-7
                        ag.append(dict(panel=p,order=o,layer=layer,form=k,draw=rep,bags=len(idx),**sig,
                                gap=sig['same']-sig['other'],vs_near=sig['same']-sig['inband'],
                                mean_energy=v['mean'].mean(),center8=v['eight'].mean()))
            print(p,o,flush=True)
    writecsv('bag_depth_runs.csv',ag);writecsv('depth_sources.csv',checks)
    tab=[]
    for p,o,l,k in sorted(set((r['panel'],r['order'],r['layer'],r['form']) for r in ag)):
        src=[r for r in ag if (r['panel'],r['order'],r['layer'],r['form'])==(p,o,l,k)]
        assert len(src)==5
        r=dict(panel=p,order=o,layer=l,form=k,bags=src[0]['bags'],draws=5)
        for key in ['same','other','inband','gap','vs_near','mean_energy','center8']:
            y=np.array([a[key] for a in src]);r.update({key:y.mean(),key+'_min':y.min(),key+'_max':y.max()})
        tab.append(r)
        if k=='raw':print(p,o,l,*np.round(100*arr(r,'same other gap vs_near'),2))
    writecsv('bag_depth.csv',tab)
if __name__=='__main__':run()
