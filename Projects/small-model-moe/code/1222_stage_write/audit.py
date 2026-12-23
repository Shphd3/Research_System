"""Independent order, geometry, inference shape and bootstrap checks. Does not run the model."""
import numpy as np,os,csv
from pathlib import Path
O=Path(os.environ['SW_OUT']);L=Path(os.environ['SW_LOG'])
table=lambda name:list(csv.DictReader(open(L/(name+'.csv'))))
effects=table('effects');idx=table('index')
assert len(set(i['prefix'] for i in idx if i['source']!='mmlu'))==sum(i['source']!='mmlu' for i in idx)
assert len(set(i['row'] for i in idx if i['source']=='mmlu'))==768
for panel,N,T,Q in [('pilot',8,128,32),('main',384,128,32),('hold',256,128,32),('long',128,512,32),('m32',512,32,8),('m24',256,24,8)]:
    ids=np.load(O/f'{panel}.npz')
    assert list(ids['row'])==[int(i['row']) for i in idx if i['panel']==panel]
    a=ids['ids']
    z=dict(np.load(O/f'{panel}_raw.npz'))
    assert a.shape==(N,T+(Q==32)) and np.array_equal(a[:,-Q:],z['y'])
    assert np.array_equal(z['n_seg7_KF'],z['n_drop7_KF'])
    assert all(np.isfinite(v).all() for v in z.values())
    assert all(v.shape==(N,Q) for key,v in z.items() if key.startswith(('n_','kl_','top')))
    keys=[k[2:] for k in z if k.startswith('n_')]
    if panel!='pilot':
        assert len(keys)==len([x for x in effects if x['panel']==panel])
        for key in keys:
            d=(z['n_'+key].astype('f8')-z['ref']).mean(1)
            row=next(i for i in effects if i['panel']==panel and i['arm']==key)
            assert abs(d.mean()-float(row['delta']))<1e-10
            if key.startswith('drop'):
                loc=np.random.default_rng(122219).integers(N,size=(5000,N))
                ci=np.quantile(d[loc].mean(1),[.025,.975])
                assert np.allclose(ci,[float(row[v]) for v in ('lo','hi')],rtol=0,atol=1e-10)
                assert ci[0]>.001
    if panel!='long':
        files=sorted(O.glob(panel+'_proj*.npz'),key=lambda a:int(a.stem.split('proj')[-1]))
        total=0
        for file in files:
            with np.load(file) as part:
                assert int(file.stem.split('proj')[1])==total
                mat=part['basis_K7'];assert mat.shape[1:]==(4,T,128)
                total+=len(mat)
        assert total==N
        with np.load(files[0]) as part:
            def basis(k):return np.linalg.svd(part['basis_K'+str(k)][:3].astype(float),full_matrices=False)[2][...,:8,:]
            r=basis(7)@basis(9).swapaxes(-1,-2)
            diff=np.max(abs((r*r).sum((-1,-2))/8-np.load(O/f'{panel}_geo.npz')['anchorK9'][:3]))
            assert diff<1e-7
    print(panel,N,T,Q,len(keys),'passed')
for panel in ['main','hold']:
    for tag in ('raw','trim'):
        a=[i for i in table('age') if i['panel']==panel and i['prep']==tag and i['layer']=='4-7']
        assert len(a)==3 and min(float(i['lo']) for i in a)>0
    for key in ('K7','K9star'):
        a=[i for i in table('align') if i['panel']==panel and i['key']==key and i['comparison']=='fixV0-fixF' and i['metric']=='nll']
        assert len(a)==2 and min(float(i['lo']) for i in a)>0
print('age and alignment contrasts passed')
print('H18 separate, H19 raw data verified')
