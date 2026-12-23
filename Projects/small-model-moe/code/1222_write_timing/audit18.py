"""Read-only check of article inclusion, arithmetic and table correspondence."""
from evaluate import O,L,arms
import csv,hashlib,numpy as np,math,json
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(name):return list(csv.DictReader(open(L/(name+'.csv'))))
docs=read('articles');eff=read('effects');arm=read('arms');idx=read('index')
assert len(idx)==len({r['prefix'] for r in idx})==1544
for panel in read('panels'):
    tag=panel['split']
    p=O/(tag+'.npz')
    assert panel['sha256']==digest(p)
    xs=np.load(p)['ids']
    assert [r['prefix'] for r in idx if r['split']==tag]==[hashlib.sha256(x[:128].astype('<i4').tobytes()).hexdigest() for x in xs]
    if tag=='pilot':continue
    for step in ['15259','30518']:
        def subset(records):return [r for r in records if (r['panel'],r['step'])==(tag,step)]
        d=dict(np.load(O/f'{step}_{tag}.npz'))
        x=subset(docs)
        assert np.array_equal(d['target'],xs[:,-32:])
        for a in subset(arm):
            key=a['arm'];A=d['top_A'];t=d['target'];f=d['top_'+key]
            v=d[key].astype(float)
            assert np.allclose(v.mean(axis=1),[float(q[key]) for q in x],rtol=0,atol=1e-11)
            assert abs(v.mean()-float(a['mean']))<1e-12
            assert int(a['correct'])==int(np.sum(f==t))
            assert int(a['broken'])==int(np.sum((f!=t)&(A==t)))
            assert int(a['fixed'])==int(np.sum((f==t)&(A!=t)))
        for a in subset(eff):
            if a['metric']=='recovery':
                v=(d['B'].astype(float)-d['D']).sum()/(d['B'].astype(float)-d['A']).sum()
            else:
                u,w=a['metric'].split('-');v=(d[u].astype(float)-d[w]).mean()
            assert abs(float(a['mean'])-v)<1e-11
            assert float(a['lo'])<v<float(a['hi'])
        print(tag,step,len(x),len(subset(eff)),len(subset(arm)), 'passed')
tests=[float(x.split()[-1]) for x in open(O/'run02.log') if x.startswith('full reference')]
checks=[float(x.split()[3]) for x in open(O/'verify01.log') if 'mae' in x]
assert len(tests)==48 and len(checks)==12 and max(tests+checks)<.0001
print('full vs suffix',len(tests),max(tests),'reconstructed writer',len(checks),max(checks))
