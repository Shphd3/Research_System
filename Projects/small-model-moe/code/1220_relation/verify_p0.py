"""Independent checks on saved P0 results. Does not load either network."""
from pathlib import Path
import sys,json
import numpy as np
from collections import defaultdict
root=Path(sys.argv[1])
rows=[json.loads(line) for line in (root/'panel.jsonl').open()]
assert len(rows)==9216
codes={tuple(r[x] for x in ['g','style','k','ask','a','b','c']):r['id'] for r in rows}
assert len(codes)==len(rows)
indices=np.random.default_rng(122014).integers(0,96,(10000,96))
def check(record,x,gs):
    x=np.asarray(x, dtype=np.float64)
    assert record['den']==len(x)
    assert np.isclose(record['num'],np.sum(x),atol=1e-7,rtol=1e-8), (record['num'],np.sum(x),np.sum(x,dtype=float),x.dtype)
    y=np.bincount(gs,weights=x,minlength=96)/np.bincount(gs,minlength=96)
    lo,hi=np.percentile(y[indices].mean(axis=1),[2.5,97.5])
    np.testing.assert_allclose([lo,hi,np.mean(x)], [record[t] for t in ('lo95','hi95','mean')],atol=1e-9)
for arm in ('full','latest'):
    saved=json.loads((root/(arm+'.json')).read_text())
    data=np.load(root/(arm+'.npz'))
    ans=data['ans']
    assert np.array_equal(ans,[r['ans'] for r in rows])
    assert np.array_equal(data['id'],np.arange(len(rows)))
    v=data['logits'].astype(float)
    i=np.arange(len(rows))
    gap=v[i,ans]-v[i,1-ans]
    assert (data['nll']+1e-5>=np.logaddexp(0,-gap)).all()
    for style in [0,1]:
        for k in [1,2,3]:
            name=f'style{style}_k{k}'
            cell=saved['cells'][name]
            group=[key for key in codes if key[1:3]==(style,k)]
            idx=np.array([codes[t] for t in group])
            g=[t[0] for t in group]
            for key,x in [('accuracy',gap>0),('margin',gap),('tie_rate',gap==0),('nll',data['nll'])]:
                check(cell[key],x[idx],g)
            pairs=[]
            for pos,e in enumerate('abc',4):
                item=cell['edges'][e]
                a=[t for t in group if t[pos]==0]
                i=np.array([codes[t] for t in a])
                j=np.array([codes[t[:pos]+(1,)+t[pos+1:]] for t in a])
                assert len(i)==768
                assert np.all((ans[i]!=ans[j])==item['active'])
                assert all(rows[x]['text'].split('\n')[1]==rows[y]['text'].split('\n')[1] for x,y in zip(i,j))
                check(item['both_correct'],(gap[i]>0)&(gap[j]>0),[t[0] for t in a])
                pred=v[:,1]-v[:,0]
                check(item['flip_rate'],pred[i]*pred[j]<0,[t[0] for t in a])
                pairs.append(str(item['both_correct']['num']) if item['active'] else '-')
            print(arm,name,cell['accuracy']['num'],pairs,cell['passed'])
    print(arm,saved['depths'])
print('Verified full panel and all metrics including intervals')
