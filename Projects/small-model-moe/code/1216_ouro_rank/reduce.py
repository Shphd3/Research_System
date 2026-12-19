"""R4-compatible point rule. Paired document bootstrap, separate replication panel."""
from inputs import ROOT, RANKS, sha
from rankstats import summarize
import numpy as np, pathlib, json, csv, sys

def table(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def aggregate(folder):
    done=json.loads((folder/'done.json').read_text())
    assert done['restored'] and done['sha']==sha(folder/'curves.jsonl')
    data=[json.loads(l) for l in (folder/'curves.jsonl').read_text().splitlines()]
    assert len(data)==416
    by={(r['panel'],r['layer'],r['loop'],r['block']):r['delta'] for r in data}
    assert set(by)=={(p,i,t,b) for i in range(25) for p in ('AB' if i==0 else 'A') for t in range(1,5) for b in 'QKVO'}
    bases={p:json.loads((folder/f'base_{p}.json').read_text()) for p in 'AB'}
    assert all(max(r['checks'].values())==0 for r in bases.values())
    curves=[]
    rows=[]
    intervals=[]
    for (p,i,t,b),a in sorted(by.items()):
        a=np.array(a)
        assert a.shape==(len(RANKS),16) and np.isfinite(a).all() and not a[-1].any()
        meta=dict(panel=p,layer=i,loop=t,block=b)
        for j,k in enumerate(RANKS):
            curves.append(dict(**meta,rank=k,delta=a[j].mean(),se=a[j].std(ddof=1)/4))
        for tol in (.005,.01,.02):
            s=summarize(RANKS,a,tol=tol)
            k=s['stable']
            # Independent R4 implementation, including unchanged original.
            ref=RANKS[int(np.max(np.where(a.mean(1)>tol,np.arange(len(a))+1,0)))]
            assert k==ref
            idx=RANKS.index(k)
            rows.append(dict(**meta,tolerance=tol,stable=k,smallest=s['minimum'],
                             lower_tested=RANKS[idx-1] if idx else None,
                             lower_delta=s['means'][idx-1] if idx else None,delta=s['means'][idx],
                             lo=s['ci'][0],hi=s['ci'][1],reversals=s['reversals']))
    kv=json.loads((folder/'kv.json').read_text())
    spectra=json.loads((folder/'weights.json').read_text())
    assert len({(r['loop'],r['layer'],r['block']) for r in kv})==192
    assert len({(r['layer'],r['block']) for r in spectra})==96
    for p in 'AB':
        for t in range(1,5):
            # Same retained rank shared by the two interventions at a matched fraction.
            # Positive delta means V lost more quality than K.
            for rank in [512,1024,1536,1920]:
                k=RANKS.index(rank)
                contrast=np.array(by[p,0,t,'V'])[k]-np.array(by[p,0,t,'K'])[k]
                ids=np.random.default_rng(1216).integers(0,16,(2000,16))
                lo,hi=np.quantile(contrast[ids].mean(1),[.025,.975])
                intervals.append(dict(panel=p,loop=t,rank=rank,mean=contrast.mean(),lo=lo,hi=hi))
    return dict(baseline={p:np.mean(x['baseline']) for p,x in bases.items()},rows=rows,curves=curves,
                kv=kv,weights=spectra,contrasts=intervals)

def main(folder):
    data=aggregate(folder)
    for key in ['rows','curves','kv','weights','contrasts']:
        table(folder/(key+'.csv'),data[key])
    (folder/'tables.json').write_text(json.dumps(data,allow_nan=False))
    print('baseline',data['baseline'])
    for p in 'AB':
        for b in 'QKVO':
            r=[x for x in data['rows'] if x['panel']==p and x['block']==b and x['tolerance']==.01 and not x['layer']]
            print(p,b,[(x['stable'],x['lo'],x['hi']) for x in r])
    for b in 'KV':
        print(b,'mean effective rank by loop',[round(np.mean([x['erank'] for x in data['kv'] if x['block']==b and x['loop']==t]),1) for t in range(1,5)])
if __name__=='__main__':main(ROOT/sys.argv[1])
