"""Standalone, data-backed view of the frozen A8 causal intervention."""
import csv,json,shutil,sys
import numpy as np
from real_results import verify
from util import ROOT,HERE,sha,save
from pathlib import Path


def read(stage,name):
    a=[]
    with open(ROOT/stage/(name+'.csv')) as f:
        for row in csv.DictReader(f):
            for k,v in row.items():
                try:row[k]=float(v)
                except ValueError:pass
            a.append(row)
    return a


def package(out):
    out.mkdir(exist_ok=True,parents=True)
    proof={}
    for d in ['a8','a8examples','a8precision','a8prep_b32']:
        verify(ROOT/d)
        proof[d]=sha(ROOT/d/'manifest.json')
    scores=read('a8','scores')
    pairs=read('a8','pairs')
    examples=json.load(open(ROOT/'a8examples/examples.json'))
    labels=['recipient','donor','sae611','sae614','rot614','sae624','svd4','pca4','axis4','sae61full']
    for e in examples:
        i=e['row']
        gates={}
        for name in labels:
            with np.load(ROOT/'a8prep_b32'/(name+'.npz')) as v:
                idx=v['indices'][i]
                wt=v['weights'][i]
                tab=np.zeros((32,4),np.float64)
                np.put_along_axis(tab,idx,wt,-1)
                assert np.allclose(tab.sum(1),1.) and np.all((tab>0).sum(1)==2)
            rec=next(r for r in e['scores'] if r['key']==name)
            if gates:
                x=np.asarray(gates['recipient'])
                assert np.count_nonzero((tab*x)>0)==rec['overlap']
                np.testing.assert_allclose(np.square(tab-x).sum(),rec['gate_mse'],rtol=2.e-5,atol=1.e-6)
            gates[name]=tab.tolist()
        e['gates']=gates
    proof['weights']=json.load(open(ROOT/'a8prep_b32/manifest.json'))['checkpoint']
    store=dict(examples=examples,summary=[s for s in scores if s['group'] in ('all','first')],
             pairs=[s for s in pairs if s['group'] in ('all','first') and s['method'] in ('sae611','sae614','sae621','sae624') and s['vs'] in ('svd1','pca1','svd4','pca4')],
             numeric=read('a8precision','sensitivity'),sources=proof)
    save(out/'sae_repair.json',store)
    for stage,name in [('a8','pairs'),('a8','scores'),('a8precision','sensitivity'),('a8precision','errors')]:
        shutil.copy(ROOT/stage/(name+'.csv'),out/('sae_'+name+'.csv'))
    html=(HERE/'repair_template.html').read_text()
    assert html.count('%%DATA%%')==1
    html=html.replace('%%DATA%%',json.dumps(store,ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('<',r'\u003c'))
    (out/'sae_repair.html').write_text(html)
    print('wrote',out,'bytes',len(html.encode()),'SHA',sha(out/'sae_repair.html'))


if __name__=='__main__':package(Path(sys.argv[1]))

