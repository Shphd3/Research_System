"""Build an offline explorable record from both A9 phases. No further model calls."""
from pathlib import Path
import json
import sys

import numpy as np

from util import ROOT,HERE,sha,save
from real_results import verify

MODES=['raw','same','other','pooled','amplified']


def prepare(w):
    path=ROOT/('corpus_alias_nested'+str(w))
    verify(path)
    vocab=json.load(open(path/'vocab.json'))
    truth=json.load(open(path/'truth.json'))
    groups=np.array(truth['groups'])
    docs=np.load(path/'dev.npy')
    old=dict(np.load(ROOT/'a9first'/f's41.0_{w}.npz'))
    new=dict(np.load(ROOT/'a9second'/f's42.4_{w}.npz'))
    lines=np.flatnonzero(new['task']==2)
    assert len(lines)==768 and np.all(lines[::2]+1==lines[1::2])
    assert all(np.array_equal(old[k],new[k]) for k in ['row','task','answer','alternative'])
    lookup={k:(int(groups[i,0]),int(groups[i^1,0])) for i,g in enumerate(groups) for k in g[1:]}
    records=[]
    for j in lines:
        idx=int(new['row'][j])
        x=docs[idx,:34];token=x[31]
        own,sib=lookup[token]
        read=dict(row=idx,x=x[1:].tolist(),own=own,sib=sib,y=int(new['answer'][j]),alt=int(new['alternative'][j]))
        assert read['y']==docs[idx,34]!=read['alt'] and read['y'] not in x and read['alt'] not in x
        vals=[]
        for data in [old,new]:
            gate=np.array([data[k][j] for k in ['q','own','sib']])
            assert np.max(np.abs(gate.sum(-1)-1))<1.e-5
            vals.append(dict(c=float(data['c'][j]),q=gate.tolist(),
                pred=[int(data[k][j]) for k in MODES],margin=[float(data['margin_'+k][j]) for k in MODES]))
        read['models']=vals
        records.append(read)
    stats=[]
    for stage,data in enumerate((old,new)):
        stats.append([])
        def pairs(v,y):return int((v[lines]==y[lines]).reshape(-1,2).all(1).sum())
        for k in MODES:
            stats[-1].append([pairs(data[k],data['answer']),pairs(data[k],data['alternative'])])
        if stage==1:
            assert stats[-1][0][0]==stats[-1][1][0]==stats[-1][2][1]==384
    return dict(records=records,stats=stats,vocab=vocab,groups=groups.tolist(),
                train_known=[v for p in truth['donor_splits']['train_tail'] for v in truth['tools'][2*p:2*p+2]])


def main(out):
    for t in ['a9first','a9second']:verify(ROOT/t)
    data={str(w):prepare(w) for w in [101,102]}
    data['evidence']={k:sha(ROOT/k/'manifest.json')for k in ['a9first','a9second']}
    out=Path(out)
    assert out.is_dir()
    text=json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':'))
    (out/'nested_cases.json').write_text(text+'\n')
    base=(HERE/'nested_template.html').read_text()
    assert base.count('RAW_PAYLOAD')==1
    (out/'nested.html').write_text(base.replace('RAW_PAYLOAD',text.replace('<',r'\u003c')))
    print('generated',len(text),'bytes',data['101']['stats'],data['102']['stats'])


if __name__=='__main__':main(sys.argv[1])

