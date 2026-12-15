"""Re-tabulate archived scores by the part of the question that changes. No model calls."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

EXPLICIT = ('name', 'use')
KINDS = {'person': 2, 'item': 1}
FIELDS = ('two_positions', 'two_colors', 'all_positions', 'all_colors', 'open')
SEED = 12132026

def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()

def table(f, records):
    with f.open('w', newline='') as s:
        w = csv.DictWriter(s, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)

def main(archive, out):
    out.mkdir(exist_ok=False, parents=True)
    prior = {line[66:]:line[:64] for line in (archive/'SHA256SUMS').read_text().splitlines()}
    checks = {}
    for fn in ['inputs/stories.jsonl', 'full/stories.npz', 'analysis/paired_read.json', 'analysis/answers.csv']:
        checks[fn] = sha(archive/fn)
        assert checks[fn] == prior[fn]
    rows = [json.loads(line) for line in (archive/'inputs/stories.jsonl').read_text().splitlines()]
    idx = {(r['family'],r['style'],r['flip'],r['query']): i for i,r in enumerate(rows) if r['family']>=0}
    assert len(idx) == 4096
    z = np.load(archive/'full/stories.npz')
    attn = z['qk'][:,19,4,:]
    logits = z['logits']
    tops = z['top']
    def correct(i, j):
        r, s = rows[i], rows[j]
        pos, alt = r['query'], s['query']
        target, other = r['answer'], s['answer']
        assert (pos != alt and target != other and r['cids']==s['cids'])
        assert r['ids'][:r['question']]==s['ids'][:s['question']] and r['positions']==s['positions']
        assert r['ids'][r['positions'][pos]]==r['cids'][target]
        return (attn[i,pos] > attn[i,alt], logits[i,target] > logits[i,other],
                attn[i,pos] > np.delete(attn[i],pos).max(),
                logits[i,target] > np.delete(logits[i],target).max(),
                tops[i]==r['cids'][target])
    groups = {}
    records = []
    matched = np.ones(128,dtype=bool)
    for kind,bit in KINDS.items():
        for style in EXPLICIT:
            pairs = []
            for f in range(128):
                for flip in range(4):
                    for q in range(4):
                        if q & bit: continue
                        i,j = idx[f,style,flip,q],idx[f,style,flip,q^bit]
                        m,n = len(rows[i]['ids']),len(rows[j]['ids'])
                        matched[f] &= m==n
                        hits=np.logical_and(correct(i,j),correct(j,i)).astype(int)
                        pairs.append(hits)
                        records.append(dict(family=f,swap=kind,style=style,flip=flip,first=i,second=j,
                            tokens_a=m,tokens_b=n,**dict(zip(FIELDS,hits))))
            groups[kind,style]=np.asarray(pairs).reshape(128,8,len(FIELDS))
    orig=json.loads((archive/'analysis/paired_read.json').read_text())
    for st in EXPLICIT:
        counts=groups['person',st].sum((0,1))
        assert counts[2]==orig[st]['both_located']['count']
        assert counts[4]==orig[st]['both_open']['count']
    table(out/'pairs.csv',records)
    rng=np.random.default_rng(SEED)
    summary=[]
    for panel,select in [('all',np.ones(128,bool)),('within_style_equal_length',matched)]:
        m=int(select.sum())
        if not m: continue
        w=rng.multinomial(m,np.full(m,1/m),size=5000)/m
        v={k:a[select].mean(axis=1) for k,a in groups.items()}
        for kind in KINDS:
            v[kind,'name_minus_use']=v[kind,'name']-v[kind,'use']
        v['item_minus_person','name_minus_use']=v['item','name_minus_use']-v['person','name_minus_use']
        for (swap,style),a in v.items():
            lo,hi=np.percentile(w@a,[2.5,97.5],axis=0)
            for k,name in enumerate(FIELDS):
                summary.append(dict(panel=panel,swap=swap,style=style,measure=name,
                      count=int(round(a[:,k].sum()*8)) if style in EXPLICIT else '',
                      pairs=m*8,stories=m,estimate=a[:,k].mean(),lo=lo[k],hi=hi[k]))
    table(out/'summary.csv',summary)
    (out/'receipt.json').write_text(json.dumps(dict(inputs=checks,source=str(archive),
        script_sha256=sha(Path(__file__)),replicates=5000,seed=SEED,matched_families=np.where(matched)[0].tolist(),
        model_calls=0,order=['positions_in_prompt','candidate_color_ids'],ties='strict for two and four, native top for open'),
        indent=2)+'\n')
    for r in summary:
        if r['measure'] in ('two_positions','two_colors') or (r['panel']=='all' and r['style'] in EXPLICIT):
            print(r['panel'][:3],r['swap'],r['style'],r['measure'],r['count'],r['pairs'],
                  np.round([100*r[k] for k in ['estimate','lo','hi']],2))

if __name__=='__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('archive',type=Path)
    arg.add_argument('out',type=Path)
    opt=arg.parse_args()
    main(opt.archive,opt.out)
