"""Online-compatible C3 transfer: official L12 SAE, last table-line endpoint to query endpoint.
Fit only on real annotated step jumps from C3 discovery families. The synthetic forward sees no labels or edits.
"""
import json
import os
import sys
from pathlib import Path
from scipy.cluster.hierarchy import linkage,cut_tree
import numpy as np
from sklearn.preprocessing import normalize
import torch
from b_model import Reader
from c_common import ROOT,OUT,SEEDS,atomic,folder,cross_template,json_rows,text_row,hist
from c_natural import heldout


def centers():
    b=ROOT/'B'
    data=np.load(b/'step_edges_L12.npz')
    rr=[json.loads(s) for s in (b/'step_edges_metadata.jsonl').open()]
    assert np.array_equal(data['ids'],[r['id'] for r in rr])
    x=data['delta'].astype(np.float32);cc={}
    for seed in SEEDS:
        fit,_=heldout(rr,seed);vals=normalize(x[fit])
        z=cut_tree(linkage(vals,method='average'),n_clusters=4)[:,0]
        center=normalize(np.stack([vals[z==k].mean(0) for k in range(4)]))
        cc[seed]=torch.tensor(center,device='cuda')
    return cc


@torch.inference_mode()
def assign(reader,cc,texts):
    batches=[reader.r.encode(t) for t in texts]
    end=[];source=[]
    for text,tok in zip(texts,batches):
        # Source is the last digit of the final table line in the visible prefix, before the query.
        boundary=text.rfind('\n')
        pos=next(i for i,(lo,hi) in enumerate(tok.offsets) if lo<=boundary-1<hi)
        if pos<1 or text[boundary-1] not in '0123':raise ValueError('Missing final table')
        source.append(pos);end.append(len(tok.ids)-1)
    _,capture=reader.score([t.ids for t in batches],[[0,1]]*len(texts),True)
    h=capture['res',12];ii=torch.arange(len(texts),device=h.device)
    a,_=reader.residual_encoding(12,h[ii,source]);b,_=reader.residual_encoding(12,h[ii,end])
    delta=torch.nn.functional.normalize(b-a)
    return {s:(delta@cent.T).argmax(1).cpu().numpy() for s,cent in cc.items()}


def main():
    dest=OUT/'natural_transfer';dest.mkdir(parents=True,exist_ok=True)
    cc=centers();rd=Reader('qwen35');metrics={};arrays={}
    # Each seed sees the same frozen official model, each has its own independently fitted centers.
    np.savez(dest/'centers_L12.npz',**{str(s):c.cpu().numpy() for s,c in cc.items()})
    for split in ('val','test','train'):
        rows=json_rows(split);all_r={}
        for template in (('base',) if split=='train' else ('base','paraphrase')):
            pred={s:[] for s in SEEDS}
            for off in range(0,len(rows),32):
                text=[text_row(r,template) for r in rows[off:off+32]]
                for s,rr in assign(rd,cc,text).items():pred[s].extend(rr)
            all_r[template]={s:np.array(v) for s,v in pred.items()}
            for s in SEEDS:arrays[f'{split}_{template}_{s}']=all_r[template][s]
        if split=='train':continue
        for s in SEEDS:
            result,delta=cross_template(rows,all_r['base'][s],all_r['paraphrase'][s])
            metrics[f'{split}_{s}']={**result,'base':hist(all_r['base'][s]),'paraphrase':hist(all_r['paraphrase'][s])}
            arrays[f'{split}_delta_{s}']=delta
        print(split,metrics,flush=True)
    np.savez_compressed(dest/'routes.npz',**arrays)
    atomic(dest/'transfer.json',metrics)
    # Examples fixed before examination of scores, sampled across both test templates.
    candidates=[];rng=np.random.default_rng(120266);rows=json_rows('test')
    for k in range(4):
        chosen=set()
        for mode in ('base','paraphrase','base'):
            matches=[i for i in np.flatnonzero(arrays[f'test_{mode}_17']==k) if i not in chosen]
            if matches:
                i=int(rng.choice(matches));chosen.add(i)
                candidates.append(dict(cluster=k,template=mode,id=rows[i]['id'],prompt=text_row(rows[i],mode),answer=rows[i]['answer']))
    (dest/'examples.jsonl').write_text(''.join(json.dumps(c)+'\n' for c in candidates))
if __name__=='__main__':main()
