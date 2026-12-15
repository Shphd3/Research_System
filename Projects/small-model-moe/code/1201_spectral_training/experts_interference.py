"""Which answer mapping explains random experts' errors when the endpoint is supplied?"""
import argparse
import json
from pathlib import Path
import numpy as np

ROOT=Path('/data/250010109/MoE_Router/experiments/1201_spectral_training')
TABLE=np.array([[0,1,2,3],[2,0,3,1],[1,3,0,2],[3,2,1,0]])


def main(root):
    with np.load(root/'data/test.npz') as z: panel=dict(z)
    docs=[json.loads(s) for s in (root/'data/test.jsonl').read_text().splitlines()]
    outputs=[]
    for run in sorted((root/'experts').glob('random*_endpoint_s*')):
        if not (run/'result.json').is_file():continue
        cfg=json.loads((run/'config.json').read_text())
        if cfg.get('uniform_mapping'):continue
        assignment=np.array(cfg['combo_to_expert']);combos=panel['combo'].astype(int)
        families=np.array([int(np.unique(panel['family'][combos==i]).item()) for i in range(16)])
        frequencies=np.array([int(np.unique(panel['freq'][combos==i]).item()) for i in range(16)])
        pred={}
        for group in ('random','oracle','shared','readout'):
            f=run.with_name(run.name.replace('random',group,1))/'test_predictions.npz'
            if f.exists():
                with np.load(f) as q:
                    logits=q['candidate_logits'];tied=logits==logits.max(1,keepdims=True)
                    pred[group]=tied/tied.sum(1,keepdims=True)
        own=TABLE[panel['family'],panel['end']]
        gold=panel['choices'][own]
        assert np.array_equal(gold,panel['labels'])
        bins=[];examples=[];track=np.full(len(own),-1)
        for c in np.flatnonzero(frequencies==1):
            competitor=int(np.flatnonzero((frequencies==16)&(assignment==assignment[c])).item())
            idx=np.flatnonzero(combos==c)
            rivals=TABLE[families[competitor],panel['end'][idx]]
            track[idx]=rivals
            valid=own[idx]!=rivals
            ixs=idx[valid];ref=rivals[valid]
            metrics={}
            for g,prob in pred.items():
                metrics[g]={'own':float(prob[ixs,own[ixs]].mean()) if len(ixs) else None,
                            'co_routed_common':float(prob[ixs,ref].mean()) if len(ixs) else None}
            bins.append(dict(rare_combo=int(c),common_combo=competitor,eligible=len(ixs),metrics=metrics))
            if 'oracle' in pred:
                hits=ixs[(pred['random'][ixs,ref]==1)&(pred['oracle'][ixs,own[ixs]]==1)]
                if len(hits):
                    i=hits[0];examples.append(dict(base_id=int(i),query=docs[i]['prompt'],lookup=docs[i]['edges'],
                        endpoint=int(panel['end'][i]),family=int(panel['family'][i]),co_routed_common_family=int(families[competitor]),
                        true_answer='LMNP'[own[i]],random_answer='LMNP'[track[i]],oracle_answer='LMNP'[own[i]]))
        elig=np.flatnonzero((track>=0)&(track!=own))
        overall={}
        for g,prob in pred.items():
            if not len(elig):continue
            own_score=prob[elig,own[elig]]
            common_score=prob[elig,track[elig]]
            overall[g]=dict(n=len(elig),own=float(own_score.mean()),co_routed_common=float(common_score.mean()),
                 common_fraction_of_errors=float(common_score.sum()/(1-own_score).sum()) if (1-own_score).sum() else None)
        outputs.append(dict(run=run.name,overall=overall,comparisons=bins,examples=examples))
    if outputs:(root/'experts/endpoint_interference.json').write_text(json.dumps(outputs,ensure_ascii=False,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=ROOT);main(p.parse_args().root)
