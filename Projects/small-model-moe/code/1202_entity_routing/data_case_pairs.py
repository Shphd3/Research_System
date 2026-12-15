"""Prespecify matched real holdout examples before any test predictions are read."""
from collections import defaultdict
import json
from data_generate import atomic_json
from data_panel import ROOT, load_panel, load_text

def select_pairs(out=ROOT):
    rows=load_text('test',root=out);p=load_panel('test',root=out)
    keys=lambda d:(d['family_id'],d['person'],d['u'],d['answer'],d['versions']['key_edit']['answer'])
    candidates=defaultdict(list)
    for r in rows:
        if r['shell_id']==0:candidates[keys(r)].append(r)
    pairs=defaultdict(list)
    for rare in rows:
        if rare['shell_id']!=3:continue
        for head in candidates[keys(rare)]:
            distance=lambda d:int(p['lengths'][d['row_id']]-1-d['evidence_pos'][1])
            gap=abs(distance(head)-distance(rare));pairs[rare['family_id']].append((gap,head['row_id'],rare['row_id'],distance(head),distance(rare)))
    result=[]
    for f in range(4):
        diff,h,r,dh,dr=min(pairs[f])
        result.append(dict(family=f,common_row=h,rare_row=r,common_id=rows[h]['id'],rare_id=rows[r]['id'],
              common_distance=dh,rare_distance=dr,gap=diff,person=rows[r]['person'],u=rows[r]['u'],orig=rows[r]['answer'],
              flip=rows[r]['versions']['key_edit']['answer'],eligible_pairs=len(pairs[f])))
    atomic_json(out/'case_pairs.json',dict(selection='real held-out original vs rare shells, same family/person/middle entity/original and flipped values; minimum second-hop evidence distance gap; lexicographic row-ID ties. No prediction or routing used.',pairs=result))
    return result

if __name__=='__main__':print(json.dumps(select_pairs(),ensure_ascii=False))
