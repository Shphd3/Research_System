"""Retrospective sensitivity to surface token classes, no new inference."""
from pathlib import Path
from tokenizers import Tokenizer
import numpy as np
import csv,re,sys
src=Path(sys.argv[1])
t=Tokenizer.from_file('/data/250010109/MoE_Router/experiments/1219_loop/hrj/gpt2-tokenizer.json')
def flags(row):
    s=t.decode([int(row)]).strip()
    return bool(re.fullmatch('[a-zA-Z]{2,}',s)) and s.lower()!='unk'
with open(sys.argv[2],'w') as f:
    w=csv.writer(f)
    w.writerow(['model','domain','filter','docs_with_target','targets','metric','estimate','lo','hi'])
    for i,d in enumerate(['dclm','news','wiki','math']):
        ids=np.load(src/f'data_{d}.npz')['ids']
        targets=ids[:,129:145]
        alpha=np.array([[flags(u) for u in row] for row in targets])
        types={'alpha':alpha,'other':~alpha}
        if d=='wiki':
            # Look beyond token 145 to include placeholders at the boundary.
            from data_wiki import wiki
            idx=np.load(src/f'data_{d}.npz')['idx']
            index={val:j for j,val in enumerate(idx)}
            keep=np.ones_like(targets,dtype=bool)
            for z,doc in enumerate(wiki()):
                if z not in index:continue
                j=index[z]
                enc=t.encode(doc,add_special_tokens=False)
                np.testing.assert_array_equal(ids[j],enc.ids[:145])
                for m in re.finditer('<unk>',doc):
                    if m.start()>=enc.offsets[144][1]:break
                    for p,(a,b) in enumerate(enc.offsets[129:145]):
                        if a<m.end() and b>m.start():keep[j,p]=False
            types['exclude_unk']=keep
            # Post hoc classes proposed by independent audit for this corpus.
            codes = [t.encode(s,add_special_tokens=False).ids for s in (' ,',' .')]
            assert all(len(seq)==1 for seq in codes)
            types['space_punct']=np.isin(targets,np.array(codes).ravel())
            types['remaining']=~types['space_punct']
        n=len(ids)
        draw=np.random.default_rng(122182+i).multinomial(n,np.ones(n)/n,5000)
        for m in ['base','unet2','nomix','full','latest','full30','latest30']:
            p=src/f'{m}_{d}.npz'
            if not p.exists() and '--partial' in sys.argv: continue
            u=np.load(p)
            for name,mask in types.items():
                counts=mask.sum(1)
                for key,val in [('D-C',u['D']-u['C']),('B',u['B']-u['A']),('C-B',u['C']-u['B'])]:
                    sums=(val*mask).sum(1)
                    lo,hi=np.quantile((draw@sums)/(draw@counts),[.025,.975])
                    w.writerow([m,d,name,(counts>0).sum(),counts.sum(),key,*[round(v,7) for v in [sums.sum()/counts.sum(),lo,hi]]])
