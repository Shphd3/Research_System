from functools import lru_cache
from collections import defaultdict
import numpy as np
from data import OUT,OLD,content
def recover(row,tag):
    a,b=row['base'];x,y=row['jobs'][tag]
    return ((x-a)+(b-y))*.5/(b-a) if abs(b-a)>=.25 else np.nan
def ordered(rows):
    keys=[s for s in rows[0]['jobs'] if s.startswith('h_')]
    mean={k:np.nanmean([recover(r,k) for r in rows]) for k in keys}
    return [[int(t) for t in k.split('_')[1:]] for k in sorted(keys,key=lambda k:-mean[k])[:8]]
def layers(rows):
    # Select an observed downstream loss of original gold signal relative to correct cases.
    scores=[]
    for l in range(len(rows[0]['trace'])//2,len(rows[0]['trace'])):
        for k in ('attention','mlp'):
            groups=[[r['trace'][l][k][0] for r in rows if r['group']==g] for g in ('wrong','correct')]
            if not all(groups):continue
            scores.append((np.mean(groups[0])-np.mean(groups[1]),l,k))
    if not scores:raise ValueError('No out-of-family contrast')
    _,l,k=min(scores)
    return [[l,k]]
@lru_cache(maxsize=2)
def design(name):
    p=content(OUT/f'proof_{name}_trace.jsonl');h=content(OUT/f'history_{name}_trace.jsonl')
    if len(p)!=60 or len(h)!=48:raise ValueError('Incomplete discovery evidence')
    def mk(rows,layerrows):
        return dict(new_heads=ordered(rows),layers=layers(layerrows))
    result={'external':mk(p,p)}
    for cases in (p,h):
        for fam in {r['family'] for r in cases}:
            ps=[r for r in p if r['family']!=fam]
            cfg=mk(ps,[r for r in cases if r['family']!=fam])
            for r in cases:
                if r['family']==fam:result[r['id']]=cfg
    return result
@lru_cache(maxsize=512)
def loadvec(name,setname,id):
    from run import vpath
    return np.load(vpath(name,setname,id),mmap_mode='r')
@lru_cache(maxsize=3)
def panel(setname):return content(OLD/'proofwriter_verified.jsonl' if setname=='history' else OUT/(setname+'_panel.jsonl'))
def donor_delta(name,setname,c,engine,cg,l,k):
    refset='history' if setname=='history' else 'proof'
    others=[r for r in panel(refset) if r['group']=='correct' and r['family']!=c['family'] and r.get('doc')!=c.get('doc')]
    if setname=='proof':others=[r for r in others if r['mode']==c['mode']] or others
    if setname=='natural':others=[r for r in others if r['mode']=='A'] or others
    x=engine.before[l][0].float().cpu().numpy()
    def similarity(r):
        z=loadvec(name,refset,r['id'])[l,0].astype('float32')
        return float(z@x / max(np.linalg.norm(z)*np.linalg.norm(x),1e-10))
    best=max(others,key=similarity);col=1 if k=='attention' else 2
    delta=loadvec(name,refset,best['id'])[l,col].astype('float32')-engine.cap[l,k][0,engine.query].float().cpu().numpy()
    return dict(id=best['id'],family=best['family'],cosine=similarity(best)),delta
