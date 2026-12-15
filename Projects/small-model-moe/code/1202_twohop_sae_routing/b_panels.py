"""Assemble Round-3 certified counterfactuals at a matched moderate distance.

Moving an entire independent fact within a declarative theory preserves its
closure. For released OT tests the problem/teacher excerpt and all published
instances are retained verbatim; only the placement of the instance moves.
"""
import hashlib
import json
import re
import sys
from pathlib import Path
from collections import Counter
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
PRIOR = Path('/data/250010109/MoE_Router/experiments/1130_long_range_reasoning')
OLD = PRIOR / 'round3_nonlexical_mlp_trace'
B = PRIOR.parent / '1202_twohop_sae_routing/B'
B.mkdir(parents=True,exist_ok=True)
MODEL35 = Path('/mnt/bucket/109_cache_dir/model_cache/Qwen/Qwen3.5-2B-Base')
if not (MODEL35/'tokenizer.json').exists():
    MODEL35=B/'staged/Qwen3.5-2B-Base'
QD = MODEL35.parent / 'SAE-Res-Qwen3.5-2B-Base-W32K-L0_50'
VERS = ('orig','flip_premise','irrelevant_ctrl')
SEEDS = (17,29,43)
def read(p): return [json.loads(x) for x in p.open()]
def save(p,rs):
    with p.open('w') as f:
        for r in rs: f.write(json.dumps(r,ensure_ascii=False)+'\n')
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def validate(texts,opts,tok):
    ids=[tok.encode(t,add_special_tokens=False).ids for t in texts]
    if len({len(a) for a in ids}) != 1:return
    inds=[[j for j,(x,y) in enumerate(zip(ids[0],a)) if x!=y] for a in ids[1:]]
    if any(len(a)!=1 for a in inds):return
    dist=[len(ids[0])-1-a[0] for a in inds]
    if not (40<=dist[0]<=100 and abs(dist[1]-dist[0])<=2):return
    ans=[]
    for opt in opts:
        ext=tok.encode(texts[0]+opt,add_special_tokens=False).ids
        if ext[:-1]!=ids[0]:return
        ans.append(ext[-1])
    return dict(indices=inds,distance=dist,answer_ids=ans)
def layouts(r):
    src=[r[k] for k in VERS]
    yield 'archived',src
    if r['mode']=='OT':
        # The source's reasoning is a prefix of the released trajectory, with
        # no numeric test values subsequently injected into its quoted prose.
        sentences=re.split(r'(?<=[.!?])\s+',r['source_reasoning'])
        for cut in range(len(sentences)):
            before=r['source_text']+'\n\n'+' '.join(sentences[:cut])
            after=' '.join(sentences[cut:])+'\n\nFor the given instance, which decision follows? Answer yes or no. Answer:'
            yield f'instance_before_excerpt_sentence_{cut}',[before+'\n\nTest instance (one case):\n'+r[k]+'\n\n'+after for k in ('instance','flip_instance','ctrl_instance')]
    else:
        lines=[t.splitlines() for t in src]
        for n in range(1,len(lines[0])):
            if not lines[0][n-1].strip() or lines[0][n-1].startswith('Can '):break
            def move(x):return '\n'.join(x[1:n]+[x[0]]+x[n:])
            yield f'fact_line_{n}',[move(x) for x in lines]
def main():
    tok=Tokenizer.from_file(str(MODEL35/'tokenizer.json'))
    rows=[];seen=set();counts=Counter();hashes={}
    for k in ('proof','extra','natclean'):
        path=OLD/(k+'_candidates.jsonl');hashes[path.name]=digest(path)
        for r in read(path):
            if r['id'] in seen:continue
            seen.add(r['id'])
            opts=r['options'];counts[k+':source']+=1
            for tag,trip in layouts(r):
                a=validate(trip,opts,tok)
                if a is None:continue
                enc=tok.encode(trip[0],add_special_tokens=False)
                last=trip[0][enc.offsets[-10][0]:]
                target=set(re.findall(r'[a-z0-9]+',' '.join(opts+[last]).lower()))
                if any(w.lower() in target for pair in r['words'].values() for w in pair):continue
                rows.append(dict(id=r['id'],family=r['family'],corpus='OpenThoughts' if k=='natclean' else 'ProofWriter',layout=tag,options=opts,gold=r['gold'],audit=a,operation='released_test_verdict' if k=='natclean' else ('rule_entailment' if r['mode']=='A' else 'rule_branch'),oracle=r['oracle'],source_file=path.name,source_row=r.get('source_row'),words=r['words'],**dict(zip(VERS,trip))))
                counts[k+':eligible_distance']+=1;break
    save(B/'moderate_distance_cases.jsonl',rows)
    (B/'panel_manifest.json').write_text(json.dumps(dict(counts=counts,input_sha256=hashes,basis='one layout per original case; first passing matched layout; independently certified edits; lexical audit inherited and terminal spans rechecked'),indent=2))
if __name__=='__main__':main()
