"""Source grounding, matched edits and machine-readable eligibility."""
from pathlib import Path
from collections import defaultdict, Counter
import csv, hashlib, json, re, sys
import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'round2_causal_circuit'))
from proof_cases import ROOT, BASE, content, save_csv, save_jsonl
from build_proofwriter import atom, ground_rules, entities, proof_applications
sys.path.insert(0,str(HERE))
OLD=ROOT/'round2_causal_circuit'
OUT=ROOT/'round3_nonlexical_mlp_trace'
WORDS=re.compile(r"[a-zA-Z]+|\d+")
from snowballstemmer import stemmer
from functools import lru_cache
_stemmer=stemmer('english')
@lru_cache(maxsize=16384)
def stem(word):
    return _stemmer.stemWord(word.lower())

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''): h.update(block)
    return h.hexdigest()

def encode_all():
    return {m:Tokenizer.from_file(str(p/'tokenizer.json')) for m,p in BASE.items()}

def audit(row,toks):
    out={}
    for model,tok in toks.items():
        native=tok.encode(row['orig'],add_special_tokens=False)
        suffix=tok.decode(native.ids[-10:])
        forbidden={stem(s.lower()) for s in WORDS.findall(' '.join(row['options'])+' '+suffix)}
        changed=set()
        edits=[]
        for name in ('flip_premise','irrelevant_ctrl'):
            modified=tok.encode(row[name],add_special_tokens=False)
            if len(native.ids)!=len(modified.ids): return
            indices=[i for i,(a,b) in enumerate(zip(native.ids,modified.ids)) if a!=b]
            if not indices or indices[0]==0 or indices!=list(range(indices[0],indices[-1]+1)): return
            changed.update(stem(s.lower()) for word in row['words'][name] for s in WORDS.findall(word))
            edits.append(indices)
        distance=[len(native.ids)-g[-1]-1 for g in edits]
        if changed&forbidden or min(distance)<40 or abs(distance[0]-distance[1])>2 or len(edits[0])!=len(edits[1]): return
        answers=[tok.encode(row['orig']+x,add_special_tokens=False).ids for x in row['options']]
        if any(a[:-1]!=native.ids for a in answers) or answers[0][-1]==answers[1][-1]: return
        out[model]=dict(distance=distance,width=len(edits[0]),gap=abs(distance[0]-distance[1]),
                        indices=edits,answer_ids=[a[-1] for a in answers],last_ten=suffix,overlap=[])
    return out

def depths(facts,rules):
    dist=dict.fromkeys(facts,0)
    for _ in range(len(rules)+1):
        moved=False
        for left,right in rules:
            if all(x in dist for x in left):
                n=1+max(dist[x] for x in left)
                if n<dist.get(right,999):
                    moved=True
                    dist[right]=n
        if not moved: break
    return dist

def surface(name):
    return name.capitalize() if name in ('bob','dave','charlie','anne','fiona','harry','gary','erin') else 'The '+name

def sentence(a):
    s,r,o,sign=a
    if r=='is': return f"{surface(s)} is {'not ' if sign=='-' else ''}{o}."
    return f"{surface(s)} {r} the {o}."

def make_rows(d,source,toks):
    g=d['source']['proof_graph']
    use,root=proof_applications(g['tree'])
    ints={x['id']:atom(x) for x in g['intermediates']}
    leaf_ids={f for _,fs in use.values() for f in fs if f.startswith('triple')}
    facts={r['id']:atom(r) for r in source['facts']}
    rules={r['id']:r for r in source['rules']}
    all_atoms=list(facts.values())+[atom(x) for r in rules.values() for x in [*r['premises'],r['conclusion']]]
    oracle=[v for group in ground_rules(rules,entities(all_atoms)).values() for v in group]
    target=ints[root]
    depth=d['depth']
    for leaf in sorted(leaf_ids):
        x=facts[leaf]
        if x[1]!='is' or x[3]!='+' or not x[2].isalpha(): continue
        if target[1]!='is' and target[3]=='-': continue
        others=[v for k,v in facts.items() if k!=leaf]
        y=(x[0],'is','silver','+')
        if 'silver' in str(all_atoms) or target in depths([y,*others],oracle): continue
        if depths([x,*others],oracle).get(target)!=depth: continue
        head=f"{surface(x[0])} has the following two properties: "
        fixed='\n'.join([f['text'] for f in source['facts'] if f['id']!=leaf]+[f['text'] for f in source['rules']])
        for mode in ('A','B'):
            extra=[]
            text=fixed
            if mode=='A':
                opts=[' Yes',' No']
                question=f"Can the statement \"{d['steps'][d['gold_root_step']]['text']}\" be derived from these facts and rules?\nAnswer yes or no. Answer:"
            else:
                if target[3]!='+' or ' ' in target[2]: continue
                alt=(*target[:2], 'purple' if target[1]=='is' else 'goat','+')
                if alt[2] in str(all_atoms): continue
                effects=[(x[0],'is',w,'+') for w in ['striped','wooden','golden','quiet'][:depth-1]]+[alt]
                if any(z in all_atoms for z in effects): continue
                prev=y
                for z in effects:
                    extra.append(((prev,),z))
                    text+=f"\nIf {sentence(prev)[:-1].lower()}, then {sentence(z).lower()}"
                    prev=z
                opts=[' '+target[2], ' '+alt[2]]
                question=f"Which conclusion follows under these rules? Complete: {d['steps'][d['gold_root_step']]['text'].rsplit(target[2],1)[0].strip()}"
            for orientation in (0,1):
                a,b=(y,x) if orientation else (x,y)
                gold=orientation
                check=[]
                for cond,cur,ctrl in [('orig',a,'calm'),('flip_premise',b,'calm'),('irrelevant_ctrl',a,'mild')]:
                    ds=depths([*others,cur,(x[0],'is',ctrl,'+')],oracle+extra)
                    truth=[target in ds,target not in ds] if mode=='A' else [target in ds,alt in ds]
                    check.append(truth)
                if check!=[[gold==0,gold==1],[gold==1,gold==0],[gold==0,gold==1]]: continue
                def prompt(val,ctrl):
                    return head+val+', '+ctrl+'.\n'+text+'\n\n'+question
                row=dict(id=f"{d['id']}:{mode}:{orientation}",doc=d['id'],family=d['family'],depth=depth,
                         mode=mode,gold=gold,options=opts,orig=prompt(a[2],'calm'),flip_premise=prompt(b[2],'calm'),
                         irrelevant_ctrl=prompt(a[2],'mild'),words={'flip_premise':[a[2],b[2]],'irrelevant_ctrl':['calm','mild']},
                         source_leaf=leaf,source_text=d['source']['theory_text'],query=question,oracle=check)
                row['audit']=audit(row,toks)
                if row['audit']: yield row
        return

def main():
    toks=encode_all()
    path=ROOT/'round1_data/proofwriter/source/owa-test.parquet'
    docs=content(ROOT/'round1_data/proofwriter/panel.jsonl')
    sources={x['id']:x for x in pq.read_table(path).to_pylist()}
    rows=[r for d in docs for r in make_rows(d,sources[d['source']['theory_id']],toks)]
    for r in rows: r['source_split']=next(d['split'] for d in docs if d['id']==r['doc'])
    save_jsonl(OUT/'proof_candidates.jsonl',rows)
    files=[OLD/f for f in ['head_assignments.jsonl','spectral_verified_qwen06.jsonl','proofwriter_verified.jsonl','joint_head_bootstrap.csv','spectral_bootstrap.csv','gate2_decision.json']]
    files += [path,ROOT/'round1_data/proofwriter/panel.jsonl',HERE.parent/'round2_causal_circuit/spectra.py']
    files += list((ROOT/'round1_openthoughts/source').glob('*.parquet'))
    (OUT/'input_sha256.json').write_text(json.dumps({str(p):sha(p) for p in files},indent=2))
    print(len(rows),Counter((r['mode'],r['source_split']) for r in rows),flush=True)

if __name__=='__main__':main()
