"""Screen real algorithmic branching with native one-token numeric outputs from released tests."""
from collections import Counter, defaultdict
import hashlib
import itertools
import json
import random
import re
from pathlib import Path
import pyarrow.parquet as pq
from tokenizers import Tokenizer
from b_panels import B, MODEL35, PRIOR, validate, save
from natural_sources import BANNED, excerpts, WORD

ALGORITHM=re.compile(r'\b(array|graph|substring|subsequence|paths?|sequence|permutation|distinct|trees?|sorted|palindrome|strings?|schedule|intervals?|algorithm|maximum number|minimum number)\b',re.I)


def get_cases(tests,problem):
    truth=defaultdict(set)
    for raw,ans in zip(tests['inputs'],tests['outputs']):
        if not isinstance(raw,str) or not isinstance(ans,str):continue
        lines=raw.strip().splitlines()
        ys=ans.strip().splitlines()
        if not lines or not ys or len(ys)>5000 or any(not re.fullmatch('[0-9]',v.strip()) for v in ys):continue
        if len(ys)==1: groups=[lines]
        elif 'test case' in problem.lower() and lines[0].strip()==str(len(ys)) and (len(lines)-1)%len(ys)==0:
            n=(len(lines)-1)//len(ys)
            if n not in (1,2):continue
            groups=[lines[1+i*n:1+(i+1)*n] for i in range(len(ys))]
        else:continue
        for segments,y in zip(groups,ys):
            s='\n'.join(' '.join(v.split()) for v in segments)
            if 3<=len(s)<=85 and len(segments)<=5:truth[s].add(y.strip())
    return {s:next(iter(v)) for s,v in truth.items() if len(v)==1}


def triples(truth,rng):
    keys=sorted(truth)
    if len(keys)>8000:keys=rng.sample(keys,8000)
    masks=defaultdict(list)
    for s in keys:
        for i,char in enumerate(s):
            if char.isalnum() and char.isascii():masks[i,s[:i],s[i+1:]].append(s)
    neighbours=defaultdict(list)
    for (k,_,_),vs in masks.items():
        for a,b in itertools.combinations(vs,2):
            neighbours[a].append((k,b));neighbours[b].append((k,a))
    keys=list(neighbours);rng.shuffle(keys)
    for a in keys:
        potential=[]
        for i,b in neighbours[a]:
            if truth[a]==truth[b]:continue
            for j,c in neighbours[a]:
                if i==j or abs(i-j)>9 or truth[c]!=truth[a] or a[i].isdigit()!=a[j].isdigit():continue
                if not re.search(r'\s',a[min(i,j):max(i,j)+1]):continue
                if {truth[a],truth[b]} & {a[i],b[i],a[j],c[j]}:continue
                potential.append((a,b,c,i,j))
        if potential:yield rng.choice(potential)


def main():
    tok=Tokenizer.from_file(str(MODEL35/'tokenizer.json'))
    corpus=next((PRIOR/'round1_openthoughts/source').glob('*11-of*'))
    p=pq.ParquetFile(corpus)
    out=[];seen=set();counts=Counter()
    row=0
    for batch in p.iter_batches(batch_size=32,columns=['domain','problem','deepseek_reasoning','test_cases']):
        for data in batch.to_pylist():
            rid=row;row+=1
            if data['domain']!='code' or not data.get('test_cases'):continue
            problem=(data.get('problem') or '').strip();reason=(data.get('deepseek_reasoning') or '').strip()
            if not reason or len(problem)>13000 or BANNED.search(problem) or not ALGORITHM.search(problem):continue
            try:tests=json.loads(data['test_cases']);truth=get_cases(tests,problem)
            except (KeyError,ValueError,TypeError):continue
            if len(truth)<3 or len(set(truth.values()))<2:continue
            base=re.split(r'(?im)^\s*(?:#{1,3}\s*)?(?:examples?|sample\s+(?:inputs?|outputs?))(?:\s*\d+)?\s*:?\s*$',problem,1)[0].strip()
            if len(tok.encode(base,add_special_tokens=False).ids)>1150:continue
            family=hashlib.sha256(base.encode()).hexdigest()[:12]
            if family in seen:continue
            counts['sources_with_multiple_digit_outputs']+=1
            rng=random.Random(rid+17012)
            ex=list(dict.fromkeys(excerpts(reason,tok)))[:12]
            if not ex:continue
            n=0
            for a,b,c,i,j in triples(truth,rng):
                choices=sorted([truth[a],truth[b]]);tail='What single integer should be printed for the given instance?\nOutput:\n'
                words={'flip_premise':[a[i],b[i]],'irrelevant_ctrl':[a[j],c[j]]}
                for frag in ex:
                    texts=[base+'\n\nInstance under review:\n'+s+'\n\n'+frag+'\n\n'+tail for s in (a,b,c)]
                    audit=validate(texts,choices,tok)
                    if not audit:continue
                    last=tok.decode(tok.encode(texts[0],add_special_tokens=False).ids[-10:])
                    forbid=set(WORD.findall((' '.join(choices)+' '+last).lower()))
                    if any(k.lower() in forbid for pair in words.values() for k in pair):continue
                    key=hashlib.sha256(a.encode()).hexdigest()[:16]
                    out.append(dict(id=f'OTN11-{rid}-{key}',family='OT-'+family,corpus='OpenThoughts',gold=choices.index(truth[a]),options=choices,
                                    layout='published_algorithmic_instance_then_original_reasoning',audit=audit,operation='released_integer_output',
                                    oracle=[truth[a],truth[b],truth[c]],source_file=corpus.name,source_row=rid,words=words,exact_original_instances=[a,b,c],
                                    original_excerpt=frag,source_problem_sha256=hashlib.sha256(problem.encode()).hexdigest(),
                                    orig=texts[0],flip_premise=texts[1],irrelevant_ctrl=texts[2]))
                    n+=1;seen.add(family);break
                if n>=18:break
    save(B/'new_numeric_cases.jsonl',out)
    recap=dict(candidates=len(out),families=len(seen),source=str(corpus),counts=counts)
    (B/'new_numeric_manifest.json').write_text(json.dumps(recap,indent=2))
    print(recap)


if __name__=='__main__':main()
