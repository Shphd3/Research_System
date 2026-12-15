"""Mine new released OpenThoughts task families using only certified categorical test I/O."""
from collections import Counter, defaultdict
import hashlib
import itertools
import json
import os
import random
import re
from pathlib import Path

import pyarrow.parquet as pq
from tokenizers import Tokenizer
from b_panels import B, MODEL35, OLD, PRIOR, validate, read

LABELS = (("Yes","No"),("Alice","Bob"),("First","Second"),("Win","Lose"),("Possible","Impossible"),("Even","Odd"),("Draw","Win"))
WORD = re.compile(r'[A-Za-z]+|[0-9]+')
BANNED = re.compile(r'\b(malware|exploit|shellcode|ransomware|firearm|bomb|missile|pathogen|virus|weapons?)\b', re.I)


def published(record, labels):
    allowed = [s.lower() for s in labels]
    ds = json.loads(record['test_cases'])
    truth = defaultdict(set)
    for test_no, (src, target) in enumerate(zip(ds['inputs'], ds['outputs'])):
        if not isinstance(src,str) or not isinstance(target,str):continue
        lines=src.strip().splitlines()
        labels_out=[v.strip().lower() for v in target.strip().splitlines()]
        if not labels_out or any(s not in allowed for s in labels_out): continue
        if len(labels_out)==1:
            cases=[lines]
        elif 2<=len(labels_out)<=3000 and lines[0].strip()==str(len(labels_out)) and len(lines)==1+len(labels_out):
            cases=[[line] for line in lines[1:]]
        else:continue
        for case, val in zip(cases,labels_out):
            # Keep complete single-case inputs, or a single row per published verdict in an aligned t-case batch.
            text='\n'.join(' '.join(v.split()) for v in case)
            if 2<=len(text)<=100 and len(case)<=5:
                truth[text].add(val)
    return {k:allowed.index(next(iter(v))) for k,v in truth.items() if len(v)==1}


def candidates(truth):
    groups=defaultdict(list)
    for s in truth:
        for i, char in enumerate(s):
            if char.isascii() and char.isalnum(): groups[i,s[:i],s[i+1:]].append(s)
    neighbours=defaultdict(list)
    for (i, _, _), vals in groups.items():
        for a,b in itertools.combinations(vals,2):
            neighbours[a].append((i,b)); neighbours[b].append((i,a))
    for a,near in neighbours.items():
        for i,b in near:
            if truth[b]==truth[a]: continue
            for j,c in near:
                if j==i or abs(i-j)>8 or truth[c]!=truth[a]:continue
                if a[i].isdigit()!=a[j].isdigit():continue
                # Different input fields make the irrelevant edit independently auditable.
                if not re.search(r'\s',a[min(i,j):max(i,j)+1]):continue
                yield a,b,c,i,j


def excerpts(reason,tokenizer):
    spans=[m.span() for m in re.finditer(r'[^.!?\n]+(?:[.!?]|(?=\n)|$)',reason[:2800])]
    if not spans:return
    # Only contiguous original spans. Avoid worked examples and explicit answers.
    for sn in range(min(6,len(spans))):
        left=spans[sn][0]
        for k in range(sn,min(sn+8,len(spans))):
            excerpt=reason[left:spans[k][1]].strip()
            if re.search(r'\b(sample\s*(input|output)|answer\s+is|example\s*\d)\b',excerpt,re.I): break
            n=len(tokenizer.encode(excerpt,add_special_tokens=False).ids)
            if 24<=n<=68:yield excerpt
            if n>68:break


def main():
    tok=Tokenizer.from_file(str(MODEL35/'tokenizer.json'))
    corpus=next((PRIOR/'round1_openthoughts/source').glob('*11-of*'))
    prior_rows={r['source_row'] for r in read(OLD/'natclean_candidates.jsonl')}
    target=B/'new_source_cases.jsonl'
    examples=[]
    seen_families=set()
    counts=Counter()
    db=pq.ParquetFile(corpus)
    row=0
    for batch in db.iter_batches(batch_size=32,columns=['domain','problem','deepseek_reasoning','test_cases']):
        for data in batch.to_pylist():
            rid=row;row+=1
            if data['domain']!='code' or not data['test_cases'] or rid in prior_rows:continue
            question=(data['problem'] or '').strip()
            reason=(data['deepseek_reasoning'] or '').strip()
            if not question or not reason or len(question)>14500 or BANNED.search(question):continue
            try:
                ds=json.loads(data['test_cases'])
                values=' '.join(v for v in ds.get('outputs',[])[:10] if isinstance(v,str)).lower()
            except (TypeError,ValueError,KeyError):continue
            base=re.split(r'(?im)^\s*(?:#{1,3}\s*)?(?:examples?|sample\s+(?:inputs?|outputs?))(?:\s*\d+)?\s*:?\s*$',question,1)[0].strip()
            if len(tok.encode(base,add_special_tokens=False).ids)>1450:continue
            ph=hashlib.sha256(base.encode()).hexdigest()
            if ph in seen_families:continue
            for labs in LABELS:
                if any(not re.search(r'\b'+v.lower()+r'\b',values) for v in labs):continue
                truth=published(data,labs)
                if len(set(truth.values()))!=2:continue
                counts['categorical_sources']+=1
                options=[' '+v for v in labs]
                if any(len(tok.encode(v,add_special_tokens=False).ids)!=1 for v in options):continue
                ex=list(dict.fromkeys(excerpts(reason,tok)))[:12]
                if not ex:continue
                chosen=set();rng=random.Random(rid+1202)
                pool=list(itertools.islice(candidates(truth),2500))
                rng.shuffle(pool)
                for a,b,c,i,j in pool:
                    if a in chosen:continue
                    changes=[a[i],b[i],a[j],c[j]]
                    tail=f'For the given instance, which verdict follows, {labs[0]} or {labs[1]}? Answer:'
                    forbidden=set(WORD.findall((' '.join(options)+' '+tok.decode(tok.encode(tail).ids[-10:])).lower()))
                    if any(v.lower() in forbidden for v in changes):continue
                    for fragment in ex:
                        texts=[base+'\n\nInstance under review:\n'+s+'\n\n'+fragment+'\n\n'+tail for s in (a,b,c)]
                        audit=validate(texts,options,tok)
                        if not audit:continue
                        key=hashlib.sha256(a.encode()).hexdigest()[:16]
                        result=dict(id=f'OTS11-{rid}-{key}',family='OT-'+ph[:12],corpus='OpenThoughts',gold=truth[a],options=options,
                            layout='published_categorical_instance_then_contiguous_original_reasoning',audit=audit,operation='released_test_verdict',
                            oracle=[labs[truth[k]] for k in (a,b,c)],source_file=corpus.name,source_row=rid,words={'flip_premise':changes[:2],'irrelevant_ctrl':changes[2:]},
                            exact_original_instances=[a,b,c],original_excerpt=fragment,source_problem_sha256=hashlib.sha256(question.encode()).hexdigest(),
                            orig=texts[0],flip_premise=texts[1],irrelevant_ctrl=texts[2])
                        examples.append(result);chosen.add(a);seen_families.add(ph);break
                    if len(chosen)>=18:break
                if chosen:break
    from b_panels import save
    save(target,examples)
    recap=dict(candidates=len(examples),families=len(seen_families),excluded_previously_mined_rows=len(prior_rows),source=str(corpus),counts=counts)
    (B/'new_source_manifest.json').write_text(json.dumps(recap,indent=2))
    print(recap,flush=True)


if __name__=='__main__':main()
