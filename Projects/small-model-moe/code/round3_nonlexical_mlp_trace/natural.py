"""Identify minimally differing released natural examples and their published judgments."""
from data import *
from itertools import combinations
def triples(record):
    tests=json.loads(record['test_cases'])
    observed={}
    for inp,out in zip(tests['inputs'],tests['outputs']):
        if not isinstance(inp,str) or not isinstance(out,str):continue
        lines=inp.strip().splitlines()
        ys=[s.strip().lower() for s in out.strip().splitlines()]
        if not lines or not ys or any(y not in ('yes','no') for y in ys):continue
        if lines[0].strip()==str(len(ys)) and len(lines)>1 and (len(lines)-1)%len(ys)==0:
            size=(len(lines)-1)//len(ys)
            if size>3:continue
            chunks=[lines[1+i*size:1+(i+1)*size] for i in range(len(ys))]
        elif len(ys)==1:chunks=[lines]
        else:continue
        for chunk,y in zip(chunks,ys):
            v='\n'.join(' '.join(line.split()) for line in chunk)
            if 2<=len(v)<=110:observed.setdefault(v,set()).add(y)
    obs={v:list(y)[0] for v,y in observed.items() if len(y)==1}
    if set(obs.values())!={'yes','no'}:return
    # Group same-width minimally different alternatives by their fixed text.
    neigh=defaultdict(list)
    for v in obs:
        for j,c in enumerate(v):
            if not c.isalnum():continue
            neigh[j,v[:j],v[j+1:]].append(v)
    edges=defaultdict(list)
    for (j,_,_),vs in neigh.items():
        for a,b in combinations(vs,2):
            edges[a].append((j,b));edges[b].append((j,a))
    for a,ns in edges.items():
        for j,b in ns:
            if obs[a]==obs[b]:continue
            for k,c in ns:
                if k==j or a[j].isdigit()!=a[k].isdigit() or obs[a]!=obs[c] or abs(k-j)>5:continue
                yield a,b,c,j,k,obs[a],obs[b],obs[c]
def run():
    toks=encode_all()
    seen=set();rows=[]
    path=next((ROOT/'round1_openthoughts/source').glob('*11-of*'))
    docno=-1
    for batch in pq.ParquetFile(path).iter_batches(batch_size=32):
        for r in batch.to_pylist():
            docno+=1
            if not r['test_cases'] or not r['problem'] or not r['deepseek_reasoning']:continue
            statement=re.split(r'(?im)^\s*(?:#+\s*)?(?:input(?: format)?|examples?|sample input|constraints)\s*[:\n]',r['problem'])[0].strip()
            statement=re.split(r'(?i)-{2,}\s*(?:samples?|examples?)\b',statement)[0].strip()
            if len(statement)<110 or len(statement)>1750 or re.search(r'(?i)exploit|malware|bomb|weapon|rifle|missile|hacker|shoot|virus|murder|gunfire',statement):continue
            family='OT-'+hashlib.sha256(statement.encode()).hexdigest()[:12]
            if family in seen:continue
            seen.add(family)
            reasoning=r['deepseek_reasoning'].strip()
            sentences=re.split(r'(?<=[.!?])\s+',reasoning)
            excerpt=' '.join(sentences[:4])
            if len(excerpt)>650:excerpt=' '.join(sentences[:2])
            if len(excerpt)>700 or len(excerpt)<40:continue
            tail='\n\n'+statement+'\n\n'+excerpt+'\n\nFor the given instance, which decision follows? Answer yes or no. Answer:'
            def prompt(val):return 'Test instance (one case):\n'+val+tail
            n=0
            try:
                for a,b,c,j,k,ya,yb,yc in triples(r):
                    tokens=list(re.finditer(r'[^\s]+',a))
                    posj=next(t for t in tokens if t.start()<=j<t.end())
                    posk=next(t for t in tokens if t.start()<=k<t.end())
                    # Separate scalar fields, or separate symbols in an explicitly positional string task.
                    sequence_rows={2933,3010,3107,3655,3761,3919,4138,4186,4410,4431,4475}
                    if posj.start()==posk.start() and docno not in sequence_rows:continue
                    if docno in {753,1927,1943,2606,2840,2932,3263,3341,3462,3495,3619,3639,4404,4490}:continue
                    if re.search(r'(?i)sample output|example case \d+|test case \$?\d+\$?:',statement):continue
                    if any(x['doc']==family and x['instance']==a for x in rows[-n:]) if n else False:continue
                    row=dict(id=f'{family}:{n}',family=family,doc=family,mode='OT',depth=None,source_split='natural',gold=int(ya=='no'),options=[' Yes',' No'],orig=prompt(a),flip_premise=prompt(b),irrelevant_ctrl=prompt(c),words={'flip_premise':[a[j],b[j]],'irrelevant_ctrl':[a[k],c[k]]},source_text=statement,source_reasoning=excerpt,source_row=docno,source_shard=path.name,source_name=r['source'],instance=a,flip_instance=b,ctrl_instance=c,oracle=[ya,yb,yc],query='For the given instance, which decision follows?')
                    row['source_words']=[posj.group(), b[posj.start():posj.end()],posk.group(),c[posk.start():posk.end()]]
                    forbidden=set(stem(s.lower()) for s in WORDS.findall(' '+tail[-60:]))
                    if any(stem(w.lower()) in forbidden for sw in row['source_words'] for w in WORDS.findall(sw)):continue
                    row['audit']=audit(row,toks)
                    if row['audit']:
                        rows.append(row);n+=1
                        if n>=8:break
            except (TypeError,ValueError,KeyError):continue
    save_jsonl(OUT/'natclean_candidates.jsonl',rows)
    print(len(rows),len(set(r['family'] for r in rows)))
if __name__=='__main__':run()
