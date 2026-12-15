"""Expand on additional, independently published test values of already certified OT tasks."""
import hashlib,json,re
from collections import defaultdict,Counter
from itertools import combinations
import pyarrow.parquet as pq
from tokenizers import Tokenizer
from b_panels import B,OLD,MODEL35,PRIOR,VERS,read,layouts,validate,save

def triples(record):
    tests=json.loads(record['test_cases']);truth=defaultdict(set)
    for a,b in zip(tests['inputs'],tests['outputs']):
        if not isinstance(a,str) or not isinstance(b,str):continue
        lines=a.strip().splitlines();ys=[s.strip().lower() for s in b.strip().splitlines()]
        if not ys or not lines or any(v not in ('yes','no') for v in ys):continue
        if len(lines)>1 and lines[0].strip()==str(len(ys)) and (len(lines)-1)%len(ys)==0:
            size=(len(lines)-1)//len(ys)
            if size>3:continue
            chunks=[lines[1+j*size:1+(j+1)*size] for j in range(len(ys))]
        elif len(ys)==1:chunks=[lines]
        else:continue
        for group,y in zip(chunks,ys):
            s='\n'.join(' '.join(g.split()) for g in group)
            if 2<=len(s)<=110:truth[s].add(y)
    truth={s:next(iter(v)) for s,v in truth.items() if len(v)==1}
    buckets=defaultdict(list)
    for s in truth:
        for i,c in enumerate(s):
            if c.isalnum():buckets[i,s[:i],s[i+1:]].append(s)
    nn=defaultdict(list)
    for (i,_,_),vs in buckets.items():
        for a,b in combinations(vs,2):nn[a].append((i,b));nn[b].append((i,a))
    for a,co in sorted(nn.items()):
        for i,b in co:
            if truth[a]==truth[b]:continue
            for j,c in co:
                if i!=j and abs(i-j)<=5 and a[i].isdigit()==a[j].isdigit() and truth[a]==truth[c]:yield a,b,c,i,j,[truth[a],truth[b],truth[c]]
def main():
    tok=Tokenizer.from_file(str(MODEL35/'tokenizer.json'))
    initial=read(OLD/'natclean_candidates.jsonl');fam={}
    for r in initial:fam.setdefault(r['source_row'],r)
    existing={(r['family'],r['instance']) for r in initial}
    results=[]
    p=next((PRIOR/'round1_openthoughts/source').glob('*11-of*'))
    for i,r in enumerate(pq.ParquetFile(p).iter_batches(batch_size=1,columns=['test_cases'])):
        if i not in fam:continue
        base=fam[i];n=0
        for a,b,c,j,k,ys in triples(r.to_pylist()[0]):
            if (base['family'],a) in existing:continue
            target=re.findall(r'\S+',a)
            parts=list(re.finditer(r'\S+',a));tk=next(v for v in parts if v.start()<=j<v.end());ck=next(v for v in parts if v.start()<=k<v.end())
            if tk.start()==ck.start() and i not in {2933,3010,3107,3655,3761,3919,4138,4186,4410,4431,4475}:continue
            rr=dict(base,instance=a,flip_instance=b,ctrl_instance=c,oracle=ys,gold=int(ys[0]=='no'),words=dict(flip_premise=[a[j],b[j]],irrelevant_ctrl=[a[k],c[k]]))
            for lay,ss in layouts(rr):
                if lay=='archived':continue
                audit=validate(ss,rr['options'],tok)
                if not audit:continue
                end=tok.decode(tok.encode(ss[0],add_special_tokens=False).ids[-10:])
                forbidden=set(re.findall(r'[a-z]+|\d+',(' '.join(rr['options'])+end).lower()))
                if any(w.lower() in forbidden for pair in rr['words'].values() for w in pair):continue
                rid=base['family']+':published:'+hashlib.sha256(a.encode()).hexdigest()[:14]
                results.append(dict(id=rid,family=base['family'],corpus='OpenThoughts',layout=lay,options=rr['options'],gold=rr['gold'],audit=audit,operation='released_test_verdict',oracle=ys,source_file=p.name,source_row=i,words=rr['words'],**dict(zip(VERS,ss))))
                existing.add((base['family'],a));n+=1;break
            if n>=120:break
    # Test second faithful wording on the two PW proof modes without changing any facts.
    # ID carries source key; count each original case at most once.
    for r in read(B/'moderate_distance_cases.jsonl'):
        if r['corpus']!='ProofWriter':continue
        trip=[]
        for key in VERS:
            theory,q=r[key].rsplit('\n\n',1)
            if r['operation']=='rule_entailment':
                match=re.search(r'"([^"]+)"',q)
                if not match:break
                new='Taking only the stated rules as axioms, is this conclusion entailed? '+match[1]+'\nVerdict:'
            else:
                if 'Complete: ' not in q:break
                new='The rules above imply the following fact about the subject.\n'+q.split('Complete: ')[-1]
            trip.append(theory+'\n\n'+new)
        if len(trip)!=3:continue
        a=validate(trip,r['options'],tok)
        if a and not any(w.lower() in set(re.findall(r'[a-z]+|\d+',(' '.join(r['options'])+tok.decode(tok.encode(trip[0]).ids[-10:])).lower())) for pair in r['words'].values() for w in pair):
            results.append(dict(r,id=r['id']+':verdict',layout=r['layout']+'_query_variant',audit=a,**dict(zip(VERS,trip))))
    save(B/'expanded_cases.jsonl',results);print(Counter(r['corpus'] for r in results))
if __name__=='__main__':main()
