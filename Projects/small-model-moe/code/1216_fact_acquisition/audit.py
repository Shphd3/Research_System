"""Independent re-score of E10 eligibility and prescribed lookup. No alternatives enter the gate."""
import os,json,unicodedata,itertools,csv,re,hashlib
from pathlib import Path
from collections import Counter
import numpy as np
from tokenizers import Tokenizer
V=Path(os.environ['V']);R=V.parents[1];A=R/'audit/r02';sm=R/'smoke/r02';d=sm/'entry'
read=lambda p:json.load(open(p))
def tab(name,rows):
    with (A/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def normal(s):return ' '.join(unicodedata.normalize('NFKC',s).casefold().split())
def exact(s,y):
    # Explicit length scan, no regex from production.
    s=unicodedata.normalize('NFKC',s).casefold()
    for i in range(1,len(s)+1):
        if normal(s[:i])==normal(y) and s[i:].lstrip(' \t').startswith(('.',',','!','?',';','。','，','！','？','；','\n','\r','<|endoftext|>')):
            if '\n' not in s[:i] and '\r' not in s[:i]:return True
    return False
assert exact(' J. Smith.','J. Smith') and not exact('John Smith','John Smith') and not exact('**John Smith**.','John Smith')
assert exact('RENE\u0301e,','Renée') and not exact('The director is Susan.','Susan')
assert exact(' John SMITH<|endoftext|>','John Smith') and not exact('John Smithers.','John Smith')
def enum(ids):
    if not ids:yield ();return
    a=ids[0]
    for j in ids[1:]:
        for tail in enum([x for x in ids if x not in [a,j]]):yield ((a,j),)+tail
def main():
    t=Tokenizer.from_file('/data/250010109/model_cache/Qwen3-0.6B-Base-official/tokenizer.json')
    all_old=read(V/'roles.json')['old']['fit']
    old={r['fact']:r for r in all_old}
    fs=[x for x in map(json.loads,open(V/'facts.jsonl')) if x['seed'] in [1216101,1216102]]
    films={r['fact']:r for r in fs}
    assert not (set(films)&set(old))
    gpu=[x for name in ['old','start1216101','start1216102'] for x in read(d/(name+'.json'))['scores']]
    cpu=list(map(json.loads,open(A/'native.jsonl')))
    qmap={x['id']:json.loads(x['possible_answers']) for x in csv.DictReader(open(R.parent/'1210_common_tail_attention_overlap/source/test.tsv'),delimiter='\t')}
    assert len(cpu)==len(gpu)==len({(r['fact'],r['form']) for r in gpu})==264
    rows=[]
    for r,s in zip(gpu,cpu):
        fid=r['fact'];form=r['form'];x=old[fid] if form=='old' else films[fid]
        assert (fid,form,r['generated'])==(s['fact'],s['form'],s['generated']) and len(s['ids'])==16
        z=r['generated'].split('<|endoftext|>')[0];y=x['answer']
        strict=exact(r['generated'],y)
        assert strict==r['exact']
        anywhere=normal(y) in normal(z)
        bounded=bool(re.search(r'(?<!\w)'+re.escape(normal(y))+r'(?!\w)',normal(z)))
        prefix=normal(z).startswith(normal(y))
        rows.append(dict(fact=fid,form=form,relation=x.get('prop','director'),prompt=x['question']+'\nAnswer:' if form=='old' else x[form],answer=y,generated=z,strict=int(strict),begins=int(prefix),substring=int(anywhere),bounded=int(bounded),alias_strict=int(any(exact(r['generated'],a) for a in qmap[fid])),alias_mention=int(any(re.search(r'(?<!\w)'+re.escape(normal(a))+r'(?!\w)',normal(z)) for a in qmap[fid] if a)),first_id=s['ids'][0],no_stop=int(r['no_stop']),length=len(t.encode(' '+y,add_special_tokens=False).ids),unclosed=int('**' in z and z.count('**')%2==1)))
    positions=[]
    for row,native in zip(rows,cpu):
        line=native['ids']
        row['first_text']=t.decode(line[:1])
        if row['form']=='old':continue
        f=films[row['fact']]
        end=next((i for i in range(1,17) if t.decode(line[:i]).endswith('directed by')),None)
        positions.append(dict(fact=row['fact'],title=f['title'],form=row['form'],first=row['first_text'],gold_token=t.decode(f['name_ids'][:1]),gold_hit=int(f['name_ids'][0]==line[0]),repeated_by=end,remaining=None if end==None else 16-end))
    tab('positions.csv',positions)
    tab('strings.csv',rows)
    totals=[]
    for form,rel in [('old','all')]+[('old',k) for k in ['author','director','genre','screenwriter']]+[(k,'director') for k in ('A','B','prefix')]:
        sel=[x for x in rows if x['form']==form and (rel=='all' or x['relation']==rel)]
        totals.append(dict(form=form,relation=rel,n=len(sel),**{k:sum(x[k] for x in sel) for k in ('strict','begins','substring','bounded','alias_strict','alias_mention','no_stop','unclosed')},longest=max(x['length'] for x in sel)))
    tab('breakdown.csv',totals)
    assert len(old)==192 and len(films)==24
    elig=read(d/'eligibility.json');cold=[sum(all(not y['strict'] for y in rows if y['fact']==x['fact'] and y['form'] in ('A','B')) for x in fs if x['seed']==seed) for seed in (1216101,1216102)]
    assert elig['old_known']==totals[0]['strict'] and elig['cold']==cold
    assert elig['eligible']==(min(cold)>=8 and totals[0]['strict']>=12)
    assert not (R/'registry/dev-gate.json').exists()
    pairrows=[]
    for b in (1216101,1216102):
        group=[x for x in fs if x['seed']==b];tb=read(d/f'table{b}.json');grid=tb['table'];M=np.array(tb['sim'])
        assert all(tb['lookup'][i]==[f['title'],f['year']] for i,f in enumerate(group))
        options=[sum(M[i,j] for i,j in ps) for ps in enum(list(range(12)))]
        assert len(options)==10395 and abs(max(options)-sum(M[i,j] for i,j in tb['pairs']))<1e-10
        for k,T in grid.items():
            a=np.array(T);assert sorted(Counter(map(tuple,T)).values())==[2]*6 and np.all(a.sum(0)==3) and np.all((a>0).sum(1)==2)
        chosen={tuple(sorted(ij)) for ij in tb['pairs']}
        for i,j in itertools.combinations(range(12),2):
            rec=dict(seed=b,title_i=group[i]['title'],title_j=group[j]['title'],sim=M[i,j],paired=int((i,j) in chosen))
            for k,T in grid.items():
                rec[k]=np.dot(T[i],T[j])
                for p in (i,j):rec[k+('_i' if p==i else '_j')]=''.join(str(n+1) for n,v in enumerate(T[p]) if v)
            pairrows.append(rec)
    tab('routing.csv',pairrows)
    positives=[r for r in pairrows if r['paired']]
    tab('matched.csv',positives)
    report=dict(native_equal=len(gpu),eligible=elig['eligible'],cold=cold,mean_old_nll=np.mean(read(d/'old.json')['nll']),breakdown=totals,matched_sim=np.mean([r['sim'] for r in positives]),other_sim=np.mean([r['sim'] for r in pairrows if not r['paired']]),random_zero=int(sum(r['Rnd']==0 for r in positives)),design={k:float(np.mean([x[k] for x in positives])) for k in ('Ideal','Same','Rnd')})
    (A/'result.json').write_text(json.dumps(report,indent=2))
    print('eligible',report['eligible'],report['design'],report['matched_sim'],report['other_sim'])
if __name__=='__main__':main()
