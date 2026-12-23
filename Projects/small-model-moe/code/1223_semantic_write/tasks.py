"""Frozen item construction. No label fitting. Token index is defined before answers."""
import itertools as it, json, re, os, hashlib, csv
from sources import *
from tokenizers import Tokenizer
T=Tokenizer.from_file(str(TOKEN))
def enc(x):return T.encode(x,add_special_tokens=False).ids
LABELS=[['mathematics','physics'],['algebra','calculus','classical mechanics','electromagnetism'],['matrix analysis','polynomial theory','limits','integration','coupled oscillations','rigid body rotation','electrostatics','electromagnetic induction']]
def labels(y,g):
    j=y>>(2-g); l=LABELS[g]
    return l[j],l[j^1]
def put(name,rows):
    x=''.join(json.dumps(a,ensure_ascii=False,separators=(',',':'))+'\n' for a in rows)
    p=J/(name+'.jsonl')
    if p.exists():assert p.read_text()==x,p
    else:p.write_text(x)
    print(p,len(rows),sha(p))
def binding():
    pairs=['Alice Bob','David Emma','Tom Mary','James Sarah','John Anna','Sam Jane','Peter Lucy','Jack Kate','Robert Lisa','Paul Rose','Adam Grace','Mark Helen','Henry Susan','Ben Julia','Ryan Linda','Frank Jill']
    cp=['red blue','green white','black yellow','orange brown','pink purple','gold silver','gray blue','purple red']
    out=[]
    k=0
    for ix,pair in enumerate(pairs):
        for j in range(4):
            name=pair.split();color=cp[(j*2+ix)%8].split()
            box=['A','B'] if (ix//2+j)%2==0 else ['X','Y']
            for a in name+color+box:assert len(enc(' '+a))==1,(a,enc(' '+a))
            for x,y,order,q in it.product(range(2),repeat=4):
                # x changes owner; y changes color; facts of both types have counterbalanced order.
                facts=[f'{n} has box {box[r^x]}.' for r,n in enumerate(name)]
                descr=[f'Box {b} is {color[r^y]}.' for r,b in enumerate(box)]
                nm=[f"{n}'s box is {color[r^x^y]}." for r,n in enumerate(name)]
                own=' '.join(facts[::1-2*order])
                spec=' '.join(descr[::1-2*(order^(j%2))])
                history=own+' '+spec
                target=q^x^y
                for task,text,ans in [
                    ('copy',f'The color is {color[target]}. The color is',target),
                    ('box',history+f' The color of box {box[q]} is',q^y),
                    ('direct',' '.join(nm[::1-2*order])+f" The color of {name[q]}'s box is",target),
                    ('bind',history+f" The color of {name[q]}'s box is",target)]:
                    out.append(dict(fam=k,x=x,y=y,order=order,q=q,task=task,stem=text,a=color[ans],b=color[ans^1]))
            k+=1
    assert len(out)==4096
    put('binding',out)
def real():
    import pyarrow.parquet as pq
    raw=pq.read_table(MMLU,columns=['subject','question']).to_pylist()
    excluded=set();seen=set()
    for tag in ('m32','m24'):
        z=np.load(S/(tag+'.npz'))
        for i,ids in zip(z['row'],z['ids']):
            assert i not in excluded
            assert enc(raw[i]['question'])[:len(ids)]==ids.tolist()
            excluded.add(int(i));seen.add(tuple(ids[:20]))
    rng=np.random.default_rng(1223);out=[]
    for group in ['high_school','college']:
        for leaf,sub in [(0,'mathematics'),(4,'physics')]:
            subj=group+'_'+sub
            take=[]
            for i in rng.permutation([i for i,row in enumerate(raw) if row['subject']==subj]):
                a=raw[i]['question'].strip()
                b=enc(a)
                if i in excluded or not 9<=len(b)<=164 or tuple(b[:20]) in seen:continue
                if re.search(r'\b(mathematics|physics)\b',a,re.I):continue
                take.append(dict(fam=int(i),subject=subj,stem=a,leaf=leaf))
                seen.add(tuple(b[:20]))
                if len(take)==64:break
            assert len(take)==64,(subj,len(take))
            out.extend(take)
    put('real',out)
    (G/'real_rows.csv').write_text('row,subject,question_sha256\n'+''.join(f"{r['fam']},{r['subject']},{hashlib.sha256(r['stem'].encode()).hexdigest()}\n" for r in out))
def questions():
    out=[];seen=set()
    for leaf in range(8):
        lines=[a for a in (C/f'q{leaf}.txt').read_text().strip().splitlines() if a.strip() and not a.startswith('#')]
        print('leaf',leaf,len(lines))
        assert len(lines)==64
        for j,line in enumerate(lines):
            texts=line.split('|');assert len(texts)==2
            for w,text in enumerate(texts):
                text=text.strip();assert text.endswith(('?','.')) and len(enc(text))<118
                key=re.sub(r'[^a-z]','',text.lower())
                assert key not in seen,text
                seen.add(key)
                out.append(dict(fam=leaf*64+j,leaf=leaf,fold='fit' if (j//8)%2==0 else 'hold',style=w,serial=j,stem=text))
    put('questions',out)
    print('min max len',min(len(enc(q['stem'])) for q in out),max(len(enc(q['stem'])) for q in out))
    for w in [0,1]:
        print('style',w,'literal label presence and heldout mean length')
        for leaf in range(8):
            z=[r['stem'].lower() for r in out if r['style']==w and r['leaf']==leaf and r['fold']=='hold']
            print(leaf,*[sum(labels(leaf,g)[0] in a for a in z) for g in range(3)],np.mean([len(enc(a)) for a in z]))
def examples(name,mode='plain',fold='hold'):
    # For each item store indices for both label likelihoods, deduplicate shared histories.
    out=[];allrows=readset(name)
    rng=np.random.default_rng(1223)
    for row in allrows:
        if name=='questions' and row['fold']!=fold:continue
        if name=='binding':
            out.append((row['task'],row['fam'],0,0,enc(row['stem']),[enc(' '+row['a']),enc(' '+row['b'])],len(enc(row['stem']))));continue
        lo=row['leaf']; stem=row['stem'];ids=enc(stem)
        if mode=='shuffle':ids=rng.permutation(ids).tolist()
        if mode=='blank':ids=enc('A problem.')
        for g in (range(3) if name=='questions' else [0]):
            truth,other=labels(lo,g)
            for order in ([0] if mode=='nocue' else [0,1]):
                a,b=(truth,other) if not order else (other,truth)
                opts=[enc(' '+truth),enc(' '+other)]
                end='\nPossible topics: '+a+' or '+b+'.\nThis problem is about'
                if mode=='nocue':end='\nThis problem is about'
                if mode=='code':
                    end=f'\nA. {a}\nB. {b}\nAnswer:'
                    opts=[enc(' A'),enc(' B')][::1-2*order]
                prefix=ids+enc(end)
                if mode in ('plain','code','nocue'):assert enc(stem+end)==prefix
                out.append((g,row['fam'],row.get('style',0),order,prefix,opts,len(ids)))
    return out
def work(name,mode='plain',fold='hold'):
    ex=examples(name,mode,fold)
    rows=[];need=[];ptr=[]
    for i,(_,_,_,_,prefix,opts,stem) in enumerate(ex):
        # if one candidate has one token, the first answer row for the other can score both.
        zz={}
        for o in sorted(range(2),key=lambda j:-len(opts[j])):
            cand=opts[o]
            x=tuple(prefix+cand[:-1])
            idx=zz.get(x)
            if idx is None:
                idx=len(rows);rows.append((x,len(prefix)-1,stem,i));zz[x]=idx
                zz[tuple(prefix)]=idx
            for j,v in enumerate(cand):need.append((idx,len(prefix)-1+j,v,i*2+o))
            ptr.append((idx,i,o))
    return ex,rows,need,ptr
if __name__=='__main__':
    for z in sys.argv[1:]:globals()[z]()
