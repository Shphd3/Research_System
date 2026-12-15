"""Create coded 2x2 conflicting routes with shared answer vocabulary on E03 dossiers."""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
import itertools
import json
import os
from pathlib import Path
import re
import sys

import numpy as np
from data_panel import CODES, CUES, E03, FIRST, FREQ, PEOPLE_CODES, ROOT, SECOND, TEMPLATES, VARIANTS, filename

try:
    from tokenizers import Tokenizer
except ImportError:
    sys.path.append('/data/250010109/dependency_packages/hf_transformers_qwen3')
    from tokenizers import Tokenizer

SEED=12030417
MODEL=Path(os.environ.get('QWEN_BASE','/data/250010109/model_cache/Qwen3-0.6B-Base-official'))
TRAIN_COUNTS=(2288,1136,432,144)
RAW_REL=re.compile(r'^([@#]) (\w+) \[ (\w+) \] -> (\w+)\.$')
RAW_MAP=re.compile(r'^([&%]) (\w+) / (\w+) = (\w+) , (\w+)\.$')
RAW_FILL=re.compile(r'^~ (\w+) / (\w+) : (\w+)\.$')


def digest(path):
    h=sha256()
    with path.open('rb') as f:
        for part in iter(lambda:f.read(1<<20),b''):h.update(part)
    return h.hexdigest()


def dump(path,value):
    tmp=path.with_suffix(path.suffix+'.partial')
    tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n');tmp.replace(path)


class Codec:
    def __init__(self):
        self.tok=Tokenizer.from_file(str(MODEL/'tokenizer.json'))
        self.pad=self.tok.token_to_id('<|endoftext|>')
        self.answers=np.array([self.one(' '+w) for w in CODES],np.int32)
        assert len(np.unique(self.answers))==16
        assert all(len(self.ids(w))==1 for w in CODES)

    @lru_cache(maxsize=131072)
    def ids(self,text):
        return tuple(self.tok.encode(text,add_special_tokens=False).ids)

    def one(self,text):
        ids=self.ids(text)
        if len(ids)!=1:raise ValueError((text,ids))
        return ids[0]


def plan(counts,rng):
    """Every exact question has 16 equally frequent gold answers, including name code."""
    rows=[]
    for family in range(4):
        for shell,n in enumerate(counts):
            assert n%16==0
            for _ in range(n//16):
                person=str(rng.choice(PEOPLE_CODES))
                partition=rng.permutation(16).reshape(4,4)
                for quartet in partition:
                    for gold in range(4):
                        rows.append((family,shell,person,quartet.tolist(),gold))
    rng.shuffle(rows)
    return rows


def filler_bank(codec):
    left=('AX','BX','CX','DX','EX','FX','GX','MX','PX','RX','SX','TX','ZX')
    middle=('mix','pin','peg','tab','hub','bit','pod','fan')
    right=('red','tan','ash','ink','oak','elm','fir','wax')
    bank=[]
    for x,y,z in itertools.product(left,middle,right):
        line=f'~ {x} / {y} : {z} |.'
        if len(codec.ids(line+'\n'))==8:bank.append(line)
    assert len(bank)>=64
    return bank


def dossier(src,spec,idx,rng):
    f,s,alias,choices,gold=spec
    people=src['people']
    labels=[alias,*rng.choice([x for x in PEOPLE_CODES if x!=alias],2,replace=False).tolist()]
    people_order=rng.permutation(3)
    people=[people[int(i)] for i in people_order]
    # Sample one of the original E03 middle entities per relation type; placement
    # is independent of family, so an intermediate's old semantic class is not a cue.
    roster=[str(rng.choice(pool)) for pool in src['entities']];rng.shuffle(roster)
    route0=rng.permutation(4)[:3].tolist()
    route1=[i^2 for i in route0]
    first=[route0,route1]
    y0=rng.permutation(4).tolist();y1=[0]*4
    for group,other in (((0,2),(1,3)),((1,3),(0,2))):
        assigned=rng.permutation([y0[i] for i in other])
        for i,v in zip(group,assigned):y1[i]=int(v)
    maps=[y0,y1]
    u=first[f//2][0];old=maps[f%2][u]
    relabel=lambda v:gold if v==old else old if v==gold else v
    maps=[[relabel(c) for c in row] for row in maps]
    a,b=CUES[0][f//2],CUES[1][f%2]
    question=TEMPLATES[s].format(p=alias,a=a,b=b)
    noise=[str(rng.choice(src['entities'][i])) for i in range(4)]
    return dict(id=f"{src['split']}-{idx:05d}",split=src['split'],row_id=idx,source_e03_id=src['id'],
                source_people=src['people'],source_entities=src['entities'],family_id=f,shell_id=s,frequency=FREQ[s],combo_id=4*f+s,
                people=people,person=people[0],query_alias=alias,aliases=labels,entities=roster,first_routes=first,second_routes=maps,
                choices=[CODES[x] for x in choices],gold_index=gold,answer=CODES[choices[gold]],middle=u,u=roster[u],u_choices=roster,
                question=question,cue_parts=[a,b],noise=noise,order=rng.permutation(14).tolist())


def render(doc,variant):
    f=doc['family_id'];u=doc['middle'];m=[x.copy() for x in doc['second_routes']]
    if variant=='key_edit':
        i,j=u,u^2;m[f%2][i],m[f%2][j]=m[f%2][j],m[f%2][i]
    if variant in ('irrel_edit','matched_ctrl_edit'):
        i,j=u^1,u^3;m[f%2][i],m[f%2][j]=m[f%2][j],m[f%2][i]
    lines=[];ents=doc['entities'];choices=doc['choices']
    for j,p in enumerate(doc['people']):
        for q,tag in enumerate(FIRST):
            lines.append(f"{tag} {p} [ {doc['aliases'][j]} ] -> {ents[doc['first_routes'][q][j]]}.")
    for j,tag in enumerate(SECOND):
        for i in (0,2):
            a,b=i,i+1
            if variant.startswith('matched_ctrl_') and j==f%2:a,b=b,a
            lines.append(f'{tag} {ents[a]} / {ents[b]} = {choices[m[j][a]]} , {choices[m[j][b]]}.')
    for j,word in enumerate(doc['noise']):
        lines.append(f"~ {doc['aliases'][j%3]} / {word} : {doc['people'][(j+1)%3]}.")
    return [lines[i] for i in doc['order']]


def parse_question(question):
    for s,q in enumerate(TEMPLATES):
        pattern=re.escape(q)
        for name in ('a','b','p'):
            pattern=pattern.replace(re.escape('{'+name+'}'), '(?P<'+name+'>[a-zA-Z]+)')
        parsed=re.fullmatch(pattern,question)
        if parsed:
            a,b,p=parsed['a'],parsed['b'],parsed['p']
            if a not in CUES[0] or b not in CUES[1] or p not in PEOPLE_CODES:raise ValueError(question)
            return 2*CUES[0].index(a)+CUES[1].index(b),s,p
    raise ValueError(question)


def solve(lines,question,codec):
    """Recover all routes and gold evidence solely from serialized text."""
    family,shell,alias=parse_question(question)
    first=[{},{}];second=[{},{}];offset=0
    for sentence in lines:
        ids=codec.ids(sentence+'\n')
        if match:=RAW_REL.fullmatch(sentence):
            tag,person,subject,ent=match.groups()
            loc=ids.index(codec.one(' '+ent))
            tab=first[FIRST.index(tag)];assert subject not in tab
            tab[subject]=(ent,offset+loc)
        elif match:=RAW_MAP.fullmatch(sentence):
            tag,x,y,v,w=match.groups()
            tab=second[SECOND.index(tag)]
            for ent,value in ((x,v),(y,w)):
                assert ent not in tab and value in CODES
                tab[ent]=(value,offset+ids.index(codec.one(' '+value)))
        else:
            assert RAW_FILL.fullmatch(sentence),sentence
        offset+=len(ids)
    assert all(len(a)==3 for a in first) and all(len(a)==4 for a in second)
    assert set(first[0])==set(first[1])
    for person in first[0]:
        alternatives=[second[b][first[a][person][0]][0] for a,b in itertools.product(range(2), repeat=2)]
        assert len(set(alternatives))==4
    paths=[second[b][first[a][alias][0]][0] for a,b in itertools.product(range(2), repeat=2)]
    u,up=first[family//2][alias];gold,vp=second[family%2][u]
    return family,shell,alias,u,gold,[up,vp],paths,offset


def snapshot(path,rows,feed,distance,pad):
    length=max(len(row['ids']) for row in rows)+distance
    ids=np.full((len(rows),length),pad,dtype=np.int32)
    fields=('family_id','shell_id','frequency','combo_id','labels','source_global_labels','answer_ids','choices','middle',
            'u_ids','u_choices','evidence_pos','path_answer_ids','row_id','insert_pos','lengths')
    columns={k:[] for k in fields}
    for i,r in enumerate(rows):
        import_ids=r['ids'];pos=r['insert_pos']
        words=import_ids[:pos]+feed[i][:distance]+import_ids[pos:] if distance else import_ids
        ids[i,:len(words)]=words
        for name in fields:
            columns[name].append(len(words) if name=='lengths' else r[name])
    arr={k:np.asarray(v,dtype=np.int32) for k,v in columns.items()}
    arr['global_labels']=arr.pop('source_global_labels')
    tmp=path.with_suffix('.partial')
    with tmp.open('wb') as f:np.savez_compressed(f,input_ids=ids,**arr)
    tmp.replace(path)


def build(out):
    out.mkdir(parents=True,exist_ok=True)
    codec=Codec();fillers=filler_bank(codec)
    prior=json.loads((E03/'data_manifest.json').read_text())['file_sha256']
    assert all(digest(E03/(s+'.jsonl'))==prior[s+'.jsonl'] for s in ('train','val','test'))
    wordmap=dict(zip(CODES,codec.answers.tolist()))
    dump(out/'vocab.json',dict(codes=CODES,codebook_ids=codec.answers.tolist(),bare_ids=[codec.one(w) for w in CODES]))
    manifest=dict(version=1,seed=SEED,tokenizer=str(MODEL/'tokenizer.json'),tokenizer_sha256=digest(MODEL/'tokenizer.json'),
        codebook=CODES,codebook_ids=codec.answers.tolist(),answer_ids=codec.answers.tolist(),pad_id=codec.pad,
        e03_sources={s:prior[s+'.jsonl'] for s in ('train','val','test')},splits={},split_indices={'calibration':[0,1024],'validation':[1024,2048]},
        evidence='two original proof value token indices, zero-based, hosted before all distance fillers',
        candidates='the four unordered valid terminal codes occur in both fact tables; candidate list and labels are never serialized in the question',
        path_order=[[a,b] for a,b in itertools.product(range(2),repeat=2)])
    all_hashes=set();all_dossiers=set();sample={}
    primary_files={'vocab.json'}
    for splitidx,split in enumerate(('train','val','test')):
        rng=np.random.default_rng(SEED+splitidx)
        specs=plan(TRAIN_COUNTS,rng) if split=='train' else (plan([64]*4,rng)+plan([64]*4,rng) if split=='val' else plan([256]*4,rng))
        variants=VARIANTS if split!='train' else ('orig',)
        cases={v:[] for v in variants};feed=[];q_balance=defaultdict(Counter);offered=defaultdict(Counter)
        input_size=len(specs);tmp=out/(split+'.jsonl.partial')
        with (E03/(split+'.jsonl')).open() as read,tmp.open('w') as write:
            for idx,(line,spec) in enumerate(zip(read,specs)):
                src=json.loads(line);d=dossier(src,spec,idx,rng);assert d['source_e03_id']==src['id']
                f,s,p=spec[:3];words=d['choices'];q=d['question'];assert not any(w.lower() in q.lower() for w in CODES)
                versions={};uu=[codec.one(' '+k) for k in d['u_choices']]
                for v in variants:
                    lines=render(d,v);sol_f,sol_s,alias,u,g,pos,paths,insert=solve(lines,q,codec)
                    assert (sol_f,sol_s,alias,u)==(f,s,p,d['u']) and (g==d['answer'])==(v!='key_edit')
                    assert set(paths)==set(words)
                    prompt='\n'.join(lines)+'\n? '+q+'\nAnswer:'
                    ids=codec.ids(prompt)
                    assert len(ids)>insert and ids[-1]==codec.one(':') and ids[0]!=codec.pad
                    assert ids[pos[0]]==codec.one(' '+u) and ids[pos[1]]==wordmap[g]
                    fp=sha256(prompt.encode()).hexdigest();assert fp not in all_hashes;all_hashes.add(fp)
                    if v=='orig':
                        dossier_hash=sha256('\n'.join(sorted(lines)).encode()).hexdigest();assert dossier_hash not in all_dossiers;all_dossiers.add(dossier_hash)
                    row=dict(ids=ids,**{k:d[k] for k in ('family_id','shell_id','frequency','combo_id','middle','row_id')},
                             labels=words.index(g),source_global_labels=CODES.index(g),answer_ids=wordmap[g],choices=[wordmap[k] for k in words],
                             u_ids=codec.one(' '+u),u_choices=uu,evidence_pos=pos,path_answer_ids=[wordmap[k] for k in paths],insert_pos=insert,
                             lengths=len(ids))
                    cases[v].append(row)
                    versions[v]=dict(text=prompt,answer=g,evidence_pos=pos,edit_pos=[],path_answers=paths,fingerprint=fp)
                if split!='train':
                    o,k,n,c,e=[cases[v][-1]['ids'] for v in VARIANTS]
                    assert len(o)==len(k)==len(n)==len(c)==len(e) and all(Counter(o)==Counter(a) for a in (k,n,c,e))
                    for v,x,y in [('key_edit',o,k),('irrel_edit',o,n),('matched_ctrl_edit',c,e)]:
                        positions=[i for i,(a,b) in enumerate(zip(x,y)) if a!=b];assert len(positions)==2
                        versions[v]['edit_pos']=positions
                    kp=versions['key_edit']['edit_pos'];ip=versions['irrel_edit']['edit_pos'];ep=versions['matched_ctrl_edit']['edit_pos']
                    assert kp==ep and all(abs(a-b)==2 for a,b in zip(kp,ip))
                foilset=tuple(words);q_balance[q][d['answer']]+=1;offered[q,foilset][d['answer']]+=1
                d['filler']=rng.choice(fillers,32,replace=False).tolist() if split!='train' else []
                feed.append(tuple(itertools.chain.from_iterable(codec.ids(x+'\n') for x in d['filler'])))
                if split!='train':assert len(feed[-1])==256
                d['versions']=versions;d['text']=d['prompt']=versions['orig']['text'];d['evidence_pos']=versions['orig']['evidence_pos'];d['path_answers']=versions['orig']['path_answers']
                d['labels']=spec[-1];d['answer_ids']=wordmap[d['answer']]
                if split=='test' and s==3 and f not in sample:sample[f]=d
                write.write(json.dumps(d,ensure_ascii=False,separators=(',',':'))+'\n')
        assert len(cases['orig'])==input_size
        tmp.replace(out/(split+'.jsonl'))
        primary_files.add(split+'.jsonl')
        for tab,count in ((q_balance,16),(offered,4)):
            assert all(len(set(dis.values()))==1 and len(dis)==count for dis in tab.values())
        lengths=np.asarray([k['lengths'] for k in cases['orig']])
        manifest['splits'][split]=dict(n=input_size,distinct_exact_questions=len(q_balance),distinct_question_quartets=len(offered),
            question_only_optimum_16=1/16,question_and_ordered_options_optimum_4=.25,min_tokens=int(lengths.min()),max_tokens=int(lengths.max()),
            counts=[[sum(r['family_id']==f and r['shell_id']==s for r in cases['orig']) for s in range(4)] for f in range(4)])
        for v in variants:
            for dist in ((0,128,256) if split!='train' else (0,)):
                name=filename(split,v,dist)
                snapshot(out/name,cases[v],feed,dist,codec.pad)
                primary_files.add(name)
        print(split,'ready',input_size,int(lengths.min()),int(lengths.max()),flush=True)
    manifest['original_unique_archives']=len(all_dossiers);manifest['short_view_fingerprints']=len(all_hashes)
    manifest['file_sha256']={name:digest(out/name) for name in sorted(primary_files)}
    dump(out/'data_manifest.json',manifest)
    dump(out/'case_selection.json',dict(rule='first rare test row by row ID for each family, frozen without predictions',cases=[dict(family=f,row_id=d['row_id'],id=d['id']) for f,d in sorted(sample.items())]))
    text=['# 四种冲突检索路径的真实例题','本表在模型评分前选取每族行号最小的稀有问法。两个符号分别选择第一跳和第二跳的表。所有分支在每道题中都落入同一组四个候选代码。']
    for f,d in sorted(sample.items()):
        opts='、'.join(d['choices']);paths='、'.join(d['path_answers'])
        text.extend([f"## F{f}　{d['id']}（来自 E03 {d['source_e03_id']}）",f"查询「{d['question']}」选中 {d['person']}（别名 {d['query_alias']}），第一跳为 {d['u']}。本题四个评分候选为 {opts}，题面不提供候选清单。四条路径按固定顺序分别给出 {paths}。"])
        for v in VARIANTS:
            r=d['versions'][v]
            text.extend([f"### {v}　答案 {r['answer']}",f"证据位 {r['evidence_pos']}，更改位 {r['edit_pos']}。",'\n'.join(['```text',r['text'],'```'])])
    (out/'sample_cases.md').write_text('\n\n'.join(text)+'\n')
    print('dataset complete',len(all_dossiers),flush=True)


if __name__=='__main__':
    arg=argparse.ArgumentParser();arg.add_argument('--out',type=Path,default=ROOT);build(arg.parse_args().out)
