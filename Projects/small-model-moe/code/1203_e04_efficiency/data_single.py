"""A separate, single-assertion-per-sentence rendering of the four conflicting paths."""
import argparse
from collections import Counter,defaultdict
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

from data_generate import Codec,SEED,digest,dossier,dump,filler_bank,plan,snapshot
from data_cue import audit_vocab,literal
from data_panel import CODES,ROOT,VARIANTS,filename


SINGLE=ROOT.parent/'data_qwen_single'
SIGNPOST=ROOT.parent/'data_qwen_signpost'
LEGEND=ROOT.parent/'data_qwen_legend'
FILE_GUIDE='File guide. vk means home. zf means work. xj means red. qp means blue.'
FIRST_NAMES=('home','work')
LAST_NAMES=('red','blue')
V2_SEED=SEED+402000


def records(doc,v):
    family=doc['family_id'];u=doc['middle'];table=np.array(doc['second_routes'])
    if v in ('key_edit','irrel_edit','matched_ctrl_edit'):
        x=u if v=='key_edit' else u^1
        table[family%2,[x,x^2]]=table[family%2,[x^2,x]]
    entries=doc['entities'];options=doc['choices'];rows=[]
    for person,(name,alias) in enumerate(zip(doc['people'],doc['aliases'])):
        for t,tag in enumerate(FIRST_NAMES):
            ent=entries[doc['first_routes'][t][person]]
            rows.append([f'The {tag} file sends {alias} ({name}) to {ent}.'])
    for t,color in enumerate(LAST_NAMES):
        for i in (0,2):
            j,k=(i+1,i) if v.startswith('matched_ctrl') and t==family%2 else (i,i+1)
            rows.append([f'The {color} file gives {entries[j]} the code {options[table[t,j]]}.',
                         f' {options[table[t,k]]} is the code for {entries[k]} in the {color} file.'])
    for j,term in enumerate(doc['noise']):
        rows.append([f"~ {doc['aliases'][j%3]} / {term} : {doc['people'][(j+1)%3]}."])
    lines=[s for i in doc['order'] for s in rows[i]]
    paths=[options[table[t,doc['first_routes'][w][0]]] for w,t in itertools.product(range(2),repeat=2)]
    return lines,paths


def sources(original):
    people=set();entities=[set() for _ in range(4)];seen=set()
    for s in ('train','val','test','course_reserve1','course_reserve2'):
        with (original/(s+'.jsonl')).open() as f:
            for line in f:
                d=json.loads(line);people.update(d['source_people']);raw=d['source_entities']
                for pool,values in zip(entities,raw):pool.update(values)
                seen.add(tuple(sorted(d['source_people']+list(itertools.chain.from_iterable(raw)))))
    return sorted(people),[sorted(x) for x in entities],seen


def instruction(family):
    return f'Use the {FIRST_NAMES[family//2]} file first and the {LAST_NAMES[family%2]} file second.'


def documents(split,original,population,fillers,seed=V2_SEED):
    if split in ('train','test'):
        with (original/(split+'.jsonl')).open() as f:
            for line in f:yield json.loads(line)
        return
    people,pools,seen=population
    rng=np.random.default_rng(seed+('val','course_reserve1','course_reserve2').index(split))
    specs=plan([64]*4,rng)+plan([64]*4,rng) if split=='val' else plan([0,0,0,64],rng)
    for idx,s in enumerate(specs):
        while True:
            group=rng.choice(people,3,replace=False).tolist();es=[rng.choice(pool,4,replace=False).tolist() for pool in pools]
            key=tuple(sorted(group+list(itertools.chain.from_iterable(es))))
            if key not in seen:break
        seen.add(key)
        src=dict(id=None,split=split,people=group,entities=es)
        doc=dossier(src,s,idx,rng);doc['source_e03_id']=None
        doc['source_population']='independent single-sentence version draw; entity bag excluded from every prior split and reserve'
        doc['filler']=rng.choice(fillers,32,replace=False).tolist() if split=='val' else []
        yield doc


def locate(doc,lines,paths,codec):
    f=doc['family_id'];u=doc['u'];ans=paths[f];tag=FIRST_NAMES[f//2];color=LAST_NAMES[f%2]
    a=f"The {tag} file sends {doc['query_alias']} ({doc['person']}) to {u}."
    b=f'The {color} file gives {u} the code {ans}.'
    reverse=f' {ans} is the code for {u} in the {color} file.'
    positions=[-1,-1];n=0
    for line in lines:
        ids=codec.ids(line+'\n')
        if line==a:positions[0]=n+len(ids)-2
        if line==b:positions[1]=n+len(ids)-2
        if line==reverse:positions[1]=n
        n+=len(ids)
    assert min(positions)>=0
    return n,positions


def generate(root,original=ROOT,signpost=False,legend=False):
    if signpost and legend:raise ValueError('Choose one text condition')
    root.mkdir(exist_ok=True,parents=True);codec=Codec();fillers=filler_bank(codec);population=sources(original)
    seed=V2_SEED+300000*int(signpost)+600000*int(legend)
    if signpost or legend:
        assert len({len(codec.ids(instruction(f)+'\n')) for f in range(4)})==1
        extra=[(SINGLE,p) for p in ('val','course_reserve1','course_reserve2')]
        if legend:
            extra.extend((SIGNPOST,p) for p in ('val','course_reserve1','course_reserve2','auto_reserve1','auto_reserve2','diagnostic'))
        for dr,prev in extra:
            with (dr/(prev+'.jsonl')).open() as file:
                for line in file:
                    d=json.loads(line);population[2].add(tuple(sorted(d['source_people']+list(itertools.chain.from_iterable(d['source_entities'])))))
    manifest0=json.loads((original/'data_manifest.json').read_text())
    assert all(digest(original/(s+'.jsonl'))==manifest0['file_sha256'][s+'.jsonl'] for s in ('train','test'))
    answers=dict(zip(CODES,codec.answers.tolist()));files={'vocab.json'};bins={}
    audit_vocab(root,codec)
    dump(root/'vocab.json',json.loads((original/'vocab.json').read_text()))
    for split in ('train','val','course_reserve1','course_reserve2','test'):
        pairs=('orig','key_edit') if split=='train' or split.startswith('course_') else VARIANTS
        store={v:[] for v in pairs};rowq=defaultdict(Counter);opt=defaultdict(Counter);feed=[];swap=[];summary=Counter();longs=split in ('val','test')
        partial=root/(split+'.jsonl.partial');distances=(0,128,256) if longs else (0,)
        with partial.open('w') as target:
            for i,doc in enumerate(documents(split,original,population,fillers,seed)):
                assert doc['row_id']==i and doc['split']==split
                doc['question']=literal(doc)
                q=doc['question'];f=doc['family_id'];s=doc['shell_id'];options=doc['choices'];middle=doc['u'];base_ans=doc['answer']
                assert not any(code.lower() in q.lower() for code in CODES)
                if signpost:
                    guide=instruction(f);doc['signpost']=guide
                    assert not any(word.lower() in guide.lower().strip('.').split() for word in (*CODES,middle,doc['query_alias']))
                else:guide=''
                if legend:
                    doc['global_legend']=FILE_GUIDE
                    assert not any(word.lower() in FILE_GUIDE.lower().replace('.','').split() for word in (*CODES,middle,doc['query_alias']))
                aliases=[codec.one(' '+w) for w in doc['u_choices']];choices=[answers[w] for w in options]
                variants={};rowq[q][base_ans]+=1;opt[q,tuple(options)][base_ans]+=1;summary[f,s]+=1
                for v in pairs:
                    lines,paths=records(doc,v);assert len(lines)==18 and set(paths)==set(options)
                    gold=paths[f];assert (gold==base_ans)==(v!='key_edit')
                    text='\n'.join(lines)+('\n'+FILE_GUIDE if legend else '')+'\n? '+q+('\n'+guide if guide else '')+'\nAnswer:';ids=codec.ids(text);insert,positions=locate(doc,lines,paths,codec)
                    if legend:insert+=len(codec.ids(FILE_GUIDE+'\n'))
                    assert ids[positions[0]]==codec.one(' '+middle) and ids[positions[1]]==answers[gold]
                    row=dict(ids=ids,**{k:doc[k] for k in ('family_id','shell_id','frequency','combo_id','middle','row_id')},
                             labels=options.index(gold),source_global_labels=CODES.index(gold),answer_ids=answers[gold],choices=choices,
                             u_ids=codec.one(' '+middle),u_choices=aliases,evidence_pos=positions,path_answer_ids=[answers[c] for c in paths],insert_pos=insert)
                    store[v].append(row);variants[v]=dict(text=text,answer=gold,evidence_pos=positions,path_answers=paths,edit_pos=[],fingerprint=hashlib.sha256(text.encode()).hexdigest())
                orig=store['orig'][-1]['ids'];key=store['key_edit'][-1]['ids']
                def delta(a,b):
                    assert len(a)==len(b) and Counter(a)==Counter(b)
                    pts=[j for j,(x,y) in enumerate(zip(a,b)) if x!=y];assert len(pts)==2
                    return pts
                kp=delta(orig,key);variants['key_edit']['edit_pos']=kp;swap.append(kp)
                if longs:
                    kp2=delta(orig,store['irrel_edit'][-1]['ids']);aligned=delta(store['matched_ctrl_orig'][-1]['ids'],store['matched_ctrl_edit'][-1]['ids'])
                    assert all(abs(a-b)==2 for a,b in zip(kp,kp2)) and kp==aligned
                    assert Counter(orig)==Counter(store['matched_ctrl_orig'][-1]['ids'])
                    variants['irrel_edit']['edit_pos']=kp2;variants['matched_ctrl_edit']['edit_pos']=aligned
                doc['versions']=variants;doc['text']=doc['prompt']=variants['orig']['text'];doc['evidence_pos']=variants['orig']['evidence_pos'];doc['path_answers']=variants['orig']['path_answers']
                doc['labels']=options.index(base_ans);doc['answer_ids']=answers[base_ans]
                feed.append(tuple(itertools.chain.from_iterable(codec.ids(x+'\n') for x in doc['filler'])))
                if longs:assert len(feed[-1])==256
                target.write(json.dumps(doc,ensure_ascii=False,separators=(',',':'))+'\n')
        partial.replace(root/(split+'.jsonl'));files.add(split+'.jsonl')
        for data,k in ((rowq,16),(opt,4)):
            assert all(len(v)==k and len(set(v.values()))==1 for v in data.values())
        for variant,rows in store.items():
            for dist in distances:
                file=filename(split,variant,dist);snapshot(root/file,rows,feed,dist,codec.pad);files.add(file)
                if variant=='key_edit' and split=='train':
                    with np.load(root/file) as current:z=dict(current)
                    z['edit_pos']=np.asarray(swap,np.int16);z['complementary_edit_pos']=np.where(z['edit_pos'][:,0]==z['evidence_pos'][:,1],z['edit_pos'][:,1],z['edit_pos'][:,0])
                    temp=root/(file+'.partial')
                    with temp.open('wb') as buf:np.savez_compressed(buf,**z)
                    temp.replace(root/file)
        bins[split]=dict(n=len(feed),counts=[[summary[f,s] for s in range(4)] for f in range(4)],min_tokens=min(len(r['ids']) for r in store['orig']),max_tokens=max(len(r['ids']) for r in store['orig']))
        print('written',split,bins[split],flush=True)
    dump(root/'case_selection.json',json.loads((original/'case_selection.json').read_text()))
    dump(root/'data_manifest.json',dict(version='static-four-rule-legend-v4' if legend else 'single-sentence-signpost-v3' if signpost else 'single-sentence-v2',tokenizer=manifest0['tokenizer'],tokenizer_sha256=manifest0['tokenizer_sha256'],
         source_data_manifest_sha256=digest(original/'data_manifest.json'),train_test_source=json.loads((original/'data_manifest.json').read_text())['e03_sources'],
         validation_seed=seed,splits=bins,split_indices={'calibration':[0,1024],'validation':[1024,2048]},codebook=CODES,codebook_ids=codec.answers.tolist(),
         answer_ids=codec.answers.tolist(),pad_id=codec.pad,file_sha256={name:digest(root/name) for name in sorted(files)},
         public_signpost=signpost,constant_lookup_legend=FILE_GUIDE if legend else None,candidate_scope='four uniformly permuted scored codes; candidate list, intermediate and gold absent from query; selected files disclosed only in the per-case signpost condition',
         evidence='two original 0-based token coordinates; train_key_edit adds exact edit_pos and complementary_edit_pos',
         distance='two adjacent one-assertion fact lines put a sentence-final and following sentence-initial code exactly two tokens apart; cross-reference matching coordinates equal'))


if __name__=='__main__':
    arg=argparse.ArgumentParser();arg.add_argument('--out',type=Path);arg.add_argument('--signpost',action='store_true');arg.add_argument('--legend',action='store_true');args=arg.parse_args()
    generate(args.out or (LEGEND if args.legend else SIGNPOST if args.signpost else SINGLE),signpost=args.signpost,legend=args.legend)
