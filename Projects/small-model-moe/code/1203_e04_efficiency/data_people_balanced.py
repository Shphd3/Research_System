"""Counterbalance all four queried people within exactly the same dossier and rule."""
from collections import Counter,defaultdict
import hashlib
import itertools
import json
from pathlib import Path
import re
import numpy as np
from data_audit import sha_file
from data_control_sources import RUN,write_json,read_json
from data_generate import Codec,digest,filler_bank,snapshot
from data_panel import CODES,CUES,PEOPLE_CODES,VARIANTS,filename
from data_cue import literal
from data_person_generate import source_population
from data_single import FIRST_NAMES,LAST_NAMES

OUT=RUN/'data_qwen_balanced_people'
SEED=1204200167
SPLITS=('train','val','course_reserve1','course_reserve2','test')
ROWS={'train':(2288,1136,432,144),'val':(128,)*4,'test':(256,)*4,'course_reserve1':(0,0,0,64),'course_reserve2':(0,0,0,64)}
FREQ=(16,8,3,1)


def plans(counts,rng,atomics,seed):
    """The same literal question sees both code pairs within each ordered quartet."""
    allworld=[]
    pool=np.random.default_rng(seed+5227).permutation(CODES).reshape(4,4)
    for f,s in itertools.product(range(4),range(4)):
        n=counts[s]
        if not n:continue
        assert n%16==0
        nclosure=n//16
        nset=min(4,nclosure//2)
        for j in range(nset):
            quartet=pool[(j+2*(s%2))%4].tolist()
            n_here=nclosure//nset+int(j<nclosure%nset)
            groups=[2]*(n_here//2)
            if n_here%2:groups[-1]+=1
            for m in groups:
                pair=rng.choice(atomics,2*m,replace=False).reshape(m,2)
                for i in range(m):
                    previous=(i-1)%m
                    aliases=[pair[i,0],pair[previous,0],pair[i,1],pair[previous,1]]
                    allworld.append((f,s,aliases,quartet))
    rng.shuffle(allworld)
    return allworld


def new_world(spec,rng,pop,fillers,long,worldno,tag):
    f,s,aliases,candidates=spec;people,entity_pools,seen=pop
    while True:
        names=rng.choice(people,4,replace=False).tolist();groups=[rng.choice(xs,4,replace=False).tolist() for xs in entity_pools]
        bucket=tuple(sorted(names+list(itertools.chain.from_iterable(groups))))
        if bucket in seen or set(names)&set(itertools.chain.from_iterable(groups)):continue
        break
    seen.add(bucket);entities=[str(rng.choice(xs)) for xs in groups];rng.shuffle(entities)
    a=int(rng.integers(4));b=int(rng.choice([a^1,a^3]))
    t0=np.array([a,b,a^2,b^2]);first=np.stack([t0,t0^2])
    y0=rng.permutation(4);y1=np.zeros(4,int)
    for a,b in (((0,2),(1,3)),((1,3),(0,2))):y1[list(a)]=rng.permutation(y0[list(b)])
    second=np.stack((y0,y1));before=second[f%2,first[f//2]]
    rename=np.empty(4,int);rename[before]=np.arange(4);second=rename[second]
    assert np.array_equal(second[f%2,first[f//2]],np.arange(4))
    # These irrelevant lines contain nobody from the four factual records.
    random_names=rng.choice([a for a in people if a not in names and a not in entities],4,replace=False).tolist()
    nonactors=rng.choice([a for a in PEOPLE_CODES if a not in aliases],4,replace=False).tolist()
    noise=[f'~ {a} / {rng.choice(group)} : {nm}.' for a,nm,group in zip(nonactors,random_names,groups)]
    # A filler alias is never one of the actual actors in that world.
    fs=rng.choice([line for line in fillers if line.split()[1] not in aliases],32,replace=False).tolist() if long else []
    return dict(closure_id=f'four-{tag}-{worldno:05}',family_id=f,shell_id=s,combo_id=4*f+s,frequency=FREQ[s],
        aliases=aliases,people=names,source_people=names,source_entities=groups,entities=entities,u_choices=entities,choices=candidates,
        first_routes=first.tolist(),second_routes=second.tolist(),noise_lines=noise,order=rng.permutation(16).tolist(),filler=fs,
        cue_parts=[CUES[0][f//2],CUES[1][f%2]])


def closure_state(world,state):
    # The two disjoint, commuting exchanges generate all four selected-file
    # tables. The first-hop routes, every distracting fact and order are fixed.
    w=dict(world)
    second=np.asarray(w['second_routes']).copy()
    selected=w['family_id']%2
    for parity in (0,1):
        if state&(1<<parity):
            other=parity^2
            second[selected,[parity,other]]=second[selected,[other,parity]]
    w.update(world_id=f"{world['closure_id']}-{state}",closure_state=state,second_routes=second.tolist())
    return w


def layout(w,actor,view):
    f=w['family_id'];u=w['first_routes'][f//2][actor];second=np.array(w['second_routes']);choices=w['choices'];e=w['entities']
    if view in ('key_edit','irrel_edit','matched_ctrl_edit'):
        v=u if view=='key_edit' else u^1
        second[f%2,[v,v^2]]=second[f%2,[v^2,v]]
    groups=[]
    for j in range(4):
        for t in (0,1):
            groups.append([f"The {FIRST_NAMES[t]} file sends {w['aliases'][j]} ({w['people'][j]}) to {e[w['first_routes'][t][j]]}."])
    for t,tag in enumerate(LAST_NAMES):
        for i in (0,2):
            j,k=(i+1,i) if view.startswith('matched_ctrl') and t==f%2 else (i,i+1)
            groups.append([f"The {tag} file gives {e[j]} the code {choices[second[t,j]]}.",
                           f" {choices[second[t,k]]} is the code for {e[k]} in the {tag} file."])
    groups.extend([[l] for l in w['noise_lines']])
    lines=[l for i in w['order'] for l in groups[i]]
    key=FIRST_NAMES[f//2];color=LAST_NAMES[f%2];name=w['aliases'][actor]
    path=[choices[second[t,w['first_routes'][r][actor]]] for r,t in itertools.product(range(2),repeat=2)]
    assert len(set(path))==4
    y=path[f]
    return lines,e[u],y,path,(f"The {key} file sends {name} ({w['people'][actor]}) to {e[u]}.",
            f"The {color} file gives {e[u]} the code {y}.",f" {y} is the code for {e[u]} in the {color} file.")


def render(w,actor,view,codec,rowid):
    lines,u,y,paths,need=layout(w,actor,view)
    d={**w,'query_alias':w['aliases'][actor]};q=literal(d)
    prefix='\n'.join(lines)+'\n';text=prefix+'? '+q+'\nAnswer:'
    ids=[];evidence=[-1,-1]
    for line in lines:
        piece=codec.ids(line+'\n')
        if line==need[0]:evidence[0]=len(ids)+len(piece)-2
        if line==need[1]:evidence[1]=len(ids)+len(piece)-2
        if line==need[2]:evidence[1]=len(ids)
        ids.extend(piece)
    insert=len(ids);ids+=codec.ids('? '+q+'\nAnswer:');assert min(evidence)>=0
    assert ids[evidence[0]]==codec.one(' '+u) and ids[evidence[1]]==codec.one(' '+y)
    row=dict(ids=tuple(ids),row_id=rowid,family_id=w['family_id'],shell_id=w['shell_id'],frequency=w['frequency'],combo_id=w['combo_id'],middle=w['entities'].index(u),
        u_ids=codec.one(' '+u),u_choices=[codec.one(' '+v) for v in w['entities']],labels=w['choices'].index(y),source_global_labels=CODES.index(y),answer_ids=codec.one(' '+y),
        choices=[codec.one(' '+v) for v in w['choices']],evidence_pos=evidence,path_answer_ids=[codec.one(' '+v) for v in paths],insert_pos=insert)
    record=dict(text=text,answer=y,u=u,question=q,evidence_pos=evidence,all_paths=paths,edit_pos=[],fingerprint=hashlib.sha256(text.encode()).hexdigest())
    return row,record


def generate(split,pop,codec,fillers):
    ix=SPLITS.index(split);rng=np.random.default_rng(SEED+ix);atomics=[a for a in PEOPLE_CODES if len(codec.ids(' '+a))==1]
    variant=('orig','key_edit') if split=='train' or split.startswith('course_') else VARIANTS
    long=split in ('test','val');shape={v:[] for v in variant};foods=[];world_ids=[];query_actors=[];closures=[];states=[]
    plans_in=[]
    if split=='val':plans_in=[('calibration',plans([64]*4,rng,atomics,SEED+1210)),('validation',plans([64]*4,rng,atomics,SEED+1310))]
    else:plans_in=[(split,plans(ROWS[split],rng,atomics,SEED+ix*2001))]
    raw=OUT/(split+'.jsonl');tmp=raw.with_suffix('.partial');rid=0;worlds=0;nclosures=0
    with tmp.open('w') as target:
        for scope,plan in plans_in:
            buckets=[]
            for spec in plan:
                closure_index=nclosures;seed_world=new_world(spec,rng,pop,fillers,long,closure_index,scope);nclosures+=1
                for state in range(4):
                    wi_here=worlds;w=closure_state(seed_world,state);worlds+=1
                    for actor in rng.permutation(4):buckets.append((w,int(actor),wi_here,closure_index))
            rng.shuffle(buckets)
            for w,actor,world_index,closure_index in buckets:
                source=dict(w);f=w['family_id'];s=w['shell_id'];alias=w['aliases'][actor];vs={}
                source.update(split=split,partition=scope,id=f'four-{split}-{rid:05}',row_id=rid,world_index=world_index,closure_index=closure_index,query_actor=actor,query_alias=alias,
                    person=w['people'][actor],u=w['entities'][w['first_routes'][f//2][actor]],middle=w['first_routes'][f//2][actor],source_e03_id=None)
                for v in variant:
                    row,doc=render(w,actor,v,codec,rid);shape[v].append(row);vs[v]=doc
                    if v=='orig':
                        source.update(text=doc['text'],prompt=doc['text'],question=doc['question'],answer=doc['answer'],labels=row['labels'],gold_index=row['labels'],
                           answer_ids=row['answer_ids'],evidence_pos=row['evidence_pos'],path_answers=doc['all_paths'])
                    elif v in ('key_edit','irrel_edit','matched_ctrl_edit'):
                        src=shape['matched_ctrl_orig' if v=='matched_ctrl_edit' else 'orig'][-1]
                        assert len(row['ids'])==len(src['ids']);changed=np.flatnonzero(np.array(src['ids'])!=row['ids']).tolist()
                        assert len(changed)==2 and sorted(row['ids'])==sorted(src['ids']);doc['edit_pos']=changed
                if 'matched_ctrl_edit' in vs:assert vs['key_edit']['edit_pos']==vs['matched_ctrl_edit']['edit_pos']
                source['versions']=vs;target.write(json.dumps(source,separators=(',',':'))+'\n')
                foods.append(tuple(itertools.chain.from_iterable(codec.ids(l+'\n') for l in w['filler'])))
                world_ids.append(world_index);query_actors.append(actor);closures.append(closure_index);states.append(w['closure_state']);rid+=1
    tmp.replace(raw);hashes={raw.name:sha_file(raw)}
    for v,examples in shape.items():
        for dist in ((0,128,256) if long else (0,)):
            p=OUT/filename(split,v,dist);snapshot(p,examples,foods,dist,codec.pad)
            with np.load(p) as z:records={k:z[k] for k in z}
            records.update(world_id=np.array(world_ids,np.int32),query_actor=np.array(query_actors,np.int8),
                           closure_id=np.array(closures,np.int32),closure_state=np.array(states,np.int8))
            if v=='key_edit':
                records['edit_pos']=np.array([np.flatnonzero(np.asarray(x['ids'])!=o['ids']) for x,o in zip(examples,shape['orig'])],np.int32)
                records['complementary_edit_pos']=np.where(records['edit_pos'][:,0]==records['evidence_pos'][:,1],records['edit_pos'][:,1],records['edit_pos'][:,0])
            with p.with_suffix('.partial').open('wb') as h:np.savez_compressed(h,**records)
            p.with_suffix('.partial').replace(p);hashes[p.name]=digest(p)
    assert nclosures*16==worlds*4==rid
    summary=dict(questions=rid,worlds=worlds,independent_closures=nclosures,rows_by_condition=ROWS[split],all_file_hashes=hashes)
    write_json(OUT/(split+'_manifest.json'),summary);print(split,summary['questions'],worlds,flush=True);return summary


def main():
    OUT.mkdir(parents=True,exist_ok=True);pop=source_population();codec=Codec();fillers=filler_bank(codec)
    old=RUN/'data_qwen_person_audit'
    for s in ('calibration','confirmation'):
        p=old/(s+'.jsonl')
        if p.exists():
            with p.open() as ff:
                for l in ff:
                    d=json.loads(l);pop[2].add(tuple(sorted(d['source_people']+list(itertools.chain.from_iterable(d['source_entities'])))))
    frozen=RUN/'data_qwen_fourpeople_local_two_code'
    for s in SPLITS:
        with (frozen/(s+'.jsonl')).open() as ff:
            for l in ff:
                d=json.loads(l);pop[2].add(tuple(sorted(d['source_people']+list(itertools.chain.from_iterable(d['source_entities'])))))
    initial=len(pop[2]);summaries={s:generate(s,pop,codec,fillers) for s in SPLITS}
    files={'vocab.json':None}
    write_json(OUT/'vocab.json',read_json(RUN/'data_qwen_single/vocab.json'));files['vocab.json']=sha_file(OUT/'vocab.json')
    for r in summaries.values():files.update(r['all_file_hashes'])
    sample=[]
    with (OUT/'test.jsonl').open() as f:
        for line in f:
            d=json.loads(line)
            if d['frequency']==1 and d['family_id'] not in [x['family'] for x in sample]:sample.append(dict(family=d['family_id'],row_id=d['row_id'],id=d['id'],world_id=d['world_id']))
    write_json(OUT/'case_selection.json',dict(rule='first rare row per family in frozen row order',cases=sorted(sample,key=lambda r:r['family'])))
    files['case_selection.json']=sha_file(OUT/'case_selection.json')
    write_json(OUT/'data_manifest.json',dict(seed=SEED,schema='bare four-person interchangeable worlds; no individualized name or file hint',qwen_tokenizer='Qwen3-0.6B-Base',
        splits={s:{k:v for k,v in r.items() if k!='all_file_hashes'} for s,r in summaries.items()},file_sha256=files,old_entity_bags=initial,
        shared_world='Each physical closure contains the two independent two-code swaps on the selected file (four states) times all four different queried actors. The same ordered dossier and operator has four different answers in every variant. Split, sample unique exposures and bootstrap by closure_id. world_id identifies one four-question table state.',
        ordinary_context='Two first files for four people, two distinct code files for four intermediate entities, four neutral records with no participant aliases/names and independent order; other words for distant distractors omit all genuine aliases.',
        candidate_rotation='Closures are paired/tripled per ordered quartet. Each alias enters two closures with complementary answer pairs. Each literal question plus ordered choices receives each of four answers equally in every variant.',
        preliminary_archive=str(frozen),ordinary_key_edit_tokens=2,
        split_indices={'calibration':[0,1024],'validation':[1024,2048]}))
    print('frozen',sha_file(OUT/'data_manifest.json'),flush=True)


if __name__=='__main__':main()
