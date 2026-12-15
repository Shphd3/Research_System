"""Describe the actor-frequency shortcut and build fully paired independent counterfactuals."""
import collections
import itertools
import json
from pathlib import Path
import re
import numpy as np
from data_control_sources import read_json,write_json,write_rows,RUN
from data_generate import Codec,digest,dossier,filler_bank,plan,snapshot
from data_panel import CODES,PEOPLE_CODES
from data_person_panel import ROOT,VARIANTS,SPLITS,file
from data_single import SINGLE,records
from data_cue import literal
from data_single_audit import interpret,bag

SEED=1204191119
NOISE=re.compile(r'^~ (\w+) / (\w+) : (\w+)\.$')
WORDS=re.compile(r'\b[A-Za-z]+\b')
ASSET_NAMES=('data_qwen','data_qwen_single','data_qwen_signpost','data_qwen_legend','data_qwen_readable_diagnostic','data_micro_blind')
SOURCES=('train','val','test','course_reserve1','course_reserve2','auto_reserve1','auto_reserve2','diagnostic')


def source_population():
    people=set();entities=[set() for _ in range(4)];bags=set()
    for name in ASSET_NAMES:
        for split in SOURCES:
            p=RUN/name/(split+'.jsonl')
            if not p.exists():continue
            with p.open() as f:
                for line in f:
                    d=json.loads(line)
                    if 'source_entities' not in d:
                        d.update(source_people=d['people'],source_entities=d['entities'])
                    people.update(d['source_people'])
                    for a,b in zip(entities,d['source_entities']):a.update(b)
                    bags.add(bag(d))
    return sorted(people),[sorted(x) for x in entities],bags


def swap_q(q,old,new):
    v,num=re.subn(r'\b'+old+r'\b',new,q)
    assert num==1
    return v


def unique_high(counts):
    h=max(counts)
    return counts.index(h) if counts.count(h)==1 else -1


def simple_counts(lines,aliases,people):
    noise=[m.groups() for l in lines if (m:=NOISE.fullmatch(l))]
    a=collections.Counter(v[0] for v in noise);p=collections.Counter(v[2] for v in noise)
    allc=collections.Counter(WORDS.findall('\n'.join(lines)))
    return [a[w] for w in aliases],[p[w] for w in people],[allc[w] for w in aliases]


def historical():
    checks=[]
    for split in ('train','val','test'):
        stats=collections.Counter();freq_counter=collections.Counter()
        with (SINGLE/(split+'.jsonl')).open() as inp:
            for line in inp:
                d=json.loads(line);a=d['aliases'];p=d['people'];f=d['family_id'];cur=d['versions']['orig']['text'];pre,_=cur.split('\n? ')
                nc,names,ac=simple_counts(pre.splitlines(),a,p)
                high=unique_high(nc);txt=unique_high(ac);stats['rows']+=1
                stats['noise_alias_picks_person']+=high>=0 and a[high]==d['query_alias']
                stats['all_alias_freq_picks_person']+=txt>=0 and a[txt]==d['query_alias']
                stats['human_name_top_is_second']+=unique_high(names)==1
                q=('vk','zf')[f//2]+' '+('xj','qp')[f%2]+' '+a[high]
                found=interpret(pre+'\n? '+q+'\nAnswer:')[3]
                stats['no_question_freq_person_plus_family_and_facts_gold']+=found==d['answer']
                word=collections.Counter(WORDS.findall(pre));scores=[word[v] for v in d['choices']]
                stats['four_code_frequency_tied']+=len(set(scores))==1
                stats['answer_frequency_first_of_tie_correct']+=d['choices'][scores.index(max(scores))]==d['answer']
                freq_counter[(f,a[high],tuple(d['choices']),d['answer'])]+=1
        grouped=collections.defaultdict(collections.Counter)
        for (f,alias,ch,ans),n in freq_counter.items():grouped[f,alias,ch][ans]+=n
        stats['best_using_family_freq_person_and_option_list_only']=sum(max(c.values()) for c in grouped.values())
        checks.append(dict(split=split,**stats))
    write_rows(ROOT/'historical_shortcut.csv',checks);return checks


def world(raw,spec,i,rng):
    people,pools,seen=raw
    while True:
        ps=rng.choice(people,3,replace=False).tolist();es=[rng.choice(v,4,replace=False).tolist() for v in pools]
        if set(ps)&set(itertools.chain.from_iterable(es)):continue
        doc=dossier(dict(split='identity',id=None,people=ps,entities=es),spec,i,rng)
        if bag(doc) not in seen:break
    seen.add(bag(doc));return doc


def edit_noise(lines,doc,variant,which,rot,neutral):
    seen=0;orig=doc['query_alias'];out=[]
    for l in lines:
        m=NOISE.fullmatch(l)
        if m and m[1]==orig:
            seen+=1
            if seen==2:
                if variant=='noise_wrong':new=doc['aliases'][which]
                elif variant=='noise_equal':new=neutral
                elif variant=='noise_rotated':new=doc['aliases'][rot]
                else:new=orig
                l=f'~ {new} / {m[2]} : {m[3]}.'
        out.append(l)
    assert seen==2
    return out


def base_views(doc,alt,rot,neutral,codec):
    family=doc['family_id'];aliases=doc['aliases'];choices=doc['choices'];uc=doc['u_choices']
    q=literal(doc);code=dict(zip(CODES,codec.answers.tolist()));first=doc['first_routes'];result={}
    for v in VARIANTS:
        actor=alt if v in ('query_edit','query_key_edit','query_ctrl_edit') else 0
        cue=swap_q(q,aliases[0],aliases[actor]) if actor else q
        item=dict(doc);item['middle']=first[family//2][actor]
        if v.startswith('query_ctrl_'):
            item['first_routes']=[list(x) for x in first]
            for fs in item['first_routes']:fs[alt]=fs[0]
        source=v if v.startswith('matched_ctrl_') else 'key_edit' if v in ('key_edit','query_key_edit') or v.endswith('_key') else 'orig'
        lines,_=records(item,source)
        if v.startswith('noise_'):lines=edit_noise(lines,doc,v.removesuffix('_key'),alt,rot,neutral)
        pre='\n'.join(lines);body=pre+'\n? '+cue+'\nAnswer:'
        f,paths,u,y,spans,accepted=interpret(body)
        assert f==family and accepted==cue and {y,*paths}==set(choices)
        encoded=codec.tok.encode(body,add_special_tokens=False);ids=tuple(encoded.ids)
        sp=[next(k for k,(lo,hi) in enumerate(encoded.offsets) if lo<=start and end==hi) for start,end in spans]
        assert ids[sp[0]]==codec.one(' '+u) and ids[sp[1]]==code[y]
        actor_values=[];actor_mids=[]
        for alias in aliases:
            xq=cue if alias==aliases[actor] else swap_q(cue,aliases[actor],alias)
            _,legal,uu,yy,_,_=interpret(pre+'\n? '+xq+'\nAnswer:')
            assert set(legal)==set(choices);actor_values.append(code[yy]);actor_mids.append(codec.one(' '+uu))
        if not v.startswith('query_ctrl_'):assert len(set(actor_values))==len(set(actor_mids))==3
        nc,pc,allc=simple_counts(lines,aliases,doc['people'])
        insert=len(codec.ids(pre+'\n'));qindices=[i for i,tok in enumerate(ids) if i>=insert and tok==codec.one(' '+aliases[actor])]
        assert len(qindices)==1,(v,cue,aliases[actor],qindices,ids[insert:])
        query_token=qindices[0]
        side=dict(actor_answer_ids=actor_values,actor_u_ids=actor_mids,actor_alias_ids=[codec.one(' '+a) for a in aliases],actor_noise_count=nc,actor_noise_name_count=pc,
                  actor_dossier_count=allc,actor_high=unique_high(nc),actor_dossier_high=unique_high(allc),actor_query=actor,actor_old=0,actor_swap=alt,actor_rotated=rot,query_alias_pos=query_token)
        row=dict(ids=ids,row_id=doc['row_id'],family_id=family,shell_id=doc['shell_id'],combo_id=doc['combo_id'],frequency=doc['frequency'],middle=uc.index(u),u_ids=codec.one(' '+u),u_choices=[codec.one(' '+w) for w in uc],
                 labels=choices.index(y),source_global_labels=CODES.index(y),answer_ids=code[y],choices=[code[w] for w in choices],evidence_pos=sp,
                 path_answer_ids=[code[w] for w in paths],insert_pos=insert)
        result[v]=(row,side,dict(text=body,question=cue,answer=y,u=u,all_paths=paths,query_alias=aliases[actor],evidence_pos=sp))
    return result


def differences(a,b):
    return np.flatnonzero(np.array(a)!=np.array(b)).tolist()


def check_views(group):
    a=lambda v:group[v][0]
    s=lambda v:group[v][1]
    assert a('orig')['answer_ids']!=a('query_edit')['answer_ids'] and a('orig')['u_ids']!=a('query_edit')['u_ids']
    causal=differences(a('orig')['ids'],a('query_edit')['ids']);null=differences(a('query_ctrl_orig')['ids'],a('query_ctrl_edit')['ids'])
    assert causal==null==[s('orig')['query_alias_pos']]
    assert a('query_ctrl_orig')['u_ids']==a('query_ctrl_edit')['u_ids'] and a('query_ctrl_orig')['answer_ids']==a('query_ctrl_edit')['answer_ids']
    for baseline,perturb in [('orig','key_edit'),('query_edit','query_key_edit'),('noise_wrong','noise_wrong_key'),('noise_equal','noise_equal_key'),('noise_rotated','noise_rotated_key')]:
        assert a(baseline)['answer_ids']!=a(perturb)['answer_ids'] and a(baseline)['u_ids']==a(perturb)['u_ids']
        assert len(differences(a(baseline)['ids'],a(perturb)['ids']))==2
    assert differences(a('orig')['ids'],a('key_edit')['ids'])==differences(a('matched_ctrl_orig')['ids'],a('matched_ctrl_edit')['ids'])
    for v in ('noise_wrong','noise_equal','noise_rotated'):
        delta=differences(a('orig')['ids'],a(v)['ids'])
        assert len(delta)==(v!='noise_rotated' or s(v)['actor_rotated']!=0) and a(v)['answer_ids']==a('orig')['answer_ids'] and a(v)['u_ids']==a('orig')['u_ids']
    assert s('orig')['actor_high']==0 and s('noise_equal')['actor_high']==-1 and s('noise_wrong')['actor_high']==s('orig')['actor_swap'] and s('noise_rotated')['actor_high']==s('orig')['actor_rotated']


def generate(split,population,codec):
    index=SPLITS.index(split);rng=np.random.default_rng(SEED+index);specs=plan([64]*4,rng);fillers=filler_bank(codec)
    atomics=[q for q in PEOPLE_CODES if len(codec.ids(' '+q))==1]
    remap={q:(q if q in atomics else atomics[k%len(atomics)]) for k,q in enumerate(PEOPLE_CODES)}
    n=len(specs);allrows={v:[] for v in VARIANTS};sides={v:[] for v in VARIANTS};feed=[];extra=[];samples=[]
    rotation=np.empty(n,int);alternative=np.empty(n,int)
    for f,s in itertools.product(range(4),repeat=2):
        match=[i for i,sp in enumerate(specs) if sp[:2]==(f,s)]
        rotation[match]=rng.permutation(np.resize(np.arange(3),len(match)));alternative[match]=rng.permutation(np.resize(np.array([1,2]),len(match)))
    raw=ROOT/(split+'.jsonl');tmp=raw.with_suffix('.partial')
    with tmp.open('w') as stream:
        for i,spec in enumerate(specs):
            doc=world(population,spec,i,rng);doc['row_id']=i;doc['id']=f'identity-{split}-{i:05}'
            primary=remap[spec[2]];doc['query_alias']=primary
            doc['aliases']=[primary,*rng.choice([q for q in atomics if q!=primary],2,replace=False).tolist()]
            neutral=str(rng.choice([q for q in atomics if q not in doc['aliases']]))
            insertr=rng.choice(fillers,32,replace=False).tolist();feed.append(tuple(itertools.chain.from_iterable(codec.ids(x+'\n') for x in insertr)))
            extra.append([[sum(WORDS.findall(s).count(alias) for s in insertr[:dist//8]) for alias in doc['aliases']] for dist in (0,128,256)])
            variants=base_views(doc,int(alternative[i]),int(rotation[i]),neutral,codec);check_views(variants)
            entry=dict(row_id=i,id=doc['id'],source_people=doc['source_people'],source_entities=doc['source_entities'],people=doc['people'],aliases=doc['aliases'],family_id=doc['family_id'],shell_id=doc['shell_id'],
                       frequency=doc['frequency'],choices=doc['choices'],filler=insertr,versions={v:z[2] for v,z in variants.items()})
            stream.write(json.dumps(entry,separators=(',',':'))+'\n')
            for v,(row,side,info) in variants.items():
                allrows[v].append(row);sides[v].append(side)
            if doc['frequency']==1 and doc['family_id'] not in [a['family'] for a in samples]:
                samples.append(dict(family=doc['family_id'],row_id=i,id=doc['id'],query=variants['orig'][2]['question'],changed_query=variants['query_edit'][2]['question']))
    tmp.replace(raw);hashes={raw.name:digest(raw)};extra=np.array(extra)
    for v in VARIANTS:
        meta={k:np.asarray([s[k] for s in sides[v]],dtype=np.int32) for k in sides[v][0]}
        for j,dist in enumerate((0,128,256)):
            path=ROOT/file(split,v,dist,'panel');snapshot(path,allrows[v],feed,dist,codec.pad);hashes[path.name]=digest(path)
            p=ROOT/file(split,v,dist,'actors');attrs=dict(meta)
            attrs['actor_dossier_count']=meta['actor_dossier_count']+extra[:,j]
            attrs['actor_dossier_high']=np.array([unique_high(x.tolist()) for x in attrs['actor_dossier_count']],np.int32)
            attrs['query_alias_pos']=meta['query_alias_pos']+dist
            with p.with_suffix('.partial').open('wb') as writer:np.savez_compressed(writer,**attrs)
            p.with_suffix('.partial').replace(p);hashes[p.name]=digest(p)
    result=dict(split=split,rows=n,worlds=n,views=list(VARIANTS),minimum_frequency_rows=n//4,all_case_files_sha256=hashes,preselected_cases=samples,query_edits_one_token_at_control_position=n,
                fingerprint_scope='one unique sorted people-plus-source-entities bag per row; shared throughout 14 views times three distances')
    write_json(ROOT/(split+'_manifest.json'),result);return result


def main():
    ROOT.mkdir(parents=True,exist_ok=True);old=historical();print('Original text-only shortcut census',old,flush=True)
    pop=source_population();previous=len(pop[2]);codec=Codec();specs={}
    for split in SPLITS:
        specs[split]=generate(split,pop,codec);print(split,'complete',flush=True)
    write_json(ROOT/'vocab.json',read_json(SINGLE/'vocab.json'))
    write_json(ROOT/'data_manifest.json',dict(name='Independent actor identity stress, common worlds across 14 views, two disjoint 1024-world splits',seed=SEED,
       prior_worlds=previous,source_version='single bare',split_sha256={s:digest(ROOT/(s+'_manifest.json')) for s in SPLITS},per_split_rows=1024,
       codebook=digest(ROOT/'vocab.json'),variant_names=list(VARIANTS),distances=[0,128,256],historical_counts=old,
       query_control='For a separate matched pair the two named people have identical legitimate first-hop assignments in both files. Only the question-alias token changes at exactly the same index as ordinary true query edit. Each person still has four distinct legal route outcomes.',
       noise_control='noise_wrong reassigns the duplicate alias to the non-queried swap target; noise_equal substitutes an unassigned neutral alias so all three legitimate people count one; noise_rotated cycles the repeated alias independently. Neutral human-name frequency is unchanged in these isolated alias interventions. Corrected training worlds will remove all name and cycle channels.'))
    print('completed control manifests',flush=True)


if __name__=='__main__':main()
