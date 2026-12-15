"""Fresh diagnostic-only triple: opaque question, file-name signpost, exact natural-language join."""
import argparse
from collections import Counter,defaultdict
from copy import deepcopy
from itertools import chain,product
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from data_control_sources import write_json
from data_cue import cue_pieces,literal
from data_generate import Codec,digest,dossier,plan,snapshot
from data_panel import CODES,CUES,PEOPLE_CODES,ROOT,VARIANTS,filename
from data_single import FILE_GUIDE,LEGEND,SINGLE,SIGNPOST,records,sources,instruction
from data_single_audit import bag,interpret


NAMES=dict(zip(PEOPLE_CODES,'Bob Dan Neil John Mary Tom Sam Jack James Kate Rose Mark Paul Luke Nora Ruth'.split()))
NATURAL=ROOT.parent/'data_qwen_readable_diagnostic'
ENGLISH=('For {p} read {a} then {b}. Which code?',
         'Use {a} for {p}, then use {b}. Which code is next?',
         'In {a} find {p}. In {b} find the code for that place.',
         'Start with {p} in {a}. What code does that place have in {b}?')
BRIDGE=('hop1_edit','hop1_irrel')
BASE_FILES=('train','val','test','course_reserve1','course_reserve2')
VIEWS=(*VARIANTS,*BRIDGE)


def fresh():
    _,entities,seen=sources(ROOT)
    for root in (SINGLE,SIGNPOST):
        for s in ('val','course_reserve1','course_reserve2'):
            with (root/(s+'.jsonl')).open() as f:
                for line in f:seen.add(bag(json.loads(line)))
    rng=np.random.default_rng(414120303);specs=plan((16,16,16,16),rng);output=[]
    for i,spec in enumerate(specs):
        while True:
            es=[rng.choice(pool,4,replace=False).tolist() for pool in entities]
            raw=dict(split='diagnostic',id=None,people=['one','two','three'],entities=es)
            d=dossier(raw,spec,i,rng);d['people']=[NAMES[c] for c in d['aliases']];d['person']=d['people'][0]
            d['source_people']=d['people'].copy()
            if not set(d['people']).intersection(chain.from_iterable(es)) and bag(d) not in seen:break
        seen.add(bag(d));d['question']=literal(d);d['filler']=[];d['source_e03_id']=None;d['source_population']='fresh paired diagnostic-only semantic record common across rendering conditions'
        output.append(d)
    return output


def readable(doc,lines):
    text=[];tag={'home':'vk','work':'zf','red':'xj','blue':'qp'}
    for line in lines:
        m=re.fullmatch(r'The (home|work) file sends (\w+) \((\w+)\) to (\w+)\.',line)
        if m:
            name,alias,person,where=m.groups();assert person==NAMES[alias]
            text.append(f'The {name} file ( {tag[name]} ) sends {person} to {where}.')
        else:
            out=line
            for col in ('red','blue'):out=out.replace(col+' file',col+' file ( '+tag[col]+' )')
            text.append(out)
    q=ENGLISH[doc['shell_id']].format(p=doc['person'],a=doc['cue_parts'][0],b=doc['cue_parts'][1])
    return text,q


def natural_solve(prompt):
    pre,tail=prompt.split('\n? ');q,stop=tail.splitlines();assert stop=='Answer:'
    words=set(re.findall(r'[A-Za-z]+',q));person,=words&set(NAMES.values());a,=words&set(CUES[0]);b,=words&set(CUES[1]);fam=2*CUES[0].index(a)+CUES[1].index(b)
    first={};second={};pos=0
    for line in pre.splitlines():
        if m:=re.fullmatch(r'The (home|work) file \( (vk|zf) \) sends (\w+) to (\w+)\.',line):
            host,code,name,place=m.groups();assert (host,code) in [('home','vk'),('work','zf')];k=code,name
            assert k not in first;first[k]=(place,(pos+m.start(4),pos+m.end(4)))
        elif m:=re.fullmatch(r'The (red|blue) file \( (xj|qp) \) gives (\w+) the code (\w+)\.',line):
            host,code,place,val=m.groups();assert (host,code) in [('red','xj'),('blue','qp')];k=code,place
            assert k not in second;second[k]=(val,(pos+m.start(4),pos+m.end(4)))
        elif m:=re.fullmatch(r' (\w+) is the code for (\w+) in the (red|blue) file \( (xj|qp) \)\.',line):
            val,place,host,code=m.groups();assert (host,code) in [('red','xj'),('blue','qp')];k=code,place
            assert k not in second;second[k]=(val,(pos+m.start(1),pos+m.end(1)))
        else:assert line.startswith('~ ')
        pos+=len(line)+1
    assert len(first)==6 and len(second)==8
    for individual in {nam for _,nam in first}:
        paths=[];entities=[];evidence=[]
        for t0,t1 in product(CUES[0],CUES[1]):
            u,sp0=first[t0,individual];v,sp1=second[t1,u];paths.append(v);entities.append(u);evidence.append((sp0,sp1))
        assert len(set(paths))==4 and set(paths)<=set(CODES)
        if individual==person:result=fam,paths,entities[fam],paths[fam],evidence[fam],q
    return result


def build(output,items,style,codec):
    output.mkdir(parents=True,exist_ok=True);codes=dict(zip(CODES,codec.answers.tolist()));shape={v:[] for v in VIEWS};questions=defaultdict(Counter)
    raw=output/'diagnostic.jsonl';tmp=raw.with_suffix('.jsonl.partial');controls=0
    with tmp.open('w') as writer:
        for i,base in enumerate(items):
            doc=deepcopy(base);versions={};old_mid=doc['middle'];f=doc['family_id'];orig=doc['answer'];possible=doc['choices'];u_choices=doc['u_choices']
            for view in VIEWS:
                alt=deepcopy(doc)
                if view in BRIDGE:
                    subj=0 if view=='hop1_edit' else 1
                    a,b=alt['first_routes'];a[subj],b[subj]=b[subj],a[subj]
                lines,known=records(alt,'orig' if view in BRIDGE else view)
                if style=='natural':lines,q=readable(alt,lines)
                else:q=alt['question']
                hint=('\n'+instruction(f)) if style=='signpost' else ''
                if style=='legend':lines.append(FILE_GUIDE)
                whole='\n'.join(lines)+'\n? '+q+hint+'\nAnswer:'
                solver=natural_solve if style=='natural' else interpret
                fam,paths,u,gold,charsp,actual=solver(whole)
                assert fam==f and known==paths and {gold}<=set(possible) and q==actual
                assert (gold!=orig)==(view in ('key_edit','hop1_edit'))
                assert (u!=doc['u'])==(view=='hop1_edit') and not any(c.lower() in q.lower() for c in CODES)
                encoded=codec.tok.encode(whole,add_special_tokens=False);tokpos=[]
                for lo,hi in charsp:
                    p,=[j for j,(a,b) in enumerate(encoded.offsets) if a<=lo and b==hi]
                    tokpos.append(p)
                assert encoded.ids[tokpos[0]]==codec.one(' '+u) and encoded.ids[tokpos[1]]==codes[gold]
                parts=(*doc['cue_parts'],doc['person'] if style=='natural' else doc['query_alias'])
                assert cue_pieces(codec.tok,'? '+q+hint+'\nAnswer:',parts)==[codec.ids(' '+word) for word in parts]
                insert=sum(len(codec.ids(line+'\n')) for line in lines)
                ix=dict(ids=tuple(encoded.ids),family_id=f,shell_id=doc['shell_id'],frequency=doc['frequency'],combo_id=doc['combo_id'],row_id=i,
                    middle=u_choices.index(u),u_ids=codec.one(' '+u),u_choices=[codec.one(' '+v) for v in u_choices],
                    labels=possible.index(gold),source_global_labels=CODES.index(gold),answer_ids=codes[gold],choices=[codes[v] for v in possible],
                    evidence_pos=tokpos,path_answer_ids=[codes[v] for v in paths],insert_pos=insert)
                shape[view].append(ix);versions[view]=dict(text=whole,answer=gold,u=u,all_paths=paths,evidence_pos=tokpos,edit_pos=[])
                if view=='orig':
                    doc['text']=doc['prompt']=whole;doc['question']=q;doc['evidence_pos']=tokpos;doc['path_answers']=paths;doc['labels']=possible.index(gold);doc['answer_ids']=codes[gold]
                    questions[q][gold]+=1;questions[q,tuple(possible)][gold]+=1
            noswap=np.array(shape['orig'][-1]['ids']);assert doc['middle']==old_mid
            for view in ('key_edit','irrel_edit','matched_ctrl_edit',*BRIDGE):
                before=shape['matched_ctrl_orig'][-1]['ids'] if view=='matched_ctrl_edit' else noswap
                after=np.array(shape[view][-1]['ids']);p=np.flatnonzero(before!=after)
                assert len(p)==2 and np.array_equal(np.sort(before),np.sort(after));versions[view]['edit_pos']=p.tolist()
            assert versions['key_edit']['edit_pos']==versions['matched_ctrl_edit']['edit_pos']
            assert all(abs(a-b)==2 for a,b in zip(versions['key_edit']['edit_pos'],versions['irrel_edit']['edit_pos']))
            controls+=2;doc['versions']=versions;writer.write(json.dumps(doc,ensure_ascii=False,separators=(',',':'))+'\n')
    tmp.replace(raw);files={raw.name:digest(raw)}
    for name,rows in shape.items():
        file=filename('diagnostic',name);snapshot(output/file,rows,None,0,codec.pad);files[file]=digest(output/file)
    for k,tab in questions.items():
        bins=4 if isinstance(k,tuple) else 16
        assert len(tab)==bins and len(set(tab.values()))==1
    if style=='natural':write_json(output/'vocab.json',json.loads((SINGLE/'vocab.json').read_text()))
    write_json(output/'diagnostic_manifest.json',dict(scope='Nonselective diagnostic only. No training, model selection, course gate or confirmation.',condition=style,
        dossiers=256,rare=64,each_family_each_shell=16,files_sha256=files,independent_source='New subject and entity tuples absent from all official E04 splits and reserves, shared across these three measurement conditions',
        variants=list(VIEWS),edit_controls='hop1_edit swaps the queried person\'s intermediate between both first-hop lists, flipping both u and gold; hop1_irrel makes the same exchange for another person preserving u and gold; key_edit interchanges two second-hop codes leaving u fixed',
        mirror_exact_coordinates=controls,all_questions_empirical_best_16=.0625,question_plus_options_best_4=.25,
        ordinary_query='no family ID vector, no answer, no intermediate; holds readable per-file labels in signpost, tag identity on fact lines in natural, or the identical four-entry guide for all in legend'))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--legend-only',action='store_true');args=parser.parse_args()
    if args.legend_only:
        with (SINGLE/'diagnostic.jsonl').open() as f:items=[json.loads(l) for l in f]
        outputs=[('legend',LEGEND)]
    else:
        items=fresh();outputs=[('opaque',SINGLE),('signpost',SIGNPOST),('natural',NATURAL)]
    codec=Codec()
    for name,out in outputs:
        build(out,items,name,codec);print(name,len(items),out,flush=True)
