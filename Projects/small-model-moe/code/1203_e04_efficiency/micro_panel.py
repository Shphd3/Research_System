"""E04 training-only short dossiers, native fact-binding annotations, and held-out key edits."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from functools import lru_cache

import numpy as np
HERE=Path(__file__).resolve().parent
E03=HERE.parent/'1202_entity_routing'
sys.path.insert(0,str(E03))
from data_generate import Codec,RE_FIRST,RE_SECOND,lines,solve
from data_panel import ROOT as E03DATA, OPTIONS, load_panel, load_text
from micro_train import digest,write_json,npz

ROOT=Path('/data/250010109/MoE_Router/experiments/1203_e04_efficiency')
PREP=ROOT/'data_micro'
OUT=ROOT/'results/micro'
SEEDS=(17,29,43)
GROUPS=("G1","G2","G3","G4","G5gate","G6oracle","G6gate")
DONOR={"G6oracle":"G4","G6gate":"G5gate"}


@lru_cache(maxsize=4096)
def question_location(text,person,codec):
    q='Question: '+text+'\nAnswer:'
    result=codec.tok.encode(q,add_special_tokens=False)
    begin=q.index(person,len('Question: '));end=begin+len(person)
    indices=[i for i,(lo,hi) in enumerate(result.offsets) if lo<end and hi>begin]
    if not indices:raise ValueError((q,person))
    return np.array(result.ids,np.int32),indices[-1]


@lru_cache(maxsize=100000)
def phrase(text,codec):
    t=codec.tok.encode(text+'\n',add_special_tokens=False)
    def tail(span):
        lo,hi=span
        return max(i for i,(a,b) in enumerate(t.offsets) if a<hi and lo<b)
    for f,reg in enumerate(RE_FIRST):
        m=reg.fullmatch(text)
        if m:
            return t.ids,[(tail(m.span('x')),tail(m.span('p')))],f,0
    for f,reg in enumerate(RE_SECOND):
        m=reg.fullmatch(text)
        if m:
            return t.ids,[(tail(m.span('a')),tail(m.span('x'))),(tail(m.span('b')),tail(m.span('y')))],f,1
    raise ValueError(text)


def select_rows(doc,rows,level):
    f=doc['family_id'];first=[];second=[];needed=[]
    for ix,text in enumerate(rows):
        m=RE_FIRST[f].fullmatch(text)
        if m:
            first.append(ix)
            if m['p']==doc['person']:needed.append(ix)
        m=RE_SECOND[f].fullmatch(text)
        if m:
            second.append(ix)
            if doc['u'] in (m['x'],m['y']):needed.append(ix)
    assert len(needed)==2 and len(first)==3 and len(second)==2
    if level=='full':return range(len(rows))
    rng=np.random.default_rng(1204+int(doc['row_id'])*19)
    selected=set(needed)
    # Include at least one alternative person and both candidate-value lines.
    selected.add(int(rng.choice(sorted(set(first)-selected))))
    selected.update(second)
    count=6 if level=='short' else 12
    selected.update(rng.choice(sorted(set(range(len(rows)))-selected),count-len(selected),replace=False))
    return sorted(selected)


def build_row(doc,which,level,codec):
    r=lines(doc,which);f,u,answer,gold_evidence,_=solve(r,doc['question'],codec)
    assert f==doc['family_id'] and u==doc['u']
    tokens=[];bindings=[];evidence=[];start=0
    selected=set(select_rows(doc,r,level))
    for i,text in enumerate(r):
        ids,pairs,_,_=phrase(text,codec)
        if i in selected:
            local=len(tokens)
            bindings.extend((a+local,b+local) for a,b in pairs)
            evidence.extend((h,e-start+local) for h,e in enumerate(gold_evidence) if start<=e<start+len(ids))
            tokens.extend(ids)
        start+=len(ids)
    qp,pi=question_location(doc['question'],doc['person'],codec)
    who=len(tokens)+pi;tokens.extend(qp.tolist())
    evidence=[v for _,v in sorted(evidence)]
    assert len(evidence)==2 and tokens[evidence[0]]==codec.one(' '+u) and tokens[evidence[1]]==codec.one(' '+answer)
    return (tokens,bindings,evidence,who,codec.one(' '+answer),OPTIONS[f].index(answer))


def save_rows(dest,records,pad):
    n=len(records);length=max(len(x[0]) for x in records)
    ids=np.full((n,length),pad,np.int32);bounds=np.full((n,28,2),-1,np.int16)
    e=np.zeros((n,2),np.int16);who=np.zeros(n,np.int16);y=np.zeros(n,np.int32);lab=np.zeros(n,np.int8);lengths=[]
    for i,(t,b,ev,q,ans,tag) in enumerate(records):
        ids[i,:len(t)]=t;bounds[i,:len(b)]=b;e[i]=ev;who[i]=q;y[i]=ans;lab[i]=tag;lengths.append(len(t))
    npz(dest,input_ids=ids,lengths=np.array(lengths,np.int16),bindings=bounds,evidence_pos=e,query_person=who,answer_ids=y,labels=lab)


def prepare():
    PREP.mkdir(parents=True,exist_ok=True);codec=Codec()
    if (PREP/'manifest.json').is_file():return
    for split,levels in [('val',['full']),('train',['full','short','medium'])]:
        data=load_text(split);base=load_panel(split)
        for level in levels:
            for v in ('orig','key_edit'):
                dest=PREP/f'{split}_{level}_{v}.npz'
                records=[build_row(d,v,level,codec) for d in data]
                if level=='full' and v=='orig':
                    for i,rec in enumerate(records):
                        assert np.array_equal(rec[0],base['input_ids'][i,:base['lengths'][i]]) and np.array_equal(rec[2],base['evidence_pos'][i])
                save_rows(dest,records,codec.pad);del records
                print(split,level,v,len(data),flush=True)
    write_json(PREP/'manifest.json',dict(bridge=codec.ids('\nIntermediate:'),answer_marker=codec.ids('\nAnswer:'),pad=codec.pad,
               train_rows=16000,val_rows=2048,source_manifest_sha256=digest(E03DATA/'data_manifest.json'),
               source_code_sha256=digest(Path(__file__)),file_sha256={p.name:digest(p) for p in PREP.glob('*.npz')},
               course='Fixed training subsets of 6 / 12 / 20 sentences, both gold fact rows retained, includes competing first and second hops; validation always all 20 facts.'))
    print('micro data ready',flush=True)


def read_panel(split,level='full',variant='orig',distance=0):
    if split=='test':return load_panel('test',variant,distance)
    base=load_panel(split)
    with np.load(PREP/f'{split}_{level}_{variant}.npz') as a:base.update(dict(a))
    return base


if __name__=='__main__':prepare()
