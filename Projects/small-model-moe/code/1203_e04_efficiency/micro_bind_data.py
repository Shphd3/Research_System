"""E04 add training-only binding targets from training text and a two-fact first stage."""
import json
from functools import lru_cache
import numpy as np
from micro_panel import ROOT,PREP,build_row,question_location,phrase,select_rows,save_rows
from data_generate import Codec,RE_FIRST,RE_SECOND,lines,solve
from data_panel import OPTIONS,load_text
from micro_train import npz,write_json,digest

BIND=ROOT/'data_micro_bind'

@lru_cache(maxsize=100000)
def labels(sentence,codec):
    for f,pattern in enumerate(RE_FIRST):
        m=pattern.fullmatch(sentence)
        if m:return [[codec.ids(' '+m['p'])[-1],2*f,codec.one(' '+m['x'])]]
    for f,pattern in enumerate(RE_SECOND):
        m=pattern.fullmatch(sentence)
        if m:return [[codec.one(' '+m['x']),2*f+1,codec.one(' '+m['a'])],[codec.one(' '+m['y']),2*f+1,codec.one(' '+m['b'])]]
    raise ValueError(sentence)


def produce(doc,variant,level,codec):
    sentences=lines(doc,variant);f=doc['family_id'];people=doc['person'];mid=doc['u']
    if level=='minimal':
        wanted=[]
        for i,sentence in enumerate(sentences):
            a=RE_FIRST[f].fullmatch(sentence);b=RE_SECOND[f].fullmatch(sentence)
            if (a is not None and a['p']==people) or (b is not None and mid in (b['x'],b['y'])):wanted.append(i)
        assert len(wanted)==2
    else:wanted=select_rows(doc,sentences,level)
    label=[];tokens=[];pairs=[];evidence=[-1,-1];answer=None
    for i in wanted:
        sentence=sentences[i];pis,b,_,_=phrase(sentence,codec);start=len(tokens);tokens+=pis
        for (q,s),lk in zip(b,labels(sentence,codec),strict=True):
            assert pis[q]==lk[2]
            pairs.append((q+start,s+start));label.append(lk)
            if lk[1]==2*f and lk[0]==codec.ids(' '+people)[-1]:evidence[0]=q+start
            elif lk[1]==2*f+1 and lk[0]==codec.one(' '+mid):evidence[1]=q+start;answer=lk[2]
    assert min(evidence)>=0
    qs,qi=question_location(doc['question'],people,codec);qp=len(tokens)+qi;tokens+=qs.tolist()
    candidates=[codec.one(' '+t) for t in OPTIONS[f]]
    return (tokens,pairs,evidence,qp,answer,candidates.index(answer)),label,codec.ids(' '+people)[-1]


def main():
    BIND.mkdir(parents=True,exist_ok=True);docs=load_text('train');codec=Codec()
    if (BIND/'manifest.json').is_file():return
    tokens={w:codec.ids(' '+w) for d in docs for w in d['people']}
    assert len({ids[-1] for ids in tokens.values()})==len(tokens)
    write_json(BIND/'training_person_aliases.json',{w:{'line_start':codec.ids(w),'leading_space':pieces,'identity':pieces[-1]} for w,pieces in tokens.items()})
    for level in ('minimal','short','medium','full'):
        for v in ('orig','key_edit'):
            h=[];la=np.zeros((len(docs),28,3),np.int32);identity=np.zeros(len(docs),np.int32)
            for j,doc in enumerate(docs):
                row,labs,identity[j]=produce(doc,v,level,codec);la[j,:len(labs)]=labs
                if level=='minimal':h.append(row)
            if h:save_rows(BIND/f'{level}_{v}.npz',h,codec.pad)
            npz(BIND/f'labels_{level}_{v}.npz',binding_labels=la,person_token=identity)
            print(level,v,flush=True)
    write_json(BIND/'manifest.json',dict(train_count=len(docs),test_annotations_used=False,
              origin=digest(PREP/'manifest.json'),source=digest(__file__),sha={p.name:digest(p) for p in BIND.glob('*.npz')}))


if __name__=='__main__':main()
