"""Replay the exact input-token and annotation costs of the selected Qwen common courses on CPU."""
from functools import lru_cache
import json
import re

import numpy as np

from data_audit import sha_file
from data_control_sources import OUTPUT, RUN, read_json, write_json, write_rows
from data_generate import Codec


COSTS=('entity_input_tokens','replay_input_tokens','entity_targets','replay_targets','extra_binding_labels')
Q=RUN/'results/qwen'
VOCAB=Codec()


def order(seed,rows,count):
    rng=np.random.default_rng(seed)
    return np.concatenate([rng.permutation(rows) for _ in range((count+len(rows)-1)//len(rows))])[:count]


def array_sha(values):
    import hashlib
    return hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()


@lru_cache(65536)
def public_fact(line):
    x=re.fullmatch(r'The (home|work) file sends (\w+) \([^)]+\) to (\w+)\.',line)
    if x:return ('home','work').index(x[1]),x[2],x[3]
    x=re.fullmatch(r'The (red|blue) file gives (\w+) the code (\w+)\.',line)
    if x:return 2+('red','blue').index(x[1]),x[2],x[3]
    x=re.fullmatch(r' (\w+) is the code for (\w+) in the (red|blue) file\.',line)
    if x:return 2+('red','blue').index(x[3]),x[2],x[1]
    return None


def compact(d):
    texts={k:v['text'] for k,v in d['versions'].items() if k in ('orig','key_edit')}
    return (d['query_alias'],int(d['family_id']),d['u'],texts)


def row_cost(d,version,phase_step,rng,extra_suffix):
    person,family,bridge,texts=d
    pre,query=texts[version].split('\n? ');lines=pre.splitlines();facts=[public_fact(t) for t in lines]
    i,= [k for k,f in enumerate(facts) if f and f[:2]==(family//2,person)]
    j,= [k for k,f in enumerate(facts) if f and f[:2]==(2+family%2,bridge)]
    assert facts[i][2]==bridge
    full=len(lines);depth=2 if phase_step<=200 else 4 if phase_step<=450 else 8 if phase_step<=800 else full
    if rng.random()<(.15 if phase_step<450 else .35):depth=full
    if depth==full:chosen=list(range(full))
    else:
        available=[k for k,f in enumerate(facts) if f and k not in (i,j)]
        wrong=[k for k in available if facts[k][0]>=2 and facts[k][2]!=facts[j][2]]
        k=int(rng.choice(wrong));additional=[v for v in available if v!=k]
        rest=[] if depth==2 else rng.choice(additional,min(depth-2,len(additional)),replace=False).tolist()
        chosen=sorted([i,j,k,*rest])
    joined='\n'.join(lines[k] for k in chosen)+'\n? '+query
    return len(VOCAB.tok.encode(joined,add_special_tokens=False).ids)+extra_suffix,sum(facts[k] is not None for k in chosen)


def read_frequency(data):
    with np.load(data/'train.npz') as p:return p['frequency'],p['lengths']


def stage1(seed,states,out):
    cfg=read_json(Q/f'course_{seed}/config.json');data=RUN/'data_qwen';freq,lens=read_frequency(data)
    b=cfg['batch'];w=cfg['wiki_batch'];full=max(cfg['steps'])
    valid=np.flatnonzero(np.isin(freq,[8,16]));rows=order(seed,valid,full*b)
    docs=order(seed+4092,np.arange(4608),full*w);pos=np.random.default_rng(seed+9202).integers(63,255,len(docs))
    assert (cfg['order_sha'],cfg['wiki_order_sha'],cfg['wiki_columns_sha'])==tuple(array_sha(x) for x in (rows,docs,pos))
    entries=Q/f'course_{seed}/train.jsonl';history=[json.loads(l) for l in entries.open()]
    suffix=len(VOCAB.ids('\nThe intermediate entity is'))
    for s in range(1,251):
        ix=rows[(s-1)*b:s*b];wi=pos[(s-1)*w:s*w];coverage=int(np.count_nonzero(freq[ix]==1));assert coverage==0
        delta=(int(lens[ix].sum())+suffix*b,int((wi+1).sum()),2*b,w,0);states+=delta
        assert not history[s-1].get('known_bridge_aux',False)
        assert tuple(states[:4])==tuple(history[s-1][key] for key in COSTS[:4])
        out.append(dict(seed=seed,stage='original_opaque',step=s,rare=coverage,**dict(zip(COSTS,map(int,delta)))))


def binding(seed,steps,signposted,states,out):
    if not steps:return
    prefix='course_signpost' if signposted else 'course_unhinted';folder=Q/f'{prefix}_{seed}';cfg=read_json(folder/'config.json')
    dr=RUN/('data_qwen_signpost' if signposted else 'data_qwen_single')
    b=16;w=12 if signposted else 16;full=max(cfg['marks'] if signposted else cfg['course_updates'])
    freq,_=read_frequency(dr);hi=np.flatnonzero(np.isin(freq,[8,16]))
    rows=order(seed+(433001 if signposted else 150489),hi,full*b)
    docs=order(seed+(61031 if signposted else 854130),np.arange(4608),full*w)
    pos=np.random.default_rng(seed+(191123 if signposted else 663811)).integers(63,255,len(docs))
    orderkey='order_sha' if signposted else 'training_order_sha256';assert array_sha(rows)==cfg[orderkey]
    if not signposted:assert array_sha(docs)==cfg['wiki_order_sha256']
    unique=set(rows[:steps*b].tolist())
    with (dr/'train.jsonl').open() as journal:
        examples={i:compact(json.loads(line)) for i,line in enumerate(journal) if i in unique}
    suffix=len(VOCAB.ids('\nThe intermediate entity is'));ledger=[json.loads(l) for l in (folder/'train.jsonl').open()]
    for s in range(1,steps+1):
        selected=rows[(s-1)*b:s*b];wi=pos[(s-1)*w:s*w];assert np.all(np.isin(freq[selected],[8,16]))
        rng=np.random.default_rng(871003+s+7919*seed if signposted else seed*8711+s)
        phase=s if signposted else (1000 if s%3 else 675)
        token_count=0;slots=0
        for view in ('orig','key_edit'):
            for ix in selected:
                cost,labels=row_cost(examples[ix],view,phase,rng,suffix);token_count+=cost;slots+=labels
        extra=3*slots+6*2*b if (not signposted or s<1700) else 0
        difference=(token_count,int((wi+1).sum()),4*b,w,extra);states+=difference
        recorded=ledger[s-1]
        assert tuple(states)==tuple(recorded[k] for k in COSTS),(seed,prefix,s,states,recorded)
        out.append(dict(seed=seed,stage=prefix,step=s,rare=0,**dict(zip(COSTS,map(int,difference)))))


def main():
    approved=read_json(Q/'qualified_courses.json');assert approved['method']=='course_unhinted' and approved['deployment']=='single_native_forward'
    assert sha_file(RUN/'data_qwen_single/train.npz')==approved['train_sha256']
    out=[];summary=[]
    for seed_s,record in approved['seeds'].items():
        seed=int(seed_s);actual=np.zeros(5,np.int64);stage1(seed,actual,out)
        selected=record['calibration'];n=selected['source_task_step'];m=selected['unhinted_training_updates']
        binding(seed,n,True,actual,out);binding(seed,m,False,actual,out)
        assert tuple(actual)==tuple(selected[k] for k in COSTS)
        summary.append(dict(seed=seed,ordinary_supervised_updates=250,file_hint_supervised_updates=n,unhinted_supervised_updates=m,
                selected_scale=selected['scale'],rare_supervision=0,**dict(zip(COSTS,map(int,actual))),total_input_tokens=int(actual[0]+actual[1])))
        print(summary[-1],flush=True)
    write_rows(OUTPUT/'qualified_course_cost_per_step.csv',out);write_rows(OUTPUT/'qualified_course_totals.csv',summary)
    write_json(OUTPUT/'qualified_course_costs.json',dict(courses=summary,method='Independent CPU replay of every selected source training row, random text truncation, official-tokenizer length and teacher fact labels. Development scans, scales with zero updates and discarded candidates are excluded from this selected-path training cost.',registrar_sha256=sha_file(Q/'qualified_courses.json')))


if __name__=='__main__':main()
