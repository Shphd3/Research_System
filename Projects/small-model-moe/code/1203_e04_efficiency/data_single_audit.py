"""Independently parse natural single-valued rows, all four paths, spans and paired variants."""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
from itertools import product
import json
from pathlib import Path
import re

import numpy as np

from data_control_sources import audit_cases,write_json,write_rows
from data_cue import cue_pieces
from data_generate import Codec,digest
from data_panel import CODES,ROOT,VARIANTS,filename
from data_single import FILE_GUIDE,SIGNPOST,SINGLE

F1=re.compile(r'The (home|work) file sends (\w+) \((\w+)\) to (\w+)\.')
F2=re.compile(r'The (red|blue) file gives (\w+) the code (\w+)\.')
F2R=re.compile(r' (\w+) is the code for (\w+) in the (red|blue) file\.')


def interpret(prompt):
    pre,tail=prompt.split('\n? ');question_lines=tail.splitlines();q=question_lines[0];assert question_lines[-1]=='Answer:'
    query=re.findall('[A-Za-z]+',q);who,=[s for s in query if s.isupper()]
    t0,=[s for s in query if s in ('vk','zf')];t1,=[s for s in query if s in ('xj','qp')]
    fam=2*int(t0=='zf')+int(t1=='qp');a={};b={};start=0
    if len(question_lines)==3:
        proof=re.fullmatch(r'Use the (home|work) file first and the (red|blue) file second\.',question_lines[1]);assert proof
        assert proof.groups()==(('home','work')[fam//2],('red','blue')[fam%2])
    else:assert len(question_lines)==2
    for line in pre.splitlines():
        if line.startswith('File guide.'):
            rule=re.findall(r'\b(vk|zf|xj|qp) means (home|work|red|blue)\.',line)
            assert rule==[('vk','home'),('zf','work'),('xj','red'),('qp','blue')] and line==FILE_GUIDE
        elif m:=F1.fullmatch(line):
            tag,alias,_,terminal=m.groups();slot=tag,alias;assert slot not in a
            a[slot]=(terminal,(start+m.start(4),start+m.end(4)))
        elif m:=F2.fullmatch(line):
            tag,entity,value=m.groups();slot=tag,entity;assert slot not in b
            b[slot]=(value,(start+m.start(3),start+m.end(3)))
        elif m:=F2R.fullmatch(line):
            value,entity,tag=m.groups();slot=tag,entity;assert slot not in b
            b[slot]=(value,(start+m.start(1),start+m.end(1)))
        else:
            assert line.startswith('~ '),line
        start+=len(line)+1
    assert len(a)==6 and len(b)==8
    for alias in {s for _,s in a}:
        all_paths=[];middle=[];spans=[]
        for t,j in product(('home','work'),('red','blue')):
            u,usp=a[t,alias];v,vsp=b[j,u];all_paths.append(v);middle.append(u);spans.append((usp,vsp))
        assert len(set(all_paths))==4 and set(all_paths)<=set(CODES)
        if alias==who:result=(fam,all_paths,middle[fam],all_paths[fam],spans[fam],q)
    return result


def bag(doc):
    return tuple(sorted(doc['source_people']+[x for group in doc['source_entities'] for x in group]))


def split_audit(args):
    data,split=args;codec=Codec();codes=dict(zip(CODES,codec.answers.tolist()));seen=[];bins=[];balance=defaultdict(Counter);hist=defaultdict(Counter)
    legend=json.loads((data/'data_manifest.json').read_text()).get('constant_lookup_legend')
    with (data/(split+'.jsonl')).open() as f:docs=[json.loads(line) for line in f]
    base=np.arange(len(docs));distances=(0,128,256) if split in ('val','test') else (0,)
    variants=VARIANTS if len(distances)>1 else ('orig','key_edit');short={};scope=[];conflicts=0;fingerprints=set()
    if split in ('train','test'):
        with (ROOT/(split+'.jsonl')).open() as f:
            for doc,line in zip(docs,f):
                old=json.loads(line);assert all(old[k]==doc[k] for k in ('source_e03_id','person','query_alias','u','family_id','source_people','source_entities','choices','answer','first_routes','second_routes'))
    for i,d in enumerate(docs):
        assert d['row_id']==i
        h=bag(d);seen.append(hashlib.sha256('\0'.join(h).encode()).hexdigest())
        q=d['question'];sel='calibration' if split=='val' and i<1024 else 'validation' if split=='val' else split
        parts=(*d['cue_parts'],d['query_alias']);assert cue_pieces(codec.tok,'? '+q+'\nAnswer:',parts)==[codec.ids(' '+x) for x in parts]
        assert not any(c.lower() in q.lower() for c in CODES)
        balance[sel,q][d['answer']]+=1;balance[sel,q,tuple(d['choices'])][d['answer']]+=1;hist[sel,d['family_id']][d['answer']]+=1
    for group in set(k[0] for k in balance):
        for degree,ls in [(16,2),(4,3)]:
            cells=[v for k,v in balance.items() if k[0]==group and len(k)==ls]
            assert all(len(v)==degree and len(set(v.values()))==1 for v in cells)
            bins.append(dict(partition=group,predictor='question only' if degree==16 else 'question + ordered candidates',cells=len(cells),items=sum(sum(v.values()) for v in cells),correct=sum(max(v.values()) for v in cells),optimum=1/degree))
    for dist in distances:
        for v in variants:
            with np.load(data/filename(split,v,dist)) as p:
                arr=dict(p)
            if dist==0:short[v]=arr
            else:
                assert np.array_equal(arr['lengths'],short[v]['lengths']+dist)
                assert all(np.array_equal(arr[k],short[v][k]) for k in arr.keys()-{'input_ids','lengths'})
            ids=arr['input_ids'];lengths=arr['lengths'];assert np.array_equal(arr['row_id'],base)
            assert np.array_equal(arr['choices'][base,arr['labels']],arr['answer_ids'])
            assert np.array_equal(arr['path_answer_ids'][base,arr['family_id']],arr['answer_ids'])
            assert np.array_equal(ids[base,arr['evidence_pos'][:,0]],arr['u_ids']) and np.array_equal(ids[base,arr['evidence_pos'][:,1]],arr['answer_ids'])
            for j in range(0,len(docs),64):
                txt=[];spans_batch=[]
                for di,d in enumerate(docs[j:j+64],j):
                    render=d['versions'][v]['text'];assert hashlib.sha256(render.encode()).hexdigest()==d['versions'][v]['fingerprint']
                    if legend:assert render.count(legend)==1 and render.split('\n? ')[0].splitlines()[-1]==legend and len(render.split('\n? ')[1].splitlines())==2
                    if dist:
                        pre,post=render.split('\n? ');render=pre+'\n'+'\n'.join(d['filler'][:dist//8])+'\n? '+post
                    fp=hashlib.sha256(render.encode()).digest();assert fp not in fingerprints;fingerprints.add(fp)
                    fam,paths,u,gold,span,q=interpret(render)
                    assert (fam,u,q)==(d['family_id'],d['u'],d['question']) and gold==d['versions'][v]['answer'] and paths==d['versions'][v]['path_answers']
                    assert codes[gold]==arr['answer_ids'][di] and set(paths)==set(d['choices'])
                    assert d['versions'][v]['evidence_pos']==arr['evidence_pos'][di].tolist()
                    txt.append(render);spans_batch.append(span);conflicts+=3
                for k,(en,sp) in enumerate(zip(codec.tok.encode_batch(txt,add_special_tokens=False),spans_batch),j):
                    assert en.ids==ids[k,:lengths[k]].tolist()
                    for ind,(a,b) in zip(arr['evidence_pos'][k],sp):
                        ta,tb=en.offsets[ind];assert ta<=a and b==tb
            scope.append(dict(split=split,view=v,added_tokens=dist,dossiers=len(docs),two_scanned_spans=len(docs)*2,independently_decoded_paths=len(docs)*4))
    original=short['orig']['input_ids'];key=short['key_edit']['input_ids'];ind=original!=key
    assert np.all(ind.sum(1)==2) and np.array_equal(np.sort(original,1),np.sort(key,1))
    kp=np.where(ind)[1].reshape(len(docs),2);aligned=0;gap=None
    if split=='train':assert np.array_equal(kp,short['key_edit']['edit_pos'])
    for v,arr in short.items():assert np.array_equal(np.sort(original,1),np.sort(arr['input_ids'],1))
    if len(variants)==5:
        ordinary=original!=short['irrel_edit']['input_ids'];mirror=short['matched_ctrl_orig']['input_ids']!=short['matched_ctrl_edit']['input_ids']
        assert np.all(ordinary.sum(1)==2) and np.array_equal(mirror,ind)
        dif=np.abs(np.where(ordinary)[1].reshape(len(docs),2)-kp);gap=int(dif.max());assert (dif==2).all()
        aligned=kp.size*len(distances)
    assert all(len(v)==16 and len(set(v.values()))==1 for v in hist.values())
    print('single-sentence independent',split,len(docs),len(fingerprints),flush=True)
    return seen,bins,scope,dict(split=split,full_retokenizations=len(fingerprints),literal_overlap=0,all_person_wrong_paths_legal=conflicts,
                               equal_bag_key_pairs=len(docs),matched_coordinates=aligned,primary_control_coordinate_gap=gap),fingerprints


def main(data):
    m=json.loads((data/'data_manifest.json').read_text());signpost=m.get('public_signpost',False);legend=m.get('constant_lookup_legend')
    assert all(digest(data/file)==expected for file,expected in m['file_sha256'].items())
    splits=('train','val','test','course_reserve1','course_reserve2')
    with ProcessPoolExecutor(max_workers=5) as pool:results=list(pool.map(split_audit,[(data,split) for split in splits]))
    prior=set()
    for split in splits:
        with (ROOT/(split+'.jsonl')).open() as f:
            for line in f:prior.add(hashlib.sha256('\0'.join(bag(json.loads(line))).encode()).hexdigest())
    if signpost or legend:
        for split in splits:
            with (SINGLE/(split+'.jsonl')).open() as f:
                for line in f:prior.add(hashlib.sha256('\0'.join(bag(json.loads(line))).encode()).hexdigest())
    if legend:
        for split in (*splits,'auto_reserve1','auto_reserve2','diagnostic'):
            with (SIGNPOST/(split+'.jsonl')).open() as f:
                for line in f:prior.add(hashlib.sha256('\0'.join(bag(json.loads(line))).encode()).hexdigest())
    seen=set();probes=[];checks=[];scope=[];prompts=set()
    for split,(groups,bins,views,metadata,hashes) in zip(splits,results):
        assert len(set(groups))==len(groups) and not seen.intersection(groups)
        if split not in ('train','test'):assert not prior.intersection(groups)
        assert not prompts.intersection(hashes)
        seen.update(groups);prompts.update(hashes);probes.extend(bins);checks.append(metadata);scope.extend(views)
    write_rows(data/'token_replay.csv',scope);write_rows(data/'question_only_audit.csv',probes);write_rows(data/'distance_lexical_audit.csv',checks)
    audit_cases(data,data,interpret)
    total=sum(r['full_retokenizations'] for r in checks);aligned=sum(r['matched_coordinates'] for r in checks)
    write_json(data/'data_audit.json',dict(unique_inputs=total,full_retokenizations=total,matched_coordinates=aligned,common_base_gap=2,mirror_gap=0,public_signpost=signpost,constant_four_mapping_legend=bool(legend),
        validated_families=4,distinct_entity_bags=len(seen),new_development_and_spare_bags=2560,query_code_intersections=0,
        retained_train_and_test_semantic_records=20096,development_overlap_with_any_earlier_split=0,uniform_four_choice_from_question=0.25,uniform_global_code_from_question=0.0625))
    guide=('本版每个查询公开第一跳、第二跳所选的文件名，同题所有反事实共享同一句指令。路标不出现中间实体、答案、别名或金标。四个指令模板的词元数相等。新开发数据同时与不加路标的单句版及旧代码版隔离。' if signpost else '本版在题末用两个不透明代码指定检索算子。')
    if legend:guide='本版在每个档案末和问句前提供固定的全部四项码表。所有族、频率、文档、距离和编辑都收到同样的四项顺序，问句仍只有两个不透明码用于选择。普通输入中没有逐题挑出的两个表名。长距干扰放在统一图例与问句之间。当前开发和备用与前面所有正式版本及两份自产桥备用、独立机理诊断的源档案不重叠。'
    summary=f'''# E04 单事实自然句的两跳代码面板

训练 16,000 题，最终确认 4,096 题，沿用第一版每个档案、查询规则、候选与金标。校准和独立验证各 1,024 题，两个备用面板各 256 稀有题，这 2,560 份档案与第一版所有数据均无重复。训练按每族 2,288／1,136／432／144 分配，独立验证和测试的每个族及每个外壳具有相同权重。

{guide}

第一跳有 home、work 两种文件。第二跳的 red、blue 文件每行只陈述一个实体的一个代码。四条组合路径都能返回题内四个不同合法代码。两个输入线索和人物别名在四种外壳的实际 Qwen 词元序列完全一致。单看问句时16码最优准确率为6.25%，再给出按原顺序排列的四个候选时最优为25%。每个族的 16 种金标代码等频，每份档案的四个候选在两张末端表中都各出现一次。

独立解析器重算 {total:,} 条实际输入的语义和实际词元，核对两跳字符片段与金标词元坐标以及全部非金标路线。每个关键／无关交换均更改两个值并保持整篇词元计数。一次自然句的末位和下一句首位之间仅隔一个标点词元，因此共同原题上的无关位置分别距关键值 2 词元。在镜像参考下 {aligned:,} 个编辑位置全部精确同距。长版本完整重分词后恰好多 128 或 256 词元。

[逐字实例和金标证据](selected_case_original_text.json) · [词元边界](token_cue_audit.csv) · [逐视图词元复核](token_replay.csv) · [编辑距离](distance_lexical_audit.csv) · [字面问句准确率上界](question_only_audit.csv) · [哈希和划分](data_manifest.json)
'''
    (data/'data_audit.md').write_text(summary)
    print(total,aligned,len(seen),flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('--data',type=Path,default=SINGLE);main(cli.parse_args().data)
