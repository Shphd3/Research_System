"""External textual solver and full official-tokenizer replay for the E04 Qwen panel."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
from itertools import product
import json
from pathlib import Path
import re
import sys

import numpy as np
from data_panel import CODES, E03, ROOT, VARIANTS, filename

try:
    from tokenizers import Tokenizer
except ImportError:
    sys.path.append('/data/250010109/dependency_packages/hf_transformers_qwen3')
    from tokenizers import Tokenizer

# These are the task's public symbol grammar, written independently of the renderer.
SELECT1={'vk':'@','zf':'#'}
SELECT2={'xj':'&','qp':'%'}


def run_solver(text):
    pre,post=text.split('\n? ')
    q=post.removesuffix('\nAnswer:')
    assert post.endswith('\nAnswer:')
    cues=re.findall(r'[a-zA-Z]+',q)
    b0,=[SELECT1[c] for c in cues if c in SELECT1]
    b1,=[SELECT2[c] for c in cues if c in SELECT2]
    whom,=[c for c in cues if c.isupper()]
    subject={};table={};pos=0
    for line in pre.splitlines():
        parts=line[:-1].split()
        if parts[0] in SELECT1.values():
            tag,name,lbr,code,rbr,arrow,value=parts
            assert (lbr,rbr,arrow)==('[',']','->') and (tag,code) not in subject
            st=pos+line.index(' -> ')+4
            subject[tag,code]=(value,(st,st+len(value)))
        elif parts[0] in SELECT2.values():
            tag,x,sep,y,eq,v,comma,w=parts
            assert (sep,eq,comma)==('/','=',',') and (tag,x) not in table and (tag,y) not in table
            ix=pos+line.index(' = ')+3
            iy=pos+line.index(' , ')+3
            table[tag,x]=v,(ix,ix+len(v))
            table[tag,y]=w,(iy,iy+len(w))
        else:
            assert parts[0]=='~'
        pos+=len(line)+1
    ans=[];targets=[];spans=[];subjects={p for a,p in subject}
    for p in subjects:
        vals=[]
        for a,b in product(('@','#'),('&','%')):
            x,span=subject[a,p];v,vspan=table[b,x]
            vals.append(v)
            if p==whom:
                ans.append(v);targets.append(x);spans.append((span,vspan))
        assert len(set(vals))==4 and all(c in CODES for c in vals)
    fam=(2 if b0=='#' else 0)+(1 if b1=='%' else 0)
    return fam,ans,targets[fam],ans[fam],spans[fam],q


def sha_file(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for x in iter(lambda:f.read(1<<20),b''):h.update(x)
    return h.hexdigest()


def csvout(path,rows):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)


def replay(out):
    manifest=json.loads((out/'data_manifest.json').read_text())
    reserve=json.loads((out/'reserve_manifest.json').read_text())
    t=Tokenizer.from_file(str(manifest['tokenizer']))
    cb=np.asarray([t.encode(' '+w,add_special_tokens=False).ids[0] for w in CODES]);assert np.array_equal(cb,manifest['codebook_ids'])
    assert all(len(t.encode(x,add_special_tokens=False).ids)==1 for w in CODES for x in (w,' '+w))
    for fn,sha in manifest['file_sha256'].items():assert sha_file(out/fn)==sha,fn
    for extras in reserve['cohorts'].values():
        assert all(sha_file(out/k)==v for k,v in extras['hashes'].items())
    allfp=set();sources=set();doc_fp=set();scope=[];dist_rows=[];question_rows=[];code_rows=[]
    for dataset in ('train','val','test','course_reserve1','course_reserve2'):
        docs=[json.loads(x) for x in (out/f'{dataset}.jsonl').open()]
        is_extra=dataset.startswith('course_reserve')
        if not is_extra:
            with (E03/f'{dataset}.jsonl').open() as f:
                for d,line in zip(docs,f):
                    s=json.loads(line);assert d['source_e03_id']==s['id']
                    assert s['people']==d['source_people'] and s['entities']==d['source_entities'] and s['id'] not in sources
                    sources.add(s['id'])
        for d in docs:
            f=tuple(sorted(d['source_people']+[g for sub in d['source_entities'] for g in sub]))
            assert f not in doc_fp;doc_fp.add(f)
        selection={'train':('orig',),'course_reserve1':('orig','key_edit'),'course_reserve2':('orig','key_edit')}.get(dataset,VARIANTS)
        distances=(0,) if dataset=='train' or is_extra else (0,128,256)
        subset_labels=['calibration' if i<1024 else 'validation' for i in range(len(docs))] if dataset=='val' else [dataset]*len(docs)
        by_question=defaultdict(Counter);by_choices=defaultdict(Counter);by_family=defaultdict(Counter); by_combo=Counter()
        for i,d in enumerate(docs):
            q=d['question'];assert not any(c.lower() in q.lower() for c in CODES)
            dset=subset_labels[i];by_question[dset,q][d['answer']]+=1
            by_choices[dset,q,tuple(d['choices'])][d['answer']]+=1
            by_family[dset,d['family_id']][d['answer']]+=1;by_combo[dset,d['family_id'],d['shell_id']]+=1
        for dset in sorted(set(subset_labels)):
            for tables,nopt,view in [(by_question,16,'literal question'),(by_choices,4,'literal question + ordered candidates')]:
                rr=[v for k,v in tables.items() if k[0]==dset]
                assert all(len(v)==nopt and len(set(v.values()))==1 for v in rr)
                n=sum(sum(v.values()) for v in rr);correct=sum(max(v.values()) for v in rr)
                question_rows.append(dict(partition=dset,information=view,distinct_inputs=len(rr),items=n,best_correct=correct,optimum=correct/n))
            for fam in range(4):
                fc=by_family[dset,fam];assert len(fc)==16 and len(set(fc.values()))==1
                for c in CODES:code_rows.append(dict(partition=dset,family=fam,code=c,items=fc[c]))
        p0={}
        for v in selection:
            nn=filename(dataset,v,0)
            with np.load(out/nn) as a:p0[v]=dict(a)
        if len(selection)>=5:
            a,k,n,b,m=(p0[v]['input_ids'] for v in VARIANTS)
            eq=lambda x,y:np.array_equal(np.sort(x,axis=1),np.sort(y,axis=1))
            assert all(eq(a,y) for y in (k,n,b,m))
            delta=[x!=y for x,y in ((a,k),(a,n),(b,m))]
            assert all((v.sum(1)==2).all() for v in delta)
            kp,ip,ep=[np.where(v)[1].reshape(len(docs),2) for v in delta]
            assert (np.abs(kp-ip)==2).all() and np.array_equal(kp,ep)
        for v in selection:
            for dist in distances:
                if dist:
                    with np.load(out/filename(dataset,v,dist)) as a:z=dict(a)
                else:z=p0[v]
                n=len(docs);meta=p0[v];ix=np.arange(n)
                for key in meta.keys()-{'input_ids','lengths'}:assert np.array_equal(z[key],meta[key]),(v,dist,key)
                assert np.array_equal(z['lengths'],meta['lengths']+dist)
                assert (z['evidence_pos']<z['insert_pos'][:,None]).all()
                assert np.array_equal(cb[z['global_labels']],z['answer_ids']) and np.array_equal(z['choices'][ix,z['labels']],z['answer_ids'])
                assert np.array_equal(z['path_answer_ids'][ix,z['family_id']],z['answer_ids'])
                assert np.array_equal(z['input_ids'][ix,z['evidence_pos'][:,0]],z['u_ids'])
                assert np.array_equal(z['input_ids'][ix,z['evidence_pos'][:,1]],z['answer_ids'])
                for j in range(0,n,64):
                    ds=docs[j:j+64];strings=[];sol=[]
                    for d in ds:
                        short=d['versions'][v]['text']
                        txt=short
                        if dist:
                            before,question=short.split('\n? ')
                            txt=before+'\n'+'\n'.join(d['filler'][:dist//8])+'\n? '+question
                        h=hashlib.sha256(txt.encode()).digest()
                        assert h not in allfp;allfp.add(h)
                        f,paths,u,expected,spans,query=run_solver(txt)
                        assert f==d['family_id'] and u==d['u'] and expected==d['versions'][v]['answer'] and paths==d['versions'][v]['path_answers']
                        strings.append(txt);sol.append(spans)
                    enc=t.encode_batch(strings,add_special_tokens=False)
                    for start,(en,spans,txt) in enumerate(zip(enc,sol,strings),j):
                        length=int(z['lengths'][start]);assert en.ids==z['input_ids'][start,:length].tolist()
                        for h,(first,last) in enumerate(spans):
                            pos=int(z['evidence_pos'][start,h]);ta,tb=en.offsets[pos]
                            assert ta<=first and tb==last and txt[ta:tb].strip()==txt[first:last]
                scope.append(dict(split=dataset,variant=v,added_tokens=dist,dossiers=n,raw_tokenizations=n,two_evidence_spans=2*n,path_values_checked=4*n))
        if len(selection)>=5:
            for d in distances:
                dist_rows.append(dict(split=dataset,added_tokens=d,paired_dossiers=len(docs),swapped_tokens_each=2,
                       maximum_direct_distance_difference=int(np.abs(kp-ip).max()),maximum_matched_distance_difference=int(np.abs(kp-ep).max()),
                       exactly_matched_coordinates=int((kp==ep).sum()),total_coordinates=kp.size,whole_wordpiece_histograms_equal=True))
        print('independent replay',dataset,len(docs),flush=True)
    csvout(out/'token_replay.csv',scope);csvout(out/'distance_lexical_audit.csv',dist_rows)
    csvout(out/'question_only_audit.csv',question_rows);csvout(out/'family_code_counts.csv',code_rows)
    sel=json.loads((out/'case_selection.json').read_text())
    assert len(set(s['row_id'] for s in sel['cases']))==4
    summary=dict(distinct_all_prompt_hashes=len(allfp),distinct_source_entity_bags=len(doc_fp),
            e03_original_source_rows=len(sources),matched_edits=sum(r['total_coordinates'] for r in dist_rows),
            signed_output_codes=16,direct_edit_distance_delta=2,mirrored_edit_distance_delta=0,
            full_retokenizations=sum(r['raw_tokenizations'] for r in scope),fallback_documents=512)
    (out/'data_audit.json').write_text(json.dumps(summary,indent=2)+'\n')
    report=['# E04 冲突代码两跳面板',
           'E04 复用 E03 的独立训练、验证和测试档案行、原人物与中间实体池，对每份档案重新构造两跳规则。一个问法的两个线索分别选一个人物→实体的表、一个实体→代码的表。同一档案每个起点的四种组合各有一个不同答案。四个评分候选都在上下文中出现，题面省略候选列表，模型预测后按候选索引评分。',
           '| 分区 | 题数 | 每个规则族的 16 / 8 / 3 / 1 档题数 | 用途 |','|---|---:|---|---|',
           '| 训练 | 16,000 | 2,288 / 1,136 / 432 / 144 | 共同课程仅取前两档，专家训练用全档 |',
           '| 校准 | 1,024 | 64 / 64 / 64 / 64 | 选择课程起点与门控偏置步长 |',
           '| 独立验证 | 1,024 | 64 / 64 / 64 / 64 | 检查校准候选是否满足起点门槛 |',
           '| 最终确认 | 4,096 | 256 / 256 / 256 / 256 | 固定训练后评分 |',
           '| 两份备用 | 各 256 | 0 / 0 / 0 / 64 | 按事前顺序复核候选，各自有新独立档案 |','',
           '16 个答案依次为 AA 至 PP 的双写代码，裸词和作答时带空格均为 Qwen 单词元。每族每个代码精确等频，族号不能预测答案词类。每个逐字问句的16个答案精确等频，单看问句的实际最优命中率为 6.25%。给出同题的有序四候选，只看问句与候选的最优命中率为25%。关键交换保持全档案所有词元计数，而正确值改变。任何只用词袋的固定决策器都不能在一对关键编辑上连续选对。',
           '例中 vk/zf 选择第一跳，xj/qp 选择第二跳。每个单独线索由两个族共享。同族四种外壳会更换符号顺序和问句结构。每题的中间实体来自原 E03 四类各一个，再打乱次序。问法、评分代码均与旧语义类别脱钩。训练中的低频数量因按 16 码严格均衡而取每族144题。',
           f"独立语法解析器从序列化题面重建每条路径，将两个证据的实际字符跨度与官方分词器给出的词元覆盖范围逐题比较。共重分词 {summary['full_retokenizations']:,} 条真实输入，全部词元、答案和证据一致。新增干扰均恰好落在全部证据和问句之间，长度严格增加 128 或 256。关键及无关交换各改 2 个词元，同原题的无关改动距关键改动逐项差 2 个词元，镜像参考下 {summary['matched_edits']:,} 个坐标逐项差 0。",
           '两份备用只在预先指定的候选顺序下用于门禁复核。生成时独立抽取人物与原实体池的组合，要求与主面板及彼此无重复。面板可根据固定种子从 data_reserve.py 重放。各项审计均在 CPU 上完成。',
           '[四条事前选定完整案例](sample_cases.md) · [逐视图完整重分词](token_replay.csv) · [距离与词袋审计](distance_lexical_audit.csv) · [逐字问句与候选对照](question_only_audit.csv) · [每个族的16码计数](family_code_counts.csv) · [输入哈希](data_manifest.json) · [备用来源](reserve_manifest.json)']
    prefix='\n\n'.join(report[:2]);table='\n'.join(report[2:10]);rest='\n\n'.join(report[10:])
    (out/'data_audit.md').write_text(prefix+'\n\n'+table+'\n\n'+rest+'\n')
    print(summary,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,default=ROOT);replay(ap.parse_args().out)
