"""New unseen English dossiers for terminal micro checkpoints after their selection seal."""
from collections import Counter,defaultdict
import hashlib
import itertools
import json
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'1202_entity_routing'))
from data_generate import Codec,MODEL,atomic_json,digest_file,filler_bank,generate,lines,plan,solve,write_panel
from data_panel import FREQ,OPTIONS,ROOT as E03,VARIANTS,filename

RUN=E03.parent.parent/'1203_e04_efficiency'
DEST=RUN/'data_micro_blind'
SEED=2026120318461927


def hash_text(text):return hashlib.sha256(text.encode()).digest()


def entity_key(people,entities):
    return hash_text('\0'.join(sorted([*people,*itertools.chain.from_iterable(entities)])))


def prior_assets():
    bags=set();surfaces=set();sources={}
    roots=[E03,*[RUN/name for name in ('data_qwen','data_qwen_single','data_qwen_signpost','data_qwen_legend','data_qwen_readable_diagnostic')]]
    for home in roots:
        for path in sorted(home.glob('*.jsonl')):
            if path.name.startswith('.'):continue
            sources[str(path)]=digest_file(path)
            with path.open() as f:
                for line in f:
                    d=json.loads(line);bags.add(entity_key(d.get('source_people',d.get('people')),d.get('source_entities',d.get('entities'))))
                    for v in d.get('versions',{'orig':{'text':d['text']}}).values():
                        txt=v['text'];surfaces.add(hash_text(txt))
                        if d.get('filler'):
                            sep='\nQuestion:' if home==E03 else '\n? '
                            for count in (16,32):
                                older,last=txt.split(sep);surfaces.add(hash_text(older+'\n'+'\n'.join(d['filler'][:count])+sep+last))
                    if home==E03 and d['split'] in ('train','val'):
                        txt='\n'.join(lines(d,'key_edit'))+'\nQuestion: '+d['question']+'\nAnswer:';surfaces.add(hash_text(txt))
    return bags,surfaces,sources


def main():
    DEST.mkdir(parents=True,exist_ok=True);codec=Codec();fill=filler_bank(codec);rng=np.random.default_rng(SEED)
    bag,prior,source_hashes=prior_assets();prior_bags=len(bag);prior_prompts=len(prior)
    new=set();case={};rr={v:[] for v in VARIANTS};docs=[];counts=Counter();qgroups=defaultdict(Counter);fillers=[];rejections=0
    filename_raw=DEST/'test.jsonl';tmp=filename_raw.with_suffix('.jsonl.partial')
    with tmp.open('w') as writer:
        for i,spec in enumerate(plan('test',rng)):
            while True:
                d=generate('test',i,spec,rng,fill);entity=entity_key(d['people'],d['entities'])
                if entity not in bag:break
                rejections+=1
            bag.add(entity);d['id']=f'blind-{i:05d}';d['cohort']='post-E03 independent frozen English confirmation'
            f,s,person,label=spec;opts=d['choices'];d['versions']={}
            for v in VARIANTS:
                sentences=lines(d,v);fam,u,answer,pos,insert=solve(sentences,d['question'],codec)
                assert (fam,u)==(f,d['u']) and (answer==d['answer'])==(v!='key_edit')
                raw='\n'.join(sentences)+'\nQuestion: '+d['question']+'\nAnswer:';ids=codec.ids(raw)
                assert ids[pos[0]]==codec.one(' '+u) and ids[pos[1]]==codec.one(' '+answer)
                fp=hash_text(raw);assert fp not in prior and fp not in new;new.add(fp)
                row=dict(input_ids=ids,lengths=len(ids),family_id=f,shell_id=s,frequency=FREQ[s],combo_id=4*f+s,
                         labels=opts.index(answer),answer_ids=codec.one(' '+answer),choices=codec.answer[f],middle=d['middle'],
                         u_ids=codec.one(' '+u),u_choices=[codec.one(' '+w) for w in d['u_choices']],evidence_pos=pos,row_id=i,insert_pos=insert)
                rr[v].append(row);d['versions'][v]=dict(text=raw,answer=answer,evidence_pos=pos,edit_pos=[],fingerprint=fp.hex())
            for k,r in [('key_edit','orig'),('irrel_edit','orig'),('matched_ctrl_edit','matched_ctrl_orig')]:
                x,y=(np.asarray(rr[w][-1]['input_ids']) for w in (k,r));p=np.flatnonzero(x!=y);assert len(p)==2 and np.array_equal(x[p],y[p[::-1]])
                d['versions'][k]['edit_pos']=p.tolist()
            assert Counter(rr['orig'][-1]['input_ids'])==Counter(rr['matched_ctrl_orig'][-1]['input_ids'])
            assert d['versions']['key_edit']['edit_pos']==d['versions']['matched_ctrl_edit']['edit_pos']
            assert all(abs(a-b)==2 for a,b in zip(d['versions']['irrel_edit']['edit_pos'],d['versions']['key_edit']['edit_pos']))
            d['text']=d['prompt']=d['versions']['orig']['text'];d['evidence_pos']=d['versions']['orig']['evidence_pos'];d['labels']=label;d['answer_ids']=codec.answer[f][label];d['diagnostic_first_entity']=d['u']
            assert all(word not in d['question'].lower() for group in OPTIONS for word in group)
            counts[f,s]+=1;qgroups[d['question']][d['answer']]+=1
            if s==3:case.setdefault(f,dict(family=f,row_id=i,id=d['id'],frequency=1))
            feed=list(itertools.chain.from_iterable(codec.ids(x+'\n') for x in d['filler']));assert len(feed)==256;fillers.append(feed)
            writer.write(json.dumps(d,ensure_ascii=False,separators=(',',':'))+'\n');docs.append(d)
    assert len(docs)==4096 and all(counts[f,s]==256 for f,s in itertools.product(range(4),repeat=2))
    assert all(len(v)==4 and len(set(v.values()))==1 for v in qgroups.values())
    tmp.replace(filename_raw);hashes={filename_raw.name:digest_file(filename_raw)}
    for v in VARIANTS:
        for dist in (0,128,256):
            prepared=[]
            for j in range(0,len(docs),64):
                group=docs[j:j+64];texts=[];sources=[]
                for ii,d in enumerate(group,j):
                    base=rr[v][ii];ix=base['insert_pos'];orig=base['input_ids'];text=d['versions'][v]['text']
                    if dist:
                        pre,q=text.split('\nQuestion:');text=pre+'\n'+'\n'.join(d['filler'][:dist//8])+'\nQuestion:'+q
                        fp=hash_text(text);assert fp not in new and fp not in prior;new.add(fp)
                    row=base.copy();row['input_ids']=(*orig[:ix],*fillers[ii][:dist],*orig[ix:]);row['lengths']=base['lengths']+dist
                    assert max(row['evidence_pos'])<ix and len(row['input_ids'])==row['lengths'];sources.append(row);texts.append(text)
                for row,encoded in zip(sources,codec.tok.encode_batch(texts,add_special_tokens=False)):
                    assert tuple(encoded.ids)==row['input_ids']
                prepared.extend(sources)
            file=DEST/filename('test',v,dist);write_panel(file,prepared,codec.pad);hashes[file.name]=digest_file(file)
        print('blind',v,4096,flush=True)
    assert len(new)==4096*15 and len(bag)==prior_bags+4096
    atomic_json(DEST/'case_selection.json',dict(rule='lowest row ID in rare stratum in each family; frozen before model scoring',cases=[case[i] for i in range(4)]))
    meta=dict(seed=SEED,tokenizer_sha256=digest_file(MODEL/'tokenizer.json'),raw_generator_sha256=digest_file(HERE.parent/'1202_entity_routing/data_generate.py'),
              generator_sha256=digest_file(Path(__file__)),source_distribution='unmodified E03 English figure grammar, vocabulary and test sampling plan; independent random draws',
              source_sha256=source_hashes,file_sha256=hashes,splits={'test':{'rows':4096,'combination_counts':[[256]*4 for _ in range(4)]}},
              answer_ids=codec.answer,options=OPTIONS,pad_id=codec.pad,bare_answer_ids=[[codec.one(x) for x in group] for group in OPTIONS],
              unique_archives=4096,prior_distinct_entity_sets=prior_bags,prior_unique_surface_fingerprints=prior_prompts,rejected_source_entity_bags=rejections,
              duplicated_entity_bags=0,overlap_with_any_prior_surface=0,full_retokenized_inputs=len(new),irrelevant_same_base_gap=2,mirrored_gap=0,
              exactly_matched_edit_coordinates=2*4096*3,exact_literal_question_only_accuracy=.25,
              evidence='two source token locations before long filler, indices zero-based; labels are per-family 0-3; all none/true/irrelevant judgments distinct from corpus role',
              release_condition='same independent set for all 21 strong-binding checkpoints; authorize computation only after all weights, route controls and analysis choices are sealed; generation/QC never runs a language model')
    atomic_json(DEST/'data_manifest.json',meta)
    (DEST/'data_audit.md').write_text(f'''# 微型强绑定模型的额外独立确认面板

4,096 份新档案按 4 族 × 4 档各取 256 份，来自 E03 原始自然句式、人物字表和采样规则。独立种子为 {SEED}。相比全部先前相关数据，排除 {prior_bags:,} 个顺序无关的实体集合，并直接比较 {prior_prompts:,} 个前次实际输入指纹。新档案实体组合和新题面指纹的交集均为 0。只看完整字面问句的四选一最优值仍为25%。

原题、关键交换、同原题无关交换、镜像参考与镜像无关交换分别提供原距、+128与+256。61,440 个完整输入均按正式 Qwen 分词器独立重分词，语句解析验证第一跳、中间实体、答案和两跳证据。关键交换翻转金标，所有编辑保持整篇词袋；同一原题比较的位置差始终为2，镜像下 24,576 个词元坐标完全一致。

样本编号为 `blind-00000` 至 `blind-04095`，`row_id` 为各视图公用位置。文件加载与 E03 相同。正式评分须基于已经封存的全部21个强绑定检查点及其路由供体；本文件描述数据生成和审计。

[哈希、来源和划分](data_manifest.json) · [四个事前案例](case_selection.json) · [全部英文原文](test.jsonl)
''')
    print('blind generation finished',len(new),prior_bags,prior_prompts,flush=True)


if __name__=='__main__':main()
