"""Generate and independently solve the E03 two-hop entity panel."""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import itertools
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import numpy as np
from data_panel import ASK, ENTITIES, FREQ, LINKS, OPTIONS, PEOPLE, RECORDS, ROOT, VARIANTS, filename

try:
    from tokenizers import Tokenizer
except ImportError:
    sys.path.append('/data/250010109/dependency_packages/hf_transformers_qwen3')
    from tokenizers import Tokenizer

MODEL = Path(os.environ.get('QWEN_BASE','/data/250010109/model_cache/Qwen3-0.6B-Base-official'))
SPLITS = ('train','val','test')
SEED = 2026120203
# Integer apportionment first at corpus level and then per family. Multiples of
# four permit an exact uniform gold distribution for each literal question.
TRAIN_COUNTS = ((2284,1144,428,144),(2284,1144,428,144),(2288,1140,428,144),(2288,1144,428,140))
STOP = set("a an and are at be by for from in is it of on should that the to what which will with where does who s".split())
FIELD = re.compile(r'\{(\w+)\}')
def compile_pattern(s):
    parts = FIELD.split(s)
    return re.compile('^'+''.join(re.escape(w) if i%2==0 else '(?P<'+w+'>'+'[A-Za-z]+)' for i,w in enumerate(parts))+'$')
RE_FIRST = [compile_pattern(s) for s in LINKS]
RE_SECOND = [compile_pattern(s) for s in RECORDS]
WORDS = re.compile(r"[A-Za-z]+")
class Codec:
    def __init__(self):
        self.tok = Tokenizer.from_file(str(MODEL/'tokenizer.json'))
        self.pad = self.tok.token_to_id('<|endoftext|>')
        self.answer = [[self.one(' '+w) for w in words] for words in OPTIONS]
        assert all(len(self.ids(w))==1 for words in OPTIONS for w in words)
        assert len(set(itertools.chain(*self.answer)))==16
        assert not set(PEOPLE)&set(itertools.chain(*ENTITIES))
        assert all(len(set(ws))==len(ws) and all(len(self.ids(' '+w))==1 for w in ws) for ws in ENTITIES)
        assert all(not set(map(str.lower,ws))&set(itertools.chain(*OPTIONS)) for ws in [PEOPLE,*ENTITIES])
    @lru_cache(maxsize=65536)
    def ids(self,text):
        return tuple(self.tok.encode(text,add_special_tokens=False).ids)
    def one(self,text):
        ids=self.ids(text)
        if len(ids)!=1:raise ValueError((text,ids))
        return ids[0]

def sha(data):
    return hashlib.sha256(data).hexdigest()
def digest_file(p):
    with p.open('rb') as f:
        h=hashlib.sha256()
        for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
    return h.hexdigest()
def atomic_json(p,obj):
    t=p.with_suffix(p.suffix+'.partial');t.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n');t.replace(p)

def filler_bank(codec):
    fillers=[]
    for a,b,c in itertools.product(
            ['The porter','The clerk','A visitor','A courier','The tailor','The chef','The pilot','The usher','A librarian','The artist','A driver','The baker'],
            ['kept','filed','carried','packed','found','brought'],
            ['a quiet daily note','a folded city map','a faded paper map','a spare paper tag','a plain paper slip','a small paper note','a blue paper card','a local street map']):
        s=f'{a} {b} {c}.'
        if len(codec.ids(s+'\n'))==8:fillers.append(s)
    assert len(fillers)>=32
    return fillers

def plan(split,rng):
    counts=TRAIN_COUNTS if split=='train' else np.full((4,4),128 if split=='val' else 256)
    specs=[]
    for f in range(4):
        for s in range(4):
            for _ in range(counts[f][s]//4):
                who=str(rng.choice(PEOPLE))
                for label in rng.permutation(4):
                    specs.append((f,s,who,int(label)))
    rng.shuffle(specs)
    return specs

def generate(split, row_id, spec, rng, fillers):
    f,s,person,label=spec
    people=[person,*[str(v) for v in rng.choice([p for p in PEOPLE if p!=person],2,replace=False)]]
    ents=[[str(v) for v in rng.choice(pool,4,replace=False)] for pool in ENTITIES]
    assignments=[rng.permutation(4).tolist()[:3] for _ in range(4)]
    attrs=[rng.permutation(4).tolist() for _ in range(4)]
    target=assignments[f][0]
    old=attrs[f].index(label)
    attrs[f][target],attrs[f][old]=attrs[f][old],attrs[f][target]
    order=rng.permutation(20).tolist()
    return dict(id=f'{split}-{row_id:05d}',row_id=row_id,split=split,family_id=f,shell_id=s,frequency=FREQ[s],combo_id=4*f+s,
                people=people,entities=ents,assignments=assignments,attrs=attrs,sentence_order=order,person=person,
                question=ASK[f][s].format(p=person),choices=list(OPTIONS[f]),answer=OPTIONS[f][label],middle=target,
                u=ents[f][target],u_choices=ents[f],filler=[fillers[i] for i in rng.choice(len(fillers),32,replace=False)] if split=='test' else [])

def lines(doc,variant):
    f=doc['family_id'];q=doc['middle'];attrs=[row.copy() for row in doc['attrs']]
    pair=q^2
    # Key swap in the relevant columns; control swap in adjacent columns. Both
    # preserve the entire set and multiplicity of answer tokens in every family.
    if variant=='key_edit': attrs[f][q],attrs[f][pair]=attrs[f][pair],attrs[f][q]
    if variant in ('irrel_edit','matched_ctrl_edit'):
        a,b=q^1,pair^1;attrs[f][a],attrs[f][b]=attrs[f][b],attrs[f][a]
    out=[]
    for fam in range(4):
        for j,p in enumerate(doc['people']):
            u=doc['entities'][fam][doc['assignments'][fam][j]]
            out.append(LINKS[fam].format(p=p,x=u))
    for fam in range(4):
        for i in (0,2):
            a,b=i,i+1
            if fam==f and variant.startswith('matched_ctrl_'):a,b=b,a
            out.append(RECORDS[fam].format(x=doc['entities'][fam][a],y=doc['entities'][fam][b],
                                           a=OPTIONS[fam][attrs[fam][a]],b=OPTIONS[fam][attrs[fam][b]]))
    return [out[i] for i in doc['sentence_order']]

def solve(rendered,question,codec):
    """Independent parser: no generator metadata or hidden assignment tables."""
    firsts=[{} for _ in range(4)];seconds=[{} for _ in range(4)]
    for ix,line in enumerate(rendered):
        found=False
        for f,pat in enumerate(RE_FIRST):
            m=pat.fullmatch(line)
            if m:
                p,u=m['p'],m['x'];assert p not in firsts[f];firsts[f][p]=(u,ix);found=True;break
        if found:continue
        for f,pat in enumerate(RE_SECOND):
            m=pat.fullmatch(line)
            if m:
                for u,w in ((m['x'],m['a']),(m['y'],m['b'])):
                    assert u not in seconds[f];seconds[f][u]=(w,ix)
                found=True;break
        assert found,line
    for f in range(4):
        assert len(firsts[f])==3 and Counter(w for w,_ in seconds[f].values())==Counter(OPTIONS[f])
    matched=[(f,g) for f,templates in enumerate(ASK) for s in templates if (g:=compile_pattern(s).fullmatch(question))]
    assert len(matched)==1
    f,m=matched[0];p=m['p'];u,i1=firsts[f][p];w,i2=seconds[f][u]
    positions=[];prefix=[0]
    for line in rendered:prefix.append(prefix[-1]+len(codec.ids(line+'\n')))
    for ix,word in ((i1,u),(i2,w)):
        ids=codec.ids(rendered[ix]+'\n');token=codec.one(' '+word)
        assert ids.count(token)==1
        positions.append(prefix[ix]+ids.index(token))
    return f,u,w,positions,prefix[-1]

def write_panel(p,rows,pad):
    length=max(len(r['input_ids']) for r in rows)
    ids=np.full((len(rows),length),pad,dtype=np.int32)
    for i,r in enumerate(rows):
        ids[i,:len(r['input_ids'])]=r['input_ids']
    fields={k:np.asarray([r[k] for r in rows],dtype=np.int32) for k in rows[0] if k!='input_ids'}
    t=p.with_name(p.name+'.partial')
    with t.open('wb') as fp:np.savez_compressed(fp,input_ids=ids,**fields)
    t.replace(p)

def structured_cases(path,examples):
    out=['# E03 四个家族的完整题面与反事实','',
         '每个样例的两组修改在同一原题上进行。一次交换两个属性值，使四种答案仍各出现一次。精确同距对照另外提供语义相同的镜像原题，两个被改词元位置与关键编辑完全一致。']
    for doc in examples:
        f=doc['family_id'];out.extend(['',f"## F{f}　{doc['id']}　频次 {doc['frequency']}",'',
                f"目标人物 {doc['person']}，第一跳 {doc['u']}。四个备选为 {', '.join(doc['choices'])}。位置从零计。"])
        for k in VARIANTS[:3]:
            v=doc['versions'][k];out.extend(['',f"### {k}　答案 {v['answer']}",'',
                      f"第一跳和第二跳的证据位置为 {v['evidence_pos']}，成对编辑词元为 {v['edit_pos']}。",'','```text',v['text'],'```'])
    path.write_text('\n'.join(out)+'\n')

def raw_input_names():
    return sorted({'train.jsonl','val.jsonl','test.jsonl','vocab.json',filename('train'),filename('val'),
                   *(filename('test',v,d) for v in VARIANTS for d in (0,128,256))})


def build(out):
    codec=Codec();fillers=filler_bank(codec);out.mkdir(exist_ok=True,parents=True)
    from data_case_pairs import select_pairs
    manifest_path=out/'data_manifest.json'
    if manifest_path.is_file() and all((out/p).is_file() for p in ('sample_cases.md','data_audit.md')):
        previous=json.loads(manifest_path.read_text())
        complete=(previous.get('seed')==SEED and previous.get('tokenizer_sha256')==digest_file(MODEL/'tokenizer.json')
                  and set(previous['file_sha256'])==set(raw_input_names()) and
                  all((out/name).is_file() and digest_file(out/name)==value for name,value in previous['file_sha256'].items()))
        if complete:
            if not (out/'case_pairs.json').is_file():select_pairs(out)
            print('validated existing panel',out,flush=True)
            return
    report={'seed':SEED,'tokenizer':str(MODEL/'tokenizer.json'),'tokenizer_sha256':digest_file(MODEL/'tokenizer.json'),
            'pad_id':codec.pad,'options':OPTIONS,'answer_ids':codec.answer,
            'bare_answer_ids':[[codec.one(w) for w in opts] for opts in OPTIONS],
            'right_padding':True,'add_special_tokens':False,'frequency_targets':FREQ,'splits':{}}
    all_queries={q.format(p=name).lower() for family in ASK for q in family for name in PEOPLE}
    assert not any(answer in query for query in all_queries for group in OPTIONS for answer in group)
    overlap=[]
    for f in range(4):
        main=set(WORDS.findall(' '.join(ASK[f][:2]).replace('{p}','').lower()))-STOP
        rare=set(WORDS.findall(ASK[f][3].replace('{p}','').lower()))-STOP
        overlap.append(sorted(main&rare))
    report['head_rare_content_word_intersection']=overlap
    assert not any(overlap),overlap
    fingerprints=set();archives=set();entity_sets=set();vocab=set(codec_id for row in codec.answer for codec_id in row)
    vocab.add(codec.pad);samples=[]
    # Generate test variants from the original rows in a separate pass to keep
    # memory bounded and to make orig training arrays available immediately.
    for k,split in enumerate(SPLITS):
        rng=np.random.default_rng(SEED+k);records=[];rowmeta=[];freq=Counter();question_labels=defaultdict(Counter)
        variants=VARIANTS if split=='test' else ('orig',);check_fp=0
        generated=out/(split+'.jsonl.partial')
        with generated.open('w') as fjson:
            for i,spec in enumerate(plan(split,rng)):
                doc=generate(split,i,spec,rng,fillers)
                f,s,person,label=spec;opts=OPTIONS[f];four=codec.answer[f]
                versions={};shortrows={};question=doc['question']
                assert not set(WORDS.findall(question.lower()))&set(itertools.chain(*OPTIONS))
                question_labels[question][label]+=1;freq[(f,s)]+=1
                for v in variants:
                    sentences=lines(doc,v);fam,u,answer,pos,insert=solve(sentences,question,codec)
                    assert fam==f and u==doc['u']
                    if v=='key_edit':assert answer!=doc['answer']
                    else:assert answer==doc['answer']
                    pieces=[codec.ids(x+'\n') for x in sentences]
                    text='\n'.join(sentences)+'\nQuestion: '+question+'\nAnswer:'
                    ids=tuple(itertools.chain.from_iterable(pieces))+codec.ids('Question: '+question+'\nAnswer:')
                    # Full rescan on each short prefix ensures boundary concatenation
                    # matches the official tokenizer. Terms added for the distances
                    # are audited after assembly below.
                    assert ids==tuple(codec.tok.encode(text,add_special_tokens=False).ids)
                    assert ids[-1]==codec.one(':') and ids[0]!=codec.pad
                    fp=sha(text.encode());assert fp not in fingerprints
                    fingerprints.add(fp);check_fp+=1
                    if v=='orig':
                        archive=sha('\n'.join(sorted(sentences)).encode());assert archive not in archives;archives.add(archive)
                        entities=sha('\n'.join(sorted(doc['people']+list(itertools.chain(*doc['entities'])))).encode());assert entities not in entity_sets;entity_sets.add(entities)
                    shortrows[v]=dict(input_ids=ids,lengths=len(ids),family_id=f,shell_id=s,frequency=FREQ[s],combo_id=4*f+s,
                          labels=opts.index(answer),answer_ids=codec.one(' '+answer),choices=four,middle=doc['middle'],
                          u_ids=codec.one(' '+u),u_choices=[codec.one(' '+w) for w in doc['entities'][f]],
                          evidence_pos=pos,row_id=i,insert_pos=insert)
                    versions[v]=dict(text=text,answer=answer,evidence_pos=pos,edit_pos=[],fingerprint=fp)
                if split=='test':
                    diffs={}
                    for v,base in [('key_edit','orig'),('irrel_edit','orig'),('matched_ctrl_edit','matched_ctrl_orig')]:
                        a,b=shortrows[v]['input_ids'],shortrows[base]['input_ids']
                        assert len(a)==len(b) and Counter(a)==Counter(b)
                        diffs[v]=[i for i,(x,y) in enumerate(zip(a,b)) if x!=y];assert len(diffs[v])==2
                        versions[v]['edit_pos']=diffs[v]
                    assert all(abs(i-j)==2 for i,j in zip(diffs['key_edit'],diffs['irrel_edit']))
                    assert diffs['key_edit']==diffs['matched_ctrl_edit']
                    assert shortrows['orig']['evidence_pos'][1] in diffs['key_edit']
                    assert shortrows['orig']['evidence_pos'][1] not in diffs['irrel_edit']
                    assert Counter(shortrows['orig']['input_ids'])==Counter(shortrows['matched_ctrl_orig']['input_ids'])
                    doc['versions']=versions
                    fid=tuple(itertools.chain.from_iterable(codec.ids(x+'\n') for x in doc['filler']))
                    assert len(fid)==256
                    rowmeta.append((shortrows,fid))
                    if s==3 and not any(xx['family_id']==f for xx in samples):samples.append(doc)
                doc['text']=doc['prompt']=versions['orig']['text']
                doc['evidence_pos']=shortrows['orig']['evidence_pos']
                doc['labels']=label;doc['answer_ids']=four[label];doc['diagnostic_first_entity']=doc['u']
                records.append(shortrows['orig']);vocab.update(shortrows['orig']['input_ids'])
                fjson.write(json.dumps(doc,ensure_ascii=False,separators=(',',':'))+'\n')
        generated.replace(out/(split+'.jsonl'));write_panel(out/filename(split),records,codec.pad)
        assert all(list(sorted(count.values()))==[sum(count.values())//4]*4 for count in question_labels.values())
        report['splits'][split]=dict(rows=len(records),combination_counts=[[freq[f,s] for s in range(4)] for f in range(4)],
                exact_question_strings=len(question_labels),question_only_empirical_bayes=sum(max(c.values()) for c in question_labels.values())/len(records),
                unique_short_prompts=check_fp,min_tokens=min(r['lengths'] for r in records),max_tokens=max(r['lengths'] for r in records))
        print('generated',split,len(records),flush=True)
        if split!='test':continue
        # Re-tokenize all 5x2 perturbations for every input, validating the
        # exact changes in distance for both evidence relations and controls.
        documents=[json.loads(l) for l in (out/'test.jsonl').open()]
        for v in VARIANTS:
            for dist in (0,128,256):
                if v=='orig' and dist==0:continue
                output=[]
                for i,(versions,fid) in enumerate(rowmeta):
                    row=dict(versions[v]);inp=row['input_ids'];ix=row['insert_pos']
                    assert max(row['evidence_pos'])<ix
                    row['input_ids']=inp[:ix]+fid[:dist]+inp[ix:];row['lengths']+=dist
                    assert row['lengths']==len(row['input_ids'])
                    if dist:
                        d=documents[i];raw=d['versions'][v]['text'].replace('\nQuestion:', '\n'+'\n'.join(d['filler'][:dist//8])+'\nQuestion:')
                        assert tuple(codec.tok.encode(raw,add_special_tokens=False).ids)==row['input_ids']
                        fp=sha(raw.encode());assert fp not in fingerprints;fingerprints.add(fp)
                    output.append(row);vocab.update(row['input_ids'])
                write_panel(out/filename('test',v,dist),output,codec.pad)
    vocab.update(codec.one(' '+w) for pool in ENTITIES for w in pool)
    atomic_json(out/'vocab.json',dict(ids=sorted(vocab),pad_id=codec.pad,options=OPTIONS,answer_ids=codec.answer))
    report.update(cross_split_surface_collisions=0,unique_backgrounds=len(archives),unique_entity_bags=len(entity_sets),
            checked_surface_fingerprints=len(fingerprints),lexical_overlap=0,matched_control_gap_tokens=0,same_original_control_gap_tokens=2,
            evidence_attribute_histogram='each of 16 answer tokens has exactly one fact in all dossiers and edits',
            exact_long_distance_retokenizations=4096*5*2,full_corpus_short_retokenizations=16000+2048+4096*5,
            long_distractor_bank_size=len(fillers),vocab_size_observed=len(vocab),samples=[x['id'] for x in sorted(samples,key=lambda d:d['family_id'])])
    report['file_sha256']={name:digest_file(out/name) for name in raw_input_names()}
    atomic_json(out/'data_manifest.json',report)
    structured_cases(out/'sample_cases.md',sorted(samples,key=lambda d:d['family_id']))
    (out/'data_audit.md').write_text(audit_text(report))
    select_pairs(out)
    print('panel validated',len(fingerprints),flush=True)


def audit_text(r):
    out=['# E03 实体两跳数据审计','', '每道题的档案包含三个人、四种完整检索关系。每一族有四个二跳实体，每个答案值恰出现一次。关键和无关编辑都保持全档案词元计数不变。','',
         '| 切分 | 题数 | 16／8／3／1 档逐族数量 | 不同的逐字问题 | 仅看问句的最优四选一 |','|---|---:|---|---:|---:|']
    for k,s in r['splits'].items():
        out.append('| '+k+' | '+str(s['rows'])+' | '+' · '.join('/'.join(map(str,row)) for row in s['combination_counts'])+' | '+str(s['exact_question_strings'])+' | 25.00% |')
    out+=['','为让每一种包含人名的逐字问题都恰好对应四个等频答案，训练数按每题四联组分配，四族稀有组合分别为 144、144、144、140 题。目标比例 16:8:3:1 在 16,000 题中必须取整。独立新表检验与训练集大小分别为 4,096 和 16,000，留出稀有组合共 1,024 道。','',
          '| 检索族 | 答案字符串 | 接在 Answer: 后（含空格）的词元 ID | 裸词 ID |','|---|---|---|---|']
    for i,w in enumerate(OPTIONS):
        out.append(f"| F{i} | "+', '.join(w)+' | '+', '.join(map(str,r['answer_ids'][i]))+' | '+', '.join(map(str,r['bare_answer_ids'][i]))+' |')
    out+=['','Qwen 原分词器逐字检查 16 个答案在裸词、作答位置都是单词元。另将 80 个人名代入全部 16 套模板，1,280 个可能问句中，16 个候选答案连忽略大小写的子串命中也均为零。问题词面剔除人名及功能词后，每族 16、8 两个高频档与 1 档的内容词也没有交集。','',
          f"原始档案、顺序无关的实体集合分别有 {r['unique_backgrounds']:,} 和 {r['unique_entity_bags']:,} 个，训练、验证、测试均无重复。跨全部版本校验 {r['checked_surface_fingerprints']:,} 条题面指纹。另一路文本解析器从实际英语句子恢复人物、实体和属性，逐题断言金标。没有向普通题面写入族号、候选列表或答案提示。",'',
          '每题保留两组无关编辑。共享同一原题时，改同族另一列的两个答案词元，因此和关键编辑的两个位置各差 2 词元。在严格零差的配对控制中，将两个并列实体和值各自对调，先生成语义相同的参考原题，再交换无关值。这两个无关编辑词元与原始关键编辑的绝对位置逐项相同。比较零差无关编辑应使用其自有参考原题，避免把换序效应计入干预。两类交换都只改变第二跳的事实指派。实际 Qwen 词元的全部计数和档案长度逐题完全相同，而 orig 与 key_edit 的金标不同。因此，任何只读无序词袋的固定决策器，都不可能在这两版上同时答对。','',
          '在证据之后、问题之前插入 16 或 32 句与档案无关、每句恰 8 个词元的实体活动记录。所有测试变体逐字重分词核验，距离恰增加 128 或 256 个词元，词元位置 0 是自然文本。','',
          '[文件及各层校验](data_manifest.json) · [逐词元独立复核](../results/independent_controls/paired_edits.csv) · [原题及全部反事实示例](sample_cases.md)']
    return '\n'.join(out)+'\n'


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=ROOT);build(p.parse_args().out)
