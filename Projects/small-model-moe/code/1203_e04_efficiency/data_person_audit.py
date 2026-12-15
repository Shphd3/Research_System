"""Independent whole-token, actor identity, equal-position and negative-control checks on frozen dossiers."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import re
import numpy as np
from data_audit import sha_file
from data_control_sources import RUN,write_json,read_json,write_rows
from data_generate import Codec
from data_person_panel import ROOT,VARIANTS,SPLITS,load_panel,load_sidecar
from data_single_audit import interpret,bag


def text_counts(prefix,aliases):
    words=Counter(re.findall(r'\b[A-Za-z]+\b',prefix))
    structural=Counter(m[1] for l in prefix.splitlines() if (m:=re.fullmatch(r'~ (\w+) / \w+ : \w+\.',l)))
    return [structural[a] for a in aliases],[words[a] for a in aliases]


def check(job):
    split,v=job;codec=Codec()
    panels=[load_panel(split,v,d) for d in (0,128,256)];side=[load_sidecar(split,v,d) for d in (0,128,256)]
    c=Counter();return_bags=[];peers=[]
    for i,line in enumerate((ROOT/(split+'.jsonl')).open()):
        ds=json.loads(line);aliases=ds['aliases'];src=ds['versions'][v];pre,q=src['text'].split('\n? ')
        original_pre,oq=ds['versions']['orig']['text'].split('\n? ');o=ds['versions']['orig'];qclean=src['question'];qwho=src['query_alias']
        family,paths,u,g,sp,_=interpret(src['text'])
        assert family==ds['family_id'] and u==src['u'] and g==src['answer'] and paths==src['all_paths']
        for j,d in enumerate((0,128,256)):
            p=panels[j];a=side[j]
            pref=pre+('' if d==0 else '\n'+'\n'.join(ds['filler'][:d//8]));archive=pref+'\n? '+q
            enc=codec.tok.encode(archive,add_special_tokens=False);ids=enc.ids
            assert len(ids)==p['lengths'][i]==panels[0]['lengths'][i]+d and ids==p['input_ids'][i,:len(ids)].tolist()
            assert str(p['row_id'][i])==str(ds['row_id']) and p['answer_ids'][i]==codec.one(' '+g) and p['u_ids'][i]==codec.one(' '+u)
            assert ids[int(a['query_alias_pos'][i])]==codec.one(' '+qwho)
            assert [ids[k] for k in p['evidence_pos'][i]]==[codec.one(' '+u),codec.one(' '+g)]
            nc,wc=text_counts(pref,aliases)
            assert nc==a['actor_noise_count'][i].tolist() and wc==a['actor_dossier_count'][i].tolist()
            for key,tab in [('actor_high',nc),('actor_dossier_high',wc)]:
                idx=[k for k,n in enumerate(tab) if n==max(tab)]
                assert a[key][i]==(idx[0] if len(idx)==1 else -1)
            c['tokenized_views']+=1
        for actor,alias in enumerate(aliases):
            qq=re.sub(r'\b'+qwho+r'\b',alias,qclean)
            _,four,uu,yy,_,_=interpret(pre+'\n? '+qq+'\nAnswer:')
            assert len(set(four))==4 and side[0]['actor_answer_ids'][i,actor]==codec.one(' '+yy)
            assert side[0]['actor_u_ids'][i,actor]==codec.one(' '+uu)
        if v=='orig':return_bags.append(bag(ds))
        if v=='query_edit':
            assert pre==original_pre and o['u']!=u and o['answer']!=g
            x=ds['versions']['query_ctrl_orig'];y=ds['versions']['query_ctrl_edit']
            assert x['text'].split('\n? ')[0]==y['text'].split('\n? ')[0] and x['u']==y['u'] and x['answer']==y['answer']
            a0=np.array(codec.ids(o['text']));a1=np.array(codec.ids(src['text']));b0=np.array(codec.ids(x['text']));b1=np.array(codec.ids(y['text']))
            at,=np.flatnonzero(a0!=a1);bt,=np.flatnonzero(b0!=b1);assert at==bt==side[0]['query_alias_pos'][i] and a0[at]==b0[bt] and a1[at]==b1[bt]
            c['exact_query_edit_controls']+=1
        if v=='key_edit' or v.endswith('_key'):
            name='query_edit' if v=='query_key_edit' else 'orig' if v=='key_edit' else v.removesuffix('_key')
            parent=ds['versions'][name];aa=codec.ids(parent['text']);bb=codec.ids(src['text']);assert len(aa)==len(bb) and Counter(aa)==Counter(bb) and np.count_nonzero(np.array(aa)!=bb)==2
            assert parent['u']==u and parent['answer']!=g;c['validated_key_flips']+=1
        if v in ('noise_wrong','noise_equal','noise_rotated'):
            ra=[r for r in pre.splitlines() if not r.startswith('~')];rb=[r for r in original_pre.splitlines() if not r.startswith('~')]
            assert ra==rb and q==oq and (u,g)==(o['u'],o['answer']);c['fact_and_query_identical_noise_views']+=1
        if v=='matched_ctrl_edit':
            a,b=ds['versions']['matched_ctrl_orig'],ds['versions']['key_edit']
            changed=lambda one,two:np.flatnonzero(np.array(codec.ids(one['text']))!=codec.ids(two['text']))
            assert np.array_equal(changed(o,b),changed(a,src)) and len(changed(a,src))==2 and a['answer']==g;c['strict_key_positions_matched']+=2
        c['world_rows']+=1
    return dict(split=split,variant=v,**{k:int(c[k]) for k in ('world_rows','tokenized_views','exact_query_edit_controls','validated_key_flips','fact_and_query_identical_noise_views','strict_key_positions_matched')}),return_bags


def main():
    manifest=read_json(ROOT/'data_manifest.json')
    for split in SPLITS:
        p=ROOT/(split+'_manifest.json');assert sha_file(p)==manifest['split_sha256'][split]
        assert all(sha_file(ROOT/n)==s for n,s in read_json(p)['all_case_files_sha256'].items())
    with ProcessPoolExecutor(max_workers=6) as pool:verified=list(pool.map(check,[(s,v) for s in SPLITS for v in VARIANTS]))
    raw=[a for a,_ in verified];bags=[set(b) for a,b in verified if b];assert len(bags)==2 and all(len(b)==1024 for b in bags) and not bags[0]&bags[1]
    total={k:sum(o[k] for o in raw) for k in raw[0] if k not in ('variant','split')};assert total['tokenized_views']==2048*14*3 and total['exact_query_edit_controls']==2048
    write_rows(ROOT/'audit_coordinates.csv',raw)
    spec=dict(manifest=str(ROOT/'data_manifest.json'),data_manifest_sha256=sha_file(ROOT/'data_manifest.json'),verified=True,calibration=1024,confirmation=1024,
        split_counts={s:1024 for s in SPLITS},independent_worlds=2048,test_overlap=0,structure_audit=str(ROOT/'data_audit.json'),coordinate_audit=str(ROOT/'audit_coordinates.csv'),**total)
    write_json(ROOT/'data_audit.json',spec)
    note=['# 人物选择反事实的独立数据核验','历史原题仅靠档案人物别名出现次数，在训练16,000/16,000、验证2,048/2,048、测试4,096/4,096认出查询人。给定规则族并继续读取两份关系表，可以还原上述全部答案。只给已识别的人、族与候选顺序时，三份划分的经验最优仍是25%。','新开发与盲确认各有1,024个互不重叠的世界，每族、每种问法64。每份档案生成14种条件，并逐一核验原距、+128、+256，共86,016份完整输入。查询换人严格只有一个词元改变，真实中间实体和金标同时变化。镜像无关控制在相同绝对位置把完全相同的旧别名换为新别名，两名真实人物恰好由两张文件映到同样的地点，四路代码依旧都合法。',
          '只改中性行的三个对照保留全部正常事实和原问句。第一个把重复别名移给错误人物；第二个将额外的一次换成档案外的中性别名，让三个真实人物各一次；第三个按每题独立轮换重复标记。三个附加长度各自重算四条中性行和整个背景的词频。同一题的旧/新/其他人对应的代码和中间实体均由独立解析器核对。','[逐条件核对](audit_coordinates.csv) · [历史全集统计](historical_shortcut.csv) · [数据哈希](data_manifest.json)']
    (ROOT/'data_audit.md').write_text('\n\n'.join(note)+'\n')
    write_json(RUN/'receipts/person_panel_verified.json',spec);print(spec,flush=True)


if __name__=='__main__':main()
