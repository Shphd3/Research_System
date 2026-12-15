"""Independent CPU checks of language isolation and the preselected entity dossiers."""
import csv
import hashlib
import json
import unicodedata
from pathlib import Path

import numpy as np

from data_audit import run_solver, sha_file
from data_panel import ROOT as DATA


RUN=DATA.parent
OUTPUT=RUN/'results'/'independent_controls'
WIKI=RUN.parent/'1202_qo_training'/'data'


def read_json(path):
    return json.loads(path.read_text())


def write_json(path,doc):
    temp=path.with_name(path.name+'.partial')
    temp.write_text(json.dumps(doc,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    temp.replace(path)


def write_rows(path,rows):
    if not rows:
        return
    temp=path.with_name(path.name+'.partial')
    with temp.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    temp.replace(path)


def key(title):
    return ' '.join(unicodedata.normalize('NFKC',title).casefold().replace('_',' ').split())


def windows(tokens):
    for row in tokens:
        blocks=np.lib.stride_tricks.sliding_window_view(row,32)
        yield from (block.tobytes() for block in blocks)


def audit_wiki(out):
    m=read_json(WIKI/'language_manifest.json');groups=('train','dev','test')
    assert all(sha_file(WIKI/name)==ref for name,ref in m['payload_sha256'].items())
    arrays={k:np.load(WIKI/f'language_{k}.npy',allow_pickle=False) for k in groups}
    with (WIKI/'language_test_rows.csv').open() as f:
        held=list(csv.DictReader(f))
    with np.load(m['reference']) as ref:
        assert np.array_equal([int(r['source_row']) for r in held],ref['wiki_row'])
        assert np.array_equal([int(r['domain']) for r in held],ref['wiki_domain'])
    assert [arrays[k].shape for k in groups]==[(4608,256),(288,256),(72,256)]
    assert len(set(tuple(row) for row in arrays['test']))==72
    titles={}
    for g in ('train','dev'):
        with (WIKI/f'language_{g}_rows.csv').open() as f:
            titles[g]={key(r['title']) for r in csv.DictReader(f)}
        assert len(titles[g])==len(arrays[g])
    target=titles['train']|titles['dev'];possible_hits=set();lines_inspected=0;files=sorted((Path(m['source'])/'extracted').glob('*/test.txt'))
    assert len(files)==9
    for fname in files:
        assert sha_file(fname)==m['raw_sources_sha256'][str(fname)]
        with fname.open() as f:
            for line in f:
                if not line.strip():continue
                lines_inspected+=1
                normalized=key(line)
                if normalized in target:possible_hits.add(normalized)
    dev32=set(windows(arrays['dev']));test32=set(windows(arrays['test']))
    matching_dev=matching_test=0
    for seq in windows(arrays['train']):
        matching_dev+=seq in dev32
        matching_test+=seq in test32
    empirical={('train','dev'):(len(titles['train']&titles['dev']),matching_dev),
              ('train','test'):(len(titles['train']&possible_hits),matching_test),
              ('dev','test'):(len(titles['dev']&possible_hits),len(dev32&test32))}
    table=[]
    for (a,b),(titlehits,overlaps) in empirical.items():
        assert titlehits==overlaps==0
        table.append(dict(first=a,second=b,first_windows=len(arrays[a]),second_windows=len(arrays[b]),
                          first_32token_spans=len(arrays[a])*225,second_32token_spans=len(arrays[b])*225,
                          shared_exact_32token_spans=overlaps,common_article_titles=titlehits,
                          identical_256token_windows=len(set(x.tobytes() for x in arrays[a])&set(x.tobytes() for x in arrays[b]))))
    write_rows(out/'wiki_isolation.csv',table)
    write_json(out/'wiki_source.json',dict(frozen_data_sha256=sha_file(WIKI/'language_manifest.json'),
        heldout_original_source_ids_verified=72,heldout_target_count=72*192,heldout_domains=9,
        exact_32token_comparison='literal byte equality on every 32-token stride-1 slice within each stored 256-token context',
        complete_raw_test_files_checked=9,nonblank_raw_test_lines_inspected_for_potential_titles=lines_inspected,
        title_limit='individual article IDs for the 72 legacy packed windows are unavailable; guard against every nonblank line of the nine complete raw confirmation files',
        metadata_and_token_file_sha256=m['payload_sha256']))


def audit_cases(out,data=DATA,solver=run_solver,prefix=''):
    roster=read_json(data/'case_selection.json')['cases'];want={r['row_id']:r for r in roster}
    example_per_family={};first_rare={};table=[]
    with (data/'test.jsonl').open() as f:
        for i,line in enumerate(f):
            doc=json.loads(line);family=doc['family_id']
            if doc['frequency']==1:first_rare.setdefault(family,i)
            if i not in want:continue
            assert want[i]['family']==family and want[i]['id']==doc['id'] and doc['frequency']==1
            record=dict(id=doc['id'],row_id=i,family_id=family,source_e03_id=doc['source_e03_id'],question=doc['question'],
                        person=doc['person'],alias=doc['query_alias'],intermediate=doc['u'],candidates=doc['choices'],views={})
            for v,r in doc['versions'].items():
                fidx,paths,u,answer,spans,q=solver(r['text'])
                assert fidx==family and q==doc['question'] and u==doc['u'] and answer==r['answer']
                sentences=r['text'].splitlines();positions=np.cumsum([0]+[len(x)+1 for x in sentences])
                fact=[sentences[np.searchsorted(positions,end,side='right')-1] for _,end in spans]
                fp=hashlib.sha256(r['text'].encode()).hexdigest();assert fp==r['fingerprint']
                record['views'][v]=dict(answer=answer,all_paths=paths,evidence_sentences=fact,evidence_tokens=r['evidence_pos'],
                                         edited_token_positions=r['edit_pos'],text=r['text'],sha256=fp)
                table.append(dict(family=family,row_id=i,id=doc['id'],variant=v,source_e03_id=doc['source_e03_id'],
                                  question=q,intermediate=u,answer=answer,first_fact=fact[0],second_fact=fact[1],
                                  changed_token_positions=','.join(map(str,r['edit_pos'])),sha256=fp))
            assert record['views']['key_edit']['edited_token_positions']==record['views']['matched_ctrl_edit']['edited_token_positions']
            example_per_family[family]=record
    assert first_rare=={r['family']:r['row_id'] for r in roster}
    write_rows(out/(prefix+'selected_case_index.csv'),sorted(table,key=lambda r:r['family']))
    write_json(out/(prefix+'selected_case_original_text.json'),[example_per_family[x] for x in range(4)])


def formal_cases(out):
    from data_single_audit import interpret
    registry=read_json(RUN/'results/qwen/qualified_courses.json');data=Path(registry['data_root'])
    assert registry['deployment']=='single_native_forward' and data.name=='data_qwen_single'
    assert sha_file(data/'data_manifest.json')==registry['data_manifest_sha256']
    audit_cases(out,data,interpret,'formal_')


if __name__=='__main__':
    OUTPUT.mkdir(parents=True,exist_ok=True)
    audit_wiki(OUTPUT);audit_cases(OUTPUT)
    if (RUN/'results/qwen/qualified_courses.json').is_file():formal_cases(OUTPUT)
    print('Confirmed zero overlapping contiguous 32-token spans and zero common titles in three split pairs; 20 preselected textual case views independently verified.',flush=True)
