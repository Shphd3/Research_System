"""New all-16-code rare qualification robustness audit, unused in checkpoint selection."""
import json
from collections import Counter
from data_control_sources import RUN, read_json, write_json, write_rows
from data_generate import Codec, digest, filler_bank
from data_person_generate import source_population
from data_single_audit import bag
import data_people_balanced as base
import data_people_balanced_audit as replay

ROOT=RUN/'data_qwen_balanced_people_all16_qualification'
SPLIT='course_reserve1'
SEED=1204016631


def main():
    ROOT.mkdir(parents=True,exist_ok=True)
    people,pools,old=source_population()
    for parent,splits in [('data_qwen_person_audit',('calibration','confirmation')),
                          ('data_qwen_fourpeople_local_two_code',base.SPLITS),('data_qwen_balanced_people',base.SPLITS)]:
        for split in splits:
            with (RUN/parent/(split+'.jsonl')).open() as stream:
                for line in stream:old.add(bag(json.loads(line)))
    previous=old.copy()
    base.OUT=ROOT;base.SEED=SEED;base.ROWS={**base.ROWS,SPLIT:(0,0,0,128)}
    original=base.new_world
    def named(spec,rng,pop,fillers,long,worldno,tag):
        return original(spec,rng,pop,fillers,long,worldno,'all16-rare-check')
    base.new_world=named
    codec=Codec()
    fields=base.generate(SPLIT,(people,pools,old),codec,filler_bank(codec))
    raw=ROOT/(SPLIT+'.jsonl');tmp=raw.with_suffix('.partial')
    histogram=Counter()
    with raw.open() as src, tmp.open('w') as dst:
        for line in src:
            doc=json.loads(line);doc['partition']='all16_qualification';doc['id']=f"four-rare16-{doc['row_id']:05}"
            assert doc['frequency']==1
            for view,value in doc['versions'].items():
                histogram[doc['family_id'],view,value['answer']]+=1
            dst.write(json.dumps(doc,separators=(',',':'))+'\n')
    tmp.replace(raw)
    fields['all_file_hashes'][raw.name]=digest(raw)
    write_json(ROOT/(SPLIT+'_manifest.json'),fields)
    write_json(ROOT/'vocab.json',read_json(RUN/'data_qwen_balanced_people/vocab.json'))
    files={**fields['all_file_hashes'],'vocab.json':digest(ROOT/'vocab.json')}
    manifest=dict(seed=SEED, scope='entirely new sparse-questions qualifier used after shared checkpoint selection; original 256-item gate is frozen and unaffected',
        loader=dict(split=SPLIT,variants=['orig','key_edit'],distance=0,root=str(ROOT)), ordinary_key_edit_tokens=2, parent_manifest_sha256=digest(RUN/'data_qwen_balanced_people/data_manifest.json'),
        file_sha256=files,questions=512,visible_states=128,physical_closures=32,per_family=dict(questions=128,independent_closures=8,answers=16),
        uncertainty_unit='closure_id; all four queried actors in all four selected-table states',seen_preexisting_entity_bags=len(previous))
    write_json(ROOT/'data_manifest.json',manifest)
    assert all(digest(ROOT/k)==v for k,v in files.items())
    for f in range(4):
        for view in ('orig','key_edit'):
            group={y:n for (ff,v,y),n in histogram.items() if ff==f and v==view}
            assert len(group)==16 and set(group.values())=={8}
    replay.ROOT=ROOT
    bounds,order,coordinates,bags,roles=replay.audit(SPLIT)
    assert len(bags)==32 and not set(bags)&previous
    assert len(bounds)==2 and all(r['rows']==512 and r['background_and_family_bayes']==r['question_and_choice_bayes']==.25 for r in bounds)
    write_rows(ROOT/'all16_by_family_code.csv',[dict(family=f,variant=v,code=y,answers=n) for (f,v,y),n in sorted(histogram.items())])
    write_rows(ROOT/'two_mask_bayes.csv',bounds);write_rows(ROOT/'independent_token_replay.csv',coordinates)
    report=dict(verified=True,manifest=str(ROOT/'data_manifest.json'),data_manifest_sha256=digest(ROOT/'data_manifest.json'),
        loader=manifest['loader'], independent_physical_closures=32,individuals=512,unique_visible_states=128,all_16_codes_covered_in_each_family_and_both_views=True,
        equal_code_counts_per_family_each_view=8,paired_edit_changed_tokens=2,retokenized_inputs=1024,
        full_background_plus_family_accuracy=.25,exact_question_and_choices_accuracy=.25,
        overlap_with_original_training_calibration_reserves_and_test=0,threshold_selection=False)
    write_json(ROOT/'data_audit.json',report)
    (ROOT/'data_audit.md').write_text('# 512题全16码独立稀有旁证\n\n已选共同起点的只读复核集。四族各8个独立闭包、128题，逐族原题与关键交换均覆盖16个答案，每个出现8次。512行属于32个独立闭包、128个可见档案。每个题和交换版均从文字独立解算并用实际 Qwen 分词重放，共1,024个输入。必要交换改变两个词元。同一背景加族、或原封不动的问句加有序四选项的准确率上限分别为25%。与既有训练、开发、备用和盲测世界无交集。原256题资格门槛继续生效。\n')
    write_json(RUN/'receipts/clean_rare16_qualification_verified.json',report);print(report,flush=True)


if __name__=='__main__':main()
