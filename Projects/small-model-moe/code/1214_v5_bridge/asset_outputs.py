"""File-level digests for run families. Keep the heavy evidence out of the project repository."""
from assets import *
from concurrent.futures import ThreadPoolExecutor
from natural_stream import fcsv
import csv
E=LINE/'experiments/08_common_tail_attention_overlap'
TAG=['','E05_v5_bridge','E06_public_replay','E07_natural_bridge','E08_v5_equations','E09_native_cards']
A='analysis_e05_qkv_bridge_20261214';D='data_e05_lexical_repeat_20261214';CW='checkpoint_e07_public_20261214';DW='data_e07_chinese_fields_20261214'
DC='data_e09_qwen_red_blue_20261214';TH='analysis_e06_selection_20261214'
registry={
'replay':(2,'checkpoint','E06 真实单步写入及 64 个后续更新',[A,D],'smoke1 replay1','paired.py replay.py run_replay.sh','A0 L7 37B tokens, Qwen3-0.6B L19, 8B L24/28. Final step 64 x 8 subsequent targets. One row per source, relation, optimizer, step size, block, seed in receipt. Absolute FP32 shifts plus Adam state when applicable.','protocol.md'),
'mixed':(2,'checkpoint','E06 两任务真实问答增量与原开发网格',[A,TH],'mixedSmoke mixed1','paired.py mixed.py run_mixed.sh','0.6B L19. Global batch 16, indices and both branch increments [condition, projection weights]. 160 steps including indexed readouts every 20. SGD without momentum. 45 dev settings, 8 paired trials by 8 settings.','mixed-protocol.md'),
'extension':(2,'checkpoint','E06 延长步长网格的独立问答增量',[A,TH],'mixed2','paired.py mixed.py mixed_ext.py run_extension.sh','Same 0.6B L19 shifts. 80 additional dev settings; selected using 125 total. 8 new streams. SGD state = parameters + next slot of 16 stored indices from step.','mixed-extension.md'),
'span':(3,'checkpoint','E07 句中字段与九种更新的检索头',[DW,CW],'wordsFit1','word_task.py word_fit.py code_events.py local_records.py run_fit.sh','Q,K 96x64 V 32x32 retrieval heads, SGD test 8000 x 256 questions per condition, step + 1 and original stream ID give the next batch. Original sentence fields.','continuation.md'),
'fixed':(3,'checkpoint','E07 固定字段读法的检索头',[DW,CW],'wordsFixed1','word_task.py word_fit.py word_fixed.py code_events.py local_records.py run_fixed.sh','Same shapes and SGD counters as E07 sentence fields. Fixed literal field encoding. Its own warmup, independent streams 17221-17228.','fixed-sensitivity.md'),
'cards':(5,'checkpoint','E09 红蓝标签增量与抽样流',[DC],'cardsCheck1 cardsFit1','cards_data.py cards_fit.py local_records.py run_cards_fit.sh','Qwen3-0.6B Base L27 GQA group 7. Low-dimensional coordinate increments. SGD 600 x 8192 or exact expectations (key 0). Restore via seed, step and the counter index into event counts. Smoke tensors are not training outcomes.','continuation.md'),
'finite':(4,'analysis','E08 方程复核与有限批量轨迹',[A],'analytic1 analytic2 finiteSmoke finiteSmoke2 finite1 finite2 finite_results','analytic.py finite.cpp check_finite.py finite_stats.py run_finite.sh','Independent simulation. Only finite2 accepted. 90 modeled clusters, 32 paired streams. State samples are diagnostics without generator state, start at seed for exact rerun. Traces record worst KL and maximum public KL for each step.','protocol.md'),
'raw':(1,'analysis','E05 原始文本分布与来源反传',[D,A],'dclm1 stream_grad1 stream_grad2 stream_stats','natural_stream.py dclm.py measure_stream.py stream_grad.py stream_stats.py run_probe2.sh','Source decomposition in Qwen3-0.6B L19; only stream_grad2 accepted. DCLM lexical proxy. Sequence evidence, positions and per-occurrence score tests.','protocol.md'),
'local':(1,'analysis','E05 位置、内容敏感度及可见信息干预',[A],'local1 local2 masks1 local_results precision1 pool1','local_native.py local_bf16.py visible_masks.py position_precision.py local_stats.py value_pool.py','Frozen last answer query per selected layer. 8B uses refitted local2, exact differentiation vs finite differences in precision1. Final 320-prompt pooling contrast, both orders.','local-protocol.md'),
'geometry':(5,'analysis','E09 已拟合公共任务的谱恢复',[DC],'cardsGeo1 cardsGeo2 cardsGeo3','cards_data.py card_geometry.py','One native group. Three radii, five parameter blocks, Fisher for conditional binary predictions; not a general LM loss gradient.','protocol.md'),
}
def ident(key):
    n,kind,*_=registry[key]
    return f'{kind}_e{n+4:02d}_{key}_v5_20261214'
def file_row(p):
    sz=p.stat().st_size
    fp=sha(p)
    assert sz==p.stat().st_size
    return dict(path=p.relative_to(WORK),bytes=sz,sha256=fp,weight=int(p.suffix=='.pt'),snapshot=int(p.suffix=='.state'))
def make(key,hash_only=False):
    n,kind,name,parents,roots,code,meta,proto=registry[key]
    family=ident(key);paths=sorted(p for r in roots.split() for p in (WORK/r).rglob('*') if p.is_file())
    assert all((WORK/r).is_dir() for r in roots.split())
    checkfile=WORK/'assets'/(family+'.csv')
    if not checkfile.exists():
        with ThreadPoolExecutor(max_workers=3) as pool:
            res=list(pool.map(file_row,paths))
        fcsv(checkfile,res)
    rows=list(csv.DictReader(open(checkfile)))
    assert [str(p.relative_to(WORK)) for p in paths]==[r['path'] for r in rows]
    assert all(p.stat().st_size==int(row['bytes']) for p,row in zip(paths,rows))
    if hash_only:return
    main=[p for p in paths if p.name in ['final.pt','complete.json','selected.json','done.json','chosen.json','summary.csv','verified.json','verify.json']]
    # The location contract includes every weight even if the data loader accepts only a directory.
    main=sorted(set(main+[p for p in paths if p.suffix=='.pt']))
    assert main and rows
    if kind=='checkpoint':
        assert sum(int(r['weight']) for r in rows)>0
    details=dict(interface=meta,index=str(checkfile),files=len(rows),weight_files=sum(int(r['weight']) for r in rows),
        bytes=sum(int(r['bytes']) for r in rows),source_roots=roots.split(),status='See control status in linked experiment. Smoke runs and diagnostic failures preserved.',
        resume='Not an exact continuation of base language model pretraining. Only named head or additive shifts.' if kind=='checkpoint' else 'NOT_APPLICABLE')
    # Use the SHA index as the identity of the collection. All weight paths are individually accessible as well.
    man=WORK/'assets'/(family+'.json')
    files=[checkfile]+main
    if not man.exists():
        import datetime
        byname={str(WORK/r['path']):dict(sha256=r['sha256'],bytes=int(r['bytes'])) for r in rows}
        selected={str(p):byname[str(p)] for p in main}
        selected[str(checkfile)]=dict(sha256=sha(checkfile),bytes=checkfile.stat().st_size)
        details['file_index_sha256']=sha(checkfile)
        sources=[CODE/k for k in (code+' env.sh asset_outputs.py').split()]
        assert all(p.is_file() for p in sources)
        pointer=E/TAG[n]/proto
        dump(man,dict(id=family,created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),parents=parents,
          identity=details,code={str(p):dict(sha256=sha(p),bytes=p.stat().st_size) for p in sources},source=str(pointer),files=selected))
    import fcntl
    with open(WORK/'assets'/'families.lock','a') as owner:
        fcntl.flock(owner,fcntl.LOCK_EX)
        if not any(row['id']==family for row in json.load(open(SYS/'assets/catalog.json'))['assets']):
            blob=json.load(open(man))
            register(family,name,kind,'indexed_head_or_shift' if kind=='checkpoint' else 'audited_analysis_family',parents,files,[Path(p) for p in blob['code']],blob['identity'],Path(blob['source']))
    import subprocess
    subprocess.run([sys.executable,'tools/check_assets.py','--strict','--asset',family,'--output',f'assets/checks/20261214_e{n+4:02d}_{key}.json'],check=True,cwd=SYS)
if __name__=='__main__':
    for v in sys.argv[1:]:make(v)
