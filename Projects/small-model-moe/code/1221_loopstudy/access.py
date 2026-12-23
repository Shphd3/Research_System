import json,sys,subprocess
from pathlib import Path
z=Path(sys.argv[1])
r=Path('/data/250010109/MoE_Router/experiments')
sh=Path('/data/share/dclm_baseline_1.0_10prct/dclm_baseline_1.0_10prct/global-shard_01_of_10/local-shard_9_of_10')
rows=[a for a in json.loads((z.parent/'1221_semantic/assets.json').read_text())['assets'] if '006000' in a['id'] or '030518' in a['id'] or '003000' in a['id']]
for a in json.loads((r/'1219_loop/hrj_all_v2.catalog.json').read_text())['assets']:
    if a['id'] in ('hrj_gpt2_tokenizer_1219','hrj_test_00000_of_00001_1219'):rows.append(a)
for i in [272,273,274,275,276,277]:
    rows.append(dict(id=f'loop21_dclm_{i}',title_cn='独立 DCLM',category='dataset',payload_status='SOURCE_FILES_PRESENT',locations=[dict(path=str(sh/f'shard_{i:08d}_processed.jsonl.zst'),expected='file')]))
for name,path in [('token_bucket',r/'1219_v6_long/input/tok_bucket.npy'),('dclm_meta',r/'1219_v6_long/input/meta.json'),('v7_src',r/'1220_pair/d384/src/v7_arch.py'),('nomix_src',r/'1220_nomix/d384/src/v7_arch.py'),('val',r/'1219_v6_long/input/val.npy')]:
    rows.append(dict(id=f'loop21_{name}',title_cn='本地核对',category='dataset',payload_status='SOURCE_FILES_PRESENT',locations=[dict(path=str(path),expected='file')]))
(z/'assets.json').write_text(json.dumps(dict(projects=[],schema_version=1,assets=rows),indent=2))
subprocess.run(['python','tools/check_assets.py','--strict','--catalog',str(z/'assets.json')]+sum([['--asset',a['id']] for a in rows],[]),check=True)
