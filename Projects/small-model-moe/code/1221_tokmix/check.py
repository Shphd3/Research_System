"""Build a private catalogue for the exact saved panels and weights used by H15."""
from pathlib import Path
import sys,json,subprocess,hashlib
o,r,z=map(Path,sys.argv[1:])
ids={'read8_v7_base_006000','read8_v7_base_015259','hrj_gpt2_tokenizer_1219','loop21_v7_src'}
rows=[a for p in ['assets.json','assets_15259.json'] for a in json.loads((z/p).read_text())['assets'] if a['id'] in ids]
assert {a['id'] for a in rows}==ids
for name in ['questions.json','labels.json','data_test_web.npz','data_test_news.npz']:
    rows.append(dict(id='h15_'+Path(name).stem,title_cn='主线已存面板',category='dataset',payload_status='SOURCE_FILES_PRESENT',locations=[dict(path=str(o/name),expected='file')]))
p=r/'inputs.json'
p.write_text(json.dumps(dict(schema_version=1,projects=[],assets=rows),indent=2))
subprocess.run([sys.executable,'-B','tools/check_assets.py','--strict','--catalog',str(p)]+sum([['--asset',a['id']] for a in rows],[]),check=True)
