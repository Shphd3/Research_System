import json,os,hashlib,subprocess
from pathlib import Path
from sources import sha
assets={a['id']:a for key in ['XE','SG'] for a in json.load(open(Path(os.environ[key])/'assets.json'))['assets']}
ids='h21_full_6000 h21_full_3000 h21_src_full h21_questions h22_pages h22_items h22_freq hrj_gpt2_tokenizer_1219'.split()
for key in ids:
 a=assets[key]; p=Path(a['locations'][0]['path'])
 assert sha(p)==a['identity']['file_sha256']
 print(key,p)
out=Path(os.environ['ZE'])/'assets.json'
json.dump(dict(schema_version=1,projects=[],assets=[assets[k] for k in ids]),open(out,'w'),indent=2)
subprocess.run(['python','tools/check_assets.py','--catalog',str(out),'--strict']+sum([['--asset',k] for k in ids],[]),check=True)
