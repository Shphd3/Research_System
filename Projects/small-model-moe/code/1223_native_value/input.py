import hashlib,json,os,subprocess
from pathlib import Path
P=Path(os.environ['NV_LOG'])
E=Path(os.environ['XE'])
W=Path(os.environ['XW'])
ids='h21_full_6000 h21_full_3000 h21_src_full h22_pages hrj_gpt2_tokenizer_1219'.split()
items=[a for a in json.loads((E.parent/'1223_spectrum/assets.json').read_text())['assets'] if a['id'] in ids]
assert len(items)==len(ids)
for line in (E/'arrays.sha256').read_text().splitlines():
    h,f=line.split()
    if Path(f).name in ('depth6000.npz','depth3000.npz','match6000.npz','match3000.npz'):
        assert Path(f).parent==W
        k='h22raw_'+Path(f).stem
        items.append(dict(id=k,title_cn=k,category='dataset',payload_status='SOURCE_FILES_PRESENT',identity={'file_sha256':h},locations=[dict(path=f,expected='file')]))
assert len(items)==9
p=P/'assets.json'
p.write_text(json.dumps(dict(schema_version=1,projects=[],assets=items),indent=2))
subprocess.run(['python','tools/check_assets.py','--catalog',str(p),'--strict']+sum([['--asset',v['id']] for v in items],[]),check=True)
for v in items:
    digest=hashlib.sha256()
    with open(v['locations'][0]['path'],'rb') as f:
        for chunk in iter(lambda:f.read(2**22),b''):digest.update(chunk)
    assert digest.hexdigest()==v['identity']['file_sha256']
    print('hash OK',v['id'],flush=True)
