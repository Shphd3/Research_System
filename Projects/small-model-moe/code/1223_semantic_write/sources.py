import os,json,hashlib,sys,subprocess,glob
from pathlib import Path
import numpy as np
C,G,J,S,R,Z=(Path(os.environ[k]) for k in ('SX','SG','SJ','SW_OUT','SR','SZ'))
MMLU=Path('/data/share/109_cache_dir/hf_data/hub/datasets--cais--mmlu/snapshots/c30699e8356da336a370243923dbaf21066bb9fe/all/test-00000-of-00001.parquet')
TOP=J.parent
TOKEN=TOP/'1219_loop/hrj/gpt2-tokenizer.json'
ROOT={'base':'1220_pair/d384','l5':'1222_write_train','l8':'1222_write_train','full':'1222_v7full','unet2':'1220_pair/d384','nomix':'1220_nomix/d384'}
STE={'base':[100,250,500,1000,3000,6000,15259,30518,45777,61036], 'full':[100,250,500,1000,3000,6000], 'l5':[3000,6000], 'l8':[3000,6000], 'nomix':[3000,6000,61036], 'unet2':[3000,6000,61036]}
def ck(a,s):return TOP/ROOT[a]/('run_'+a)/('weights_%06d.pt'%s)
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for x in iter(lambda:f.read(8<<20),b''):h.update(x)
    return h.hexdigest()
def catalog(tag):
    assets=[]
    old=json.loads((G/'assets.json').read_text()) if (G/'assets.json').exists() else {'assets':[]}
    prev={x['id']:x['identity'] for x in old['assets']}
    def add(key,path,model=False,**data):
        assert path.is_file(),path
        stat=path.stat()
        if key in prev:
            ident=prev[key]
            assert (stat.st_size,stat.st_mtime_ns)==(ident['bytes'],ident['mtime_ns']),key
        else:
            ident=dict(file_sha256=sha(path),bytes=stat.st_size,mtime_ns=stat.st_mtime_ns,**data)
        assert path.stat().st_mtime_ns==stat.st_mtime_ns
        print(key,stat.st_size,ident['file_sha256'],flush=True)
        assets.append(dict(id=key,title_cn=key,category='model_checkpoint' if model else 'dataset',payload_status='MODEL_STATE_PRESENT' if model else 'SOURCE_FILES_PRESENT',identity=ident,locations=[dict(path=str(path),expected='file')]))
    add('hrj_gpt2_tokenizer_1219',TOKEN)
    add('h21_mmlu',MMLU)
    for st in ('m32','m24'):add('h21_'+st,S/(st+'.npz'))
    for a,steps in STE.items():
        add('h21_src_'+a,TOP/ROOT[a]/'src/v7_arch.py')
        for s in steps:
            if not ck(a,s).is_file() and a=='full' and s==6000:continue
            add(f'h21_{a}_{s}',ck(a,s),True,arm=a,step=s)
    for name in ('questions','binding','real'):
        p=J/(name+'.jsonl')
        if p.is_file():add('h21_'+name,p)
    path=G/'assets.json'
    path.write_text(json.dumps(dict(schema_version=1,projects=[],assets=assets),ensure_ascii=False,indent=2)+'\n')
    subprocess.run(['python','tools/check_assets.py','--catalog',str(path),'--strict']+sum([['--asset',v['id']] for v in assets],[]),check=True)
    (G/('assets_'+tag+'.json')).write_bytes(path.read_bytes())
def check(key,path):
    z={a['id']:a for a in json.load(open(G/'assets.json'))['assets']}[key]
    assert Path(z['locations'][0]['path'])==path
    assert z['identity']['bytes']==path.stat().st_size and z['identity']['mtime_ns']==path.stat().st_mtime_ns
def readset(name):
    p=J/(name+'.jsonl');check('h21_'+name,p)
    return [json.loads(s) for s in p.read_text().splitlines()]
if __name__=='__main__':catalog(sys.argv[1])
