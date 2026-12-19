"""Add an immutable dataset or a completed run bundle after hashing every payload."""
from util import *
import fcntl,sys,subprocess

def register(name):
    d=ROOT/name
    data=name in ('story','text') or name.startswith('corpus_')
    key='ce1216_'+name.replace('/','_')
    m=d/'manifest.json'
    if not m.exists() and not data:
        runs=sorted(d.rglob('final.pt'))
        assert runs and all((r.parent/'metrics.json').is_file() for r in runs)
        seal(d,dict(id=key,checkpoints=len(runs)))
    manifest=json.loads(m.read_text())
    records=manifest['files']
    check_files(d,records)
    probes=sorted(f for f in records if f.endswith('final.pt') or (data and f.endswith(('.npy','.bin','.npz'))))
    assert probes
    obj=dict(id=key,category='dataset' if data else 'model_checkpoint',
             title_cn=f'公共预测与因果专家 {name}',kind='autoregressive_language_model',
             payload_status='PREPARED_DATA_PRESENT' if data else 'MODEL_STATE_PRESENT',
             projects=['small-model-moe'],required_projects=[],storage_owner='MoE_Router',
             identity=dict(manifest=str(m),sha256=sha(m),files=len(records),
                           generated_by='Projects/small-model-moe/code/1216_causal_experts/',
                           log='research/small-model-moe/main/explore/1216_causal_experts/log.md'),
             locations=[dict(path=str(d),expected='directory',
                         probes=[dict(expected='file',path=f) for f in sorted({'manifest.json',probes[0],probes[-1]})])])
    c=REPO/'assets/catalog.json'
    with c.open('r+') as f:
        # The shared filesystem can signal EAGAIN even for a blocking lock.
        for attempt in range(60):
            try:
                fcntl.flock(f,fcntl.LOCK_EX)
                break
            except BlockingIOError:
                if attempt==59:raise
                time.sleep(.25)
        old=f.read()
        a=json.loads(old)
        found=[x for x in a['assets'] if x['id']==key]
        if found:
            assert found==[obj]
        else:
            i=old.index('[',old.index('"assets"'))+1
            s=old[:i]+'\n    '+json.dumps(obj,ensure_ascii=False,separators=(',',':'))+','+old[i:]
            a['assets'].insert(0,obj)
            assert a==json.loads(s) and old==c.read_text()
            f.seek(0);f.write(s);f.truncate()
    receipt=ROOT/'checks'/(key+'.json')
    if receipt.exists():
        receipt=receipt.with_name(key+f'_recheck_{time.time_ns()}.json')
    subprocess.run([sys.executable,'tools/check_assets.py','--strict','--asset',key,'--output',str(receipt)],cwd=REPO,check=True)
    print(key,len(records),sha(m))
if __name__=='__main__':
    for name in sys.argv[1:]:register(name)
