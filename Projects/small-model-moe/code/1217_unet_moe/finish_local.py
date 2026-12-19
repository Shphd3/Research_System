"""Repair registration of fully completed and hashed local jobs. Never run training."""
from universal import *
from registry import register
import subprocess

def verify(path,tag):
    src=path/'src'
    subprocess.run(['sha256sum','--status','--check','code.sha256'],cwd=src,check=True)
    t=read(src/'recipe.json')
    for mode in ['smoke','train']:
        out=path/mode
        expected=[f"{w}_{dose}_{i:02d}_{m['label']}" for w in (t['worlds'][:1] if mode=='smoke' else t['worlds'])
             for i,m in enumerate(t['models']) for dose in (t['doses'][:1] if mode=='smoke' else t['doses'])]
        entries=read(out/'worker_0.json')
        assert [k for k,h in entries]==expected
        for k,h in entries:
            d=out/k
            met=read(d/'metrics.json')
            assert h==sha(d/'final.pt')==met['sha']==read(d/'checkpoints.json')['final.pt']['sha']
            assert read(d/'current.json')['step']==met['info']['steps']
        print(mode,'verified',len(entries),flush=True)
    assert all(read(z)['exact'] for z in (path/'smoke').glob('*_resume/restart.json'))
    if not (path/'DONE').exists():
        (path/'DONE').write_text('Verified final step, all hashes and complete workers '+time.strftime('%FT%TZ',time.gmtime())+'\n')
    register(tag)

if __name__=='__main__':
    for tag in sys.argv[1:]:verify(ROOT/tag,tag)

