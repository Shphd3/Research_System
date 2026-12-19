"""Independently recheck local releases. Never modify the registered run."""
from universal import *
import subprocess
from remote import verify

def local(tag):
    p=ROOT/tag
    assert (p/'DONE').exists()
    path=ROOT/'checks'/(tag+'_training')
    path.mkdir(exist_ok=True)
    retained=(p/'training.manifest.json').exists()
    if retained:
        from registry import training_view
        view=read(training_view(p))
        a=read(path/'verified.json')
        assert all(sha(path/k)==v for k,v in a['shas'].items())
        assert a['code']==sha(p/'src/code.sha256') and a['registry']==view['original_sha256']
        original=read(path/'train_checked.json')
        path=path/('recheck_'+str(time.time_ns()))
        path.mkdir()
    subprocess.run([sys.executable,'tools/check_assets.py','--strict','--asset','um1217_'+tag,'--output',str(path/'asset.json')],cwd=REPO,check=True)
    stage=read(p/'src'/'recipe.json')
    if retained:
        verify(stage,p,'train',1,path)
        assert read(path/'train_checked.json')==original
        save(path/'retained.json',dict(training_sha=sha(p/'training.manifest.json'),
             acceptance=view['certificate_sha'],historical_restart_only=True))
        print('RECHECKED TRAINING',tag,flush=True)
        return
    if stage.get('nodecheck'):
        from local_validation import copy_proof
        copy_proof(p,stage,path)
    else:
        verify(stage,p,'smoke',1,path)
    verify(stage,p,'train',1,path)
    save(path/'verified.json',dict(shas={t:sha(path/t) for t in ('smoke_checked.json','train_checked.json','restart_checked.json')},
            code=sha(p/'src'/'code.sha256'),registry=sha(p/'manifest.json')))
    print('AUDITED',tag,flush=True)

if __name__=='__main__':
    for tag in sys.argv[1:]:local(tag)

