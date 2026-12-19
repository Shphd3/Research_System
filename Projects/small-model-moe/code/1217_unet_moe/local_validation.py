"""Validate private node-local engineering results before releasing their temporary storage."""
from universal import *
from remote import verify
import tempfile, subprocess

def scratch_check(folder):
    spec=read(folder/'src/recipe.json')
    assert spec['nodecheck'] is True
    out=folder/'engineering'
    out.mkdir()
    with tempfile.TemporaryDirectory(prefix='um-verify-',dir='/tmp') as scratch:
        tmp=Path(scratch)
        assert tmp.stat().st_dev!=folder.stat().st_dev
        subprocess.run([sys.executable,'matrix.py','recipe.json',str(tmp/'smoke'),'--smoke'],check=True)
        verify(spec,tmp,'smoke',1,out)
        validate_proof(spec,out)
        save(out/'verified.json',dict(code=sha(folder/'src/code.sha256'),
             smoke=sha(out/'smoke_checked.json'),restart=sha(out/'restart_checked.json'),
             scope="Scratch on node only, training checkpoints persistent."))

def validate_proof(spec,out):
    names=[m['label'] for m in spec['models']]
    rec=read(out/'smoke_checked.json');restart=read(out/'restart_checked.json')
    assert len(rec)==len(names) and len(restart)>0
    assert all(r['steps']>=8 and np.isfinite(r['end_loss']) and r['ckpt']['tokens']==r['budget'] for r in rec)
    assert all(r['exact'] and r['hash_a']==r['hash_b'] and r['steps']>=8 for r in restart.values())
    for label in spec.get('restart_labels',[]):
        assert any(k.endswith('_'+label+'_resume') for k in restart),label

def copy_proof(folder,stage,path):
    out=folder/'engineering'
    proof=read(out/'verified.json')
    assert proof['code']==sha(folder/'src/code.sha256')
    assert not (folder/'smoke').exists()
    validate_proof(stage,out)
    for k in ['smoke','restart']:
        src=out/(k+'_checked.json')
        assert sha(src)==proof[k]
        shutil.copyfile(src,path/src.name)

if __name__=='__main__':scratch_check(Path(sys.argv[1]))

