"""Finish one interrupted reference. Original job remains FAILED. Write a fresh receipt."""
from util import *
import subprocess,sys

SOURCE=ROOT/'remote/r15'
ARM='risk_all_10_operator_sig_both_unit_4_128_gridpast1'
NAME='s2771_'+ARM
PLAN=SOURCE/'release'
OLD=SOURCE/'results/train'
ORIG=OLD/NAME
RESUME=ORIG/'resume.pt'
EXPECTED=(
    '1277ff30ed0b3b99ca7172a2fe7f65897e14895da574f12e49c1d2573f5515fd',
    '9b12e0e2c9bede09f26f6a8a0fbe4339d63ddde435c6ff8892f7dcb9754dee14',
    '770a9e6064bc92255d24127a6f7da102a8d8b301417715bb9bf91bc67bd6bace'
)
def ensure_input():
    assert tuple(sha(p) for p in (PLAN/'code.sha256',OLD/'manifest.json',RESUME))==EXPECTED
    manifest=json.load(open(OLD/'manifest.json'))
    assert manifest['files'][NAME+'/resume.pt']==EXPECTED[-1]
    assert manifest['checkpoints']==29
    assert not (ORIG/'metrics.json').exists()
    for f in ['code.sha256','data.sha256']:
        subprocess.run(['sha256sum','--check','--status',f],check=True,cwd=PLAN)
    return json.load(open(ORIG/'start.json'))

def restore_missing():
    meta=ensure_input()
    out=Path(os.environ['OUT'])/'recovery_r15'
    out.mkdir()
    # Use the immutable original trainer's own revision, including its config equality guard.
    # The new envelope's release and stdout remain separately identified.
    revision=json.load(open(ORIG/'config.json'))['revision']
    assert revision=='r15' and PLAN.parent.name==revision
    save(out/'revisions.json',dict(training=revision,host=os.environ['RELEASE']))
    run=dict(os.environ,GPU_ID='0',RELEASE=revision,PYTHONPATH=str(PLAN)+':'+os.environ.get('PYTHONPATH',''))
    cmd=[sys.executable,'-u',str(PLAN/'train.py'),'text']
    for name,args in [('smoke',['--smoke']),('remaining',['--resume',str(RESUME)])]:
        root=out/name
        root.mkdir()
        todo=[*cmd,str(root),'--batch','32','--arms',ARM,'--seeds','2771','--stats','--rows','205666',*args]
        save(out/(name+'_command.json'),todo)
        with (out/(name+'.log')).open('x') as file:
            subprocess.run(todo,cwd=PLAN,env=run,stdout=file,stderr=subprocess.STDOUT,check=True)
        data=json.load(open(root/NAME/'metrics.json'))
        assert '5090' in data['gpu'] and data['checkpoint']['sha256']==sha(root/NAME/'final.pt')
        if name=='smoke':assert data['smoke']['max_diff']<1e-5
    m=root/NAME
    resume=json.load(open(m/'resume.json'))
    assert resume['step']==4821 and resume['sha256']==EXPECTED[-1]
    assert data['checkpoint']['step']==data['updates']==6428
    assert data['checkpoint']['tokens']==data['tensorboard']['last_token']==52650496
    for k in ('stream_sha256','trunk_sha256','model','budget','seed','updates','params','torch'):
        assert meta[k]==data[k],k
    def chunks(p):
        return {r['step']:r for r in (json.loads(z)for z in (p/'curve.jsonl').read_text().splitlines())}
    before=chunks(ORIG);after=chunks(m)
    overlap=sorted(before.keys()&after.keys())
    assert len(overlap)>0
    assert all(before[k]['tokens']==after[k]['tokens'] and before[k]['lr']==after[k]['lr'] for k in overlap)
    err=max(abs(before[k]['train_nll']-after[k]['train_nll']) for k in overlap)
    save(out/'timeline.json',dict(original_job='pt-6bzpms32',original_status='FAILED',resume=resume,
          old_steps=sorted(before),overlap=overlap,train_loss_max_diff=err,train_seconds=
          before[4821]['train_seconds']+data['train_seconds'],redundant_seconds=
          before[max(before)]['train_seconds']-before[4821]['train_seconds']))
    seal(out,dict(parent=EXPECTED[1],checkpoint=EXPECTED[-1],code=EXPECTED[0],arm=ARM,overlap_error=err))
    print('R15 recovered',len(overlap),'overlapping intervals, maximum difference',err,flush=True)
if __name__=='__main__':
    if len(sys.argv)==2 and sys.argv[1]=='test':print(ensure_input()['budget'])
    else:restore_missing()
