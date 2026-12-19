"""Seal successful-stage CPU evidence with the releases, input hashes and program checksums."""
from common import *
from measure import OUT
from register import put,member
import subprocess
from ledger import EXPERIMENTS
def final():
    # All status and technical details are verified by ledger, including the one failed attempt.
    src=list((ROOT/'registry').glob('*.sha256'))
    for p in sorted(src):
        subprocess.run(['sha256sum','--check','--quiet',p],cwd=REPO,check=True)
    assert len(src)>=19
    logs=sorted(ROOT.glob('e*/*/release/r*/certificate.json'))
    assert len(logs)==19
    inputs=['data_cl_e15_timing_20261216_v1'];jobs=[];specs=[]
    for p in logs:
        c=jload(p)
        if c['platform']['state']=='FAILED':continue
        assert c['platform']['state']=='SUCCEEDED'
        inputs+=c['outputs']+c['inputs'];jobs+=c['jobs']
        specs.append(dict(path=str(p),sha256=sha(p),program=c['code_sha256'],protocol=c['protocol_sha256']))
    assert len(jobs)==18
    # The raw outputs stay in their original assets. Include only successful-stage derived records.
    dirs=sorted(p for p in OUT.iterdir() if p.is_dir() and (p.name.endswith(('_dev_r03','_dev_r01','_confirm_r01')) or p.name in ('execution','e09_steps_confirm_r02')))
    assert len(dirs)>=21,[p.name for p in dirs]
    files=[f for folder in dirs for f in folder.rglob('*') if f.is_file() and f.suffix in ('.csv','.json','.npz','.txt')]
    key='analysis_cl_derived_20261216_v1'
    assert all(f.stat().st_size>0 for f in files)
    # Capture executable reconstruction files separately. The archive is not a second source of truth.
    source_dir=ROOT/'registry'/'analysis-v1'
    source_dir.mkdir(exist_ok=True)
    for f in D.iterdir():
        if f.is_file() and f.suffix in ('.py','.sh','.js','.cjs','.html','.css'):
            dst=source_dir/f.name
            if not dst.exists():dst.write_bytes(f.read_bytes())
            assert sha(f)==sha(dst)
    stamp=source_dir/'files.sha256'
    index=''.join(sha(f)+'  '+f.name+'\n' for f in sorted(source_dir.iterdir()) if f!=stamp)
    if stamp.exists():assert stamp.read_text()==index
    else:stamp.write_text(index)
    common=dict(inputs=sorted(set(inputs)),jobs=sorted(jobs),source=str(stamp),code_sha256=sha(stamp),releases=specs,
                protocols=[member(p) for p in sorted(src)])
    put(key,'analysis','P0–P3 公共条件、分轮读取、例外学习与位置复核的逐世界分析',
        'Paired outcomes and diagnostics separated by development or confirmation and by study. See execution/jobs.csv. Engineering runs excluded. Masked, role-specific and other probes cannot be pooled.',
        files,OUT,common)
    ids=sorted(set(inputs+[key]))
    (ROOT/'registry'/'verified-inputs-v1.txt').write_text('\n'.join(ids)+'\n')
    print('recorded',len(dirs),'directories',len(files),'files',len(ids),'assets',len(jobs),'successes')
if __name__=='__main__':final()
