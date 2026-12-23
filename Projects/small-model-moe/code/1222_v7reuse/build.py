"""Reuse the H100 Base training program, changing only the treatment and startup checks."""
from pathlib import Path
import hashlib,json,shutil,sys
base,pilot,out=map(Path,sys.argv[1:])
cfg=json.loads((base/'run_base/config.json').read_text())
smoke=json.loads((base/'run_base/smoke.json').read_text())
assert cfg['model']['steps']==76294 and cfg['model']['seed']==42
assert smoke['passed'] and smoke['checkpoint_roundtrip']
assert not any((out/'src').iterdir())
for root,manifest in [(base,'receipts/release.sha256'),(pilot,'release.sha256')]:
    for line in (root/manifest).read_text().splitlines():
        digest, rel=line.split()
        assert hashlib.sha256((root/rel).read_bytes()).hexdigest()==digest,rel
for f in (base/'src').iterdir():
    if f.suffix not in ('.py','.sh'): continue
    if f.name in cfg['source_sha256']:assert hashlib.sha256(f.read_bytes()).hexdigest()==cfg['source_sha256'][f.name]
    shutil.copyfile(pilot/'src'/f.name if f.name=='v7_arch.py' else f,out/'src'/f.name)
def edit(name,old,new):
    f=out/'src'/name
    s=f.read_text()
    assert s.count(old)==1,old
    f.write_text(s.replace(old,new))
def runner(a,b):edit('pair_single.py',a,b)
runner("ARMS = ('base', 'unet2')","ARMS = ('reuse',)")
runner('cfg = model_config(source, arch, name)',"""cfg = model_config(source, arch, 'base')
    cfg['reuse_initial'] = True""")
runner("    config_path = out / 'config.json'",f"""    assert cfg == dict({cfg['model']!r}, reuse_initial=True)
    assert config['data_sha256'] == {cfg['data_sha256']!r}
    assert accum == 16 and (effective, raw) == (130944, 131072)
    config_path = out / 'config.json'""")
runner('    initial_sha = single.parameter_digest(model)',f"""    model.reuse_initial = cfg['reuse_initial']
    initial_sha = single.parameter_digest(model)
    assert initial_sha == {smoke['initial_model_sha256']!r}""")
runner('            record = runner.update(',f"""            if step == 1:
                assert hashlib.sha256(host.tobytes()).hexdigest() == {smoke['input_sha256']!r}
            record = runner.update(""")
edit('launch.sh','set -euo pipefail','set -euo pipefail\ntest "$1" = reuse')
(out/'input').symlink_to((base/'input').resolve(),target_is_directory=True)
for f in (out/'src').glob('*.py'):compile(f.read_bytes(),f.name,'exec')
