from pathlib import Path
import hashlib,shutil,json,sys
base,out=map(Path,sys.argv[1:])
cfg=json.loads((base/'run_base/config.json').read_text())
sm=json.loads((base/'run_base/smoke.json').read_text())
assert cfg['model']['kv_refresh_loops']==[1,2,4,7] and cfg['model']['steps']==76294 and sm['passed'] and sm['checkpoint_roundtrip']
assert not any((out/'src').iterdir())
for line in (base/'receipts/release.sha256').read_text().splitlines():
    h,path=line.split()
    assert hashlib.sha256((base/path).read_bytes()).hexdigest()==h,path
    if path.startswith('src/'):shutil.copyfile(base/path,out/path)
for f,h in cfg['source_sha256'].items():assert hashlib.sha256((out/'src'/f).read_bytes()).hexdigest()==h,f
(out/'input').symlink_to((base/'input').resolve(),target_is_directory=True)
p=out/'src/pair_single.py';s=p.read_text()
def change(a,b):
    global s
    assert s.count(a)==1
    s=s.replace(a,b)
change("ARMS = ('base', 'unet2')","ARMS = ('l8', 'l5')")
change("cfg['stride'] = arch.config(arm)['stride']", """cfg['stride'] = arch.config('base')['stride']
    cfg['kv_refresh_loops'] = sorted([1,4,7,{'l8':8,'l5':5}[arm]])""")
change("    config_path = out / 'config.json'",f"""    assert cfg == dict({cfg['model']!r}, kv_refresh_loops={{'l8':[1,4,7,8],'l5':[1,4,5,7]}}[name])
    assert config['data_sha256'] == {cfg['data_sha256']!r}
    assert accum == 16 and (effective, raw) == (130944,131072)
    config_path = out / 'config.json'""")
change("    initial_sha = single.parameter_digest(model)",f"""    initial_sha = single.parameter_digest(model)
    assert initial_sha == {sm['initial_model_sha256']!r}
    assert sorted(model.ref_set) == cfg['kv_refresh_loops'] and len(model.slot_gates)==4
    print('writes', [0]+sorted(model.ref_set), flush=True)""")
change("            record = runner.update(",f"""            if step == 1:
                assert hashlib.sha256(host.tobytes()).hexdigest()=={sm['input_sha256']!r}
            record = runner.update(""")
p.write_text(s)
for f in (out/'src').glob('*.py'):compile(f.read_bytes(),f.name,'exec')
