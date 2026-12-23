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
change("ARMS = ('base', 'unet2')","ARMS = ('full',)")
change("cfg['stride'] = arch.config(arm)['stride']", """cfg['stride'] = arch.config('base')['stride']
    cfg['kv_refresh_loops'] = list(range(1,10))""")
change("    return RunnerLoopA(cfg)",f"""    # Use the original random stream for every parameter shared with Base.
    base = RunnerLoopA(dict(cfg,kv_refresh_loops=[1,2,4,7]))
    assert single.parameter_digest(base) == {sm['initial_model_sha256']!r}
    with torch.random.fork_rng(devices=[]):
        model = RunnerLoopA(cfg)
    missing, extra = model.load_state_dict(base.state_dict(), strict=False)
    assert not extra and set(missing)=={{f'slot_gates.{{i}}.{{k}}' for i in range(4,9) for k in ('weight','bias')}}
    named = dict(model.named_parameters())
    assert all(torch.equal(named[k], v) for k, v in base.named_parameters())
    assert all(torch.count_nonzero(named[k]).item()==0 for k in missing)
    return model""")
change("    config_path = out / 'config.json'",f"""    assert cfg == dict({cfg['model']!r}, kv_refresh_loops=list(range(1,10)))
    assert config['data_sha256'] == {cfg['data_sha256']!r}
    assert accum == 16 and (effective, raw) == (130944,131072)
    config_path = out / 'config.json'""")
change("    initial_sha = single.parameter_digest(model)","""    initial_sha = single.parameter_digest(model)
    assert sorted(model.ref_set) == cfg['kv_refresh_loops'] and len(model.slot_gates)==9
    print('writes', [0]+sorted(model.ref_set), 'init', initial_sha, flush=True)""")
change("            record = runner.update(",f"""            if step == 1:
                assert hashlib.sha256(host.tobytes()).hexdigest()=={sm['input_sha256']!r}
            record = runner.update(""")
change('                    runner.write_json(smoke_path, smoke)',"                    runner.write_json(smoke_path, smoke)\n                    if os.environ.get('V7_FIRST_ONLY') == '1':\n                        return")
p.write_text(s)
for f in (out/'src').glob('*.py'):compile(f.read_bytes(),f.name,'exec')
