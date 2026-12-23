"""Build two from-scratch variants on the exact frozen V7 training release."""
from pathlib import Path
import hashlib,json,sys,shutil
p,d=map(Path,sys.argv[1:])
cfg=json.loads((p/'run_base/config.json').read_text())
for f,h in cfg['source_sha256'].items():
    assert hashlib.sha256((p/'src'/f).read_bytes()).hexdigest()==h
d.mkdir()
for f in (p/'src').glob('*.py'):
    shutil.copyfile(f,d/f.name)
def edit(f,a,b):
    fn=d/f
    s=fn.read_text()
    assert s.count(a)==1,a
    fn.write_text(s.replace(a,b))
def arch(a,b): edit('v7_arch.py',a,b)
def runner(a,b): edit('pair_single.py',a,b)
arch('        for t in range(self.n_loops):','''        reuse = getattr(self, "reuse_initial", False)
        take = {3:2, 6:5, 9:7} if reuse else {}
        cache = {}
        for t in range(self.n_loops):''')
arch('            values = torch.cat((slots[0], fused), -1) if t else slots[0]', '''            if t in take:
                old_k, old_window, cached = cache.pop(take[t])
                assert k is old_k and old_window == window and s == 1
                values = fused
            else:
                values = torch.cat((slots[0], fused), -1) if t else slots[0]''')
arch('                raw, src = y.split(self.dh, -1)','''                if t in take:
                    raw, src = cached, y
                else:
                    raw, src = y.split(self.dh, -1)
                    if t in take.values():
                        cache[t] = (k, window, raw)''')
runner("ARMS = ('base', 'unet2')","ARMS = ('base', 'reuse')")
runner('cfg = model_config(source, arch, name)',"""cfg = model_config(source, arch, 'base')
    cfg['reuse_initial'] = name == 'reuse'""")
runner('initial_sha = single.parameter_digest(model)',"""model.reuse_initial = cfg['reuse_initial']
    initial_sha = single.parameter_digest(model)
    assert initial_sha == '5121c4525e79a2e55c97ab5d5d40cb8b7016a750421a0899fb0d6e24ac386668'""")
runner('if completed == steps:',"""limit = int(os.environ['STOP_STEP'])
    assert completed <= limit <= steps
    if completed == limit:""")
runner('range(completed + 1, steps + 1)', 'range(completed + 1, limit + 1)')
runner('            runner.emit_train(log, writer, name, record)',"""            record['input_sha256'] = hashlib.sha256(host.tobytes()).hexdigest()
            runner.emit_train(log, writer, name, record)""")
runner("if step == 250 or step % cfg['eval_every'] == 0 or step == steps:","if step in (10, 50, 100) or step % 250 == 0 or step == steps:")
runner('if step in single.MILESTONES:', 'if step == 2000:')
runner('if step == 1 or step % 100 == 0 or step in single.MILESTONES:', 'if step in (1, limit) or step % 100 == 0:')
runner("    config_path = out / 'config.json'",f"""    assert config['data_sha256'] == {cfg['data_sha256']!r}
    assert cfg == dict({cfg['model']!r}, reuse_initial=(name=='reuse'))
    config_path = out / 'config.json'""")
edit("compat.py","                'bwd_BLOCK_M1': 32,", """                'fwd_BLOCK_M': 32, 'fwd_BLOCK_N': 32, 'fwd_num_stages': 1,
                'bwd_BLOCK_M1': 32,""")
edit("compat.py","'bwd_num_stages': 2","'bwd_num_stages': 1")
for f in d.glob('*.py'): compile(f.read_bytes(),str(f),'exec')
