"""Compare only identical saved steps and true validation coordinates. No model runs."""
from pathlib import Path
import json, csv, math, sys
root=Path('/data/250010109/MoE_Router/experiments')
here=root/'1222_write_train'
out=Path(sys.argv[1]) if len(sys.argv)>1 else here/'comparison'
out.mkdir(exist_ok=True,parents=True)
steps=[100,250,500,1000,3000,6000,15259,30518,45777,61036,76294]
runs={'base':root/'1220_pair/d384/run_base','l5':here/'run_l5','l8':here/'run_l8'}
positions={'base':[1,2,4,7],'l5':[1,4,5,7],'l8':[1,4,7,8]}
def load(p):return json.loads(p.read_text())
def write(file,rows):
    dst=out/file
    with dst.with_suffix('.tmp').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)
    dst.with_suffix('.tmp').replace(dst)
base=load(runs['base']/'config.json')
initial=load(runs['base']/'smoke.json')
panels={};checks={};status=[]
for arm,run in runs.items():
    conf,sm=run/'config.json',run/'smoke.json'
    if conf.exists():
        cfg=load(conf)
        assert cfg['arms']==[arm]
        assert cfg['model']==dict(base['model'],kv_refresh_loops=positions[arm])
        for key in ['eval_batch','autocast','data_sha256','effective_tokens_per_update','raw_tokens_per_update','accum']:
            assert cfg[key]==base[key]
        for key,sha in base['source_sha256'].items():
            if key!='pair_single.py':assert cfg['source_sha256'][key]==sha
    if sm.exists():
        check=load(sm)
        for k in ['passed','initial_model_sha256','input_sha256','row_indices','checkpoint_roundtrip','tensorboard_verified']:
            assert initial[k]==check[k]
    metrics={};trained=0
    for f in sorted((run/arm).glob('from*.jsonl'),key=lambda f:f.stat().st_mtime_ns):
        with f.open() as fp:
            for line in fp:
                if not line.endswith('\n') or '\x00' in line:break  # mounted file may still be flushing
                ev=json.loads(line)
                if ev['event']=='start':
                    assert ev['params_total']==291350366 and ev['initial_model_sha256']==initial['initial_model_sha256']
                    trained=ev['resume_step']
                    metrics={k:v for k,v in metrics.items() if k<=trained}
                    continue
                step=ev['step']
                assert ev['tokens_seen']==step*130944 and ev['raw_tokens_seen']==step*131072
                assert math.isfinite(ev['loss'])
                if ev['event']=='train':trained=step
                if ev['event']=='eval':
                    assert ev['eval_targets']==(4096 if step==76294 else 1024)*1023
                    metrics[step]=ev['loss']
    panels[arm]=metrics
    checks[arm]={step for step in steps if (run/f'weights_{step:06d}.pt').is_file()}
    status.append(dict(arm=arm,step=trained,smoke=sm.is_file(),weights=len(checks[arm]),last_eval=max(metrics,default=None)))
write('status.csv',status)
write('checkpoints.csv',[dict(step=t,raw_tokens=t*131072,valid_targets=t*130944,**{a:int(t in stepset) for a,stepset in checks.items()},three_ready=int(all(t in s for s in checks.values()))) for t in steps])
rows=[]
for t in sorted(set().union(*panels.values())):
    loss={a:s.get(t) for a,s in panels.items()}
    def diff(a,b):return None if loss[a] is None or loss[b] is None else loss[a]-loss[b]
    rows.append(dict(step=t,valid_targets=t*130944,validation_targets=1023*(4096 if t==76294 else 1024),**loss,l5_minus_base=diff('l5','base'),l8_minus_base=diff('l8','base'),l8_minus_l5=diff('l8','l5')))
if rows:write('validation.csv',rows)
print(status,'common eval steps',len(set.intersection(*(set(x) for x in panels.values()))))
