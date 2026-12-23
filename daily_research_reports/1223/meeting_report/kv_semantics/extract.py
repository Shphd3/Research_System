"""Read V7 training logs and sanitized scheduler states into a new dated snapshot.
Usage: python extract.py <directory-containing-job.state-and-job.worker> <new-output-directory>
The scheduler files are local receipts. This script never contacts the scheduler.
"""
from pathlib import Path
from datetime import datetime, timedelta, timezone
import sys,json,csv,math,collections
root=Path('/data/250010109/MoE_Router/experiments')
arms={'base':('1220_pair/d384','om-6s6pdxbf'),'l5':('1222_write_train','om-3r6dl8kr'),'l8':('1222_write_train','om-0lw8p852'),'full':('1222_v7full','om-rnj41smk'),'reuse':('1222_v7reuse/d384','pt-fod4h3zg'),'nomix':('1220_nomix/d384','om-0commqeq'),'unet2':('1220_pair/d384','om-h3rkfn8v'),'fixed':('1223_v7fixed','om-joaubf9j'),'stage':('1223_v7stage','om-vdivs1cu')}
Q,out=map(Path,sys.argv[1:])
out.mkdir(parents=True, exist_ok=True)
for k in ['status','validation','training']:
    if (out/(k+'.csv')).exists(): raise FileExistsError('Supply a new directory')
zone=timezone(timedelta(hours=8))
def stamp(t):return datetime.fromtimestamp(t,zone).isoformat(timespec='seconds')
def dump(name,header,rows):
    with (out/(name+'.csv')).open('x') as f:
        w=csv.writer(f);w.writerow(header.split());w.writerows(rows)
status=[];val={};train={};checks=None
for key,(rel,job) in arms.items():
    sf=Q/(job+'.state')
    jid,disp,state,_=sf.read_text().split()
    assert job==jid
    if state=='STARTING' and 'Pending' in (Q/(job+'.worker')).read_text():state='PENDING'
    folder=root/rel/('run_'+key)
    info=[key,job,state,stamp(sf.stat().st_mtime)]
    if not folder.exists():
        assert state in ('PENDING','STARTING')
        status.append(info+['']*5+[str(folder),'','',''])
        continue
    c=json.loads((folder/'config.json').read_text())
    smoke=json.loads((folder/'smoke.json').read_text())
    m=c['model']
    assert [m['d_model'],m['seed'],m['seq'],m['global_batch']]==[384,42,1024,128]
    ck=(c['data_sha256'],c['source_sha256']['runner.py'],smoke['input_sha256'])
    if checks is None:checks=ck
    assert checks==ck
    assert c['effective_tokens_per_update']==130944 and c['raw_tokens_per_update']==131072
    ev={};tr={};files=sorted((folder/key).glob('from_*.jsonl'))
    for f in files:
        lines=f.read_bytes().replace(b'\x00',b'').splitlines()
        for i,line in enumerate(lines):
            if not line.strip(): continue
            try:r=json.loads(line)
            except ValueError:
                if i==len(lines)-1:continue
                raise
            if r['event'] not in ('train','eval'):continue
            s=r['step']
            assert r['tokens_seen']==s*130944 and math.isfinite(r['loss'])
            if r['event']=='eval':
                assert r['eval_targets']==1047552 and r['bucket_targets']==[519008,317412,156899,42378,11855]
                assert s not in ev or ev[s]==r['loss']
                ev[s]=r['loss']
            else:tr[s]=r['loss']
    assert sorted(tr)==list(range(1,max(tr)+1)), (key,len(tr),max(tr))
    assert sorted(ev)==[250]+list(range(500,max(ev)+1,500))
    val[key]=ev
    train[key]={n:math.fsum(tr[i] for i in range(n-99,n+1))/100 for n in range(100,max(tr)+1,100)}
    status.append(info+[max(tr),max(ev),ev[max(ev)],len(ev),' '.join(map(str,[0]+m['kv_refresh_loops'])),str(folder),' '.join(f.name for f in files),smoke['initial_model_sha256'],c['data_sha256']['val.npy']])
    print(key, state, max(tr),len(ev),[(s,round(ev[s],6)) for s in sorted({3000,9000,23000,max(ev)}) if s in ev],round(min(ev[i]-val['base'][i] for i in ev if i in val['base'] and i>=1000),4),round(max(ev[i]-val['base'][i] for i in ev if i in val['base'] and i>=1000),4))
now=datetime.now(zone).isoformat(timespec='seconds')
dump('status','arm job_id platform checked_cst train_step eval_step nll count writes folder logs init_sha256 validation_sha256 snapshot_cst',[r+[now] for r in status])
for name,logs,num in [('validation',val,1047552),('training',train,13094400)]:
    rows=[]
    for key,r in logs.items():
        for s,v in sorted(r.items()):
            d=v-logs['base'][s] if s in logs['base'] else ''
            rows.append([key,s,s*130944,num,v,d])
    dump(name,'arm step effective_targets scored_targets nll difference_to_base',rows)
print(now)
