"""Issue local receipts from sanitized state, execution hashes and all 4 device traces."""
from pathlib import Path
import hashlib, json, csv, re, os, sys, subprocess, datetime as dt
from math import isfinite
from read_real import ROOT,read
AC=ROOT/'acp_receipts'
MAP={'pc-r1':['pc'],'wave-r2':['rep','syndev','syn'],'natural-r3':['pcverify','transfer','checkreal','ntpdev','ntp'],
     'newwave-r4':['newdev','newtest','newcheck'],'extra-r6':['collapse','steps','largedev','large','ranks','moddev','modtest'],'finish-r8':['repair','serve'],'final-r10':['deploy','word'],'guard-r11':['guard']}
OWN='research/small-model-moe/main/experiments/12_attention_update_allocation/E01_attention_update/protocol.md'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def date(s):return dt.datetime.fromisoformat(s.replace('Z','+00:00')).astimezone(dt.timezone(dt.timedelta(hours=8)))
def save(n,ls):
    p=ROOT/'reviews'/n
    with p.open('w',encoding='utf-8-sig')as f:
        w=csv.DictWriter(f,fieldnames=list(ls[0]))
        w.writeheader()
        w.writerows(ls)
def verify(cwd,file):subprocess.run(['sha256sum','--check','--status',file],cwd=cwd,check=True)
def scan(waves):
    verify(Path.cwd(),str(ROOT/'registered'/'approval.sha256'))
    verify(ROOT/'inputs','identity.sha256')
    jobs=[]
    stageinfo=[]
    cert=AC/'certificates'
    cert.mkdir(exist_ok=True)
    for wave in waves:
        source=ROOT/'registered'/wave
        verify(source,'code.sha256')
        receipt,=AC.glob('submit-attention1215-'+wave+'-*.json')
        r=read(receipt)
        env=r['resolved_tuple']
        assert r['exit_code']==0 and env['RESOURCE_PROFILE']=='5090-4-reserved'
        ident=re.search(r'\bpt-[a-z0-9]+',r['raw_output'])[0]
        files=[p for p in AC.glob(ident+'.*.json')if p.stat().st_size>10 and read(p)['state']in ('SUCCEEDED','FAILED')]
        assert files,(ident,'terminal receipt needed')
        q=sorted(files)[-1]
        z=read(q)
        assert z['display_name']==r['job_name'] and z['scheduling']['quota_type']=='RESERVED' and z['resource_pool']['name']==env['AEC2']
        assert z['state']==('FAILED'if wave=='extra-r6'else'SUCCEEDED')
        t0,t1,t2=[date(z[k+'_time'])for k in ('create','start','complete')]
        if jobs:assert t0>=last
        last=t2
        dc=ROOT/wave/'devices.csv'
        dev=list(csv.reader(dc.open()))
        assert len(dev)==5 and len(set(d[2]for d in dev[1:]))==4 and all('5090'in d[1] for d in dev[1:])
        assert all(d[4].strip()=='32607 MiB'for d in dev[1:])
        job=dict(job=ident,wave=wave,quota=z['scheduling']['quota_type'],status=z['state'],cards=4,
              device=dev[1][1].strip(),MiB=32607,create_CST=t0.isoformat(),start_CST=t1.isoformat(),end_CST=t2.isoformat(),
              waiting_s=int((t1-t0).total_seconds()),elapsed_s=int((t2-t1).total_seconds()),code_sha=sha(source/'code.sha256'))
        jobs.append(job)
        print(ident,wave,job['status'],t1.strftime('%H:%M:%S'),t2.strftime('%H:%M:%S'),job['elapsed_s'])
        notes=['# '+wave+' · '+ident,'','Owner `'+OWN+'`  ','Status '+z['state']+'  ','Asia/Shanghai '+t1.isoformat()+' → '+t2.isoformat(),
            '', '## Resolved tuple','','| Field | Value |','|---|---|']
        for k in ['RESOURCE_PROFILE','WORKSPACE','AEC2','GPUS','WORKER_NODES','WORKER_PROCESSES','WORKER_SPEC','QUOTA_TYPE','PRIORITY',
                  'IMAGE_ID','IMAGE_URL','STORAGE_MOUNT','SUBMISSION_ENTRY_POINT']:
            notes+=['| '+k+' | `'+env[k]+'` |']
        cmd=(source/'plan.txt').read_text().split('=== remote command ===\n')[1].splitlines()[0]
        notes+=['','## Command','','```bash',cmd,'```','','## Receipts','']
        for h in [receipt,q,source/'code.sha256',source/'active.json',ROOT/'registered'/'approval.sha256',ROOT/'inputs'/'identity.sha256',dc]:
            if h.exists():notes+=['- `'+str(h)+'`  `'+sha(h)+'`']
        notes+=['','## Ports and cadence','','One process per GPU. Independent pairs, no DDP. Each stage has start and end JSON per GPU and a DONE marker. The final evaluation and training checkpoints use local effective target counts. No resumed training run. Short recovery checks are separate.','',
                '| Stage | GPU ranks | Seconds of longest worker | Max reported allocated MiB | Traces |','|---|---|---|---|---|']
        suffix=wave.split('-')[-1]
        for s in MAP[wave]:
            p=ROOT/(s+'-'+suffix)
            assert ((p/'DONE').is_file() or s=='large') and (p/'devices.csv').read_bytes()==dc.read_bytes()
            values=[]
            for j in range(4):
                a,b=p/f'start{j}.json',p/f'end{j}.json'
                if s=='large' and j==1 and not b.is_file():
                    failed=read(a)
                    assert failed['rank']==1 and failed['cap']==[12,0]
                    assert 'AssertionError' in (p/'gpu1.log').read_text()
                    stageinfo.append(dict(job=ident,stage=p.name,rank=j,torch=failed['torch'],hf=failed['hf'],cuda=failed['cuda'],sm=120,
                          kernel_loss=failed['kernel_loss'],seconds='',reported_max_MiB='',sha_start=sha(a),sha_end='FAILED_CHECK_SEE_GPU1_LOG'))
                    continue
                x,y=read(a),read(b)
                assert x['rank']==j and x['stage']==s and '5090'in x['device']and x['cap']==[12,0]and isfinite(x['kernel_loss'])
                assert x['torch']=='2.8.0+cu128' and x['cuda']=='12.8' and x['hf']=='5.3.0',x
                assert (p/f'gpu{j}.log').stat().st_size>0 and y['seconds']>0
                row=dict(job=ident,stage=p.name,rank=j,torch=x['torch'],hf=x['hf'],cuda=x['cuda'],sm=120,
                         kernel_loss=x['kernel_loss'],seconds=y['seconds'],reported_max_MiB=y.get('peak',0)/2**20,
                         sha_start=sha(a),sha_end=sha(b))
                values.append(row);stageinfo.append(row)
            notes+=['| '+p.name+' | '+('0,2,3 complete · 1 failed'if s=='large'else'0–3')+' | %.1f | %.1f | `%s` |'%(max(v['seconds']for v in values),max(v['reported_max_MiB']for v in values),p)]
        notes+=['','## Monitoring and first diagnosis','','Codex · 1215 Attention. Read-only SCO state and on-disk worker logs. Initial queue time %d s. See the eligibility statement below for failed attempts. Reported GPU allocations may be reset within a worker. They are not an upper bound on total memory.'%job['waiting_s'],
                '','## Eligibility','','This receipt certifies execution. Scientific contrasts and limitations belong to the E01 detailed record.']
        if wave=='extra-r6':
            notes+=['','The job ended FAILED. Stage large-r6, rank 1, stopped after 12 of 21 complete cells. A second Top-2 probability rounded to zero, so the original count assertion during post-training replay failed. Three other ranks and the independent stages completed. Only the 75 complete cells and stages with DONE are eligible. No missing endpoint enters a score. See inputs/zero_diag2.log and finish-r8.']
        if wave=='finish-r8':
            notes+=['','Second attempt for the missing nine N3 endpoints only. Each stream repair.json records immutable reuse and original results. N5 and N6 use the verified projection states.']
        (cert/(wave+'.md')).write_text('\n'.join(notes)+'\n')
    save('jobs.csv',jobs)
    save('workers.csv',stageinfo)
    print('jobs, worker traces, runtime, queue',len(jobs),len(stageinfo),sum(j['elapsed_s']for j in jobs),sum(j['waiting_s']for j in jobs))
if __name__=='__main__':scan(list(MAP)[:int(sys.argv[1])]if len(sys.argv)>1 else list(MAP))
