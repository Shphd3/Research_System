"""Post hoc scoring audit. Decompose the same 150 regular cells on saved E03 development endpoints, CPU only."""
import os,sys,hashlib,io,time,csv,json
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']=''
run=Path(sys.argv[1]).resolve()
out=Path(sys.argv[2])
sys.path.insert(0,str(run.parent/'registered'/run.name))
import numpy as np
import torch
import tiny
from world import World,VOCAB,IDX,TOOLS,JOBS,TOWNS
tiny.HEADS=1
torch.set_num_threads(2)
def sha(b):return hashlib.sha256(b).hexdigest()
def save(f,rows):
    with (out/f).open('w') as fp:
        w=csv.DictWriter(fp,rows[0].keys(),lineterminator='\n')
        w.writeheader();w.writerows(rows)
assert (run/'DEV_ONLY').exists()
meta=json.loads((run.parent/'registry'/('ckpt_e03_acq_dev_20261215_'+run.name+'.json')).read_text())
ledger={s['path']:s['sha256'] for s in meta['members']}
records=[]
ivy=[]
start=time.monotonic()
net=tiny.LM().eval().requires_grad_(False)
with torch.inference_mode():
    for d in sorted((run/'dev').iterdir()):
        w=World(int(d.name),'cpu')
        manifest=(d/'manifest.json').read_bytes()
        assert json.loads(manifest)['world']['bank']==w.manifest()['bank']
        ids=w.bank.reshape(192,4,15)[w.reg_t].reshape(-1,15)
        with (d/'scores.csv').open() as f: scores=list(csv.DictReader(f))
        for row in scores:
            z=int(row['target'])
            path=d/str(z)/row['arm']/row['lr']/'final.pt'
            data=path.read_bytes()
            assert ledger[str(path)]==sha(data)
            state=torch.load(io.BytesIO(data),map_location='cpu',weights_only=True)
            assert state['epoch']==64 and state['target']==z and state['heads']==1 and state['manifest_sha256']==sha(manifest)
            net.load_state_dict(state['model'])
            pred=net(ids[:,:-1])[:,11].argmax(-1).reshape(150,4).numpy()
            gold=ids[:,12].reshape(150,4).numpy()
            spec=IDX[TOOLS[w.answers[z]]]
            same=(w.reg%16)==z%16
            if d.name=='2026121502' and z==128:
                for j in np.flatnonzero(same):
                    ivy.append(dict(lr=row['lr'],arm=row['arm'],town=TOWNS[w.reg[j]//16],role=JOBS[z%16],
                                    gold=VOCAB[gold[j,0]],**{'t'+str(k):VOCAB[v] for k,v in enumerate(pred[j])}))
            for mark,sl,k in [('train',slice(0,3),'reg'),('held',slice(3,4),'reg_test')]:
                err=pred[:,sl]!=gold[:,sl]
                golden=(pred[:,sl]==spec)&err
                records.append(dict(seed=d.name,target=z,lr=row['lr'],arm=row['arm'],form=mark,
                   passed=row['success'],final=row['final_acc'],same_n=err[same].size,same_wrong=int(err[same].sum()),
                   same_exception=int(golden[same].sum()),other_n=err[~same].size,other_wrong=int(err[~same].sum()),
                   other_exception=int(golden[~same].sum()),original=float(row[k]),recalc=1-err.mean(),
                   mismatch=int(abs(1-err.mean()-float(row[k]))>1e-5)))
        print(d.name,len(records),time.monotonic()-start,flush=True)
assert len(records)==3024
save('guard_audit.csv',records)
save('ivy_old.csv',ivy)
summary=[]
for form in ['train','held']:
    for lr in ('0.01','0.03','0.1'):
        for arm in 'ABC':
            items=[x for x in records if x['lr']==lr and x['arm']==arm and x['form']==form]
            assert len(items)==168
            totals={k:sum(x[k] for x in items) for k in ['same_n','same_wrong','same_exception','other_n','other_wrong','other_exception','mismatch']}
            summary.append(dict(lr=lr,arm=arm,form=form,n=len(items),**totals,
                exact_overwrite=sum(x['same_n']==x['same_exception'] and not x['other_wrong'] for x in items),
                passed_keep_all=sum(int(x['passed']) and x['same_wrong']==0 and x['other_wrong']==0 for x in items),
                final_keep_all=sum(int(x['final']) and x['same_wrong']==0 and x['other_wrong']==0 for x in items)))
save('guard_breakdown.csv',summary)
print('mismatch',sum(x['mismatch'] for x in records),'max error',max(abs(x['recalc']-x['original']) for x in records))
