"""Evaluate only completed DEV checkpoints. Do not alter the failed job's status."""
from util import *
from recover15 import ARM,NAME,OLD,PLAN,SOURCE,EXPECTED,ensure_input
from decide import r15,FIELDS
from real_results import dump,previous,verify
from choice_dev import evaluate_checkpoint
from work_budget import main_cost
import sys,torch

def run(stage):
    parent=ROOT/'remote'/stage
    folder=parent/'results/recovery_r15'
    meta=ensure_input()
    a=verify(folder)
    assert a['parent']==EXPECTED[1] and a['arm']==ARM and a['overlap_error']<1.e-5
    timing=json.load(open(folder/'timeline.json'))
    assert len(timing['overlap'])>=3
    orig=json.load(open(sorted((SOURCE/'acp_receipts/states').glob('*.json'))[-1]))
    assert orig['state']=='FAILED' and orig['name']=='pt-6bzpms32'
    receipt=json.load(open(next((parent/'acp_receipts').glob('submit-*.json'))))
    spec=json.load(open(PLAN/'r15.json'))
    out=ROOT/'r15b_decision';out.mkdir()
    interim=out/'dev_choice';interim.mkdir()
    for f in ('decide.py','choice_dev.py','work_budget.py','rejoin15.py','recover15.py'):shutil.copy(HERE/f,out/f)
    archive=OLD/'manifest.json'
    state=json.load(open(archive))
    assert sha(archive)==EXPECTED[1]
    data=ROOT/'text'
    proof={}
    costs=[]
    res={}
    assert spec['seeds']==[2771]
    records=[]
    for arm in sum(spec['queues'],[]):
        key=f's2771_{arm}'
        p=(folder/'remaining' if arm==ARM else OLD)/key
        if arm!=ARM:
            for f in ['metrics.json','dev.npz']:
                assert sha(p/f)==state['files'][key+'/'+f]
        met=json.load(open(p/'metrics.json'))
        assert met['model']['arm']==arm and '5090' in met['gpu']
        for k in ('seed','stream_sha256','trunk_sha256','updates','budget','batch'):
            assert met[k]==meta[k],(key,k)
        assert met['budget']==met['tensorboard']['last_token']==met['checkpoint']['tokens']==52650496
        assert met['updates']==met['tensorboard']['last_step']==met['checkpoint']['step']==6428
        records.append((p,key,arm,met))
    assert len(records)==30
    torch.cuda.set_device(0)
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=True
    rows=np.load(data/'dev.npy')
    types=np.load(data/'groups.npy')
    fresh=(types[rows[:,1:]]>=2)&~previous(rows,len(types))
    docs=torch.tensor(rows.astype(np.int64),device='cuda')
    rare=torch.tensor(types>=2,device='cuda')
    for p,key,arm,met in records:
        r=evaluate_checkpoint(p,docs,rare,fresh)
        assert met['checkpoint']['sha256']==r['model_sha']
        if arm!=ARM:assert state['files'][key+'/final.pt']==r['model_sha']
        save(interim/(key+'.json'),r)
        sec=met['train_seconds'] if arm!=ARM else timing['train_seconds']
        rec={f:r[f] for f in FIELDS}
        rec.update(arm=arm,params=met['params'],positions=r['positions'],train_seconds=sec,
                  recovery=int(arm==ARM),source=str(p))
        res[arm]=rec
        cost,proof[arm]=main_cost(met['model'])
        assert cost['total']==met['params']
        costs.append(dict(cost,train_seconds=sec,targets=met['budget']))
        print('validated',key,r['mean_absolute_error'],flush=True)
    assert len(res)==30 and len({m['positions'] for m in res.values()})==1
    seal(interim,dict(partition='dev',targets=sha(data/'dev.npy')))
    choice=r15(res)
    save(out/'selection.json',choice)
    save(out/'budget.json',proof)
    dump(out/'budget.csv',costs)
    dump(out/'scores.csv',sorted(res.values(),key=lambda v:v['entire']))
    seal(out,dict(original=orig,parent=EXPECTED[1],recovery_allocation=receipt['raw_output'],
          resume=timing,rec_sha=sha(folder/'manifest.json'),inference=str(torch.cuda.get_device_name()),
          measured_at=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
    print(choice)
if __name__=='__main__':run(sys.argv[1])
