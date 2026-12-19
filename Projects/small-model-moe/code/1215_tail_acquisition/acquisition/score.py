"""Frozen E03 selection and conditional confirmation, without visual model choice."""
import csv,os,json,math,hashlib,sys
from pathlib import Path
import numpy as np


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read_set(root,seeds,stage,lr):
    data=[]
    ids=[]
    for seed in seeds:
        d=root/stage/str(seed)
        assert (d/'DONE').exists()
        with (d/'scores.csv').open() as f:
            rows=[r for r in csv.DictReader(f) if float(r['lr'])==lr]
        keys=sorted(set(int(r['target']) for r in rows))
        assert len(keys)==42 and len(rows)==126
        lookup={(int(r['target']),r['arm']):r for r in rows}
        assert all(r['manifest_sha256']==sha(d/'manifest.json') for r in rows[:1])
        data.append([[lookup[z,a] for z in keys] for a in 'ABC'])
        ids.append(dict(seed=seed,manifest=sha(d/'manifest.json'),scores=sha(d/'scores.csv')))
    return {key:np.array([[[float(r[key]) for r in g] for g in w] for w in data])
            for key in ('R','success','first','five','reg','reg_test','D','G','replay','final_acc','train_loss')},ids


def qualify(data):
    R=data['R'][:,:2]
    reg=data['reg'][:,:2].mean((0,2))
    early=(R<=4).mean((0,2))
    late=(R<=64).mean((0,2))
    ok=bool((reg>=.95).all() and (early<=.8).all() and (late>=.2).all())
    return dict(eligible=ok,mean=float(R.mean()),min_reg=float(reg.min()),
                max_early=float(early.max()),min_late=float(late.min()))


def assess(data):
    q=qualify(data)
    a,b,c=data['R'].mean(2).T
    d=a-b
    harm=data['D'][:,0].mean(1)
    relative=data['replay'][:,0].mean(1)
    boot=np.random.default_rng(16031).integers(0,12,(10000,12))
    lo,hi=np.quantile(d[boot].mean(1),[.025,.975])
    wins=int((d>0).sum())
    support=bool(q['eligible'] and wins>=10 and d.mean()>=2)
    gate=bool(support and np.mean(a-c)>0 and harm.mean()>0 and relative.mean()>0)
    output=dict(**q,delay=support,proceed=gate,lo=lo,hi=hi,wins=wins,
            p=sum(math.comb(12,j) for j in range(wins,13))/4096,
            reverse=bool(q['eligible'] and (d<0).sum()>=10 and d.mean()<=-2))
    for key,x in [('AB',d),('AC',a-c),('BC',b-c),('D',harm),('replay',relative)]:
        jack=(x.sum()-x)/11
        output[key]=dict(delta=float(x.mean()),values=x.tolist(),positive=int((x>0).sum()),
                         leave_one=[float(jack.min()),float(jack.max())])
    return output


if __name__=='__main__':
    root=Path(os.environ['OUT'])
    config=json.loads(Path('acquisition/frozen.json').read_text())
    if sys.argv[1]=='select':
        dev={}
        for lr in config['rates']:
            d,ids=read_set(root,config['development'],'dev',lr)
            dev[lr]=qualify(d)
        choice=min((x for x in dev if dev[x]['eligible']),key=lambda x:(abs(dev[x]['mean']-32),x),default=None)
        result=dict(eligible=choice is not None,eta=choice,development=dev,ids=ids,
            code=sha(Path('code.sha256')),config=sha(Path('acquisition/frozen.json')),
            approval=sha(root.parent/'registered/approval.sha256'))
        file=root/'selection.json'
    else:
        selection=json.loads((root/'selection.json').read_text())
        d,ids=read_set(root,config['confirmation'],'confirm',selection['eta'])
        result=dict(**assess(d),ids=ids)
        file=root/'decision.json'
    with file.open('x') as out:
        json.dump(result,out,allow_nan=False,indent=2)
    print('sealed',file,sha(file))
    if sys.argv[1]=='select':
        print('eligibility',result['eligible'],'eta',result['eta'])
        if not result['eligible']:
            (root/'DEV_ONLY').touch()
    else:
        print('qualified',result['eligible'],'delay',result['delay'],'proceed',result['proceed'])
