"""Replay a pilot selection solely from saved parameters and training rows."""
import sys
import numpy as np
from scipy.special import log_expit,logsumexp
import torch
from panels import ROOT,read,CODES,public_codes,write_json
from router_audit import router,official,location
from aggregate import gather,paired,pick


def train_scores(stage,r,train,loo):
    p=location(r,stage,'strong')
    opt=torch.load(p/'final.pt',map_location='cpu',weights_only=False)['config']
    x=CODES[loo[:,0]]
    y=CODES[train['y'][:,0]]
    scores=[]
    with np.load(p/'frames.npz') as ar:
        for t in [16,96]:
            i=np.flatnonzero(ar['steps']==t).item()
            params={k:ar[k][i].astype(float) for k in ar.files if k!='steps'}
            gate=router(params,train['h'].astype(float),opt['bias'],center=opt.get('center'))
            logits=np.concatenate([np.log(999)*x[None],2*x[None]+x@params['delta']])
            ll=log_expit(logits*y[None]).sum(-1).T
            scores.append(-logsumexp(np.log(gate)+ll,axis=1).mean())
    assert abs(scores[1]-r['train']['strong']['select'])<1.e-5
    return scores


def run(stage):
    rows=gather(official(stage))
    out={}
    for case in sorted({c for c,_ in rows}):
        vals=[]
        for (c,seed),w in sorted(rows.items()):
            if case!=c: continue
            train=read(seed,c,'train','robust_inputs' if stage=='confirm_stable' else 'prefix_inputs')
            _,loo=public_codes(train['j'],train['y'])
            w=sorted(w,key=lambda r:r['init'])
            assert [r['init'] for r in w]==list(range(4))
            scores=[train_scores(stage,r,train,loo) for r in w]
            best=int(np.argmin(np.array(scores)[:,0]))
            held=w[best]['results']['strong']
            vals.append(dict(world=seed,init=best,scores=scores,tail=held['new']['tail'],
                    normal=held['new']['normal'],distinct=held['new']['distinct'],
                    average=np.mean([r['results']['strong']['new']['tail'] for r in w]),
                    full=pick(w,'strong')['results']['strong']['new']['tail']))
        out[case]=vals
        a=lambda key:np.array([v[key] for v in vals])
        print(stage,case,'pilot',a('tail').mean().round(5),'normal',a('normal').mean().round(5),
              'worlds',sum(a('distinct')), 'vs avg',paired(a('tail'),a('average')).round(3),
              'vs full',paired(a('tail'),a('full')).round(3))
    return out


if __name__=='__main__':
    for stage in sys.argv[1:]:
        data=run(stage)
        out=ROOT/('screen_'+stage)
        out.mkdir(exist_ok=False)
        write_json(out/'metrics.json',data)
        (out/'race.py').write_bytes(__import__('pathlib').Path(__file__).read_bytes())

