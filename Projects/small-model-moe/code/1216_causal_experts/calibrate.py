"""Label-independent inference gate control. Select constants on DEV-A only."""
from util import *
import sys
from measure import summarize_text

def shift(loss,prior,posterior,b):
    # p_b(y) / p(y) = [r0 + exp(b) (1-r0)] / [g0 + exp(b) (1-g0)]
    factor=np.expm1(np.asarray(b,dtype=np.float64))
    return loss+np.log1p(factor*(1.-prior))-np.log1p(factor*(1.-posterior))

def load_stats(path):
    with np.load(path) as a:
        return {k:v for k,v in a.items()}

def masks(r):
    b=r['bucket'];seen=r['seen']
    return dict(all=b>=0,common=b<2,tail=b>=2,last5=b>=3,tail_new=(b>=2)&~seen,tail_seen=(b>=2)&seen)

def stats(loss,m,where):
    return {k:float(loss[where][v[where]].mean(dtype=np.float64)) for k,v in m.items()}

def diagnose(candidate,ref,ceiling=-.005):
    assert np.array_equal(candidate['seen'],ref['seen']) and np.array_equal(candidate['bucket'],ref['bucket'])
    m=masks(candidate);n=len(candidate['seen'])//2
    a=slice(0,n);b=slice(n,None);all_docs=slice(None)
    L=candidate['loss'].astype(np.float64)
    prior=candidate['gate'][:,:,0].astype(np.float64)
    post=candidate['post'][:,:,0].astype(np.float64)
    new=m['tail_new']
    assert post[new].min()>.99999
    base=-candidate['common_lp'].astype(np.float64)
    assert np.abs((L-base+np.log(prior.clip(min=1.e-35)))[new]).max()<1.e-4
    d=dict(raw=stats(L,m,all_docs),base_alone=stats(base,m,all_docs),
           reference=stats(ref['loss'],m,all_docs),
           new_common_delta=float((base-ref['loss'])[new].mean()),
           new_gate_cost=float((L-base)[new].mean()),
           dev_a=stats(ref['loss'],m,a),dev_b=stats(ref['loss'],m,b))
    scan=[]
    for bias in np.arange(0,-2.5001,-.05):
        x=shift(L[a],prior[a],post[a],float(bias))
        s=stats(x,m,a)
        scan.append(dict(bias=float(bias),scores=s,feasible=s['tail_new']<=d['dev_a']['tail_new']+ceiling))
    eligible=[t for t in scan if t['feasible']]
    if eligible: chosen=min(eligible,key=lambda x:x['scores']['all'])
    else:chosen=scan[0]
    Lc=shift(L,prior,post,chosen['bias'])
    d.update(scan=scan,selected_bias=chosen['bias'],feasible=chosen['feasible'],
             calibrated=stats(Lc,m,all_docs),held=stats(Lc,m,b),raw_held=stats(L,m,b))
    return d

def run(stage,seed):
    runs=ROOT/'remote'/stage/'results/train'
    ref=load_stats(runs/f's{seed}_dense'/'dev.npz')
    output=ROOT/(stage+'_gate_study');output.mkdir()
    shutil.copy(HERE/'calibrate.py',output/'calibrate.py')
    results={}
    for p in sorted(runs.glob(f's{seed}_*/dev.npz')):
        arm=p.parent.name.split('_',1)[1]
        s=diagnose(load_stats(p),ref)
        results[arm]=s
        print(arm,'raw',*[round(s['raw'][k],4) for k in ('all','tail','tail_new')],
              'decomp',round(s['new_common_delta'],4),round(s['new_gate_cost'],4),
              'bias',round(s['selected_bias'],2),'DEV-B deltas',*[round(s['held'][k]-s['dev_b'][k],4) for k in ('all','tail','tail_new')],flush=True)
    save(output/'decision.json',results)
    seal(output,dict(stage=stage,seed=seed))
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]))
