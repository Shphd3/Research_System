"""Independent rare-dose ratio and paired intervals for frozen four-person transfer."""
import csv
import json
import numpy as np
from data_control_sources import RUN,OUTPUT,read_json,write_json,write_rows
from data_generate import digest
from data_panel import load_panel
from data_run_controls import MARKS,SEEDS

ROOT=RUN/'results/qwen/balanced_transfer'
DATA=RUN/'data_qwen_balanced_people'
ARMS=('shared','oracle','gate','random_oracle','random_gate','readout')
PAIRS=(('shared','oracle'),('random_oracle','oracle'),('shared','gate'),('random_gate','gate'),('readout','oracle'))


def csvs(path):
    with path.open() as f:return list(csv.DictReader(f))


def bands(low,high):
    return float(np.sort(low)[24]),float(np.sort(high)[975])


def matrix():
    rng=np.random.default_rng(120304);ss=rng.integers(0,3,(1000,3));ff=rng.integers(0,4,(1000,4))
    draws=np.random.default_rng(120481).integers(0,16,(1000,4,16))
    fc=np.zeros((1001,4,16));fc[0]=1/64
    i=np.arange(1,1001)[:,None,None];f=ff[:,:,None]
    np.add.at(fc,(np.broadcast_to(i,draws.shape),np.broadcast_to(f,draws.shape),draws),1/64)
    w=np.vstack((np.ones(3)/3,np.stack([(ss==s).sum(1) for s in range(3)],1)/3))
    return np.einsum('rs,rfc->rsfc',w,fc),w


def run():
    weights,sw=matrix();doses=csvs(OUTPUT/'qwen_dose_replay.csv')
    rare=np.array([[int(next(z['rare_draws'] for z in doses if (int(z['seed']),int(z['step']))==(s,t))) for t in MARKS] for s in SEEDS])
    costs=sw@rare;out=[];rat=[]
    refs={(int(z['step']),int(z['distance']),z['edit'],z['arm'],z['minus']):z for z in csvs(ROOT/'transfer_paired.csv')}
    for dist in (0,128,256):
        for left,right in [('orig','key_edit'),('matched_ctrl_orig','matched_ctrl_edit')]:
            times=MARKS if dist==0 and left=='orig' else (600,)
            l=load_panel('test',left,dist,root=DATA);r=load_panel('test',right,dist,root=DATA)
            tab=np.empty((len(times),len(ARMS),3,4,16));selected=l['frequency']==1
            assert selected.sum()==1024
            for j,s in enumerate(SEEDS):
                folder=ROOT/f'seed_{s}'
                for k,t in enumerate(times):
                    with np.load(folder/f'{left}_{dist}_{t:03}.npz') as o,np.load(folder/f'{right}_{dist}_{t:03}.npz') as e:
                        for ai,arm in enumerate(ARMS):
                            dual=(o[arm]==l['answer_ids'])&(e[arm]==r['answer_ids'])
                            for family in range(4):
                                mask=selected&(l['family_id']==family)
                                indices=np.flatnonzero(mask);ind=indices[np.argsort(l['closure_id'][indices])].reshape(16,16)
                                assert np.all(l['closure_id'][ind]==l['closure_id'][ind[:,0],None])
                                tab[k,ai,j,family]=dual[ind].mean(1)
            ys=np.einsum('rsfc,tasfc->rta',weights,tab,optimize=True)
            for tid,t in enumerate(times):
                for arm,other in [*((a,'') for a in ARMS),*PAIRS]:
                    pred=ys[:,tid,ARMS.index(arm)].copy()
                    if other:pred-=ys[:,tid,ARMS.index(other)]
                    lo,hi=bands(pred[1:],pred[1:]);old=refs[t,dist,right,arm,other]
                    assert np.allclose([pred[0],lo,hi],[float(old[k]) for k in ('estimate','lo95','hi95')],atol=2e-11)
                    out.append(dict(step=t,distance=dist,edit=right,arm=arm,minus=other,estimate=pred[0],lo95=lo,hi95=hi))
            if len(times)==len(MARKS):
                first={}
                for ai,a in enumerate(ARMS):
                    yes=ys[:,:,ai]>=.75-1e-15;passage=yes.any(1)
                    idx=np.where(passage,yes.argmax(1),len(MARKS)-1)
                    first[a]=(passage,costs[np.arange(len(ys)),idx])
                for c,a in PAIRS:
                    hc,cc=first[c];ha,ca=first[a];quot=np.divide(cc,ca,out=np.full(len(cc),np.inf),where=ca>0)
                    low=np.where(ha&((cc>0)|(ca>0)),quot,0.);high=np.where(hc,quot,np.inf)
                    lo,hi=bands(low[1:],high[1:]);rat.append(dict(control=c,proposed=a,control_cost=cc[0],proposed_cost=ca[0],control_observed=bool(hc[0]),proposed_observed=bool(ha[0]),lower=low[0],upper=high[0],lo95=lo,hi95=hi))
    recorded={(r['control'],r['proposed']):r for r in csvs(ROOT/'transfer_behavior_ratios.csv')}
    for row in rat:
        expected=recorded[row['control'],row['proposed']]
        assert all(np.isclose(float(expected[k]),row[k]) for k in ('control_cost','proposed_cost','lower','upper','lo95','hi95')),(row,expected)
        assert all(expected[k]==str(row[k]) for k in ('control_observed','proposed_observed'))
    write_rows(OUTPUT/'transfer_threshold_ratio_recount.csv',rat);write_rows(OUTPUT/'transfer_boundary_recount.csv',out)
    result=dict(recognized_original_grid_rare_observed_ratios=len(rat),raw_paired_interval_rows=len(out),bootstrap_count=1000,unseen_raw_families=4,independent_rare_physical_closures=64,
       ratios_sha256=digest(ROOT/'transfer_behavior_ratios.csv'),source_data_sha256=digest(DATA/'data_manifest.json'))
    write_json(OUTPUT/'transfer_threshold_control_certificate.json',result);print(result,flush=True)


if __name__=='__main__':run()
