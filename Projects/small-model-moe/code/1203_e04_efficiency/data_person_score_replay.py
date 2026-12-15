"""Independent frozen-person risk gate, score reconstruction and per-batch load certificate."""
import argparse
import time
import numpy as np
from data_control_sources import OUTPUT,RUN,read_json,write_json,write_rows
from data_generate import digest
from data_person_panel import ROOT as DATA,SPLITS,VARIANTS,load_panel,load_sidecar

MODEL=RUN/'results/qwen/person_audit'
SEEDS=(17,29,43)
ARMS=('course','shared','readout','oracle','gate','random_oracle','random_gate')
MARKS=(0,80,600)


def path(seed,split,mark,v,dist):
    return MODEL/f'seed_{seed}'/split/f'step_{mark:03}'/f'{v}_d{dist}.npz'


def estimate(data,fa,fr,world,random_family):
    # Reconstruct direct row selections separately from the production weights.
    rng=np.random.default_rng(12030229);reps=1000;ns=len(SEEDS);m=data.shape[0]
    sd=rng.integers(0,ns,(reps,ns))
    fd=rng.integers(0,4,(reps,4)) if random_family else np.tile(np.arange(4),(reps,1))
    averaged=np.zeros((m,ns,reps),np.float64)
    for fam in range(4):
        for shell in (1,3,8,16):
            ix=np.flatnonzero((fa==fam)&(fr==shell))
            ix=ix[np.argsort(world[ix])]
            assert len(ix)==64 and len(np.unique(world[ix]))==64
            for slot in range(4):
                keep=np.flatnonzero(fd[:,slot]==fam)
                if len(keep):
                    chosen=ix[rng.integers(0,len(ix),(len(keep),len(ix)))]
                    averaged[:,:,keep]+=data[:,:,chosen].mean(-1)/16
    selected=averaged[:,sd,np.arange(reps)[:,None]].mean(-1)
    return np.quantile(selected,[.025,.975],axis=1).T


def gate():
    ref=read_json(MODEL/'person_gate.json')
    assert digest(DATA/'data_manifest.json')==read_json(MODEL/'frozen.json')['panel_manifest_sha']
    kinds=('query_edit','noise_wrong')
    vals={v:[] for v in ('orig',*kinds)}
    for seed in SEEDS:
        for v in vals:
            with np.load(path(seed,'calibration',600,v,0)) as p:
                rid=p['row_id'];fa=p['family_id'];fr=p['frequency'];world=p['world_id'] if 'world_id' in p else rid
                assert np.array_equal(np.sort(world),np.sort(np.unique(world))) and len(world)==1024
                vals[v].append(p['shared__pred4']==p['answer_ids'])
    mat=np.stack([np.asarray(vals['orig'],int)-vals[v] for v in kinds])
    ci=estimate(mat,fa,fr,world,True);fixed=estimate(mat,fa,fr,world,False)
    rows=[]
    for n,v in enumerate(kinds):
        left=np.asarray(vals['orig']);right=np.asarray(vals[v]);d=mat[n].mean()
        row=dict(edit=v,trials=left.size,orig_correct=int(left.sum()),modified_correct=int(right.sum()),both=int((left&right).sum()),
                 drop=float(d),low95=float(ci[n,0]),high95=float(ci[n,1]),fixed_low95=float(fixed[n,0]),fixed_high95=float(fixed[n,1]),
                 crossed=bool(d>=.10-1e-12 and ci[n,0]>0))
        target=ref['comparisons'][v]
        assert (row['orig_correct'],row['modified_correct'],row['trials'],row['crossed'])==(target['orig_correct'],target['modified_correct'],target['trials'],target['crossed'])
        assert np.allclose([d,*ci[n],*fixed[n]],[target[k] for k in ('paired_drop','low95','high95','fixed_four_family_low95','fixed_four_family_high95')],atol=2e-6)
        rows.append(row)
    assert any(row['crossed'] for row in rows)==ref['requires_clean_replication']
    write_rows(OUTPUT/'person_risk_gate_replay.csv',rows)
    result=dict(requires_clean_replication=ref['requires_clean_replication'],scope='only three sealed shared step-600 models; 1024 independent calibration worlds at original distance',
        estimates=rows,source_sha256=digest(MODEL/'person_gate.json'),data_sha256=digest(DATA/'data_manifest.json'))
    write_json(OUTPUT/'person_risk_gate_replay.json',result);print(result,flush=True)


def verify_fixed_score(seed,split,mark,v,dist,ids):
    root=path(seed,split,mark,v,dist)
    source=load_panel(split,v,dist);side=load_sidecar(split,v,dist)
    with np.load(root) as z:
        for k in ('row_id','choices','lengths','family_id','frequency','answer_ids','evidence_pos','u_ids'):
            assert np.array_equal(source[k],z[k]),(root,k)
        for k in ('actor_answer_ids','actor_u_ids','actor_dossier_count','actor_noise_count','actor_query','actor_old','actor_high','actor_dossier_high'):
            assert np.array_equal(side[k],z[k]),(root,k)
        gold=z['answer_ids'];ch=z['choices'];own=side['actor_answer_ids'];n=len(gold);ar=np.arange(n)
        lookup=np.full(151936,-1,int);lookup[ids]=np.arange(16);cs=lookup[ch];ow=lookup[own]
        paired=0;maximum=0;direct_mismatch=0
        for name in ('oracle','gate'):
            rr=z[name+'__route'];replay=z['random_'+name+'__route']
            if name=='oracle':assert np.array_equal(rr,z['family_id'])
            for a in range(0,n,24):
                b=min(n,a+24)
                perm=np.random.default_rng(206700+seed+a).permutation(b-a)
                assert np.array_equal(rr[a:b][perm],replay[a:b])
                paired+=1
        for name in ARMS:
            tag=name+'__';scores=z[tag+'scores16'].astype(float);four=np.take_along_axis(scores,cs,axis=1)
            pred=ch[ar,four.argmax(1)]
            assert np.array_equal(pred,z[tag+'pred4']) and np.array_equal(ids[scores.argmax(1)],z[tag+'pred16'])
            vp=z[tag+'pred_vocab'];assert np.all((vp>=0)&(vp<len(lookup)))
            mm=lookup[vp]>=0
            assert np.all(scores[mm,lookup[vp[mm]]]==scores.max(1)[mm])
            probs=np.exp(four-four.max(1)[:,None]);probs/=probs.sum(1)[:,None]
            code_prob=np.zeros((n,16));code_prob[ar[:,None],cs]=probs
            calc=np.take_along_axis(code_prob,ow,1)
            assert np.allclose(calc,z[tag+'actor_p4'],rtol=3e-6,atol=1e-6)
            g=scores[ar,lookup[gold]]
            full=z[tag+'p_vocab'][:,None]*np.exp(np.take_along_axis(scores,ow,1)-g[:,None])
            assert np.allclose(full,z[tag+'actor_p_vocab'],rtol=3e-6,atol=1e-6)
            assert np.array_equal(z[tag+'predicts_actor'],pred[:,None]==own)
            wrong=z[tag+'fp32_check_diff'];err=z[tag+'fp32_max_abs']
            if np.any(wrong):
                order=np.sort(four[wrong],axis=1);assert np.all(order[:,-1]-order[:,-2]<=2*err[wrong]+1e-5)
            maximum=max(maximum,float(err.max()));direct_mismatch+=int(wrong.sum())
    return dict(seed=seed,partition=split,step=mark,variant=v,distance=dist,rows=n,arm_predictions=n*len(ARMS),matched_deployment_batches=paired,
                direct_candidate_disagreements=direct_mismatch,max_abs_candidate_dot_difference=maximum)


def dataset():
    ids=np.asarray(read_json(DATA/'vocab.json')['codebook_ids']) if (DATA/'vocab.json').exists() else np.asarray(read_json(RUN/'data_qwen_single/vocab.json')['codebook_ids'])
    rows=[]
    for seed in SEEDS:
        for split in SPLITS:
            for mark in MARKS:
                for v in VARIANTS:
                    for d in (0,128,256):
                        rows.append(verify_fixed_score(seed,split,mark,v,d,ids))
            print('checked',seed,split,flush=True)
    write_rows(OUTPUT/'person_full_score_controls.csv',rows)
    status=dict(sha256=digest(MODEL/'frozen.json'),diagnostic_data=digest(DATA/'data_manifest.json'),
       views=len(rows),raw_scored_answers=sum(r['arm_predictions'] for r in rows),
       matched_deployment_batches=sum(r['matched_deployment_batches'] for r in rows),
       direct_top1_disagreements=sum(r['direct_candidate_disagreements'] for r in rows),notes='7 predictions per input including the shared starting model',
       max_abs_candidate_dot_difference=max(r['max_abs_candidate_dot_difference'] for r in rows))
    write_json(OUTPUT/'person_control_certificate.json',status);print(status,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--wait',action='store_true');p.add_argument('--full',action='store_true');args=p.parse_args()
    source=MODEL/('complete.json' if args.full else 'person_gate.json')
    if args.wait:
        while not source.is_file():time.sleep(30)
    if not source.is_file():raise SystemExit(3)
    gate()
    if args.full:dataset()
