"""Predeclared paired risk gate and owner/noise diagnostics, from frozen per-item scores."""
import csv
from functools import lru_cache
import numpy as np
from qwen_common import SEEDS,digest,dump,immutable_json,jread
from qwen_person_audit import ARMS_ALL,MARKS,OUTPUT,sources


PAIRS={'query_changed':('orig','query_edit'),'irrelevant_query_alias':('query_ctrl_orig','query_ctrl_edit'),
    'original_key':('orig','key_edit'),'changed_query_key':('query_edit','query_key_edit'),
    'exact_location_irrelevant':('matched_ctrl_orig','matched_ctrl_edit'),
    'noise_wrong_retention':('orig','noise_wrong'),'noise_equal_retention':('orig','noise_equal'),
    'noise_rotated_retention':('orig','noise_rotated'),'noise_wrong_key':('noise_wrong','noise_wrong_key'),
    'noise_equal_key':('noise_equal','noise_equal_key'),'noise_rotated_key':('noise_rotated','noise_rotated_key')}


def file(seed,split,step,view,d):
    return OUTPUT/f'seed_{seed}'/split/f'step_{step:03}'/f'{view}_d{d}.npz'


def write(path,items):
    if not items:return
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=items[0]);w.writeheader();w.writerows(items)


@lru_cache(maxsize=850)
def decisions(seed,split,step,view,d):
    with np.load(file(seed,split,step,view,d)) as z:
        rid=z['row_id'];fam=z['family_id'];freq=z['frequency']
        # Each member of the diagnostic panel is a new, independent world.
        worlds=z['world_id'] if 'world_id' in z else rid
        return rid,fam,freq,worlds,{a:z[a+'__pred4']==z['answer_ids'] for a in ARMS_ALL}


def matrix(split,step,arm,base,alternative,d):
    olds=[];news=[];ids=None
    for seed in SEEDS:
        rid,fam,freq,world,a=decisions(seed,split,step,base,d)
        tid,ff,kk,ww,b=decisions(seed,split,step,alternative,d)
        if not (np.array_equal(rid,tid) and np.array_equal(fam,ff) and np.array_equal(freq,kk) and np.array_equal(world,ww)):
            raise ValueError('Unpaired audit worlds, families or shells')
        if ids is not None and not np.array_equal(rid,ids):raise ValueError('Seed-level pairing changed')
        ids=rid;olds.append(a[arm]);news.append(b[arm])
    return np.stack(olds),np.stack(news),fam,freq,world


@lru_cache(maxsize=3)
def bootstrap_design(families,shells,worlds,random_families=True):
    fam=np.asarray(families);freq=np.asarray(shells);world=np.asarray(worlds)
    rng=np.random.default_rng(12030229);reps=1000;nseed=len(SEEDS);n=len(fam)
    sb=rng.integers(0,nseed,(reps,nseed));seed_weights=np.eye(nseed)[sb].mean(1)
    fb=rng.integers(0,4,(reps,4)) if random_families else np.tile(np.arange(4),(reps,1))
    dw=np.zeros((reps,n),np.float64);point=np.zeros(n)
    for family in range(4):
        for shell in (1,3,8,16):
            rows=np.flatnonzero((fam==family)&(freq==shell))
            clusters,inverse,counts=np.unique(world[rows],return_inverse=True,return_counts=True)
            nw=len(clusters)
            if not nw:raise ValueError('Empty family by shell stratum')
            point[rows]=1/(16*nw*counts[inverse])
            for occurrence in range(4):
                selected=np.flatnonzero(fb[:,occurrence]==family)
                if not len(selected):continue
                indices=rng.integers(0,nw,(len(selected),nw));draw=np.zeros((len(selected),nw),float)
                np.add.at(draw,(np.arange(len(selected))[:,None],indices),1.)
                dw[np.ix_(selected,rows)]+=draw[:,inverse]/(16*nw*counts[inverse])
    dw=(dw[:,None,:]*seed_weights[:,:,None]).reshape(reps,-1)
    if not np.allclose(dw.sum(1),1) or not np.isclose(point.sum(),1):raise ValueError('Bootstrap weights do not sum to one')
    return np.tile(point/nseed,nseed),dw.astype(np.float32)


def boot_many(mats,family,freq,world,fixed=False):
    p,w=bootstrap_design(tuple(family.tolist()),tuple(freq.tolist()),tuple(world.tolist()),not fixed)
    data=np.asarray(mats,np.float32).reshape(len(mats),-1)
    return data@p,np.quantile(w@data.T,[.025,.975],axis=0)


def boot(old,new,family,freq,world,fixed=False):
    d,ci=boot_many([old.astype(np.float32)-new],family,freq,world,fixed)
    return float(d[0]),ci[:,0]


def gate():
    cases={}
    for kind in ('query_edit','noise_wrong'):
        a,b,fam,fr,w=matrix('calibration',600,'shared','orig',kind,0);d,ci=boot(a,b,fam,fr,w);_,fixed=boot(a,b,fam,fr,w,True)
        cases[kind]=dict(orig_correct=int(a.sum()),modified_correct=int(b.sum()),trials=int(a.size),
            orig_accuracy=float(a.mean()),modified_accuracy=float(b.mean()),paired_drop=float(d),low95=float(ci[0]),high95=float(ci[1]),fixed_four_family_low95=float(fixed[0]),fixed_four_family_high95=float(fixed[1]),
            by_seed=[dict(seed=s,orig=int(x.sum()),modified=int(y.sum()),both=int((x&y).sum()),n=len(x)) for s,x,y in zip(SEEDS,a,b)],
            crossed=bool(d>=.10-1.e-12 and ci[0]>0))
    info=dict(stage='calibration only, 1024 independent worlds, equal families; shared Q/O step600, distance0',
        rule='orig minus query_edit OR orig minus noise_wrong >=10pp with paired 95% lower bound >0; resample three paired seed IDs and four family IDs; within each sampled family and each of its four shells resample whole independent worlds paired across models and views; 1000 draws; fixed-family CI is sensitivity only',
        frozen_sha=digest(OUTPUT/'frozen.json'),comparisons=cases,requires_clean_replication=any(x['crossed'] for x in cases.values()))
    immutable_json(OUTPUT/'person_gate.json',info);return info


def details():
    records=[];facts=[];hops=[]
    for s in SEEDS:
        for split in ('calibration','confirmation'):
            for step in MARKS:
                for d in (0,128,256):
                    views={}
                    for v in sources():
                        with np.load(file(s,split,step,v,d)) as z:
                            names=['row_id','frequency','family_id','answer_ids','actor_answer_ids','actor_u_ids','actor_query','actor_old','actor_high',
                                'actor_dossier_high','actor_noise_count','actor_dossier_count','u_ids']
                            metrics=('pred4','p4','p_vocab','actor_p4','actor_p_vocab','predicts_actor','u_pred4','u_pred_vocab','u_p4_gold')
                            names += [a+'__'+k for a in ARMS_ALL for k in metrics]
                            views[v]={k:z[k] for k in names if k in z}
                    for kind,(ref,edit) in PAIRS.items():
                        one,two=views[ref],views[edit]
                        assert np.array_equal(one['row_id'],two['row_id'])
                        owners=two['actor_answer_ids'];n=len(owners);ar=np.arange(n);old=two['actor_old'];new=two['actor_query'];prior=owners[ar,old]
                        different=prior!=two['answer_ids'];f=two['family_id'];fr=two['frequency']
                        highs={'noise':two['actor_high'],'dossier':two['actor_dossier_high']}
                        for a in ARMS_ALL:
                            x=one[a+'__pred4']==one['answer_ids'];y=two[a+'__pred4']==two['answer_ids'];hit_old=two[a+'__pred4']==prior
                            for fam in range(4):
                                for freq in (0,1,3,8,16):
                                    mask=f==fam
                                    if freq:mask=mask&(fr==freq)
                                    cut=int(mask.sum())
                                    if not cut:continue
                                    changed=mask&different;was_right=changed&x
                                    row=dict(seed=s,split=split,step=step,arm=a,distance=d,comparison=kind,family=fam,frequency=freq,n=cut,
                                        ref_correct=int(x[mask].sum()),edited_correct=int(y[mask].sum()),both=int((x&y&mask).sum()),
                                        old_is_distinct=int(changed.sum()),chose_old_distinct=int((hit_old&changed).sum()),
                                        original_correct_and_old_distinct=int(was_right.sum()),chose_old_after_original_correct=int((hit_old&was_right).sum()),
                                        p4_ref_gold_sum=float(one[a+'__p4'][mask].sum(dtype=np.float64)),p4_edited_gold_sum=float(two[a+'__p4'][mask].sum(dtype=np.float64)),
                                        p4_edited_old_owner_sum=float(two[a+'__actor_p4'][ar,old][mask].sum(dtype=np.float64)),
                                        p_vocab_edited_old_owner_sum=float(two[a+'__actor_p_vocab'][ar,old][mask].sum(dtype=np.float64)))
                                    for tag,idx in highs.items():
                                        decoy=(idx>=0)&(idx!=new)&(owners[ar,idx.clip(min=0)]!=two['answer_ids'])&mask
                                        hit=(two[a+'__pred4']==owners[ar,idx.clip(min=0)])&decoy
                                        row[tag+'_distinct_high_n']=int(decoy.sum());row[tag+'_chose_distinct_high']=int(hit.sum())
                                        row[tag+'_p4_distinct_high_sum']=float(two[a+'__actor_p4'][ar,idx.clip(min=0)][decoy].sum(dtype=np.float64))
                                    records.append(row)
                                    if a+'__u_pred_vocab' in two and kind in ('query_changed','irrelevant_query_alias','noise_wrong_retention','noise_equal_retention','noise_rotated_retention'):
                                        original=one[a+'__u_pred_vocab']==one['u_ids'];correct=two[a+'__u_pred_vocab']==two['u_ids']
                                        prior_u=two['actor_u_ids'][ar,old];changed_u=mask&(prior_u!=two['u_ids'])
                                        hops.append(dict(seed=s,split=split,step=step,arm=a,distance=d,comparison=kind,family=fam,frequency=freq,n=cut,
                                            original_full_vocab=int((original&mask).sum()),edited_full_vocab=int((correct&mask).sum()),both_full_vocab=int((original&correct&mask).sum()),
                                            gold_u_changes=int(changed_u.sum()),predicted_old_u=int(((two[a+'__u_pred_vocab']==prior_u)&changed_u).sum())))
    write(OUTPUT/'person_family_counts.csv',records);write(OUTPUT/'first_hop_direct.csv',hops)


def aggregate():
    gate_info=gate();details();rows=[]
    for split in ('calibration','confirmation'):
        for step in MARKS:
            for d in (0,128,256):
                metadata=[];mats=[]
                for a in ARMS_ALL:
                    for name,(v,w) in PAIRS.items():
                        old,new,fam,freq,world=matrix(split,step,a,v,w,d)
                        mats.extend((old.astype(np.float32)-new,old&new))
                        metadata.append(dict(split=split,step=step,distance=d,arm=a,comparison=name,worlds=len(np.unique(world)),
                                             before=float(old.mean()),after=float(new.mean())))
                value,ci=boot_many(mats,fam,freq,world)
                for i,row in enumerate(metadata):
                    k=2*i;rows.append(dict(**row,paired_drop=value[k],low95=ci[0,k],high95=ci[1,k],
                        both=value[k+1],both_low95=ci[0,k+1],both_high95=ci[1,k+1]))
    write(OUTPUT/'person_paired_intervals.csv',rows)
    dump(OUTPUT/'complete.json',dict(frozen_sha=digest(OUTPUT/'frozen.json'),gate_sha=digest(OUTPUT/'person_gate.json'),
            requires_clean_replication=gate_info['requires_clean_replication'],estimates=len(rows)))
