"""Independent enumeration of all diagnostic outcome intervals and obsolete-owner choices."""
from collections import defaultdict
import argparse
import csv
import time
import numpy as np
from data_control_sources import read_json,write_json,write_rows,OUTPUT
from data_person_score_replay import ARMS,SEEDS,SPLITS,MARKS,MODEL,path
from data_person_panel import VARIANTS

PAIRS=(('query_changed','orig','query_edit'),('irrelevant_query_alias','query_ctrl_orig','query_ctrl_edit'),
       ('original_key','orig','key_edit'),('changed_query_key','query_edit','query_key_edit'),
       ('exact_location_irrelevant','matched_ctrl_orig','matched_ctrl_edit'),
       ('noise_wrong_retention','orig','noise_wrong'),('noise_equal_retention','orig','noise_equal'),
       ('noise_rotated_retention','orig','noise_rotated'),('noise_wrong_key','noise_wrong','noise_wrong_key'),
       ('noise_equal_key','noise_equal','noise_equal_key'),('noise_rotated_key','noise_rotated','noise_rotated_key'))


def weights(family,frequency,world):
    rng=np.random.default_rng(12030229);reps=1000
    seeds=rng.integers(0,3,(reps,3));families=rng.integers(0,4,(reps,4))
    rows=np.zeros((reps,len(family)))
    for f in range(4):
        for fr in (1,3,8,16):
            ix=np.flatnonzero((family==f)&(frequency==fr));inds=ix[np.argsort(world[ix])]
            assert len(inds)==len(np.unique(world[inds]))==64
            for slot in range(4):
                keep=np.flatnonzero(families[:,slot]==f);sel=rng.integers(0,64,(len(keep),64))
                counts=np.zeros((len(keep),64),np.int32)
                np.add.at(counts,(np.arange(len(keep))[:,None],sel),1)
                rows[np.ix_(keep,inds)]+=counts/(16*64)
    sw=np.stack([(seeds==s).sum(1) for s in range(3)],axis=1)/3
    q=(sw[:,:,None]*rows[:,None,:]).reshape(reps,-1).astype(np.float32);assert np.allclose(q.sum(1),1)
    return q


def run():
    with (MODEL/'person_paired_intervals.csv').open() as f:
        reference={(r['split'],int(r['step']),int(r['distance']),r['arm'],r['comparison']):r for r in csv.DictReader(f)}
    out=[];owner=[];bw={};largest=0.
    for split in SPLITS:
        for step in MARKS:
            for distance in (0,128,256):
                by={}
                for v in VARIANTS:
                    raw=[]
                    for s in SEEDS:
                        with np.load(path(s,split,step,v,distance)) as z:
                            g=z['answer_ids'];f=z['family_id'];q=z['frequency'];w=z['world_id'] if 'world_id' in z else z['row_id']
                            groups=tuple(a for a in ARMS)
                            all_p=np.stack([z[a+'__pred4'] for a in groups]);raw.append(all_p==g)
                            if v in ('query_edit','noise_wrong') and step==600 and distance==0:
                                previous=z['actor_old'] if v=='query_edit' else z['actor_high']
                                target=z['actor_answer_ids'][np.arange(len(g)),previous.clip(min=0)]
                                eligible=(previous>=0)&(target!=g);assert np.array_equal(z['actor_query'].shape,(1024,))
                                for i,arm in enumerate(groups):
                                    owner.append(dict(partition=split,step=step,variant=v,seed=s,arm=arm,
                                        eligible=int(eligible.sum()),chose_old_or_irrelevant_top=int(((all_p[i]==target)&eligible).sum())))
                    by[v]=np.stack(raw)
                if split not in bw:bw[split]=weights(f,q,w)
                inp=[];pending=[]
                for name,left,right in PAIRS:
                    for i,arm in enumerate(ARMS):
                        orig=by[left][:,i];new=by[right][:,i];assert orig.shape==new.shape==(3,1024)
                        drop=orig.astype(np.int8)-new
                        inp.extend((drop.reshape(-1),(orig&new).reshape(-1)))
                        pending.append(dict(partition=split,step=step,distance=distance,comparison=name,arm=arm,
                            original_correct=int(orig.sum()),changed_correct=int(new.sum()),both_correct=int((orig&new).sum()),predictions=orig.size))
                matrix=np.asarray(inp,np.float32);means=matrix.astype(float).mean(1)
                ci=np.quantile(bw[split]@matrix.T,[.025,.975],axis=0)
                for i,row in enumerate(pending):
                    j=2*i;ref=reference[split,step,distance,row['arm'],row['comparison']]
                    measured=np.array([means[j],ci[0,j],ci[1,j],means[j+1],ci[0,j+1],ci[1,j+1]])
                    wanted=np.array([float(ref[k]) for k in ('paired_drop','low95','high95','both','both_low95','both_high95')])
                    largest=max(largest,float(abs(measured-wanted).max()));assert np.allclose(measured,wanted,atol=2e-6),(row,wanted,measured)
                    row.update(dict(zip(('drop','lo95','hi95','both','both_lo95','both_hi95'),measured)));out.append(row)
    assert len(out)==len(reference)
    write_rows(OUTPUT/'person_all_outcomes_recount.csv',out);write_rows(OUTPUT/'person_obsolete_owner_votes.csv',owner)
    cert=dict(recomputed_estimands=len(out),paired_intervals=2*len(out),repetitions=1000,maximum_absolute_disagreement=largest,
        raw_pairings='three paired seeds, four task families, independent worlds resampled within each family and shell',
        independent_confirmation_worlds=1024,each_seed_level_record=1024,obsolete_owner_counts=len(owner))
    write_json(OUTPUT/'person_all_outcomes_certificate.json',cert);print(cert,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--wait',action='store_true');args=p.parse_args()
    ready=MODEL/'complete.json'
    if args.wait:
        while not ready.is_file():time.sleep(45)
    if not ready.is_file():raise SystemExit(3)
    run()
