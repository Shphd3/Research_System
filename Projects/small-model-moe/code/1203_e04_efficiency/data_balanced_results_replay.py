"""Recount four-actor generalization, closure-level paired differences and training exposures."""
from collections import defaultdict
import argparse
import csv
import time
import numpy as np
from data_control_sources import RUN,OUTPUT,read_json,write_rows,write_json
from data_generate import digest
from data_panel import load_panel
from data_run_controls import MARKS, SEEDS, QWEN, Audit, qwen_train_audit, qwen_scored, schedule

DATA=RUN/'data_qwen_balanced_people'
OLD=RUN/'results/qwen'
CLEAN=RUN/'results/qwen_balanced_people'
CONTRASTS=(('oracle','shared'),('oracle','readout'),('oracle','random_oracle'),('gate','shared'),('gate','random_gate'),('gate','oracle'))


def scores(root,refit,s,t,v,d):
    file=(root/f'confirm_{s}'/f'step_{t:03}'/f'test_d{d}_{v}.npz') if refit else (root/f'seed_{s}'/f'{v}_{d}_{t:03}.npz')
    p=load_panel('test',v,d,root=DATA);n=len(p['row_id'])
    with np.load(file) as z:
        for k in ('row_id','family_id','frequency','answer_ids'):
            assert np.array_equal(z[k],p[k]),(file,k)
        if 'world_id' in z:
            for k in ('world_id','closure_id','query_actor'):assert np.array_equal(z[k],p[k])
        names=tuple(a for a in QWEN if a+'__pred4' in z or a in z)
        raw=np.stack([z[a+'__pred4'] if a+'__pred4' in z else z[a] for a in names])
    g=p['answer_ids'];ord=np.lexsort((p['query_actor'],p['world_id'])).reshape(-1,4)
    assert ord.shape==(1024,4) and np.all(p['world_id'][ord]==p['world_id'][ord[:,0],None]) and np.all(p['query_actor'][ord]==np.arange(4))
    assert np.all(np.diff(np.sort(g[ord],1),axis=1)>0) and np.all(np.diff(np.sort(p['u_ids'][ord],1),axis=1)>0)
    return names,raw[:,ord],g[ord],(p['family_id'][ord[:,0]],p['frequency'][ord[:,0]],p['closure_id'][ord[:,0]])


def limits(points):
    # points[seed, family, closure]; rows inside each physical closure stay together.
    ns,nf,nw=points.shape;rng=np.random.default_rng(12031203);reps=1000
    seeds=rng.integers(0,ns,(reps,ns));families=rng.integers(0,nf,(reps,nf))
    grouped=np.zeros((ns,reps),float)
    for f in range(nf):
        for j in range(nf):
            keep=np.flatnonzero(families[:,j]==f)
            if len(keep):
                worlds=rng.integers(0,nw,(len(keep),nw));grouped[:,keep]+=points[:,f,worlds].mean(-1)/nf
    selected=grouped[seeds,np.arange(reps)[:,None]].mean(-1)
    return np.quantile(selected,[.025,.975])


def state_counts(root,refit):
    detailed=[];contrasts=[]
    for t in MARKS:
        for d in ((0,128,256) if t==600 else (0,)):
            all_seeds=defaultdict(list)
            for s in SEEDS:
                labels,o,g,attrs=scores(root,refit,s,t,'orig',d);nms,k,kg,attrs2=scores(root,refit,s,t,'key_edit',d)
                assert nms==labels and all(np.array_equal(a,b) for a,b in zip(attrs,attrs2))
                family,frequency,closure=attrs;hit=o==g;both=hit&(k==kg)
                stats={'critical_pair_fraction':both.mean(-1),'all_four_people_original':hit.all(-1),
                    'all_four_people_both_versions':both.all(-1),'always_same_code':np.max(o,-1)==np.min(o,-1)}
                for fr in (1,3,8,16):
                    for f in range(4):
                        ix=np.flatnonzero((family==f)&(frequency==fr));cid=closure[ix]
                        assert len(ix)==64 and len(set(cid))==16
                        wi=ix[np.argsort(cid,kind='stable')].reshape(-1,4)
                        assert np.all(closure[wi]==closure[wi[:,0],None])
                        for a,name in enumerate(labels):
                            detailed.append(dict(seed=s,step=t,added=d,frequency=fr,family=f,arm=name,
                                visible_worlds=len(ix),independent_closures=len(wi),questions=4*len(ix),
                                correct_orig=int(hit[a,ix].sum()),correct_both=int(both[a,ix].sum()),
                                all_four_orig=int(hit[a,ix].all(1).sum()),all_four_both=int(both[a,ix].all(1).sum())))
                            for metric,val in stats.items():all_seeds[fr,metric,name,f].append(val[a,wi].mean(1))
            for fr in (1,3,8,16):
                for a,b in CONTRASTS:
                    for met in stats:
                        values=np.stack([np.asarray(all_seeds[fr,met,a,f])-all_seeds[fr,met,b,f] for f in range(4)],1)
                        ci=limits(values)
                        contrasts.append(dict(step=t,distance=d,frequency=fr,metric=met,left=a,control=b,
                            difference=float(values.mean()),low95=float(ci[0]),high95=float(ci[1]),independent_closures=64))
    target=root/'balanced_closure_paired_ci.csv'
    if target.is_file():
        with target.open() as f:other=list(csv.DictReader(f))
        lookup={(int(z['step']),int(z['distance']),int(z['frequency']),z['metric'],z['left'],z['control']):z for z in other}
        for z in contrasts:
            r=lookup[tuple(z[k] for k in ('step','distance','frequency','metric','left','control'))]
            assert np.allclose([z[k] for k in ('difference','low95','high95')],[float(r[k]) for k in ('difference','low95','high95')],atol=2e-6)
    write_rows(OUTPUT/'four_person_world_rows.csv',detailed);write_rows(OUTPUT/'four_person_paired_ci.csv',contrasts)
    return len(detailed),len(contrasts)


def training_controls(root):
    a=Audit();tr=load_panel('train',root=DATA);tab=[]
    for s in SEEDS:
        base=root/f'fit_{s}';qwen_train_audit(a,s,base);qwen_scored(a,s,root/f'confirm_{s}')
        with np.load(base/'data_order.npz') as o:seq=o['entity']
        for t in MARKS:
            ix=seq[:32*t];rare=ix[tr['frequency'][ix]==1]
            tab.append(dict(seed=s,step=t,total_exposures=len(ix),rare_exposures=len(rare),
                unique_rare_queries=len(np.unique(rare)),unique_rare_visible_states=len(np.unique(tr['world_id'][rare])),unique_rare_physical_closures=len(np.unique(tr['closure_id'][rare]))))
    assert all(x['passed'] for x in a.rows)
    write_rows(OUTPUT/'four_person_training_exposures.csv',tab);write_rows(OUTPUT/'four_person_training_and_fp32_controls.csv',a.rows)
    write_rows(OUTPUT/'four_person_confirmed_fp32.csv',a.floating)
    return dict(technical_assertions=len(a.rows),fp32_projection_comparisons=sum(r['scored_items'] for r in a.floating),
        fp32_top1_changes=sum(r['differing_top1'] for r in a.floating))


def main(wait):
    gate=OLD/'person_audit/person_gate.json'
    if wait:
        while not gate.is_file():time.sleep(30)
    refit=read_json(gate)['requires_clean_replication'];root=CLEAN if refit else OLD/'balanced_transfer'
    if refit:
        paths=[root/f'confirm_{s}/result.json' for s in SEEDS]+[root/'balanced_closure_paired_ci.csv']
    else:paths=[root/f'seed_{s}/complete.json' for s in SEEDS]
    if wait:
        while any(not f.is_file() for f in paths):time.sleep(45)
    assert all(f.is_file() for f in paths)
    n,m=state_counts(root,refit)
    run=training_controls(root) if refit else {}
    cert=dict(branch='newly trained four-person readers' if refit else 'held-out four-person transfer from three-person weights',
        gate_sha=digest(gate),data_manifest_sha=digest(DATA/'data_manifest.json'),physical_closures=256,visible_states=1024,questions=4096,
        model_family_rows=n,matched_closure_level_comparisons=m,each_interval_replicates=1000,**run)
    write_json(OUTPUT/'four_person_control_certificate.json',cert);print(cert,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('--wait',action='store_true');args=cli.parse_args();main(args.wait)
