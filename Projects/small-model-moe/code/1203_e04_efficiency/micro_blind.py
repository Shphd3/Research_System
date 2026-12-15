"""Seal ALL 21 binding weights before any inference on fresh, unexamined E03-format dossiers."""
import os
for v in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[v]='1'
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import fcntl
import numpy as np
import pandas as pd
import torch
from micro_panel import ROOT,PREP,SEEDS,GROUPS,DONOR,E03
from micro_run import VIEWS
from micro_network import TwoHop
from micro_score import predict,summarize
from micro_train import digest,write_json,npz,tensor,loadmatched,append_csv
from data_generate import RE_FIRST,RE_SECOND
from data_panel import load_panel,filename,OPTIONS,load_text
from micro_results import compare,decode_piece,METRICS,COMP

OUTPUT=ROOT/'results/micro_blind'
BIND=ROOT/'results/micro_pilot'
BLIND=ROOT/'data_micro_blind'
CODE=Path(__file__).resolve().parent
FRESH_MANIFEST_SHA256='d723abbd763ec5c70f80d370bc928a235eac54cf4291fee921367e3ba65ec0ce'
PRESELECTED_ROWS=(12,6,35,4)
SCORE_BATCH=96


def commit_seal():
    OUTPUT.mkdir(parents=True,exist_ok=True)
    target=OUTPUT/'weights_seal.json'
    with (OUTPUT/'seal.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if target.exists():return
        weights={}
        for s in SEEDS:
            for arm in GROUPS:
                path=BIND/f'{arm}bind_{s}'
                final=path/'complete.json'
                if not final.is_file():raise RuntimeError(f'All 21 must be fixed before reading the blind dataset; missing {path}')
                m=json.loads(final.read_text())
                assert m['steps']==2000
                fp=digest(path/'model.pt');assert fp==m['checkpoint']
                weights[f'{arm}_{s}']=dict(path=str(path/'model.pt'),sha256=fp,config_sha256=digest(path/'config.json'),
                                           completion_sha256=digest(final),updates_sha256=digest(path/'updates.csv'))
        choices=(BLIND/'data_manifest.json',BLIND/'manifest.json')
        manifest=next((p for p in choices if p.is_file()),None)
        if manifest is None:raise FileNotFoundError('Frozen blind data manifest required')
        if digest(manifest)!=FRESH_MANIFEST_SHA256:raise ValueError('Manifest differs from original independent dataset receipt')
        # Pin all inputs using bytes only. There has been no evaluation on these dossiers.
        inputs={filename('test',v,d):digest(BLIND/filename('test',v,d)) for v in VIEWS for d in (0,128,256)}
        io=[Path(__file__),CODE/'micro_score.py',CODE/'micro_network.py',CODE/'micro_panel.py',CODE/'micro_run.py',CODE/'micro_results.py',CODE/'thresholds.py',E03/'micro_model.py',E03/'micro_train.py',E03/'data_panel.py',E03/'data_generate.py']
        data=dict(frozen_utc=datetime.now(timezone.utc).isoformat(),weights=weights,blind_manifest=str(manifest),manifest_sha256=digest(manifest),
          input_sha256=inputs,prefix_manifest_sha256=digest(PREP/'manifest.json'),case_source_sha256=digest(BLIND/'test.jsonl'),scoring_sha256={str(p):digest(p) for p in io},arms=list(GROUPS),seeds=list(SEEDS),dossier_count=4096,
          forward_batch=SCORE_BATCH,control='Random priorities are fixed by row and seed. Exact per-leaf per-96-row counts (including final partial batch) match the corresponding oracle/learned donor within each view.',conditions='All 21 final 2000-step weights frozen jointly. First u emitted by unrestricted full-vocabulary top1, y scored unrestricted/16/four; identical-FP32 choice dot-product audit; no optimization. Compare within-dossier original/key and corresponding strict unrelated pair.',
          sample_cases='Preserved data-team cases 12/6/35/4 plus first row of each family and each of frequency 16 and 1 in fixed order, deduplicated; predictions play no role',bootstrap='1000 paired seed and family resamples')
        write_json(target,data)
        print('sealed 21 weights and 15 unopened evaluation views',digest(target),flush=True)


def read_seal():
    f=OUTPUT/'weights_seal.json'
    if not f.is_file():raise RuntimeError('Whole-grid weights/inputs seal is required')
    doc=json.loads(f.read_text())
    for file,sha in doc['scoring_sha256'].items():
        if digest(file)!=sha:raise ValueError(f'Scoring source drift after sealing {file}')
    if digest(doc['blind_manifest'])!=doc['manifest_sha256'] or digest(PREP/'manifest.json')!=doc['prefix_manifest_sha256'] or digest(BLIND/'test.jsonl')!=doc['case_source_sha256']:raise ValueError('Blind manifest, generation prefix or source text changed')
    return doc


def cases(arm,seed,panel,records,data):
    examples=[]
    chosen=set(PRESELECTED_ROWS)
    chosen.update(int(np.flatnonzero((panel['family_id']==f)&(panel['frequency']==level))[0]) for f in range(4) for level in (16,1))
    for i in sorted(chosen):
        f=int(panel['family_id'][i]);level=int(panel['frequency'][i]);obj=data[i]
        for view,z in records.items():
            q=z['scores_four'][i].astype(float);q=np.exp(q-q.max());q/=q.sum()
            text=obj['versions'][view]['text']; sentences=text.splitlines()
            first=[line for line in sentences if (m:=RE_FIRST[f].fullmatch(line)) and (m['p'],m['x'])==(obj['person'],obj['u'])]
            second=[line for line in sentences if (m:=RE_SECOND[f].fullmatch(line)) and obj['u'] in (m['x'],m['y'])]
            assert len(first)==len(second)==1
            uid=int(z['u_pred'][i]); unrestricted=int(z['vocab_pred'][i])
            examples.append(dict(arm=arm,seed=seed,family=f,frequency=level,row_id=i,id=obj['id'],view=view,source_dossier=text,
                hop1=' | '.join(first),hop2=' | '.join(second),question=obj['question'],gold_u=obj['u'],generated_u_id=uid,
                generated_u=decode_piece(uid),u_correct=uid==z['u_gold'][i],gold_y=OPTIONS[f][z['gold'][i]],
                predicted_y=OPTIONS[f][z['pred'][i]],predicted_y_full_vocab=decode_piece(unrestricted),p_gold4=q[z['gold'][i]],
                p_gold_vocab=float(np.exp(z['gold_logprob'][i])),route=int(z['route'][i])))
    return examples


def score(seed):
    if not torch.cuda.is_available():raise RuntimeError('Use the assigned single H100')
    seal=read_seal();torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    dev=torch.device('cuda');meta=json.loads((PREP/'manifest.json').read_text());docs=load_text('test',root=BLIND)
    for name,want in seal['input_sha256'].items():
        if digest(BLIND/name)!=want:raise ValueError(name)
    for arm in GROUPS:
        out=OUTPUT/f'{arm}_{seed}';(out/'predictions').mkdir(parents=True,exist_ok=True)
        if (out/'complete.json').exists():
            if json.loads((out/'complete.json').read_text())['whole_grid_seal']!=digest(OUTPUT/'weights_seal.json'):raise ValueError('Results from different sealed panel')
            continue
        manifest=seal['weights'][f'{arm}_{seed}'];weights=Path(manifest['path']);assert digest(weights)==manifest['sha256']
        m=TwoHop(arm,seed);m.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True));m=m.to(dev).eval()
        allrows=[];readable=[];certificate=[]
        stage=json.loads((weights.parent/'complete.json').read_text());update=pd.read_csv(weights.parent/'updates.csv').iloc[-1]
        for dist in (0,128,256):
            views={};panel=None
            for v in VIEWS:
                panel=load_panel('test',v,dist,root=BLIND);ix=np.arange(len(panel['lengths']));assert len(ix)==4096 and np.array_equal(ix,panel['row_id'])
                yids=tensor(np.stack([panel['choices'][np.flatnonzero(panel['family_id']==j)[0]] for j in range(4)]).ravel(),dev)
                ov=None;tag=f'{v}_{dist}';matched_batches=0
                if arm in DONOR:
                    with np.load(OUTPUT/f'{DONOR[arm]}_{seed}'/'predictions'/f'{tag}.npz') as donor:
                        r=donor['route'];ov=np.empty(len(ix),np.int64)
                        for k in range(0,len(ix),SCORE_BATCH):
                            take=slice(k,k+SCORE_BATCH)
                            ov[take]=loadmatched(r[take],ix[take],seed,'fresh_blind_test')
                            assert np.array_equal(np.bincount(ov[take],minlength=4),np.bincount(r[take],minlength=4))
                            matched_batches+=1
                        assert np.array_equal(np.sort(ov),np.sort(r))
                with torch.inference_mode():
                    z=predict(m,panel,ix,meta,yids,dev,ov,gold_u=dist==0 and v in ('orig','key_edit'),bs=SCORE_BATCH)
                if ov is not None:assert np.array_equal(z['route'],ov)
                npz(out/'predictions'/f'{tag}.npz',**z);views[v]=z
                certificate.append(dict(view=v,distance=dist,n=len(ix),matched_forward_batches=matched_batches,batch_size=SCORE_BATCH,max_fp32_diff=float(z['direct_maxerr'].max()),
                    argmax_disagreements=int((z['pred']!=z['direct_pred']).sum()),u_deploy_reroute_disagreements=int(z['route_prefix_mismatch'].sum())))
            for typ,a,b in [('key','orig','key_edit'),('ordinary_irrel','orig','irrel_edit'),('exact_irrel','matched_ctrl_orig','matched_ctrl_edit')]:
                allrows.extend(summarize(views[a],views[b],2000,int(update.inputs),64000,int(update.rare),int(update.unique_rare),f'{typ}_{dist}'))
            if dist==0:readable=cases(arm,seed,panel,views,docs)
        pd.DataFrame(allrows).to_csv(out/'test_summary.csv',index=False);pd.DataFrame(readable).to_csv(out/'blind_cases.csv',index=False)
        pd.DataFrame(certificate).to_csv(out/'fp32_certificate.csv',index=False)
        write_json(out/'complete.json',dict(arm=arm,seed=seed,whole_grid_seal=digest(OUTPUT/'weights_seal.json'),weight_sha256=manifest['sha256'],
                   n=4096,views=15,formal_updates=0,device=torch.cuda.get_device_name(0),summary_sha256=digest(out/'test_summary.csv')))
        print('blind frozen evaluation',arm,seed,flush=True);del m;torch.cuda.empty_cache()


def aggregate():
    seal=read_seal();tables=[];caseset=[];cert=[];per=[]
    for arm in GROUPS:
        for seed in SEEDS:
            p=OUTPUT/f'{arm}_{seed}'
            if not (p/'complete.json').exists():raise RuntimeError(f'Blind grid incomplete {arm}/{seed}')
            meta=json.loads((p/'complete.json').read_text());assert meta['whole_grid_seal']==digest(OUTPUT/'weights_seal.json')
            df=pd.read_csv(p/'test_summary.csv').assign(arm=arm,seed=seed);tables.append(df)
            caseset.append(pd.read_csv(p/'blind_cases.csv'));cert.append(pd.read_csv(p/'fp32_certificate.csv').assign(arm=arm,seed=seed))
            high=df[(df.scope=='key_0')&(df.group=='high')&(df.family==-1)].iloc[0]
            rare=df[(df.scope=='key_0')&(df.group=='rare')&(df.family==-1)].iloc[0]
            per.append(dict(arm=arm,seed=seed,n=high.n,high_orig=high.orig,high_key_dual=high.dual,high_u=high.u,rare_key_dual=rare.dual,
                            gate=min(high.orig,high.dual)>=.8,full_vocab_dual=high.unrestricted_dual))
    d=pd.concat(tables);a=OUTPUT/'analysis';a.mkdir(exist_ok=True)
    d.to_csv(a/'test_by_family_seed.csv',index=False);pd.concat(caseset).to_csv(a/'blind_cases.csv',index=False)
    pd.concat(cert).to_csv(a/'fp32_certificate.csv',index=False);pd.DataFrame(per).to_csv(a/'gate_by_arm_seed.csv',index=False)
    ci=compare(d,['scope','group'],[(arm,None) for arm in GROUPS]+COMP,METRICS)
    ci.to_csv(a/'paired_endpoint.csv',index=False);print('fresh unseen dossiers complete',len(tables),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group(required=True);g.add_argument('--seal',action='store_true');g.add_argument('--score-seed',type=int,choices=SEEDS);g.add_argument('--aggregate',action='store_true');a=p.parse_args()
    if a.seal:commit_seal()
    elif a.aggregate:aggregate()
    else:score(a.score_seed)
