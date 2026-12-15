"""Independently reconstruct train costs, routing controls and scored answers on CPU."""
import argparse
from collections import Counter
import csv
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np

from data_control_sources import DATA, OUTPUT, RUN, read_json, write_json, write_rows
from data_audit import sha_file
from data_panel import E03, VARIANTS, filename


SEEDS=(17,29,43)
MICRO=('G1','G1plain','G2','G3','G4','G5gate','G6oracle','G6gate')
DONOR={'G6oracle':'G4','G6gate':'G5gate'}
DONOR.update({k+'bind':v+'bind' for k,v in tuple(DONOR.items())})
QWEN=('course','shared','readout','oracle','gate','random_oracle','random_gate')
MARKS=(0,20,40,80,120,160,240,320,400,600)
FIELDS=('row_id','family_id','frequency','labels','answer_ids','choices','u_ids','lengths','combo_id','evidence_pos')


@lru_cache(40)
def metadata(path):
    with np.load(path,allow_pickle=False) as f:
        return {k:f[k] for k in FIELDS if k in f}


def records(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def schedule(seed,n,steps,batch):
    rng=np.random.default_rng(seed)
    draws=steps*batch
    return np.concatenate([rng.permutation(n) for _ in range((draws+n-1)//n)])[:draws].reshape(steps,batch)


def digest_array(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def counts(route):
    return np.stack([(route==j).sum(-1) for j in range(4)],axis=-1)


def entropy(load):
    p=load/load.sum();p=p[p>0]
    return float(-(p*np.log2(p)).sum())


def hard_replay(prob,bias,route):
    rank=prob+bias;route=np.asarray(route)
    if np.any((route<0)|(route>3)) or np.any(~np.isfinite(rank)):
        return False,int(route.size),0
    best=rank.max(-1);ties=np.sum((rank==best[...,None]).sum(-1)>1)
    selected=np.take_along_axis(rank,route[...,None],axis=-1)[...,0]
    # The GPU topk tie convention need not be NumPy's lowest-index argmax.
    fail=np.count_nonzero(selected!=best)
    return bool(fail==0),int(fail),int(ties)


class Audit:
    def __init__(self):
        self.rows=[];self.floating=[];self.dose=[];self.gates=[];self.cases=[];self.heldout=[];self.courses=[];self.loads=[]

    def test(self,track,seed,arm,name,ok,n,detail=''):
        self.rows.append(dict(track=track,seed=seed,arm=arm,check=name,passed=bool(ok),units=int(n),detail=str(detail)))

    def fp(self,track,seed,arm,view,n,err,dis,scores):
        second=np.partition(scores,-2,axis=1)[:,-2];margin=scores.max(1)-second
        wide=dis&(margin>2*err)
        self.test(track,seed,arm,view+' FP32 direct disagreements confined to margins within computation error',
                  np.isfinite(scores).all() and np.isfinite(err).all() and (err>=0).all() and not wide.any(),n)
        self.floating.append(dict(track=track,seed=seed,arm=arm,view=view,scored_items=n,
                                  differing_top1=int(np.count_nonzero(dis)),max_abs_logit_difference=float(np.max(err)),
                                  max_affected_margin=float(margin[dis].max()) if dis.any() else 0.,
                                  wide_margin_disagreements=int(wide.sum())))


def check_modes(a,track,seed,arm,path):
    with np.load(path) as w:
        att=w['train_route'];ev=w['eval_route'];reverse=w['reverse_route'] if 'reverse_route' in w else w['reverse_eval_route']
        p=w['train_prob'];p2=w['eval_prob'];p3=w['reverse_prob'] if 'reverse_prob' in w else w['reverse_eval_prob']
        exact,bad,ties=hard_replay(p,w['bias'],att)
        a.test(track,seed,arm,path.parent.name+'/'+path.stem+': same inputs train/eval and reversed batch',
               exact and np.array_equal(att,ev) and np.array_equal(att,reverse) and np.allclose(p,p2,rtol=1e-4,atol=1e-6) and np.allclose(p,p3,rtol=1e-4,atol=1e-6),
               att.size,f'P+b mismatches {bad}; exact score ties {ties}; largest probability change {max(abs(p-p2).max(),abs(p-p3).max()):.8g}')


def deterministic_priority(rows,seed,scope):
    """Independent replay of the public row hash. Supports both 1-D panels and batch matrices."""
    salt=int.from_bytes(hashlib.sha256(f'{seed}/{scope}'.encode()).digest()[:8],'little')
    raw=np.asarray(rows,dtype=np.uint64)+np.uint64(salt)
    raw=(raw^(raw>>30))*np.uint64(0xbf58476d1ce4e5b9)
    raw=(raw^(raw>>27))*np.uint64(0x94d049bb133111eb)
    return np.argsort(raw^(raw>>31),axis=-1,kind='stable')


def matched_order(observed,donor,rows,seed,scope):
    idx=deterministic_priority(rows,seed,scope)
    return np.array_equal(np.take_along_axis(observed,idx,axis=-1),np.sort(donor,axis=-1))


def course_audit(a,seed,d):
    cfg=read_json(d/'config.json');done=read_json(d/'result.json')
    hist_file=d/'calibration.json'
    scaled=not hist_file.exists()
    hist=read_json(d/'candidate_development.json' if scaled else hist_file)
    version=Path(done.get('data_root',cfg.get('data_root',DATA)));cal=metadata(version/'val.npz');high=np.arange(1024)[cal['frequency'][:1024]==1]
    with np.load(version/'val_key_edit.npz') as x:keygold=x['answer_ids'][:1024]
    best_ok=None
    for st in hist:
        s=st['step'];tag=st.get('id',str(s))
        path=d/(tag+'_calibration.npz') if scaled else d/f'cal_step_{s}.npz'
        if scaled and not path.exists():
            # Out-of-band candidates have summary-only values and never enter the shortlist.
            assert st['wiki_delta'] is None and not .2<=st['rare_both']<=.45
            continue
        with np.load(path) as x:
            auto='orig_orig_gold' in x
            row,fam,og,kg=('orig_row','orig_family','orig_orig_gold','key_orig_gold') if auto else ('row','family','orig_gold','key_gold')
            same=all(np.array_equal(left,right) for left,right in [(x[row],high),(x[fam],cal['family_id'][high]),(x[og],cal['answer_ids'][high]),(x[kg],keygold[high])])
            if auto:same &= np.array_equal(x['key_row'],high) and np.array_equal(x['key_family'],cal['family_id'][high])
            y=(x['orig_pred4']==x[og])&(x['key_pred4']==x[kg]);assert len(y)==256
            # All original and counterfactual input rows and labels must be aligned.
            a.test('qwen',seed,d.name,f'calibration {tag} source alignment and exact joint counts',same and np.isclose(y.mean(),st['rare_both']) and st.get('rare_training_exposures',0)==0,y.size)
            wpath=d/(tag+'_wiki_dev.npz') if scaled else d/f'wiki_dev_full_{s}.npz'
            if wpath.exists():
                with np.load(wpath) as w:
                    delta=float((w['nll'].astype(float)-w['native']).mean())
                    a.test('qwen',seed,d.name,f'full-development Wiki {tag} recomputed',w['nll'].shape==w['native'].shape==(288,192) and np.isclose(delta,st['wiki_delta'],atol=1e-7),w['nll'].size)
            eligible=(.2<=y.mean()<=.45 and st['wiki_delta']<=.05)
            if eligible:best_ok=s
            a.courses.append(dict(seed=seed,condition=d.name,step=s,candidate=tag,window='calibration',n=256,paired_correct=int(y.sum()),paired_accuracy=float(y.mean()),wiki_delta=st['wiki_delta'],eligible=bool(eligible)))
    for verify in done['verification']:
        source=verify['split'];p=d/(source+'_chosen.npz')
        archive='val' if source=='validation' else source
        m=metadata(version/(archive+'.npz'));sel=np.arange(len(m['frequency']));sel=sel[(sel>=1024)&(m['frequency']==1)] if archive=='val' else sel[m['frequency']==1]
        with np.load(p) as x,np.load(version/(archive+'_key_edit.npz')) as k:
            row,og,kg=('orig_row','orig_orig_gold','key_orig_gold') if 'orig_orig_gold' in x else ('row','orig_gold','key_gold')
            check=np.array_equal(x[row],m['row_id'][sel]) and np.array_equal(x[og],m['answer_ids'][sel]) and np.array_equal(x[kg],k['answer_ids'][sel]);y=(x['orig_pred4']==x[og])&(x['key_pred4']==x[kg])
            a.test('qwen',seed,d.name,source+' independent check reproduced',check and np.isclose(y.mean(),verify['confirmed']),len(y))
            a.courses.append(dict(seed=seed,condition=d.name,step=verify['cal_step'],candidate=verify.get('id',str(verify['cal_step'])),window=source,n=len(y),paired_correct=int(y.sum()),paired_accuracy=float(y.mean()),wiki_delta='',eligible=bool(.20<=y.mean()<=.45)))
    if done['gate']:
        a.test('qwen',seed,d.name,'passed both independent validation and development cost gates',best_ok is not None and .20<=done['verification'][-1]['confirmed']<=.45 and done['selected']['wiki_delta']<=.05,1)


def micro_train_audit(a,seed,arm,base):
    d=base/f'{arm}_{seed}';cfg=read_json(d/'config.json');done=read_json(d/'complete.json')
    t=metadata(E03/'train.npz');train=schedule(seed,len(t['labels']),cfg['steps'],cfg['batch']);n=train.size
    bind=arm.endswith('bind')
    if not bind:a.test('micro',seed,arm,'full shuffled input order and example count',digest_array(train)==cfg['order_sha256'] and n==done['examples'],n)
    a.test('micro',seed,arm,'effective parameter counts',cfg['capacity']['active']==17628448 and cfg.get('full_vocabulary',151936)==151936,n)
    man=read_json(RUN/'data_micro'/'manifest.json');extra=len(man['bridge'])+1+len(man['answer_marker'])
    lengths={};binding_slots={}
    for level in (('minimal','full','short','medium') if bind else ('full','short','medium')):
        for edit in ('orig','key_edit'):
            file=RUN/'data_micro_bind'/f'minimal_{edit}.npz' if level=='minimal' else RUN/'data_micro'/f'train_{level}_{edit}.npz'
            with np.load(file) as v:
                lengths[level,edit]=v['lengths']
                if bind:binding_slots[level,edit]=(v['bindings'][:,:,0]>=0).sum(1)
    updates=records(d/'updates.csv');status=True;total=0;raw=0;seen=set();balances=[];extra_targets=0
    for i,r in enumerate(updates):
        step=i+1;ix=train[i];lv=r['stage'];key=(bind or r['fallback']=='1')&(np.random.default_rng(seed+step*10007).permutation(len(ix))<len(ix)//2)
        row_len=np.where(key,lengths[lv,'key_edit'][ix],lengths[lv,'orig'][ix])
        toks=int(row_len.sum()+extra*len(ix));total+=toks
        rare=ix[t['frequency'][ix]==1];raw+=len(rare);seen.update(rare.tolist())
        status &= tuple(map(int,[r['step'],r['inputs_update'],r['inputs'],r['rare'],r['unique_rare'],r['targets']]))==(step,toks,total,raw,len(seen),2*step*len(ix))
        if 'load0' in r:balances.append([int(r[f'load{k}']) for k in range(4)])
        if bind:
            slots=int(np.where(key,binding_slots[lv,'key_edit'][ix],binding_slots[lv,'orig'][ix]).sum()) if step<1850 else 0
            ext=4*slots+6*len(ix) if slots else 0;extra_targets+=ext
            status &= int(r['memory_slots'])==slots and int(r['extra_labels_update'])==ext and int(r['cumulative_extra_labels'])==extra_targets
        if step%50==0:a.dose.append(dict(track='micro',seed=seed,arm=arm,step=step,rare_draws=raw,unique_rare=len(seen),
                                         repeated_rare=raw-len(seen),entity_prefixes=total,wiki_prefixes=0,entity_targets=2*step*len(ix),wiki_targets=0))
    if bind:
        check=done['test_high'];target=(done['inputs'],check['rare'],check['unique_rare']);status &= extra_targets==done['additional_label_count']
    else:target=(done['input_tokens'],done['rare'],done['unique_rare'])
    a.test('micro',seed,arm,'actual curriculum prefix lengths, unpadded costs, extra supervision and rare/repeat ledger',status and len(updates)==cfg['steps'] and (total,raw,len(seen))==target,len(updates))
    rt_path=d/'train_routes.npz'
    if rt_path.exists():
        with np.load(rt_path) as rt:routes=rt['route']
    else:
        if arm!='G2bind' or seed!=17:raise FileNotFoundError(rt_path)
        # The initial G2 pilot preceded instrumentation. G2 has only a shared path.
        return
    a.test('micro',seed,arm,'per-optimizer-step realized 4-way counts',np.array_equal(counts(routes),balances),len(routes))
    if arm in ('G3','G4','G3bind','G4bind'):a.test('micro',seed,arm,'actual oracle routing matches true training family',np.array_equal(routes,t['family_id'][train]),n)
    if arm in DONOR:
        with np.load(base/f'{DONOR[arm]}_{seed}'/'train_routes.npz') as donor:
            a.test('micro',seed,arm,'four integer counts equal donor on every optimization batch',np.array_equal(counts(routes),counts(donor['route'])),len(routes))
            a.test('micro',seed,arm,'exact individual random choices regenerated from seeded row priorities',matched_order(routes,donor['route'],train,seed,'train'),n)
    if arm in ('G5gate','G5gatebind'):
        with np.load(d/'gate_policy.npz') as g:
            prior=g['pre_bias'];ok,bad,ties=hard_replay(g['prob'],prior[:,None],routes)
            a.test('micro',seed,arm,'all training decisions replayed CPU from P+b',ok and np.array_equal(routes,g['route']) and np.array_equal(train,g['row_ids']),n,f'ties {ties}; mismatches {bad}')
            updated=prior[:-1]+np.float32(.001)*np.sign(cfg['batch']/4-counts(routes[:-1])).astype(np.float32)
            a.test('micro',seed,arm,'next training bias follows A0 sign rule on every 32-question batch',np.array_equal(updated,prior[1:]),len(updated))
        for p in sorted((d/'monitor').glob('gate_replay_*.npz')):check_modes(a,'micro',seed,arm,p)


def micro_scored(a,seed,arm,base,source=E03,track='micro'):
    d=base/f'{arm}_{seed}'
    c=metadata(E03/'train.npz');choices16=np.concatenate([c['choices'][np.flatnonzero(c['family_id']==f)[0]] for f in range(4)])
    for offset in (0,128,256):
        for edit in VARIANTS:
            suffix=f'{edit}_{offset}';t=metadata(source/filename('test',edit,offset));n=len(t['labels']);ii=np.arange(n)
            with np.load(d/'predictions'/f'{suffix}.npz') as p:
                four=p['scores16'].reshape(n,4,4)[ii,t['family_id']];g=t['labels'];pr=p['pred'];rg=p['route']
                a.test(track,seed,arm,suffix+' row gold and score reconstruction',np.array_equal(p['row_id'],ii) and np.array_equal(p['choices'],t['choices']) and np.array_equal(p['gold'],g) and np.array_equal(p['u_gold'],t['u_ids']) and np.array_equal(four,p['scores_four']) and np.array_equal(four.argmax(-1),pr) and np.array_equal(p['scores16'].argmax(-1),p['pred16']),n)
                vp=p['vocab_pred'];mask=np.isin(vp,choices16)
                best_within=p['scores16'].max(-1)[mask];chosen=np.argmax(vp[mask,None]==choices16,axis=-1)
                a.test(track,seed,arm,suffix+' 151936-way prediction consistent with 16-way scores when measurable',np.all((vp>=0)&(vp<151936)) and np.array_equal(p['scores16'][mask,chosen],best_within),mask.sum())
                a.fp(track,seed,arm,suffix,n,p['direct_maxerr'],p['direct_pred']!=pr,four)
                a.test(track,seed,arm,suffix+' same causal routing in original and extended second-pass prefix',np.all(~p['route_prefix_mismatch']),n,f"mismatches {int(p['route_prefix_mismatch'].sum())}")
                if arm in ('G3','G4','G3bind','G4bind'):a.test(track,seed,arm,suffix+' oracle evaluation route',np.array_equal(rg,t['family_id']),n)
                if arm in DONOR:
                    with np.load(base/f'{DONOR[arm]}_{seed}'/'predictions'/f'{suffix}.npz') as b:
                        donor=b['route'];batches=[slice(k,min(k+96,n)) for k in range(0,n,96)]
                        matched=sum(np.array_equal(counts(rg[ix]),counts(donor[ix])) for ix in batches)
                        a.loads.append(dict(track=track,seed=seed,arm=arm,view=suffix,size=n,batch_size=96,forward_batches=len(batches),equal_load_batches=matched,matched_scope='each forward batch' if track=='micro_blind' else 'whole view'))
                        a.test(track,seed,arm,suffix+' donor control heldout population matches',np.array_equal(counts(rg),counts(donor)),n)
                        if track=='micro_blind':
                            a.test(track,seed,arm,suffix+' independently regenerate each random assignment in every inference batch',matched==len(batches) and all(matched_order(rg[ix],donor[ix],ii[ix],seed,'fresh_blind_test') for ix in batches),n)
                        else:a.test(track,seed,arm,suffix+' independently regenerate every random assignment on original full cohort',matched_order(rg,donor,ii,seed,'test'),n)


def blind_seal(a):
    folder=RUN/'results/micro_blind';path=folder/'weights_seal.json'
    if not path.is_file():return None
    seal=read_json(path);manifest=RUN/'data_micro_blind/data_manifest.json';expected=read_json(manifest)['file_sha256']
    a.test('micro_blind',0,'all','frozen panel and raw text SHA256',sha_file(manifest)==seal['manifest_sha256']=='d723abbd763ec5c70f80d370bc928a235eac54cf4291fee921367e3ba65ec0ce' and sha_file(manifest.parent/'test.jsonl')==seal['case_source_sha256']==expected['test.jsonl'],4096)
    for name,sha in seal['input_sha256'].items():
        a.test('micro_blind',0,'all',f'frozen view {name}',sha==expected[name]==sha_file(manifest.parent/name),4096)
    for file,sha in seal['scoring_sha256'].items():
        a.test('micro_blind',0,'all',f'frozen evaluation program {Path(file).name}',sha_file(Path(file))==sha,1)
    expected_weights={f'{name}_{seed}' for seed in SEEDS for name in MICRO if name!='G1plain'}
    a.test('micro_blind',0,'all','21 strong-binding 2000-step checkpoints sealed before blind evaluation',set(seal['weights'])==expected_weights and len(seal['input_sha256'])==15,21)
    for name,record in seal['weights'].items():
        arm,seed=name.rsplit('_',1);w=Path(record['path']);d=w.parent
        if not w.is_file():raise FileNotFoundError(w)
        m=read_json(d/'complete.json')
        same=(m['steps']==2000 and m['checkpoint']==record['sha256']==sha_file(w) and sha_file(d/'complete.json')==record['completion_sha256'] and
              sha_file(d/'config.json')==record['config_sha256'] and sha_file(d/'updates.csv')==record['updates_sha256'])
        a.test('micro_blind',int(seed),arm,'untouched trained weight and corresponding training receipts',same,1)
    return sha_file(path)


def qwen_train_audit(a,seed,d,live=False):
    cfg=read_json(d/'config.json');steps=cfg['step'];bs=cfg['batch'];rw=cfg['replay'];version=Path(cfg.get('data_root',DATA));t=metadata(version/'train.npz')
    train=schedule(seed+91800,len(t['labels']),steps,bs);docs=schedule(seed+41209,4608,steps,rw)
    places=np.random.default_rng(seed+95211).integers(63,255,rw*steps).reshape(steps,rw)
    with np.load(d/'data_order.npz') as o:
        a.test('qwen',seed,'all','complete identical training order, Wiki rows and targets',np.array_equal(o['entity'],train.ravel()) and np.array_equal(o['language'],docs.ravel()) and np.array_equal(o['language_prediction_position'],places.ravel()) and digest_array(train)==cfg['order_sha'],train.size)
    a.test('qwen',seed,'all','matched active adapter scalars',set(cfg['active'].values())=={155692},len(cfg['active']))
    timeline=read_json(d/'timeline.json')
    with np.load(d/'training_routes.npz') as tr:
        if live:
            steps=min(len(tr['step']),timeline[-1]['step'])
            train=train[:steps];docs=docs[:steps];places=places[:steps];timeline=[r for r in timeline if r['step']<=steps]
        a.test('qwen',seed,'all','every actual train/Wiki row ID matches schedule',np.array_equal(tr['row_id'],train) and np.array_equal(tr['wiki_row'],docs) and np.array_equal(tr['step'],np.arange(1,steps+1)),train.size)
        a.test('qwen',seed,'oracle','entity route equals true family',np.array_equal(tr['oracle'][:,:bs],t['family_id'][train]),train.size)
        a.test('qwen',seed,'oracle','Wiki oracle uses deployment proxy',np.array_equal(tr['oracle'][:,bs:],tr['gate'][:,bs:]),docs.size)
        for arm in ('gate','oracle'):
            for name,sl in [('entity',slice(0,bs)),('Wiki',slice(bs,None))]:
                x=tr[arm][:,sl];y=tr['random_'+arm][:,sl]
                a.test('qwen',seed,'random_'+arm,name+' counts match every optimization batch',np.array_equal(counts(x),counts(y)),len(x),f'{x.size} assignments')
            donor=tr[arm];observed=tr['random_'+arm]
            for idx in range(steps):
                rng=np.random.default_rng(seed+77317*(idx+1));order=np.r_[rng.permutation(bs),bs+rng.permutation(rw)]
                if not np.array_equal(donor[idx,order],observed[idx]):break
            else:idx=steps
            a.test('qwen',seed,'random_'+arm,'independent replay of actual entity and Wiki random choices per step',idx==steps,donor.size)
        ok,bad,ties=hard_replay(tr['gate_prob'],tr['gate_bias_before'][:,None],tr['gate'])
        a.test('qwen',seed,'gate','all training routes reproduced CPU from P+b',ok,tr['gate'].size,f'ties {ties}; mismatches {bad}')
        by_step={r['step']:r for r in timeline};bias0=tr['gate_bias_before'];rr=tr['gate'];rate=None;aligned=True
        for ix in range(steps):
            if ix in by_step:
                r=by_step[ix];rate=np.float32(r['rate_next'])
                aligned &= np.array_equal(bias0[ix],np.array(r['bias'],np.float32))
            after=bias0[ix]+rate*np.sign((bs+rw)/4-counts(rr[ix])).astype(np.float32)
            if ix+1 in by_step:observed=np.array(by_step[ix+1]['bias_before_feedback'],np.float32)
            elif ix+1<steps:observed=bias0[ix+1]
            else:continue
            aligned &= np.array_equal(observed,after)
        a.test('qwen',seed,'gate','pre-calibration bias for each next batch matches A0 from all 44 actual assignments',aligned,steps)
    evt_count=Counter();timing=True
    prefix=np.cumsum(t['lengths'][train].sum(1));lang=np.cumsum((places+1).sum(1));rare=np.cumsum((t['frequency'][train]==1).sum(1))
    seen=set();uq=[]
    for row in train:
        seen.update(row[t['frequency'][row]==1]);uq.append(len(seen))
    expected={s:(int(rare[s-1]),uq[s-1],int(prefix[s-1]),int(lang[s-1]),s*bs,s*rw) if s else (0,)*6 for s in range(steps+1)}
    keys=('rare_exposures','unique_rare','entity_input_tokens','replay_input_tokens','entity_targets','replay_targets')
    with (d/'events.jsonl').open() as f:
        for line in f:
            if not line.endswith('}\n') and live:continue
            r=json.loads(line);step=r['step']
            if step>steps and live:continue
            evt_count[step,r['arm']]+=1;timing &= tuple(r[k] for k in keys)==expected[step]
    a.test('qwen',seed,'all','all six arms same actual unpadded token and rare/repeat costs at all steps',timing and all(evt_count[s,name]==1 for s in range(1,steps+1) for name in QWEN[1:]),len(evt_count))
    for r in timeline:
        s=r['step'];raw,un,pre,wi,et,wt=expected[s]
        a.test('qwen',seed,'all',f'step {s} cumulative training ledger',tuple(r[k] for k in keys)==expected[s],s*bs)
        a.dose.append(dict(track='qwen',seed=seed,arm='all',step=s,rare_draws=raw,unique_rare=un,repeated_rare=raw-un,entity_prefixes=pre,wiki_prefixes=wi,entity_targets=et,wiki_targets=wt))
        check_modes(a,'qwen',seed,'gate',d/f'step_{s:03}'/'route_witness.npz')


def qwen_scored(a,seed,d):
    q=d.parent;fit=q/f'fit_{seed}';version=Path(read_json(fit/'config.json').get('data_root',DATA))
    code=np.asarray(read_json(version/'vocab.json')['codebook_ids']);lookup=np.full(code.max()+1,-1);lookup[code]=np.arange(16)
    roster=read_json(version/'case_selection.json')['cases'];cases=[r['row_id'] for r in roster]
    seal=read_json(q/'selection.json');sealed=seal['seeds'][str(seed)]
    for s in MARKS:
        fold=d/f'step_{s:03}';bias=np.asarray(read_json(fit/f'step_{s:03}'/'metrics.json')['bias'],np.float32)
        sha=sha_file(fit/f'step_{s:03}'/'adapters.pt')
        a.test('qwen',seed,'all',f'step {s} sealed before evaluation',sha==sealed['checkpoints'][str(s)],1)
        with np.load(fold/'wiki_test.npz') as w:
            assert w['frozen_native'].shape==(72,192)
            a.test('qwen',seed,'all',f'step {s} Wiki dimensions, nine domains, causal target positions',np.array_equal(w['row'],np.arange(72)) and np.array_equal(w['position'],np.arange(63,255)) and np.array_equal(np.bincount(w['domain']),np.repeat(8,9)) and all(w[x].shape==(72,192) and np.isfinite(w[x]).all() for x in QWEN),13824)
            for j,key in enumerate(('random_oracle','random_gate')):
                cyc=np.random.default_rng(32911+seed+101*j).permutation(72);perm=np.empty(72,int);perm[cyc]=np.roll(cyc,1);r=w[key+'_route']
                a.test('qwen',seed,key,f'step {s} Wiki separate-document route with identical four counts at every position',np.all(perm!=np.arange(72)) and np.array_equal(w['gate_route'][perm],r) and np.array_equal(counts(w['gate_route'].T),counts(r.T)),13824)
            wiki_values={name:float(np.mean(w[name].astype(float)-w['frozen_native'])) for name in QWEN}
        held={}
        for path in sorted(fold.glob('test_d*.npz')):
            distance_name,edit=path.stem.split('_',2)[1:];dist=int(distance_name[1:]);t=metadata(version/filename('test',edit,dist));n=len(t['labels']);ii=np.arange(n)
            view=f'{s}_{edit}_{dist}';gold=t['answer_ids'];family=t['family_id'];freq=t['frequency']
            with np.load(path) as p:
                a.test('qwen',seed,'all',view+' source rows/targets/spans',all(np.array_equal(p[k],t[k]) for k in FIELDS),n)
                ok,bad,ties=hard_replay(p['gate__probs'],bias,p['gate__route'])
                a.test('qwen',seed,'gate',view+' deployment routes reproduced CPU from P+b',ok,n,f'ties {ties}; mismatches {bad}')
                for arm in ('oracle','gate'):
                    x=p[arm+'__route'];y=p['random_'+arm+'__route'];correct=True
                    for x0 in range(0,n,24):
                        xx=x[x0:x0+24];yy=y[x0:x0+24]
                        perm=np.random.default_rng(206700+seed+x0).permutation(len(xx))
                        correct &= np.array_equal(xx[perm],yy)
                    a.test('qwen',seed,'random_'+arm,view+' every assignment and four counts exact in each deployed batch',correct,(n+23)//24)
                for arm in QWEN:
                    prefix=arm+'__';sc=p[prefix+'scores16'];four=np.take_along_axis(sc,lookup[t['choices']],1)
                    pred=p[prefix+'pred4'];p16=p[prefix+'pred16'];v=p[prefix+'pred_vocab'];pw=np.exp(four-four.max(1,keepdims=True));pw/=pw.sum(1,keepdims=True)
                    mask=np.isin(v,code);selected=sc[mask,lookup[v[mask]]];unrestricted=(v>=0)&(v<151936)
                    check=np.array_equal(pred,t['choices'][ii,four.argmax(1)]) and np.array_equal(p16,code[sc.argmax(1)]) and np.allclose(pw[ii,t['labels']],p[prefix+'p4'],rtol=1e-4,atol=1e-6) and np.array_equal(selected,sc.max(1)[mask]) and unrestricted.all()
                    a.test('qwen',seed,arm,view+' full vocabulary, sixteen and four scores agree on eligible items',check,n)
                    a.fp('qwen',seed,arm,view,n,p[prefix+'fp32_max_abs'],p[prefix+'fp32_check_diff'],four)
                    if dist==0 and edit in ('orig','key_edit'):held[arm,edit]=(pred==gold)
                    if dist==0 and s in (0,600):
                        for i in cases:a.cases.append(dict(seed=seed,step=s,arm=arm,row_id=i,family=int(family[i]),view=edit,gold=int(gold[i]),prediction=int(pred[i]),gold_probability_4=float(p[prefix+'p4'][i]),gold_probability_unrestricted=float(p[prefix+'p_vocab'][i]),route=int(p[prefix+'route'][i])))
                if edit=='orig' and dist==0:
                    routes=p['gate__route'];tab=counts(routes);h=entropy(tab)
                    a.gates.append(dict(seed=seed,step=s,rows=n,load0=int(tab[0]),load1=int(tab[1]),load2=int(tab[2]),load3=int(tab[3]),entropy_bits=h,over_entropy_gate=h>1.5,deploy_wiki_delta=wiki_values['gate'],within_wiki_budget=wiki_values['gate']<=.05))
        for arm in QWEN:
            joint=held[arm,'orig']&held[arm,'key_edit']
            for f in range(4):
                sel=(family==f)&(freq==1)
                a.heldout.append(dict(seed=seed,step=s,arm=arm,family=f,rare_dossiers=int(sel.sum()),key_pair_correct=int(joint[sel].sum()),wiki_delta=wiki_values[arm]))


def main():
    cli=argparse.ArgumentParser();cli.add_argument('--final',action='store_true');cli.add_argument('--live',action='store_true');cli.add_argument('--track',choices=('both','micro','qwen'),default='both');args=cli.parse_args()
    out=OUTPUT;out.mkdir(exist_ok=True,parents=True);a=Audit();pending=[]
    seal=blind_seal(a) if args.track in ('both','micro') else None
    for seed in SEEDS:
        if args.track in ('micro','both'):
            for sub,arms in [('micro',MICRO),('micro_pilot',tuple(k+'bind' for k in MICRO if k!='G1plain'))]:
                base=RUN/'results'/sub
                for arm in arms:
                    if not (base/f'{arm}_{seed}'/'complete.json').exists():pending.append(f'{sub}/{arm}_{seed}');continue
                    micro_train_audit(a,seed,arm,base);micro_scored(a,seed,arm,base)
            blind=RUN/'results/micro_blind'
            for arm in (m for m in MICRO if m!='G1plain'):
                fn=blind/f'{arm}_{seed}'/'complete.json'
                if not seal or not fn.is_file():pending.append(f'micro_blind/{arm}_{seed}');continue
                receipt=read_json(fn)
                a.test('micro_blind',seed,arm,'final scoring receipt refers to complete joint seal',receipt['whole_grid_seal']==seal and receipt['n']==4096 and receipt['views']==15 and receipt['formal_updates']==0,4096)
                micro_scored(a,seed,arm,blind,source=RUN/'data_micro_blind',track='micro_blind')
        if args.track in ('qwen','both'):
            base=RUN/'results'/'qwen';fit=base/f'fit_{seed}';confirm=base/f'confirm_{seed}'
            for base_course in sorted(base.glob(f'course*_{seed}')):
                if (base_course/'result.json').exists():course_audit(a,seed,base_course)
            if (fit/'result.json').exists():qwen_train_audit(a,seed,fit)
            else:
                pending.append(f'qwen/fit_{seed}')
                if args.live and (fit/'training_routes.npz').is_file():qwen_train_audit(a,seed,fit,True)
            if (confirm/'result.json').exists():qwen_scored(a,seed,confirm)
            else:pending.append(f'qwen/confirm_{seed}')
    bad=[r for r in a.rows if not r['passed']]
    prefix='' if args.track=='both' else args.track+'_'
    for name,table in [('row_checks',a.rows),('fp32_checks',a.floating),('dose_replay',a.dose),('seed_gate_budgets',a.gates),('selected_case_scores',a.cases),('threshold_rows',a.heldout),('course_gate_replay',a.courses),('heldout_routing_loads',a.loads)]:
        write_rows(out/(prefix+name+'.csv'),table)
    write_json(out/(prefix+'control_status.json'),dict(checks=len(a.rows),failures=bad,pending=pending,fp32_rows=len(a.floating),
        scored_fp32_answers=sum(x['scored_items'] for x in a.floating),fp32_top1_differences=sum(x['differing_top1'] for x in a.floating)))
    print(f'checks {len(a.rows)}, failures {len(bad)}, pending {len(pending)}, FP32 batches {len(a.floating)}',flush=True)
    if args.track=='both':
        lines=['# 独立训练与数据核验',f'从逐题评分、逐步路由和原始档案重新计算了 {len(a.rows):,} 项检查。通过 {len(a.rows)-len(bad):,} 项，发现 {len(bad)} 项不一致。',
               f"最终完整词表与同一隐藏向量直接候选点积共比较 {sum(x['scored_items'] for x in a.floating):,} 次，最高候选改变 {sum(x['differing_top1'] for x in a.floating):,} 次。",
               '每个已完成的路由组均可在逐项表中查到实测的核验项目。训练批中逐步重算四叶负载及每题的随机路由，Qwen 的合成题与通用回放各自配对。微型原确认题按整份题单匹配，新增盲评按实际前向批匹配。逐题 ID 可重建稀有曝光总数和唯一档案数，各步实际词元成本排除了填充。',
               'Wikipedia 三对划分的题名、完整窗口和所有连续 32 词元重合数均为 0。全篇文章映射对旧打包确认窗口缺失，文题核对使用九个完整确认文本的每一个非空行作为候选标题。',
               f'当前等待终态证据 {len(pending)} 个运行或确认步骤。',
               '[逐项核验](row_checks.csv) · [逐视图 FP32 比较](fp32_checks.csv) · [稀有及词元成本](dose_replay.csv) · [语料隔离](wiki_isolation.csv) · [逐课程点双对门槛](course_gate_replay.csv)']
        if a.loads:lines.append('[逐视图随机路由及匹配的前向批次数](heldout_routing_loads.csv)')
        (out/'independent_controls_cn.md').write_text('\n\n'.join(lines)+'\n')
    if bad or (args.final and pending):raise SystemExit(2)


if __name__=='__main__':main()
