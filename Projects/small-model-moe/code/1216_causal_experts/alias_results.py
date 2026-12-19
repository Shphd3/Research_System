"""Recount every multi-question pair and verify transplant predictions in the frozen record."""
import json
import sys
import shutil
import numpy as np
from util import ROOT,HERE,sha,save,seal
from real_results import verify,dump
from badge_deltas import delta_ci,sample_weights


def pairs(pred,answer,choose):
    assert np.array_equal(choose[::2],choose[1::2]) and choose.any()
    ok=(pred==answer).reshape(-1,2)
    return ok[choose[::2]].all(1)


def score(tag,arm,world,kind,split,bank,plan,train,review,epochs=1,actual_data=None):
    pfx=f's{2000+world}_{arm}'
    path=train/pfx
    entry=review/(pfx+'.json')
    info=json.load(open(entry))
    met=json.load(open(path/'metrics.json'))
    rec=dict(np.load(review/(pfx+'_pred.npz')))
    assert met['model']['arm']==info['arm']==arm
    assert info['params']==met['params'] and met['budget']==2293760*epochs
    assert met['updates']==1024*epochs and json.load(open(path/'config.json'))['epochs']==epochs
    assert info['seed']==met['seed']==2000+world
    assert info['condition']==kind and info['world']==world
    assert np.array_equal(bank[:,34],rec['answer'])
    assert np.array_equal(plan[:,0],rec['task'])
    assert np.all(rec['targets']==35)
    assert np.isclose(info['nll'],rec['loss'].sum()/rec['targets'].sum(),atol=1e-10,rtol=1e-10)
    assert np.allclose(rec['task'][::2],rec['task'][1::2])
    for i,label in enumerate(('regular','head','tail')):
        hit=pairs(rec['pred'],rec['answer'],plan[:,0]==i)
        assert len(hit)==[1024,512,1536][i]*(2 if split=='eval' else 1)
        assert hit.mean()==info[label]
        info[label+'_correct']=int(hit.sum())
        info[label+'_total']=len(hit)
    assert info['tail_hits']==info['tail_correct']
    info['pass_ordinary']=int(info['regular']>=.99)
    info['pass_head']=int(info['head']>=.95)
    info['pass_tail']=int(info['tail']>=.90)
    info['pass_primary']=int(info['regular']>=.99 and info['head']>=.95 and info['tail']>=.90 and
                             (kind!='nested' or info['specific']>=.80))
    tail=plan[:,0]==2
    info['gap']=info['head']-info['tail']
    if kind=='nested':
        truth=json.load(open((actual_data or ROOT/('corpus_alias_'+kind+str(world)))/'truth.json'))
        leaders=np.array(truth['groups'])[:,0]
        subset=rec['answer'].reshape(-1,16,2)
        ids=[truth['aliases'].index(v) for v in leaders]
        diff=subset[:,ids[0],:]!=subset[:,ids[1],:]
        assert np.array_equal(diff,subset[:,ids[2],:]!=subset[:,ids[3],:])
        assert np.array_equal(diff[:,0],diff[:,1])
        anomalies=diff[:,0].repeat(32)
        assert (anomalies&tail).sum()*4==tail.sum()
        for query,rows in [('head',plan[:,0]==1),('tail',tail)]:
            for group,mask in [('specific',anomalies),('shared',~anomalies)]:
                hits=pairs(rec['pred'],rec['answer'],mask&rows)
                label=(query+'_' if query=='head' else '')+group
                assert info.get(label,hits.mean())==hits.mean()
                info[label]=float(hits.mean())
                info[label+'_hits']=int(hits.sum())
                info[label+'_pairs']=len(hits)
        info['pass_nested']=int(info['pass_primary'] and info['head_specific']>=.90)
    if 'assignment' in info:
        intervention=dict(np.load(review/(pfx+'_q.npz')))
        assert np.array_equal(rec['pred'],intervention['replay'])
        assert np.array_equal(rec['pred'],intervention['raw'])
        truth=json.load(open((actual_data or ROOT/('corpus_alias_'+kind+str(world)))/'truth.json'))
        members=np.array(truth['groups'])
        words=bank[:,31].reshape(-1,16,2)
        assert np.all(words==words[:1,:,:1])
        alias=words[0,:,0]
        leader=(alias[None,:]==members[:,0:1]).argmax(1)
        assigned=(members[None]==bank[:,31,None,None]).any(-1)
        assert np.all(assigned.sum(1)==1)
        cls=assigned.argmax(1)
        rows=np.arange(len(bank))
        offsets=rows//32*32+rows%2
        parent=offsets+2*leader[cls]
        other=offsets+2*leader[cls^2]
        child=offsets+2*leader[cls^1]
        y=rec['answer']
        assert np.array_equal(y,y[parent])
        if kind=='nested':
            fl=tail&(y!=y[child])
            assert 4*fl.sum()==tail.sum()
            assert pairs(rec['pred'],y,fl).mean()==info['specific']
            assert pairs(intervention['sibling'],y[child],fl).mean()==info['swap_child']
            assert pairs(intervention['sibling'],y,tail&~fl).mean()==info['no_child']
            info['pass_nested_switch']=int(info['pass_nested'] and info['swap_child']>=.80 and info['no_child']>=.90)
        if kind=='single':
            assert np.array_equal(y[child],y)
            info['sibling_retained']=float(pairs(intervention['sibling'],y,tail).mean())
        for a,b,ref in [('own','same_answer',y),('opposite','move',y[other]),
                        ('opposite','change_orig',y),('flat','flat',y)]:
            assert pairs(intervention[a],ref,tail).mean()==info[b]
        q=intervention['q'].astype(np.float64)
        assert np.allclose(q.sum(1),1.,atol=2.e-5)
        distance=((q[:,None]-q[offsets[:,None]+2*leader])**2).sum(2)
        best=distance==distance.min(1,keepdims=True)
        assert np.isclose(info['assignment'],(best[rows,cls]/best.sum(1))[tail].mean(),atol=1.e-9)
        # Unsupervised dispersion after training. Signed coordinates are not probability masses.
        info['signed_fraction']=float((q[tail].min(1)<0.).mean())
        info['magnitude']=float(np.sqrt((q[tail]**2).sum(1)).mean())
        info['pass_q']=int(info['regular']>=.99 and info['assignment']>=.90 and info['same_answer']>=.90
                          and info['move']>=.90 and info['change_orig']<=.1)
    return info


def series(tag,kind,split):
    spec=HERE/'recipes'/(tag+'.json')
    cfg=json.load(open(spec))
    trials=cfg['worlds']
    assert kind in cfg['conditions'] and split in ('dev','eval')
    arms=sum(cfg['queues'],[])
    assert len(arms)==len(set(arms))
    evid={}
    rows=[]
    for w in trials:
        data=ROOT/('corpus_alias_'+cfg.get('data_variant',kind)+str(w))
        loc=tag+'_'+kind+str(w)
        train=ROOT/loc
        review=ROOT/(loc+'_'+split+'_alias')
        for p in [data,train,review]:
            check=verify(p)
            evid[p.name]=sha(p/'manifest.json')
        assert check['data']==evid[data.name] and check['training']==evid[loc]
        assert check['models']==len(arms)
        assert sha(train/spec.name)==sha(spec)
        table=np.load(data/(split+'.npy'))
        meta=np.load(data/(split+'_meta.npy'))
        for arm in arms:
            rows.append(score(tag,arm,w,kind,split,table,meta,train,review,cfg.get('epochs',1),data))
        print(tag,w,kind,split,len(arms),'verified',flush=True)
    scheme=sample_weights(len(trials)) if len(trials)==8 else None
    stats=[]
    diffs=[]
    def vals(arm,key):
        return np.asarray([r[key] for r in rows if r['arm']==arm and r.get(key) is not None])
    for i,arm in enumerate(arms):
        summary=dict(id=i,arm=arm,worlds=len(trials),params=next(r['params'] for r in rows if r['arm']==arm))
        for key in ('nll','regular','head','tail','tail_nll','gap','specific','shared','assignment',
                    'parent_assignment','same_answer','move','change_orig','swap_child','flat','magnitude',
                    'head_specific','head_shared','no_child','sibling_retained','dev_tail_1024',
                    'signed_fraction','null_pair','dev_tail_512','seconds'):
            values=vals(arm,key)
            if not len(values):continue
            assert len(values)==len(trials)
            summary[key]=float(values.mean())
            if key in ('tail','head','specific','regular'):
                summary[key+'_min']=float(values.min())
                summary[key+'_max']=float(values.max())
        for key in ('regular_correct','regular_total','head_correct','head_total','tail_correct','tail_total',
                    'pass_ordinary','pass_head','pass_tail','pass_primary','pass_q','pass_nested','pass_nested_switch',
                    'specific_hits','specific_pairs','shared_hits','shared_pairs','head_specific_hits','head_specific_pairs'):
            v=vals(arm,key)
            if len(v):summary[key]=int(v.sum())
        stats.append(summary)
        if not scheme:continue
        for j in range(i):
            row=dict(left=i,right=j)
            for key in ('tail','head','regular','specific','nll','tail_nll','gap','dev_tail_512','move'):
                l,r=vals(arm,key),vals(arms[j],key)
                if not len(l) or not len(r):continue
                diff=l-r
                lo,hi=delta_ci(diff,scheme)
                row[key]=float(diff.mean())
                row[key+'_lo']=float(lo)
                row[key+'_hi']=float(hi)
                row[key+'_positive']=int((diff>0).sum())
                row[key+'_negative']=int((diff<0).sum())
            diffs.append(row)
    out=ROOT/f'{tag}_{kind}_{split}_results'
    out.mkdir()
    for f in [HERE/'alias_results.py',HERE/'badge_deltas.py',spec]:shutil.copy(f,out)
    save(out/'evidence.json',evid)
    dump(out/'worlds.csv',rows)
    dump(out/'stats.csv',stats)
    if diffs:dump(out/'paired.csv',diffs)
    seal(out,dict(tag=tag,worlds=trials,condition=kind,split=split,epochs=cfg.get('epochs',1),
        scheme='paired percentile bootstrap over independent whole worlds' if scheme else (
            'descriptive DEV' if split=='dev' else 'descriptive EVAL, see cross16 for paired inference'),
        draws=len(trials)**8 if scheme else 0))


if __name__=='__main__':series(*sys.argv[1:])

