"""Compare equal-size natural corpora in a paired crossover. No domain input to the model."""
import json
import shutil
import sys
import numpy as np
from real_results import previous, verify, dump
from util import ROOT, HERE, sha, save, seal


def shared_start(shared,fit,seed,case):
    from paired_width import is_control
    arm=fit['model']['arm']
    layout=is_control(arm)
    def same(key,value):
        assert shared.setdefault((seed,key),value)==value,(seed,case,arm,key)
    same(('stream',case),fit['stream_sha256'])
    same(('trunk',layout),fit['trunk_sha256'])
    check=fit['width_check']
    assert check['reallocated']==layout
    for k in ('ordinary_sha256','parallel_width'):same(k,check[k])
    if 'aligned_' in arm:
        same('expert_overlap',check['additional_sha256'])
        same(('expert',layout),fit['expert_sha256'])
    for k in ('router_start_sha256','expert_sha256','head_sha256'):
        if k in fit:same((arm,k),fit[k])


def weights(assignments):
    """One normalized contrast per domain. Rows are training cells, columns are eval domains."""
    freq=np.asarray([row['frequencies'] for row in assignments])
    assert freq.shape==(9,9)
    assert [row['case'] for row in assignments]==list(range(9))
    assert np.array_equal(np.sort(freq,axis=0),np.tile(
        np.array([0,0,256,256,256,1024,1024,4096,4096])[:,None],(1,9)))
    by_parent=freq.reshape(9,3,3).sum(-1)
    missing=by_parent==256
    assert (missing.sum(1)==1).all() and (by_parent[~missing]==5376).all()
    assert np.array_equal(missing.argmax(1),np.arange(9)%3)
    tail=freq==256
    assert (tail.reshape(9,3,3).sum(-1)==1).all()
    assert np.all(tail.reshape(3,3,9)==tail.reshape(3,3,9)[:,0:1])
    controls=missing.repeat(3,axis=1)
    panel={'rare':tail,'with':tail&~controls,'without':tail&controls,
           'head':freq==4096,'medium':freq==1024,'absent':freq==0,'all':freq>=0}
    for k,w in panel.items():
        assert w.sum(0).min()>0 and np.ptp(w.sum(0))==0
        panel[k]=w/w.sum(0)
    panel['transfer']=panel['with']-panel['without']
    assert np.allclose(panel['transfer'].sum(0),0)
    return panel


def integrated(loss,w):
    """loss[seed,cell,bucket,topic,doc], values are sums over the same evaluation targets."""
    return np.einsum('scbdj,cd->sbdj',loss,w,optimize=True)


def resample(count,seed_count,reps=2000,seed=176192):
    """Reusable paired draws, resampling entire roots and docs within each of nine fixed topics."""
    rng=np.random.default_rng(seed)
    _,d,n=count.shape
    s=rng.multinomial(seed_count,np.full(seed_count,1./seed_count),size=reps)/seed_count
    doc=rng.multinomial(n,np.full(n,1./n),size=(d,reps))
    den=np.einsum('drn,bdn->bdr',doc,count)
    if (den<=0).any():raise ValueError('empty topic bucket')
    return s,doc,den


def summarize(z,n,boot):
    # Dimensions are seed, token bucket, domain, document. Weight each domain equally.
    w,u,den=boot
    assert z.shape[1:]==n.shape and z.shape[0]==w.shape[-1]
    by=z.sum(-1)/n.sum(-1)[None]
    # Multiplying by domain separately avoids a dense draws x roots x buckets x docs tensor.
    val=np.zeros((z.shape[1],len(w)))
    for d in range(z.shape[-2]):
        sample=(z[:,:,d]@u[d].T)/den[None,:,d,:]
        val+=np.einsum('sbr,rs->br',sample,w)
    return by,val/z.shape[-2]


def paired_stats(by,v,bucket):
    runs=by[:,bucket,:].mean(1)
    dom=by[:,bucket,:].mean(0)
    lo,hi=np.quantile(v[bucket],[.025,.975])
    return dict(mean=float(dom.mean()),lo=float(lo),hi=float(hi),
        seeds_lower=int((runs<0).sum()),domains_lower=int((dom<0).sum()),
        per_seed=json.dumps(runs.tolist()),per_domain=json.dumps(dom.tolist()))


def main(stage):
    root=ROOT/'remote'/stage
    src=root/'results'
    spec=json.load(open(root/'release'/(stage+'.json')))
    data=ROOT/spec['data']
    assert data.name==spec['eval_source']=='corpus_wikimix' and spec['rows']==76544
    assert (src/'DONE').exists()
    meta=verify(data)
    verify(src/'eval')
    verify(src/'train')
    out=ROOT/(stage+'_transfer')
    out.mkdir()
    for p in (HERE/'topic_results.py',root/'release'/(stage+'.json'),data/'assignments.json'):
        shutil.copy(p,out)
    save(out/'sources.json',{str(p):sha(p/'manifest.json') for p in (data,src/'train',src/'eval')})
    rows=np.load(data/'eval.npy')
    dom=np.load(data/'eval_index.npy')
    topics=meta['topics']
    assert len(topics)==9 and rows.shape==(2304,257)
    assert len(np.unique(dom['body']))==len(rows)
    assert np.array_equal(dom['domain'],np.repeat(np.arange(9),256))
    groups=np.load(data/'groups.npy')
    low=groups[rows[:,1:]]>=2
    new=~previous(rows,len(groups))
    buckets=['all','common','low','low_first']
    use=np.stack([low|~low,~low,low,low&new])
    count=use.sum(-1).reshape(len(buckets),9,-1)
    save(out/'counts.json',{b:dict(zip(topics,count[i].sum(1).tolist())) for i,b in enumerate(buckets)})
    panel=weights(json.load(open(data/'assignments.json')))
    roots=sorted({s//10 for s in spec['seeds']})
    assert sorted(spec['seeds'])==[10*s+c for s in roots for c in range(9)]
    arms=sum(spec['queues'],[])
    primary=spec['primary']
    draws=resample(count,len(roots))
    shared={}
    results={}
    records=[]
    for arm in arms:
        sums=np.empty((len(roots),9,*count.shape))
        for r,seed in enumerate(roots):
            for c in range(9):
                name=f's{seed*10+c}_{arm}'
                p=src/'train'/name
                e=src/'eval'/name
                config=json.load(open(p/'config.json'))
                fit=json.load(open(p/'metrics.json'))
                evals=json.load(open(e/'metrics.json'))
                assert config['trial_seed']==seed and config['wiki_case']==c
                assert config['dataset_sha256']==sha(data/'manifest.json')
                assert fit['model']['arm']==evals['arm']==arm
                assert fit['budget']==fit['checkpoint']['tokens']==76544*256
                assert evals['checkpoint_sha']==fit['checkpoint']['sha256']
                assert evals['next_distribution_shift']<1.e-5
                shared_start(shared,fit,seed,c)
                assert fit['seed']==seed*10+c and fit['updates']==2392
                assert fit['tensorboard']['last_token']==fit['budget']
                with np.load(e/'text.npz') as z:loss=z['raw_loss'].astype(float)
                assert loss.shape==rows[:,1:].shape and np.isfinite(loss).all()
                sums[r,c]=(use*loss[None]).sum(-1).reshape(count.shape)
                records.append(dict(arm=arm,seed=seed,cell=c,seconds=fit['train_seconds'],
                    params=fit['params'],overall=loss.mean(),nll_by_domain=json.dumps(loss.reshape(9,-1).mean(-1).tolist())))
        results[arm]={}
        for key,w in panel.items():
            results[arm][key]=summarize(integrated(sums,w),count,draws)
        print(arm,'complete',flush=True)
    assert len({shared[(seed,('stream',case))] for seed in roots for case in range(9)})==9*len(roots)
    assert len({shared[(seed,'ordinary_sha256')] for seed in roots})==len(roots)
    save(out/'paired.json',{str(k):v for k,v in shared.items()})
    dump(out/'cells.csv',records)
    scores=[]
    differences=[]
    for key in panel:
        for arm,m in results.items():
            z,v=m[key]
            for j,bucket in enumerate(buckets):
                row=dict(metric=bucket,condition=key,arm=arm)
                scores.append(dict(**row,**paired_stats(z,v,j)))
                for method in primary:
                    if arm==method:continue
                    x,y=results[method][key]
                    differences.append(dict(**row,method=method,**paired_stats(x-z,y-v,j)))
    dump(out/'scores.csv',scores)
    dump(out/'differences.csv',differences)
    seal(out,dict(stage=stage,seeds=roots,estimand='raw next token NLL nats, equal topic weights',
       direction='method minus arm; transfer = with minus without',
       uncertainty='2000 paired root x test documents within fixed topics',primary=primary))


if __name__=='__main__':main(sys.argv[1])

