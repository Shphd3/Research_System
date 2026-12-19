"""Paired comparison over articles and nested training initializations. No fitted EVAL labels."""
from universal import *
import csv
from pair_response import PAIRS
from sae_fit import verify_events
from text_verify import masks
from accept_release import certificate
from natural_score import write
from engine import fingerprint,build
from torch import load
from topk_sae import TopKSAE

KEYS='constant token linear random sae reconstructed fine common additive nested shuffled cluster cluster_wrong within_token native oracle'.split()
BUCKETS='all common tail_first tail_seen'.split()
CONTRASTS=[('cluster','cluster_wrong'),('cluster','token'),('cluster','additive'),('cluster','native'),
    ('fine','token'),('common','token'),('additive','fine'),('additive','common'),('additive','token'),('additive','within_token'),
    ('nested','additive'),('nested','shuffled'),('nested','native'),('additive','native'),('token','native'),
    ('sae','random'),('sae','token'),('sae','linear'),('sae','native'),('linear','native'),('reconstructed','native'),
    ('oracle','native')]

def records(stage):
    root=ROOT/'remote'/stage
    spec=read(root/'release'/(stage+'.json'))
    run=root/'results'
    receipt=read(run/'manifest.json')
    check_files(run,receipt['files'])
    d=ROOT/'inputs/dclm'
    evalrows=np.load(d/'eval.npy')[:1024]
    known=masks(evalrows,np.load(d/'groups.npy'))
    counts=np.stack([known[b].sum(1) for b in BUCKETS])
    names=['ph_heads','ph_heads_gg']
    data=np.full((2,2,2,len(KEYS),len(BUCKETS),1024),np.nan)
    stats=[];rows=[];quality=[]
    for model in spec['models']:
        key=model['label']
        name=model['lm'];seed=model['root_seed']
        i=names.index(name)
        j=spec['worlds'].index(seed)
        eng=read(run/'engineering'/key/'check.json')
        assert eng['replay']['max_restore_delta']<1e-5
        p=run/'train'/key
        src=read(p/'source.json')
        assert src['model']==model and src['lm_sha']==read(p/'finish.json')['unchanged']
        assert src['lm_sha']==read(ROOT/model['root']/'metrics.json')['final']
        assert sha(ROOT/model['root']/'final.pt')==model['hashes']['final.pt']
        agree=read(p/'agreement.json')
        assert all(s['mae']<.001 for group in agree.values() for s in group.values())
        with np.load(p/'observed.npz') as a:
            np.testing.assert_array_equal(a['eval_token'],evalrows[:,:-1].ravel())
            np.testing.assert_array_equal(a['eval_target'],evalrows[:,1:].ravel())
            for b in BUCKETS:np.testing.assert_array_equal(a['eval_'+b],known[b].ravel())
            native=a['eval_native'];loss=a['eval_losses'];old=a['eval_original']
            assert loss.shape==(262144,6) and np.isfinite(loss).all()
            oracle=loss.argmin(1)
            idx=np.arange(len(native))
            assert np.abs(loss[idx,native]-old).mean()<.001
        with np.load(ROOT/model['root']/'tail_2048.npz') as a:
            diff=np.abs(a['loss'][:1024].ravel()-old)
            assert diff.mean()<.001
        quality.append(dict(model=name,seed=seed,dev_mae=agree['dev']['forced']['mae'],
                eval_mae=agree['eval']['forced']['mae'],original_mae=float(diff.mean()),original_max=float(diff.max())))
        for h,sub in enumerate(spec['dict_seeds']):
            leaf=p/f's{sub}'
            r=read(leaf/'evaluation.json')
            assert r['positions']==len(native) and r['pairs']==[list(x) for x in PAIRS]
            for layer in ['F','G','X']:
                dd=leaf/layer
                info=read(dd/'metrics.json')
                net=load(dd/'final.pt',map_location='cpu',weights_only=False)
                c=net['config'];assert c==info['config']==read(dd/'config.json')
                assert c['seed']==sub and c['items']==524288 and c['shape']==dict(dim=256,width=1024,k=16)
                assert not c['smoke'] and c['provenance']['hook']==layer and c['provenance']['source']==model
                assert net['step']==2048 and net['states']==2097152 and info['checkpoint']==sha(dd/'final.pt')
                assert verify_events(dd,2048,2097152)==info['tb']
                a=TopKSAE(**c['shape']);a.load_state_dict(net['model'],strict=True)
                assert all(np.isfinite(v.numpy()).all() for v in net['model'].values())
                stats.append(dict(model=name,seed=seed,sae_seed=sub,hook=layer,wall_seconds=info['wall_seconds'],
                                  last_mse=info['last']['mse'],**r['stats'][layer]))
            with np.load(leaf/'routes.npz') as a:
                assert set(a.files)==set(KEYS)
                np.testing.assert_array_equal(a['native'],native)
                np.testing.assert_array_equal(a['oracle'],oracle)
                for k,mode in enumerate(KEYS):
                    active=a[mode]
                    assert active.shape==native.shape and active.min()>=0 and active.max()<6
                    nll=loss[idx,active]
                    assert abs(nll.mean(dtype=np.float64)-r['results'][mode]['loss'])<1e-9
                    for bi,b in enumerate(BUCKETS):
                        take=known[b]
                        z=nll.reshape(take.shape)
                        data[i,j,h,k,bi]=(take*z).sum(1,dtype=np.float64)
                        rows.append(dict(model=name,seed=seed,sae_seed=sub,method=mode,bucket=b,targets=int(take.sum()),
                              nll=float(z[take].mean(dtype=np.float64)),match_native=float((active==native)[take.ravel()].mean()),
                              match_oracle=float((active==oracle)[take.ravel()].mean())))
    assert np.isfinite(data).all()
    return names,counts,data,stats,rows,quality

def compare(names,counts,data,methods=KEYS,controls=CONTRASTS):
    rng=np.random.default_rng(121791)
    n=counts.shape[-1]
    R=4000
    draws=rng.multinomial(n,np.full(n,1/n),size=R).astype(np.float64)
    # Crossed document draws. LM init then two SAE fits nested within each sampled LM.
    i=rng.integers(0,2,size=(R,2,1));j=rng.integers(0,2,size=(R,2,2))
    ij=(2*i+j).reshape(R,4)
    weights=np.stack([(ij==q).mean(1) for q in range(4)])
    denom=counts@draws.T
    mean=data.sum(-1)/counts.sum(-1)
    panel=np.einsum('mskbr,sr->mkbr',(data.reshape(-1,n)@draws.T).reshape(2,4,len(methods),len(BUCKETS),R),weights)/denom
    rows=[];pairs=[]
    for m,name in enumerate(names):
        for bi,b in enumerate(BUCKETS):
            base=dict(model=name,bucket=b,targets=int(counts[bi].sum()))
            for k,mode in enumerate(methods):
                x=mean[m,:,:,k,bi]
                rows.append(dict(**base,method=mode,nll=float(x.mean()),runs=json.dumps(x.ravel().tolist())))
            for a,c in controls:
                u,v=methods.index(a),methods.index(c)
                x=mean[m,:,:,u,bi]-mean[m,:,:,v,bi]
                d=panel[m,u,bi]-panel[m,v,bi]
                lo,hi=np.quantile(d,[.025,.975])
                pairs.append(dict(**base,method=a,ref=c,delta=x.mean(),lo=lo,hi=hi,lower=int((x<0).sum()),
                                  lm_lower=int((x.mean(1)<0).sum()),runs=json.dumps(x.ravel().tolist())))
    return rows,pairs

def main(tag):
    cert=certificate(tag)
    n,c,v,s,r,q=records(tag)
    rows,p=compare(n,c,v)
    out=ROOT/'analysis'/tag
    out.mkdir()
    for f,x in [('summary',rows),('paired',p),('quality',s),('by_seed',r),('verification',q)]:
        write(out/(f+'.csv'),x)
    np.savez_compressed(out/'article_sums.npz',counts=c,sums=v,models=n,methods=KEYS,buckets=BUCKETS)
    shutil.copyfile(__file__,out/'probe_audit.py')
    seal(out,dict(source=str(ROOT/'remote'/tag/'results'),certificate=sha(ROOT/'remote'/tag/'execution_certificate.json'),
                  manifest=sha(ROOT/'remote'/tag/'results/manifest.json'),seeds=cert['train_config']['worlds'],
                  metric='lower forced NLL, paired article draws, resample roots and dictionary within roots; 4000 unadjusted draws'))
    for z in p:
        if z['model']=='ph_heads' and z['bucket']=='all':print(z['method'],z['ref'],*[round(z[k],6) for k in ('delta','lo','hi')])
if __name__=='__main__':main(sys.argv[1])

