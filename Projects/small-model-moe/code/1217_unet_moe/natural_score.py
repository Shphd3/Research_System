"""Count tokens again from original corpora, then use paired 1216 document inference."""
from universal import *
from score import locate,write
from terms import check_steps
from text_verify import train_audit,masks,verify
from real_results import boot,previous
import topic_results as tr

def per_doc(path,c,val,panel):
    meta=read(path/'metrics.json')
    st=read(path/'start.json')
    assert st==meta['info'] and st['seed']==c['seed']
    assert st['post']==digest(val)
    curve=read(path/'curve.json')
    assert meta['evals']==curve
    for tick in curve:
        j=tick['step']
        k='tail' if j==st['steps'] else 'curve'
        rows=len(val) if k=='tail' else min(len(val),c['task_config']['curve_rows'])
        part={key:a[:rows] for key,a in panel.items()}
        with np.load(path/f'{k}_{j}.npz') as raw:
            n,s,h=verify(val[:rows],part,raw['loss'],raw['pred'],tick[k])
        assert tick['tokens']==min(st['budget'],j*c['batch']*(val.shape[1]-1))
    assert k=='tail' and tick['tokens']==st['budget']
    assert meta['sha']==read(path/'checkpoints.json')['final.pt']['sha']
    return n,s,h,st,meta

def budget(path,c,stream,st,meta):
    signature,inc,tail=stream
    assert signature==st['stream'] and st['budget']==inc.sum() and st['steps']==len(inc)
    with np.load(path/'updates.npz') as z:
        assert np.array_equal(inc,z['count']) and np.array_equal(tail,z['tail_count'])
        effective=(inc.cumsum()-.5*inc)/inc.sum()
        lr=c['lr']*np.where(effective<=.05,effective/.05,.55+.45*np.cos((effective-.05)/.95*np.pi))
        np.testing.assert_allclose(z['lr'],lr,rtol=1.e-11,atol=1.e-14)
        loads=check_steps(c,z['rows'])
        for x in meta['evals']:assert x['tail_seen']==int(tail[x['step']-1])
        avg=np.average(loads,axis=0,weights=inc)
        return dict(model=c['label'],seed=c['seed'],case=c['dose'],steps=st['steps'],
                tokens=st['budget'],params=st['params'],training_seconds=meta['seconds'],elapsed=meta['elapsed'],
                tok_per_s=st['budget']/meta['seconds'],peak=meta['peak'],max_load=avg.max(),
                partial_rows=inc[-1]//c['arch']['span'],nll=meta['evals'][-1]['tail']['nll'],
                lr_hash=digest(z['lr']),initial=st['initial'],canonical_initial=st.get('canonical_initial',st['initial']),stem=st['stem'],stream=signature)

def recount(dir,spec):
    d=ROOT/'inputs'/spec['data']
    manifest=read(d/'manifest.json');asset=sha(d/'manifest.json')
    tc=spec['task_config']
    sel=tc['split']
    for f in ['train.npy','groups.npy',sel+'.npy']:
        assert sha(d/f)==manifest['files'][f]
    groups=np.load(d/'groups.npy')
    rows=np.load(d/(sel+'.npy'))[:tc['validation'] or None]
    val=masks(rows,groups)
    assert np.array_equal(val['seen'],previous(rows,len(groups)))
    strata=list(val)
    train=np.load(d/'train.npy',mmap_mode='r')
    wiki=spec['data']=='wiki'
    if wiki:
        assert sha(d/'plans.npy')==manifest['files']['plans.npy']
        assert sha(d/'assignments.json')==manifest['files']['assignments.json']
        plans=np.load(d/'plans.npy')
        name=sel+'_index.npy'
        assert sha(d/name)==manifest['files'][name]
        ix=np.load(d/name)
        assert np.array_equal(ix['domain'],np.repeat(np.arange(9),256))
        assert ix['body'].dtype.itemsize==32 and len({bytes(z) for z in ix['body']})==2304
        assert spec['doses']==list(map(str,range(9))) and tc['rows']==76544
    else:assert spec['doses']==['base'] and spec['data']=='dclm'
    models=[r['label'] for r in spec['models']]
    roots=spec['worlds']
    weights=np.stack([v.sum(1) for v in val.values()])
    assert (weights.sum(1)>0).all()
    totals=np.empty((len(models),len(roots),len(spec['doses']),2,*weights.shape),np.float64)
    streams={};starts={};stem={};record=[];ticks=[]
    for b,seed in enumerate(roots):
        for j,dose in enumerate(spec['doses']):
            n=tc['rows'] or manifest['train']
            stream=train_audit(train,plans[j] if wiki else None,groups,n,spec['batch'],700000+seed)
            assert stream[0] not in streams.values()
            streams[seed,dose]=stream[0]
            for a,name in enumerate(models):
                p=dir/'train'/f'{seed}_{dose}_{a:02d}_{name}'
                c=read(p/'config.json')
                assert c['task']=='natural' and c['asset_hash']==asset and c['task_config']==tc
                assert c['dose']==dose and c['seed']==c['world']==seed and c['label']==name
                count,sums,hits,st,m=per_doc(p,c,rows,val)
                assert np.array_equal(count,weights)
                z=budget(p,c,stream,st,m)
                assert starts.setdefault((seed,name),z['initial'])==z['initial']
                stem_key=(seed,c['arch']['dim'],c['arch']['depth'])
                if c['arch'].get('engine')=='per_layer':stem_key+=('per_layer',bool(c['arch'].get('rotary')),)
                assert stem.setdefault(stem_key,z['stem'])==z['stem']
                record.append(z)
                for r in m['evals']:
                    k='tail' if r['step']==st['steps'] else 'curve'
                    ticks.append(dict(model=name,seed=seed,case=dose,step=r['step'],tokens=r['tokens'],split=k,**r[k]))
                totals[a,b,j]=np.stack([sums,hits])
            print(seed,dose,'counted',len(models),'models',stream[0][:16],flush=True)
    return models,roots,strata,weights,totals,record,ticks

def dclm_stats(models,roots,strata,weights,totals):
    draws=boot(totals,weights,2000)
    mean=totals.sum(-1)[:,:,0]/weights.sum(-1)
    scores=[];pairs=[]
    for i,m in enumerate(models):
        for j,stat in enumerate(['nll','acc']):
            for b,name in enumerate(strata):
                x=mean[i,:,j,b]
                r=dict(model=m,bucket=name,metric=stat,n=int(weights[b].sum()))
                scores.append(dict(**r,mean=x.mean(),per_seed=json.dumps(x.tolist())))
                for k,ref in enumerate(models):
                    if i==k:continue
                    diff=x-mean[k,:,j,b]
                    delta=draws[i,0,j,b]-draws[k,0,j,b]
                    lo,hi=np.quantile(delta,[.025,.975])
                    pairs.append(dict(**r,ref=ref,delta=diff.mean(),lo=lo,hi=hi,negative=int((diff<0).sum()),per_seed=json.dumps(diff.tolist())))
    return scores,pairs

def wiki_stats(models,roots,strata,weights,totals):
    counts=weights.reshape(len(strata),9,256)
    panel=tr.weights(read(ROOT/'inputs/wiki/assignments.json'))
    rng=tr.resample(counts,len(roots))
    scores=[];pairs=[]
    for label,w in panel.items():
        result=[]
        for i in range(len(models)):
            z=totals[i,:,:,0].reshape(len(roots),9,len(strata),9,256)
            result.append(tr.summarize(tr.integrated(z,w),counts,rng))
        for i,m in enumerate(models):
            z,x=result[i]
            for b,bucket in enumerate(strata):
                r=dict(model=m,condition=label,bucket=bucket,metric='nll')
                scores.append(dict(**r,**tr.paired_stats(z,x,b)))
                for j,ref in enumerate(models):
                    if i==j:continue
                    u,v=result[j]
                    a=tr.paired_stats(z-u,x-v,b)
                    pairs.append(dict(**r,ref=ref,delta=a.pop('mean'),**a))
    return scores,pairs

def main(tag):
    p=locate(tag)
    assert (p/'DONE').is_file() and (p/'manifest.json').is_file()
    recipe=p/'src'/'recipe.json' if (p/'src').is_dir() else p.parent/'release'/(tag+'.json')
    spec=read(recipe)
    assert spec['seed_offset']==0 and 'data_seed' not in spec['task_config']
    labels,seeds,names,n,raw,cells,curve=recount(p,spec)
    wiki=spec['data']=='wiki'
    scores,pairs=(wiki_stats if wiki else dclm_stats)(labels,seeds,names,n,raw)
    out=ROOT/'analysis'/tag
    out.mkdir()
    for f in [recipe,HERE/'natural_score.py',HERE/'text_verify.py',CODEBASE/'1216_causal_experts'/'topic_results.py',CODEBASE/'1216_causal_experts'/'real_results.py']:
        shutil.copyfile(f,out/f.name)
    np.savez_compressed(out/'per_document.npz',labels=labels,seeds=seeds,subsets=names,counts=n,loss=raw[:,:,:,0],hits=raw[:,:,:,1])
    for name,rows in [('cells',cells),('curve',curve),('scores',scores),('paired',pairs)]:write(out/(name+'.csv'),rows)
    seal(out,dict(stage=tag,source=str(p),sha=sha(p/'manifest.json'),worlds=seeds,
          estimand='full raw next token NLL. Negative differences favor model. First appearance within document.',
          paired='2000 paired seed and document resamples. Wiki conditions use fixed topics and within-topic documents.'))
    print('labels',*names)
    for i,l in enumerate(labels):
        print(l,*[round(v,5) for v in (raw[i,:,:,0].sum(-1).mean((0,1))/n.sum(-1))])
if __name__=='__main__':main(sys.argv[1])
