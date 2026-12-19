"""Validate frozen R8 gold-independent model outputs, score whole words, and pair seeds and documents."""
from util import *
import csv,sys
from concurrent.futures import ThreadPoolExecutor

MODES=('raw','cal','base','fixed')
METRICS=('nll','hit')

def dump(path,rows):
    with open(path,'w',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader();w.writerows(rows)

def previous(rows,vocab):
    # Reference implementation independent of the broadcast equality in confirm.py.
    x=rows[:,:-1];y=rows[:,1:]
    d,t=x.shape
    seen=np.empty_like(x,dtype=bool)
    cache=np.zeros((d,vocab),dtype=bool)
    idx=np.arange(d)
    for j in range(t):
        cache[idx,x[:,j]]=True
        seen[:,j]=cache[idx,y[:,j]]
    return seen

def spansums(a,spans):
    i,s,e=spans.T[:3]
    z=np.pad(np.cumsum(a,axis=1,dtype=np.float64),((0,0),(1,0)))
    return z[i,e]-z[i,s]

class Measures:
    def __init__(self,data,spans,layout,vocabgroups):
        self.y=data[:,1:]
        self.d=len(data)
        self.seen=previous(data,len(vocabgroups))
        self.b=vocabgroups[self.y]
        tail=self.b>=2
        sec=self.b>=3
        first=~self.seen
        self.masks=dict(all=self.b>=0,freq=~tail,tail=tail,last5=sec,last1=self.b>=4,
            seen=self.seen,new=first,tail_seen=tail&self.seen,tail_new=tail&first,
            freq_seen=~tail&self.seen,freq_new=~tail&first,last5_new=sec&first,last5_seen=sec&self.seen)
        self.spans=spans
        freq=spans[:,3]
        self.fr=np.searchsorted([0,10,100],freq).astype(np.int32)
        self.prev=spans[:,4].astype(bool)
        self.low=freq<=10
        self.reduced=np.where(self.low,4+(~self.prev).astype(np.int32),self.fr)
        self.labels=list(self.masks)+['word_all','word_zero','word_1_10','word_11_100',
                                      'word_gt100','word_0_10','word_0_10_seen','word_0_10_new']
        h=layout[:,2].astype(bool)
        self.cloze=np.stack([np.ones_like(h),h,~h])
        self.clabels=['cloze_all','cloze_seen','cloze_new']
        self.counts=np.concatenate([np.stack([m.sum(1) for m in self.masks.values()]),
                                  self.word_mass(np.ones_like(freq))])
        assert np.array_equal(self.counts[-1]+self.counts[-2],self.counts[-3])
        assert np.array_equal(self.counts[-8],self.counts[-7:-3].sum(0))
    def word_mass(self,v):
        # Each of the last two groups overlaps first-pass bins. Fill them separately.
        d=self.spans[:,0];n=self.d
        raw=np.bincount(self.fr*n+d,weights=v,minlength=4*n).reshape(4,n)
        extra=np.bincount(self.reduced*n+d,weights=v,minlength=6*n).reshape(6,n)[4:]
        return np.concatenate([raw.sum(0,keepdims=True),raw,extra.sum(0,keepdims=True),extra],0)
    def totals(self,a,is_hit):
        assert a.shape==self.y.shape and np.isfinite(a).all()
        if is_hit:a=(a==self.y)
        by_token=np.stack([np.sum(a,axis=1,where=m,dtype=np.float64) for m in self.masks.values()])
        v=spansums(a,self.spans)
        if is_hit:v=v==(self.spans[:,2]-self.spans[:,1])
        return np.concatenate([by_token,self.word_mass(v)])
    def add_novel_choice(self):
        self.labels.append('novel_choice')
        self.counts=np.concatenate((self.counts,self.masks['tail_new'].sum(-1,keepdims=True).T),axis=0)
    def score(self,source):
        meta=json.load(open(source/'metrics.json'))
        with np.load(source/'text.npz') as z:
            data=np.stack([[self.totals(z[k+'_loss'],False),self.totals(z[k+'_top'],True)] for k in MODES])
            sel=self.masks['tail_new']
            nll=z['base_loss'].astype(np.float64)+z['novel_logmass']
            correct=z['novel_top']==self.y
            assert np.isfinite(nll[sel]).all() and np.min(nll[sel])>=-1.e-4
            assert np.all(z['novel_rank'][sel&correct]==1)
            assert np.min(z['raw_loss'][sel]-nll[sel])>=-1.e-4
            mass=np.stack([np.sum(x,axis=1,dtype=np.float64,where=sel) for x in (nll,correct)])
            data=np.concatenate((data,np.broadcast_to(mass[None,:,None],(len(MODES),2,1,self.d))),axis=2)
            ranks=z['novel_rank'][sel].astype(np.float64)
            meta['novel']=dict(n=int(sel.sum()),choice_nll=nll[sel].mean(),top=correct[sel].mean(),
                    top10=(ranks<=10).mean(),mrr=(1./ranks).mean(),mean_rank=ranks.mean(),
                    median_rank=float(np.median(ranks)),
                    **{k+'_allocation_nll':(z[k+'_loss'][sel]-nll[sel]).mean() for k in MODES})
        with np.load(source/'cloze.npz') as z:
            rows=np.stack([[z[k+'_loss'],z[k+'_hit']] for k in MODES])
            cloze=rows[:,:,None,:]*self.cloze
        for i,k in enumerate(MODES):
            for j,label in enumerate(self.labels):
                if label not in meta['text'][k]:continue
                info=meta['text'][k][label]
                assert info['n']==self.counts[j].sum()
                assert abs(info['nll']-data[i,0,j].sum()/info['n'])<1e-8
            for j,label in enumerate(self.clabels):
                info=meta['cloze'][label[6:]]
                assert info['n']==self.cloze[j].sum()
                for t,metric in enumerate(('loss','hit')):
                    assert abs(info[k+'_'+metric]-cloze[i,t,j].sum(dtype=np.float64)/info['n'])<1e-7
        return data,cloze,meta

def boot(total,counts,k=2000,seed=650251,device='cpu'):
    """[model, seed, version, measure, subset, document] totals. Same resample for all models.
    Resample independent seeds, then documents once per draw, pairing all runs and all seeds.
    Centering on the first model gives accurate small differences with FP32 matrix products.
    """
    import torch
    rng=np.random.default_rng(seed)
    n=total.shape[1];d=total.shape[-1]
    assert np.array_equal(total.shape[-2:],counts.shape)
    counts=np.asarray(counts,dtype='float64')
    assert np.all(counts.sum(-1)>0)
    def weights(n):
        return rng.multinomial(n,np.ones(n)/n,size=k).astype(np.float32)
    sw=weights(n)/n;dw=weights(d)
    den=dw@counts.astype('float32').T
    assert (den>0).all()
    torch.backends.cuda.matmul.allow_tf32=False
    key=total[0,0,0].astype(np.float64)
    out=np.empty((len(total),*total.shape[2:-1],k),dtype=np.float32)
    sw_t=torch.tensor(sw.T,device=device)
    dw_t=torch.tensor(dw.T.copy(),device=device)
    den_t=torch.tensor(den.T.copy(),device=device)
    for i in range(0,len(total),4):
        block=total[i:i+4].astype(np.float64)-key
        x=torch.tensor(block.astype(np.float32),device=device)
        summed=(x.reshape(-1,d)@dw_t).reshape((*x.shape[:-1],k))
        est=(summed*sw_t[None,:,None,None,None,:]).sum(dim=1)/den_t
        out[i:i+len(block)]=est.cpu().numpy()
    return out

def pair_info(a,b,draws1,draws2):
    d=a-b
    lo,hi=np.quantile(draws1-draws2,[.025,.975])
    return dict(delta=float(d.mean()),sd=float(d.std(ddof=1)),lo=float(lo),hi=float(hi),
                negative=int(np.sum(d<0)),positive=int(np.sum(d>0)),seeds=int(len(a)))

def verify(folder):
    manifest=json.load(open(folder/'manifest.json'))
    check_files(folder,manifest['files'])
    return manifest


def paired_tables(seeds,arms,stats,counts,labels,keys,draws):
    data=stats.sum(-1,dtype=np.float64)/counts.sum(-1)
    assert data.shape==(len(arms),len(seeds),len(MODES),2,len(labels))
    byseed=[];means=[];deltas=[]
    for i,arm in enumerate(arms):
        for j,k in enumerate(MODES):
            for v,metric in enumerate(METRICS):
                for g,label in enumerate(labels):
                    r=dict(arm=arm,mode=k,metric=metric,group=label,n=int(counts[g].sum()))
                    scores=data[i,:,j,v,g]
                    for seed,score in zip(seeds,scores):
                        byseed.append(dict(**r,seed=seed,value=float(score)))
                    means.append(dict(**r,mean=float(scores.mean()),sd=float(scores.std(ddof=1)),
                                      lo=float(scores.min()),hi=float(scores.max())))
    # Report all versions versus dense plus locked comparisons against stronger controls.
    comparisons=set()
    for i,arm in enumerate(arms):
        for key in keys:
            if key in arms and key!=arm:
                comparisons.add((i,0,arms.index(key),0))
                comparisons.add((i,1,arms.index(key),1))
                comparisons.add((i,3,arms.index(key),3))
                comparisons.add((i,3,arms.index(key),0))
                if key=='dense':comparisons.add((i,2,arms.index(key),0))
        comparisons.update({(i,0,i,2),(i,1,i,2),(i,1,i,0),(i,3,i,0)})
    for i,j,r,s in sorted(comparisons):
        d=data[i,:,j]-data[r,:,s]
        # Partition all metrics of a matched pair together, exactly the scalar quantile definition.
        lo,hi=np.quantile(draws[i,j]-draws[r,s],[.025,.975],axis=-1)
        avg=d.mean(0);std=d.std(0,ddof=1)
        down=(d<0).sum(0);up=(d>0).sum(0)
        for v,metric in enumerate(METRICS):
            for g,label in enumerate(labels):
                point=dict(delta=float(avg[v,g]),sd=float(std[v,g]),lo=float(lo[v,g]),hi=float(hi[v,g]),
                           negative=int(down[v,g]),positive=int(up[v,g]),seeds=len(seeds))
                deltas.append(dict(arm=arms[i],mode=MODES[j],vs=arms[r],vs_mode=MODES[s],group=label,
                                   metric=metric,n=int(counts[g].sum()),**point))
    return byseed,means,deltas

def run(stage,device='cpu',workers=3):
    home=ROOT/'remote'/stage
    out=ROOT/(stage+'_summary')
    setup=json.load(open(home/'release'/(stage+'.json')))
    arms=sum(setup['queues'],[])
    seeds=setup['seeds']
    assert len(seeds)>1 and len(set(arms))==len(arms)
    jobs=[f's{s}_{a}' for a in arms for s in seeds]
    train=home/'results/train'
    src=home/'results/eval'
    spec=json.load(open(src/'biases.json'))
    assert sorted(jobs)==sorted(spec)
    assert json.load(open(home/'execution_certificate.json'))['job']['state']=='SUCCEEDED'
    data=ROOT/setup.get('data','text')
    corpus=ROOT/setup.get('eval_source',data.name)
    clozedir=ROOT/setup.get('cloze_source','corpus_cloze')
    word_source=corpus if corpus!=ROOT/'text' else ROOT/'corpus_words_eval'
    folders=list(dict.fromkeys([src,data,word_source,clozedir]))
    if corpus!=data:
        assert json.load(open(corpus/'manifest.json'))['parent']==sha(data/'manifest.json')
    spec_data=json.load(open(data/'manifest.json'))
    assert json.load(open(clozedir/'manifest.json'))['tokenizer_sha256']==sha(data/'tokenizer.json')
    docs_n=setup.get('rows',spec_data['train'])
    assert docs_n<=spec_data['train']
    target_n=docs_n*spec_data['span']*setup.get('epochs',1)
    updates=(docs_n*setup.get('epochs',1)+setup['batch']-1)//setup['batch']
    for f in folders:
        print('checking',f,flush=True)
        verify(f)
    m=Measures(np.load(corpus/'eval.npy'),np.load(word_source/'spans.npy'),
               np.load(clozedir/'layout.npy'),np.load(data/'groups.npy'))
    m.add_novel_choice()
    from paired_width import original_hashes
    records=[json.load(open(train/p/'metrics.json')) for p in jobs]
    trunk_seeds=set()
    for seed in seeds:
        these=[r for r in records if r['seed']==seed]
        assert len(these)==len(arms)
        trunk_seeds.add(original_hashes(these))
        for fld in ('stream_sha256','updates','budget'):
            assert len({r[fld] for r in these})==1
        assert all(r['updates']==updates and r['budget']==target_n==r['tensorboard']['last_token']
            ==r['checkpoint']['tokens'] and len(r['history'])==5 for r in these)
    assert len({r['stream_sha256'] for r in records})==len(seeds)
    assert len(trunk_seeds)==len(seeds)
    out.mkdir()
    shutil.copy(HERE/'real_results.py',out/'real_results.py')
    shutil.copy(HERE/'word_features.py',out/'word_features.py')
    save(out/'source_sha.json',{str(f):sha(f/'manifest.json') for f in folders+[train]})
    details=[];cuts=[];curve=[];text=[];cloze=[];ranking=[]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        work=pool.map(m.score,[src/p for p in jobs])
        for idx,(d,l,meta) in enumerate(work):
            p=jobs[idx];row=records[idx]
            s=row['seed'];a=row['model']['arm']
            assert meta['arm']==a and meta['bias']==spec[p]
            assert meta['checkpoint_sha']==row['checkpoint']['sha256']
            assert meta['next_distribution_shift']<1e-5 and meta['calibration_error']<1e-4
            text.append(d);cloze.append(l)
            if idx%4==0:print(idx,p,flush=True)
            ranking.append(dict(arm=a,seed=s,**meta['novel']))
            timings=meta['throughput']
            details.append(dict(arm=a,seed=s,bias=spec[p],params=row['params'],tokens=row['budget'],
                      updates=row['updates'],train_sec=row['train_seconds'],wall_sec=row['wall_seconds'],
                      tps=row['tokens_per_second'],peak_GB=row['peak_GB'],prefill_ms=timings['median_ms'],
                      latency_batch=timings['batch'],prefill_mem_GB=timings['max_alloc_GB'],
                      device=meta['device'],future=meta['next_distribution_shift'],identity=meta['calibration_error'],
                      gpu=meta['gpu'],sha256=row['checkpoint']['sha256']))
            for h in row['history']:
                curve.append(dict(arm=a,seed=s,step=h['step'],tokens=h['tokens'],
                    **{k:v['nll'] for k,v in h.items() if isinstance(v,dict)}))
            for change,summary in meta['cuts'].items():
                for mode,score in summary.items():
                    for k,v in score.items():
                        if isinstance(v,dict):
                            ref=meta['text'][mode][k]['nll']
                            cuts.append(dict(arm=a,seed=s,mode=mode,group=k,cut=change,n=v['n'],
                                             value=v['nll'],original=ref,delta=v['nll']-ref))
    dump(out/'novel.csv',ranking)
    dump(out/'runtime.csv',details);dump(out/'cuts.csv',cuts);dump(out/'curve.csv',curve)
    tables=[[],[],[]]
    for name,data,cnt,labels in [('text',text,m.counts,m.labels),('cloze',cloze,m.cloze,m.clabels)]:
        print('resampling',name,flush=True)
        totals=np.stack(data).reshape((len(arms),len(seeds),*data[0].shape))
        np.savez(out/(name+'_documents.npz'),sums=totals,counts=cnt,labels=labels,
                 models=arms,seeds=seeds,modes=MODES,metrics=METRICS)
        draws=boot(totals,cnt,device=device)
        np.save(out/(name+'_paired_bootstrap.npy'),draws)
        for target,values in zip(tables,paired_tables(seeds,arms,totals,cnt,labels,
                             setup.get('contrast_keys',['dense','gridpast1','one','cplm']),draws)):
            target.extend(values)
    for f,rows in zip(['seeds','means','paired'],tables):dump(out/(f+'.csv'),rows)
    save(out/'index.json',dict(arms=arms,seeds=seeds,eval_source=corpus.name,
             bootstrap='2000 paired draws, independent resampling of seeds and documents. Same draws shared across arms. Draws centered on first model, first seed, raw, for contrasts only.',
             groups={label:int(cnt[i].sum()) for cnt,labels in [(m.counts,m.labels),(m.cloze,m.clabels)] for i,label in enumerate(labels)},
             metrics=dict(nll='nat per BPE or sum over positions per word or cloze',
                        hit='all greedy decisions correct with gold prefix, known token length')))
    seal(out,dict(stage=stage,models=len(jobs),base='within-checkpoint vocabulary forecast before position mixing'))
if __name__=='__main__':run(*sys.argv[1:])

