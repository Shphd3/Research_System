"""Which low-frequency words can be partly copied? Original and per-step prefix definitions."""
from util import *
from real_results import previous,spansums,boot,pair_info,dump
import sys,csv

def classify(docs,buckets,spans):
    first=(spans[:,3]<=10)&(spans[:,4]==0)
    words=spans[first]
    d,s,e=words[:,:3].T
    lens=e-s
    assert np.all(lens>=1)
    seen=previous(docs,len(buckets))
    nhit=spansums(seen,words).astype('int32')
    nlow=spansums(buckets[docs[:,1:]]>=2,words)
    before=np.array([np.isin(docs[i,u+1:v+1],docs[i,:u+1]).sum() for i,u,v in zip(d,s,e)])
    # Now verify the distinction between occurrences before the word and repeated fragments inside it.
    direct=np.array([sum(docs[i,t+1] in docs[i,:t+1] for t in range(u,v)) for i,u,v in zip(d,s,e)])
    assert np.array_equal(direct,nhit) and np.all(before<=nhit)
    strict=nhit==0
    masks=dict(whole_new=lens>0,none_before=before==0,some_before=(before>0)&(before<lens),all_before=before==lens,
               none_online=strict,some_online=(nhit>0)&(nhit<lens),all_online=nhit==lens,
               none_allrare=strict&(nlow==lens),none_mixed=strict&(nlow>0)&(nlow<lens),none_frequent=strict&(nlow==0))
    return words,{k:v for k,v in masks.items() if v.sum()>=20}
def main(stage,arms):
    base=ROOT/'remote'/stage
    home=base/'results/eval'
    cfg=json.load(open(base/'release'/(stage+'.json')))
    source=ROOT/cfg.get('eval_source',cfg.get('data','text'))
    docs=np.load(source/'eval.npy')
    vocab=np.load(ROOT/cfg.get('data','text')/'groups.npy')
    wdir=ROOT/'corpus_words_eval' if source.name=='text' else source
    words,masks=classify(docs,vocab,np.load(wdir/'spans.npy'))
    d,s,e=words[:,:3].T
    def collect(v):
        return np.stack([np.bincount(d[mask],weights=v[mask],minlength=len(docs)) for mask in masks.values()])
    counts=collect(np.ones(len(d)))
    total=collect(e-s).sum(-1)
    print('counts',dict(zip(masks,map(int,counts.sum(-1)))))
    sums=[]
    seed=cfg['seeds']
    assert all(a in sum(cfg['queues'],[]) for a in arms)
    prior=json.load(open(home/'manifest.json'))['files']
    for a in arms:
        for key in seed:
            name=f's{key}_{a}/text.npz'
            assert sha(home/name)==prior[name]
            with np.load(home/name) as z:
                truth=docs[:,1:]
                control=[]
                for mode in ['raw','fixed']:
                    loss=spansums(z[mode+'_loss'],words)
                    good=spansums(z[mode+'_top']==truth,words)==(e-s)
                    control.append(np.stack([collect(loss),collect(good)]))
                sums.append(np.stack(control))
    array=np.stack(sums).reshape(len(arms),len(seed),2,2,len(masks),len(docs))
    means=array.sum(-1)/counts.sum(-1)
    listed={(v['arm'],int(v['seed']),v['mode'],v['metric']):float(v['value']) for v in csv.DictReader(open(ROOT/(stage+'_summary/seeds.csv'))) if v['group']=='word_0_10_new'}
    for i,a in enumerate(arms):
        for j,key in enumerate(seed):
            for v,mode in enumerate(['raw','fixed']):
                for t,metric in enumerate(['nll','hit']):assert abs(means[i,j,v,t,0]-listed[a,key,mode,metric])<1.e-7
    draws=boot(array,counts,device='cuda')
    rows=[]
    for i,a in enumerate(arms):
        for j,mode in enumerate(['raw','fixed']):
            for b,vs in enumerate(arms):
                if b==i:continue
                for t,metric in enumerate(['nll','hit']):
                    for g,name in enumerate(masks):
                        c=means[i,:,j,t,g];q=means[b,:,j,t,g]
                        pt=pair_info(c,q,draws[i,j,t,g],draws[b,j,t,g])
                        rows.append(dict(arm=a,vs=vs,mode=mode,group=name,metric=metric,n=int(counts[g].sum()),
                                    pieces=int(total[g]),value=c.mean(),baseline=q.mean(),**pt))
    out=ROOT/(stage+'_spelling');out.mkdir()
    dump(out/'contrasts.csv',rows)
    np.savez(out/'words.npz',words=words,**masks)
    np.savez(out/'totals.npz',totals=array,counts=counts,groups=list(masks),models=arms,seeds=seed)
    shutil.copy(HERE/'spelling.py',out)
    seal(out,dict(stage=stage,arms=arms,seeds=seed))
if __name__=='__main__':main(sys.argv[1],sys.argv[2:])

