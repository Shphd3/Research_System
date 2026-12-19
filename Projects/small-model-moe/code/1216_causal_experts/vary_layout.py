"""Check address generalization when an individual record grows by one token."""
from util import *
import data_story as ds
import csv,sys

def mix_rows(rows,meta,seed,paired,mode):
    words,v=ds.build_vocab()
    rng=np.random.default_rng(seed)
    n=len(rows)
    if paired:assert n%2==0
    pat=rng.integers(0,2,(n//2 if paired else n,4))
    if mode=='long':pat.fill(1)
    if mode=='short':pat.fill(0)
    terms=np.array([v['usually']] if mode!='different' else [v['normally'],v['typically']])
    vals=rng.choice(terms,pat.shape)
    if paired:
        pat=pat.repeat(2,0)
        vals=vals.repeat(2,0)
    pat[meta[:,0]==0]=0
    dst=np.zeros_like(rows);idx=meta.copy()
    for u,(x,info) in enumerate(zip(rows,meta)):
        seq=x[:6].tolist()
        for j,i in enumerate([6,11,16,21]):
            assert words[x[i]] in ds.NAMES and words[x[i+3]] in ds.ITEMS
            seq.append(x[i])
            if pat[u,j]:seq.append(vals[u,j])
            seq.extend(x[i+1:i+5])
        seq.extend(x[26:info[1]+2])
        assert len(seq)<=rows.shape[1]
        dst[u,:len(seq)]=seq
        idx[u,1]+=pat[u].sum()
        assert dst[u,idx[u,1]]==x[info[1]] and words[dst[u,idx[u,1]+1]]=='.'
        if paired and u%2:
            t=idx[u,1]
            assert idx[u-1,1]==t
            assert np.array_equal(np.sort(dst[u-1,:t]),np.sort(dst[u,:t]))
            assert np.array_equal(dst[u-1,26+pat[u].sum():t],dst[u,26+pat[u].sum():t])
            assert (dst[u-1,t]!=dst[u,t])==(info[0]>0)
    return dst,idx,pat

def build():
    src=ROOT/'story'
    spec=json.load(open(src/'manifest.json'))
    assert all(sha(src/f)==digest for f,digest in spec.pop('files').items())
    dst=ROOT/'corpus_varied'
    dst.mkdir()
    train=np.load(src/'train.npy');mt=np.load(src/'train_meta.npy')
    forbidden=set(a.tobytes() for split in ['train','dev','eval'] for a in np.load(src/(split+'.npy')))
    fixed,mm,_=ds._generate_paired_split(16384,41,ds.build_vocab()[1],np.random.default_rng(112234),forbidden)
    seen=set()
    for j,split in enumerate(('train','dev','eval','short','long','different')):
        data,meta=(train,mt) if split=='train' else ((np.load(src/'dev.npy'),np.load(src/'dev_meta.npy')) if split=='dev' else (fixed,mm))
        seed=51300+min(j,2)
        new,idx,mask=mix_rows(data,meta,seed,split!='train',split)
        hashes={a.tobytes() for a in new}
        assert not hashes.intersection(seen)
        if split in ('train','dev'):seen.update(hashes)
        assert np.all(idx[:,1]==meta[:,1]+mask.sum(1))
        np.save(dst/(split+'.npy'),new);np.save(dst/(split+'_meta.npy'),idx)
        np.save(dst/(split+'_layout.npy'),mask)
        counts,groups=ds.compute_counts_and_groups(new,spec['vocab'])
        if split=='train':
            np.save(dst/'counts.npy',counts);np.save(dst/'groups.npy',groups)
            spec['targets']=int(counts.sum())
        print(split,len(new),int(counts.sum()),int(mask.sum()))
    spec['eval']=len(fixed)
    spec['layout']='per-record: insert usually after name or no insertion. All profession questions kept intact.'
    spec['source']=sha(src/'manifest.json')
    for p in [src/'vocab.json',HERE/'vary_layout.py',HERE/'data_story.py',HERE/'util.py']:shutil.copy(p,dst/p.name)
    seal(dst,spec)

def check(runs):
    import torch
    from confirm import restore
    from measure import evaluate,datasets
    from real_results import dump
    torch.backends.cudnn.deterministic=True
    name='corpus_varied'
    dst=ROOT/(runs+'_report')
    for folder in [ROOT/name,ROOT/runs,ROOT/'sconfirm']:
        assert all(sha(folder/f)==digest for f,digest in json.load(open(folder/'manifest.json'))['files'].items())
    dst.mkdir()
    packs={split:datasets(name,split,'cuda') for split in ['short','long','eval','different']}
    rows=[]
    for target in sorted((ROOT/runs).glob('s*/metrics.json')):
        tag=target.parent.name
        for group in [runs,'sconfirm']:
            src=ROOT/group/tag
            if not src.exists():continue
            r=json.load(open(src/'metrics.json'))
            assert r['updates']==1024 and r['budget']==r['checkpoint']['tokens']==r['tensorboard']['last_token']
            assert r['trunk_sha256']==json.load(open(target))['trunk_sha256']
            m=restore(src)
            for split,pack in packs.items():
                data=evaluate(m,pack,128,output=dst/(group+'_'+tag+'_'+split+'.npz'))
                rows.append(dict(arm=r['model']['arm'],seed=r['seed'],train=group,split=split,targets=r['budget'],
                            nll=data['nll'],macro=data['macro_pair'],**{k:data[k]['pair'] for k in ['usual','forward','reverse']}))
            print(group,tag,[round(v['macro'],4) for v in rows[-len(packs):]],flush=True)
    dump(dst/'scores.csv',rows)
    shutil.copy(HERE/'vary_layout.py',dst/'vary_layout.py')
    seal(dst,dict(unit='8192 pairs, common across layouts and seeds',groups=[runs,'sconfirm']))

if __name__=='__main__':
    if sys.argv[1]=='build':build()
    else:check(sys.argv[1])

