"""Natural lexical-form / last hard expert association in four actual E06 long checkpoints."""
import argparse
from collections import Counter,defaultdict
import fcntl
import gzip
import io
import itertools
import json
from pathlib import Path
import time
import unicodedata
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import torch

from interference import ROOT, file_hash, load_source, read, save, stratum_rows


def normalize(text):
    return unicodedata.normalize('NFKC',text).strip().casefold()


def decoded_vocab(tokenizer_path):
    config=read(tokenizer_path)
    if config['decoder']['type']!='ByteLevel' or config['model']['type']!='BPE':
        raise ValueError('Expected the verified local ByteLevel BPE tokenizer')
    printable=list(range(ord('!'),ord('~')+1))+list(range(0xA1,0xAD))+list(range(0xAE,0x100))
    byte_symbol={chr(i):i for i in printable}
    for offset,b in enumerate(i for i in range(256) if i not in printable):
        byte_symbol[chr(256+offset)]=b
    added={x['id']:x['content'] for x in config['added_tokens']}
    for symbol,token in config['model']['vocab'].items():
        if token not in added:
            yield token,bytes(byte_symbol[ch] for ch in symbol).decode('utf-8',errors='replace')
    yield from added.items()


def source_forms(archive_path):
    with ZipFile(archive_path) as arc:
        def member(suffix):
            files=[z for z in arc.namelist() if z.endswith('/'+suffix)]
            assert len(files)==1
            return arc.read(files[0])
        lex = json.loads(gzip.decompress(member('census/data/lexicon.json.gz')))
        with np.load(io.BytesIO(member('census/data/vocabulary.npz')),allow_pickle=False) as v:
            side,token_keys=v['side'],v['token_keys']
        # These nine had at least eight matching human-readable senses out of ten, judged by Codex.
        clear={354,4383,4503,5552,6267,6281,6601,6641,7996}
        main=json.loads(member('census/main.json'));supp=json.loads(gzip.decompress(member('census/data/extra_inputs.json.gz')))
        forms={};labels={}
        for r in main:
            if r['f'] in clear and r['strong']:
                keys=lex['groups'][r['g']]['keys']; fid=int(r['f']);labels[fid]=r['label']
                forms[fid]={lex['keys'][i] for i in keys if side[i]==1}
        for r in supp:
            if r['f'] in clear and (r['family']=='coverage' or r['label']=='犬与犬类词'):
                fid=int(r['f']);labels[fid]=r['label']
                inds=np.unique(token_keys[np.asarray(r['held'],dtype=int)])
                forms[fid]={lex['keys'][int(i)] for i in inds if i>=0 and side[i]==1}
        assert set(forms)==clear
        return labels,forms,lex['tokenizer_sha']


def prepare(root,zip_path,tok_path):
    labels,groups,external_sha=source_forms(zip_path)
    keys=defaultdict(set)
    for fid,forms in groups.items():
        for form in forms:
            keys[form].add(fid)
    loc_ids=defaultdict(list)
    for i,decoded in decoded_vocab(tok_path):
        word=normalize(decoded)
        if word and len(keys.get(word,set()))==1:
            loc_ids[word].append(i)
    words=sorted(loc_ids)
    word2i={w:i for i,w in enumerate(words)}
    id_map=np.full(151936,-1,dtype=np.int32)
    for w,ids in loc_ids.items():
        id_map[ids]=word2i[w]
    preflight=read(root/'long_local'/'receipts'/'preflight.json')
    tr=np.memmap(preflight['train_source'],mode='r',dtype='<u4')
    val=np.memmap(preflight['val_source'],mode='r',dtype='<u4')
    seq=128; nrow=(len(val)-1)//seq
    excluded=set()
    for family,n in [('interference',1024),('interference_long',512)]:
        original_at=stratum_rows(np.random.default_rng(20261203),nrow,n)
        diagnostic_at=read(root/family/'samples.json')['splits']['validation']['absolute_rows']
        for i in [*original_at,*diagnostic_at]:
            excluded.update((int(i)-1,int(i),int(i)+1))
    rng=np.random.default_rng(340983);limits=np.arange(2049)*nrow//2048;rows=[]
    for lo,hi in zip(limits,limits[1:]):
        v=int(rng.integers(lo,hi))
        while v in excluded:
            v=int(rng.integers(lo,hi))
        rows.append(v)
    ids=np.array(val[np.array(rows)[:,None]*seq+np.arange(seq)],dtype=np.int64)
    mids=id_map[ids]
    represented=np.bincount(mids[mids>=0],minlength=len(words))
    trained=np.bincount(tr[1:4194304+1],minlength=len(id_map))
    freq=[int(trained[loc_ids[w]].sum()) for w in words]
    unique_group=np.array([next(iter(keys[w])) for w in words])
    enough=represented >=4
    group_count=Counter(unique_group[enough].tolist())
    keep=np.flatnonzero(enough & np.array([group_count[int(g)]>=2 for g in unique_group]))
    remap=np.full(len(words)+1,-1,dtype=int);remap[keep]=np.arange(len(keep));selected=remap[mids]
    md={'validation_file_sha':preflight['val_file_sha256'],'training_file_sha':preflight['train_file_sha256'],
        'training_prefix_le_u32_sha256':preflight['train_prefix_le_u32_sha256'],'sample_seed':340983,
        'zip_sha256':file_hash(zip_path),'source_tokenizer_sha':external_sha,'local_tokenizer_sha':file_hash(tok_path),
        'input_rows':rows,'visible_positions':ids.size,'raw_heldout_forms_per_group':{str(fid):len(forms) for fid,forms in groups.items()},
        'cross_group_ambiguous_forms':sorted(w for w,s in keys.items() if len(s)>1),'groups':{str(fid):dict(label=labels[fid],
        matched_local_forms=sum(w in loc_ids for w in groups[fid]),seen_four_times=int(group_count[fid]),
        test_forms=int(np.count_nonzero(unique_group[keep]==fid))) for fid in sorted(groups)},
        'words':[dict(form=words[i],fid=int(unique_group[i]),local_ids=loc_ids[words[i]],train_count=freq[i],
        eval_count=int(represented[i]),freq_bin=int(np.floor(np.log2(1.+freq[i])))) for i in keep]}
    return md,torch.from_numpy(ids),selected


@torch.no_grad()
def routes(model, ids, selected, n):
    counts=np.zeros((n,4),dtype=int);captured=[]
    def hook(_mod,_inputs,outputs):
        captured.append(outputs.argmax(-1).to('cpu').numpy())
    handle=model.blocks[-1].experts.router.register_forward_hook(hook)
    try:
        for off in range(0,len(ids),8):
            targets=selected[off:off+8];ix=np.flatnonzero((targets>=0).any(axis=1))
            if ix.size==0:
                continue
            batch=ids[off:off+8][ix]; x=model.embed(batch)+model.pos(torch.arange(batch.shape[1]))
            for block in model.blocks:
                x=block(x,batch,None,None,None)
            r=captured.pop();w=targets[ix];mask=w>=0
            np.add.at(counts,(w[mask],r[mask]),1)
    finally:
        handle.remove()
    return counts


def statistic(similarity,groups):
    result=[]
    for g in np.unique(groups):
        ix=np.flatnonzero(groups==g);n=len(ix)
        a=similarity[np.ix_(ix,ix)]
        result.append((a.sum()-np.trace(a))/(n*(n-1)))
    return np.array(result)


def measure(final,trainer,meta,ids,selected):
    chk=torch.load(final,weights_only=True,map_location='cpu',mmap=True)
    assert chk['step']==2048 and chk['tokens']==4194304 and chk['data']['train_prefix_le_u32_sha256']==meta['training_prefix_le_u32_sha256']
    args=SimpleNamespace(**chk['args']);model=trainer.LM(args);model.load_state_dict(chk['model']);model.eval();del chk
    start=time.perf_counter();counts=routes(model,ids,selected,len(meta['words']))
    assert counts.sum(axis=1).tolist()==[w['eval_count'] for w in meta['words']]
    probs=counts/counts.sum(axis=1,keepdims=True);sim=probs@probs.T
    labels=np.array([w['fid'] for w in meta['words']]);bins=np.array([w['freq_bin'] for w in meta['words']]);ix_by_bin=[np.flatnonzero(bins==b) for b in np.unique(bins)]
    rng=np.random.default_rng(123489);null=[]
    for _ in range(2000):
        shuffled=labels.copy()
        for ix in ix_by_bin:
            shuffled[ix]=rng.permutation(labels[ix])
        null.append(statistic(sim,shuffled).mean())
    observed=statistic(sim,labels)
    return dict(arm=args.arm,seed=args.seed,step=2048,measurement_seconds=time.perf_counter()-start,
                source_sha256=file_hash(Path(trainer.__file__)),checkpoint_sha256=file_hash(final),
                total_positions=int(counts.sum()),n_forms=len(labels),n_groups=len(np.unique(labels)),
                swappable_forms=sum(len(ix) for ix in ix_by_bin if len(np.unique(labels[ix]))>1),
                observed_equal_group_probability=float(observed.mean()),null_mean=float(np.mean(null)),
                null_percentiles_2p5_97p5=np.quantile(null,[.025,.975]).tolist(),
                observed_minus_null_mean_pp=float(100*(observed.mean()-np.mean(null))),
                one_sided_permutation_p=(1+sum(x>=observed.mean() for x in null))/2001,
                per_group={str(fid):float(s) for fid,s in zip(np.unique(labels),observed)},
                counts_by_form_in_manifest=counts.tolist())


def exact_summary(out, meta):
    words=meta['words']; labels=np.array([w['fid'] for w in words]); bins=defaultdict(list)
    for i,w in enumerate(words):
        bins[w['freq_bin']].append(i)
    assignments=[list(set(itertools.permutations(labels[v].tolist()))) for v in bins.values()]
    permutations=[]
    for groups in itertools.product(*assignments):
        test=labels.copy()
        for idx,group in zip(bins.values(),groups):
            test[idx]=group
        permutations.append(test)
    cases=[]
    for path in sorted(out.glob('*e4_*.json')):
        row=read(path);counts=np.asarray(row['counts_by_form_in_manifest']);P=counts/counts.sum(1,keepdims=True);similar=P@P.T
        obs=float(statistic(similar,labels).mean()); null=np.array([statistic(similar,g).mean() for g in permutations])
        assert abs(obs-row['observed_equal_group_probability'])<1e-10
        cases.append(dict(arm=row['arm'],seed=row['seed'],observed=obs,expected=float(null.mean()),
                          effect_pp=float(100*(obs-null.mean())),p=float(np.mean(null>=obs-1e-12)),n_exact_null=len(null),
                          minimum=float(null.min()),maximum=float(null.max())))
    order=np.argsort([row['p'] for row in cases]);last=0.
    for i,j in enumerate(order):
        last=max(last,(len(cases)-i)*cases[j]['p']);cases[j]['holm_4']=min(1.,last)
    save(out/'summary.json',dict(method='Exact exhaustive verification of within-bin label permutations, Holm across the four endpoints',cases=cases))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--zip',type=Path,required=True)
    p.add_argument('--tokenizer',type=Path,default=Path('/data/250010109/model_cache/Qwen3-0.6B-Base-official/tokenizer.json'))
    p.add_argument('--watch',action='store_true')
    args=p.parse_args();torch.set_num_threads(2);torch.set_num_interop_threads(1)
    root=args.root;out=root/'semantic_route';out.mkdir(exist_ok=True)
    meta,ids,selected=prepare(root,args.zip,args.tokenizer);save(out/'sample.json',meta)
    if not meta['words'] or len({x['fid'] for x in meta['words']})<2:
        save(out/'progress.json',{'status':'insufficient lexical support','groups':meta['groups']});return
    src=load_source(root/'long_local'/'source'/'train.py')
    while True:
        remaining=[]
        for arm in ('pre_e4','post_e4'):
            for seed in (97,109):
                key=f'{arm}_{seed}';final=root/'long_local'/key/'final.pt';dest=out/(key+'.json')
                if dest.is_file():
                    continue
                if not final.is_file():
                    remaining.append(key);continue
                with (root/'interference'/'cpu.lock').open('a+') as lock:
                    fcntl.flock(lock,fcntl.LOCK_EX)
                    save(dest,measure(final,src,meta,ids,selected))
        save(out/'progress.json',{'waiting':remaining,'complete':not remaining})
        if not remaining:
            exact_summary(out,meta)
            break
        if not args.watch:
            break
        time.sleep(30)


if __name__=='__main__':
    main()
