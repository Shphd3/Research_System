"""Sequence-paired lifecycle statistics from saved native checkpoint replays."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from inputs import BINS, DATA, EXP, MILE, OUT, SEED, SEQ, TOK_SHA, TREE, chosen, e16_split, rare_flags
from inventory import A0, Q, H, N, C

LABELS = ('point', 'ci_lo', 'ci_hi')
REF_TOK = (500_000_000, 1_000_000_000, 3_000_000_000)
EOS = int(json.loads((DATA/'split.json').read_text())['eos_token'])
STOP = set(('a an the and or but nor so yet for of in on at by from to with as than that '
            'this these those it is was are were be been can could would should may might '
            'do does did has have had he she they we you i me his her its their our '
            'which who whom whose what where when how whether not if').split())
TRANSITION = set('however therefore meanwhile although while because furthermore then thus otherwise instead nevertheless'.split())


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w') as handle:
        if fields:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)


def draws(n):
    sampled = np.random.default_rng(SEED).multinomial(n, np.full(n, 1/n), 1000)
    return np.row_stack([np.ones(n), sampled]).astype(np.float32)


def ratio(a, b):
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(np.asarray(b) > 0, a/b, np.nan)


def summary(x,centered=False):
    if not np.isfinite(x[0]):
        return dict.fromkeys(LABELS, '')
    samples = x[1:]
    if centered:
        # Use the sampling spread around the replicate mean to avoid moving
        # an absolute interval with resampling bias in nonlinear statistics.
        samples = float(x[0])+np.nanmean(samples)-samples
    return dict(zip(LABELS, (float(x[0]), *np.nanquantile(samples, (.025, .975)))))


def weighted(w, x, a, b=None):
    numerator = (x*a).sum(1, dtype='float64')
    denominator = (a if b is None else b).sum(1, dtype='float64')
    return ratio(w@numerator, w@denominator)


def point_cache(path):
    path = Path(path)
    meta = path.with_name(path.name.replace('positions_', 'eval_')).with_suffix('.json')
    j = json.loads(meta.read_text())
    with np.load(path) as f:
        if 'seq_ids' in f:
            np.testing.assert_array_equal(f['seq_ids'],np.arange(1024))
        loss = f['loss'].astype('float32').reshape(1024,SEQ)
    if 'eval_token_sha256' in j:
        assert j['eval_token_sha256']==TOK_SHA,meta
    expected = j.get('bands',{}).get('overall',{}).get('nll', j.get('overall',j.get('nll')))
    if isinstance(expected,dict):
        expected = expected['nll']
    assert expected is not None and abs(float(loss.mean())-expected)<.001,(meta,expected)
    return loss


def tokenizer_groups(y, rarity):
    p = EXP.parent.parent/'model_cache/Qwen3-0.6B-Base-official/tokenizer.json'
    t = json.loads(p.read_text())
    assert t['decoder']['type'] == 'ByteLevel'
    visible = list(range(33,127))+list(range(161,173))+list(range(174,256))
    codepoints = visible+list(range(256,256+256-len(visible)))
    order = visible+[b for b in range(256) if b not in visible]
    byte_value = dict(zip(map(chr,codepoints),order))
    vocab = {i:s for s,i in t['model']['vocab'].items()}
    ids = np.unique(y)
    words = []
    for i in ids:
        raw = vocab.get(int(i),'')
        word = bytes(byte_value[c] for c in raw).decode('utf-8',errors='replace')
        words.append(word.strip().casefold())
    word = np.zeros(EOS+1000, bool)
    function = word.copy()
    format_ = word.copy()
    transition = word.copy()
    word[ids] = [any(c.isalpha() for c in s) for s in words]
    function[ids] = [s in STOP for s in words]
    format_[ids] = [not s or not any(c.isalnum() for c in s) for s in words]
    transition[ids] = [s in TRANSITION or s in {',', ';', ':', '—', '–', '(', ')'} for s in words]
    # This role is a surface proxy. Definitions are fixed before comparing model NLL.
    return {'function_common_proxy':function[y] & (rarity < .8),
            'syntax_transition_proxy':transition[y],
            'rare_content_proxy':word[y] & ~function[y] & (rarity >= .8),
            'format_or_EOS':format_[y] | (y == EOS),
            'content_surface':word[y] & (y != EOS)}


def coverage_panel(out):
    if not (out/'teacher_EVAL_rest.npz').is_file():
        return None
    coverage = np.full((1024, SEQ, 3), -1, dtype=np.float32)
    for part in ('probe','rest'):
        with np.load(out/f'teacher_EVAL_{part}.npz') as f:
            coverage[f['seq_ids']] = f['coverage']
    return coverage


def base_inputs():
    y = np.load(DATA/'EVAL_tokens.npy', mmap_mode='r')[1:].reshape(1024, SEQ)
    bins = np.load(BINS, mmap_mode='r').reshape(1024, SEQ, 10)
    rarity = rare_flags()[y]
    return y, bins, rarity


def lifecycle(out, rows, y, bins, rarity):
    losses = {row['tag']:point_cache(row['loss']) for row in rows if row['loss']}
    if not losses:
        return
    w = draws(1024)
    strata = {'overall':np.ones_like(y, bool), 'rare_target':rarity >= .8,
              **tokenizer_groups(y, rarity)}
    strata.update({f'SAE_D{i+1:02d}':bins[:,:,i] for i in range(10)})
    strata.update({name:bins[:,:,lo:hi].sum(2) for name,lo,hi in
                   [('SAE_low',0,3), ('SAE_middle',3,7), ('SAE_high',7,10)]})
    coverage = coverage_panel(out)
    if coverage is not None:
        mass = coverage[...,2]
        valid = mass >= 0
        # A point mass at exact coverage makes quantiles degenerate. Use the
        # independently accumulated uncovered mass to split the aligned set.
        strata.update({'tree_high_cover':valid & (mass==0),
                       'tree_low_cover':valid & (mass>0),
                       'tree_contains_unseen':valid & (coverage[...,1]>0),
                       'tree_no_unseen':valid & (coverage[...,1]==0),
                       'tree_byte_unaligned':~valid})
        (out/'coverage_definition.json').write_text(json.dumps({
            'aligned_fraction':float(valid.mean()),
            'support':{k:int(v.sum()) for k,v in strata.items() if k.startswith('tree_')},
            'mass_metric':'positive activation fraction on Qwen3.5 features with build count < 20',
            'partition':'high coverage has zero uncovered mass; low coverage has any positive uncovered mass',
            'unseen_metric':'strictly positive activation mass on features absent from construction cache'},indent=2)+'\n')
    ref_250 = 'A0_262144000'
    refs = {row['tag']:f'A0_{row["tokens"]}' for row in rows}
    refs.update({'HD4-Oracle_250000000':ref_250,
                 'HD4-T_524288000':'A0_500000000','HD4-T_1000341504':'A0_1000000000',
                 'HD4-T_3000500224':'A0_3000000000'})
    result = []
    for row in rows:
        key = row['tag']
        if key not in losses:
            continue
        model,tokens,step = (row[k] for k in ('model','tokens','step'))
        other = refs[key]
        exact = other == f'A0_{tokens}'
        for slice_, mask in strata.items():
            total = int(mask.sum())
            for metric, v in [('nll', losses[key]),
                             *([('delta_vs_A0', losses[key]-losses[other])] if other in losses and model!=A0 else [])]:
                result.append(dict(model=model,tokens=tokens,step=step,slice=slice_,metric=metric,
                    panel='full EVAL',comparison=other if metric=='delta_vs_A0' else '',
                    alignment=('exact budget' if exact else 'nearby budget') if metric=='delta_vs_A0' else '',
                    sequences=1024,support=total,**summary(weighted(w,v,mask))))
    differences = [losses[f'{Q}_{t}']-losses[f'A0_{t}'] for t in (REF_TOK[0],REF_TOK[-1])]
    trajectory = {}
    for sl, a in strata.items():
        p0,p1 = [weighted(w,d,a) for d in differences]
        trajectory[sl] = p1-p0
        metrics = [('loss_of_advantage',p1-p0)]
        if np.quantile(p0[1:],.975)<0:
            metrics.append(('fraction_shrunk',ratio(p1-p0,-p0)))
        for metric,value in metrics:
            result.append(dict(model=Q,tokens=REF_TOK[-1],slice=sl,metric=metric,
                panel='full EVAL',comparison='500M to 3B vs A0',
                alignment='exact budget',sequences=1024,support=int(a.sum()),**summary(value)))
    cross = [('SAE_low','SAE_high'),('tree_low_cover','tree_high_cover'),
             ('tree_contains_unseen','tree_no_unseen'),
             ('rare_content_proxy','function_common_proxy')]
    for target,ref_label in cross:
        if target not in trajectory or ref_label not in trajectory:
            continue
        result.append(dict(model=Q,tokens=REF_TOK[-1],slice=target,
            metric='difference_of_decay',panel='full EVAL',comparison=ref_label,
            alignment='exact budget',sequences=1024,support=int(strata[target].sum()),
            **summary(trajectory[target]-trajectory[ref_label])))
    rare = strata['rare_target']
    total = np.ones_like(rare)
    for name,mask in [('rare_target',rare),('nonrare_target',~rare)]:
        value = weighted(w,differences[1]-differences[0],mask,total)
        result.append(dict(model=Q,tokens=REF_TOK[-1],slice=name,metric='overall_decay_contribution',
            panel='full EVAL',comparison='500M to 3B vs A0',alignment='exact budget',
            sequences=1024,support=int(mask.sum()),**summary(value)))
    ref = out/'A0_500000000_EVAL.npz'
    if ref.is_file():
        with np.load(ref) as f:
            ids = f['seq_ids']
            e = f['entropy']
        ew = draws(len(ids))
        q = np.quantile(e,[.25,.75])
        position = np.broadcast_to(np.arange(SEQ), e.shape)
        masks = {'entropy_low':e <= q[0],'entropy_high':e >= q[1],
                 'entropy_middle':(e>q[0]) & (e<q[1]),
                 'first_128_positions':position<128,'last_128_positions':position>=1920}
        for row in rows:
            tag = row['tag']
            if tag not in losses or refs[tag] not in losses or row['model']==A0:
                continue
            delt = losses[tag][ids]-losses[refs[tag]][ids]
            for sl,a in masks.items():
                result.append(dict(model=row['model'],tokens=row['tokens'],step=row['step'],slice=sl,
                    metric='delta_vs_A0',panel='shared 96 seq',comparison=refs[tag],
                    alignment='exact budget' if refs[tag]==f'A0_{row["tokens"]}' else 'nearby budget',
                    sequences=len(ids),support=int(a.sum()),**summary(weighted(ew,delt,a))))
    early = Path(__file__).resolve().parents[4]/'daily_research_reports/1128/a0_oracle_hd4t/source/1127_hier_teacher_50b/progress_1128/oracle_a0_3b/train.csv'
    if early.exists():
        with early.open() as handle:
            history = list(csv.DictReader(handle))
        t = [int(v['tokens']) for v in history]
        d = [float(v['delta']) for v in history]
        milestones = ((62652416,239), *MILE.items())
        for token,step in milestones:
            result.append(dict(model=Q,tokens=token,step=step,slice='overall',
                metric='training_delta_vs_A0',panel='historical smoothed train',comparison='A0 training',
                alignment='archived' if token in t else 'token interpolation',
                point=float(np.interp(token,t,d)),ci_lo='',ci_hi=''))
    write_csv(out/'lifecycle_nll_slices.csv',result)


def quadratic_rows(mat,w):
    return ((w@mat)*w).sum(1)


def exact_rank(x, ids, w):
    """Centered participation ratio using sequence-resampled cross-products."""
    if len(ids)<2:
        return np.full(len(w),np.nan)
    x = x.astype('float32')
    groups, ids = np.unique(ids, return_inverse=True)
    weights = w[:,groups]
    count = np.bincount(ids).astype('float32')
    n = weights@count
    group = np.eye(len(groups),dtype='float32')[:,ids]
    sums = group@x
    dots = x@x.T
    t0 = weights@(group@(x*x).sum(1))
    norm2 = ((weights@sums)**2).sum(1)
    frob = quadratic_rows(group@(dots**2)@group.T, weights)
    cross = (((weights@(sums@x.T))**2)*weights[:,ids]).sum(1)
    work = t0-ratio(norm2,n)
    sq = frob-2*ratio(cross,n)+ratio(norm2**2,n**2)
    return ratio(work**2,sq)


def load_rank_reference(model, layer, out, dev_high):
    file = out/f'{model.replace("+","_")}_500000000_DEV.npz'
    if not file.is_file():
        return None
    with np.load(file) as dev:
        x = dev[f'L{layer}_inp'].astype('float32')
    x = x[dev_high]
    if len(x)<16:
        return None
    # A fixed uncentered DEV subspace per architecture, never fit on EVAL.
    _, v = np.linalg.eigh(x.T@x)
    return v[:,-16:]


def emit_rows(result, base, metric, value, support, centered=False, **details):
    result.append(dict(**base,metric=metric,support=support,**details,
                       interval_method='centered bootstrap' if centered else 'percentile bootstrap',
                       **summary(value,centered)))


def time_comparisons(stats, result):
    for (model,tokens,layer,metric,arm),(ctx,end,support) in stats.items():
        if tokens!=REF_TOK[-1]:
            continue
        start = stats.get((model,REF_TOK[0],layer,metric,arm))
        if start is None:
            continue
        change = end-start[1]
        emit_rows(result,ctx,metric,change,min(support,start[2]),
                  arm=arm,comparison='3B minus 500M')
        if model==Q:
            for ref in (A0,N):
                before = stats.get((ref,REF_TOK[0],layer,metric,arm))
                after = stats.get((ref,REF_TOK[-1],layer,metric,arm))
                if before is not None and after is not None:
                    emit_rows(result,ctx,metric,change-(after[1]-before[1]),
                        min(support,before[2],after[2]),arm=arm,
                        comparison=f'Oracle change minus {ref} change')
                    emit_rows(result,ctx,metric,end-after[1],min(support,after[2]),arm=arm,
                        comparison=f'Oracle minus {ref} at 3B')


def internal(out, rows, rarity, dev_high):
    result = []
    compare = {}
    sample_stride = 4
    for row in rows:
        path = out/f'{row["tag"]}_EVAL.npz'
        if not path.is_file():
            continue
        print('internal',row['tag'],flush=True)
        with np.load(path) as p:
            seq, off = p['seq_ids'], p['offset']
            ref_seq,ref_off = chosen('EVAL')
            np.testing.assert_array_equal(seq,ref_seq)
            np.testing.assert_array_equal(off,ref_off)
            w = draws(len(seq))
            base = dict(model=row['model'],tokens=row['tokens'],step=row['step'],sequences=len(seq))
            for layer in (4,5,6,7):
                l = f'L{layer}'
                ctx = dict(**base,layer=layer)
                energy, merged, root = (p[f'{l}_{s}'] for s in ('energy','merged','root'))
                x, pull = p[f'{l}_inp'].astype('float32'),p[f'{l}_out']
                cancellation = weighted(w,energy,np.ones_like(energy),merged)
                emit_rows(result,ctx,'cancellation_ratio',cancellation,energy.size,expert='pooled')
                compare[(row['model'],row['tokens'],layer,'cancellation_ratio','pooled')] = (ctx,cancellation,energy.size)
                if np.any(root):
                    share = weighted(w,root,np.ones_like(root),energy)
                    emit_rows(result,ctx,'root_contribution_energy_share',share,energy.size,expert='root')
                    compare[(row['model'],row['tokens'],layer,'root_contribution_energy_share','root')] = (ctx,share,energy.size)
                basis = load_rank_reference(row['model'],layer,out,dev_high)
                if basis is not None:
                    hf_energy = ((x@basis)**2).sum(2)
                    x_energy = (x*x).sum(2)
                    emit_rows(result,ctx,'high_frequency_input_energy',
                        weighted(w,hf_energy,np.ones(energy.shape),x_energy),
                        energy.size,expert='fixed 500M DEV rank 16')
                selected = np.repeat(np.arange(len(seq)),len(off[::sample_stride]))
                v = pull[:,::sample_stride].reshape(-1,pull.shape[-1])
                emit_rows(result,ctx,'effect_rank_over_d',exact_rank(v,selected,w)/pull.shape[-1],
                          len(v),centered=True,expert='merged')
                for key in p.files:
                    if key.startswith(f'{l}_e') and key.endswith('_local'):
                        loc = p[key]
                        expert = key.split('_')[1]
                        if basis is not None and len(loc)>=12:
                            pos = loc//len(off)
                            a = np.bincount(pos,weights=hf_energy.ravel()[loc],minlength=len(seq))
                            b = np.bincount(pos,weights=x_energy.ravel()[loc],minlength=len(seq))
                            emit_rows(result,ctx,'high_frequency_input_energy',
                                      ratio(w@a,w@b),len(loc),expert=expert)
                        take = loc%len(off)%sample_stride==0
                        if take.sum()<12:
                            continue
                        v = p[key[:-6]+'_vec'][take]
                        seq_loc = loc[take]//len(off)
                        emit_rows(result,ctx,'effect_rank_over_d',exact_rank(v,seq_loc,w)/v.shape[-1],
                                  len(v),centered=True,expert=expert)
            gw = draws(len(p['grad_ids']))
            g = p['grad_gram']
            for a,b,metric in ((0,1,'cos_rc'),(2,3,'cos_low_high_SAE')):
                sq = quadratic_rows(g[a,a],gw)*quadratic_rows(g[b,b],gw)
                ctx = dict(**(base|{'sequences':len(p['grad_ids'])}),layer=7)
                cos = ratio(quadratic_rows(g[a,b],gw),np.sqrt(np.maximum(sq,0.)))
                support = len(gw[0])*SEQ
                emit_rows(result,ctx,metric,cos,support,centered=True,expert='all W_down 64 columns/expert')
                compare[(row['model'],row['tokens'],7,metric,'all W_down 64 columns/expert')] = (ctx,cos,support)
            if row['model']==Q:
                leaf = p['L7_ids'][...,-1]
                r = rarity[seq]
                nll = p['loss']
                ref = next((a for a in rows if a['model']==A0 and
                            a['tokens']==row['tokens'] and a['loss']),None)
                delta = nll-point_cache(ref['loss'])[seq] if ref is not None else None
                all_bands = np.zeros_like(leaf,dtype=np.int8)
                for e in np.unique(leaf):
                    idx=np.flatnonzero(leaf==e)
                    order = idx[np.argsort(r.ravel()[idx],kind='stable')]
                    all_bands.ravel()[order] = np.minimum(4,np.arange(len(idx))*5//len(idx))+1
                ctx=dict(**base,layer=7)
                for e in ['pooled',*np.unique(leaf)]:
                    for q in range(1,6):
                        mask = (all_bands==q)&((leaf==e) if e!='pooled' else True)
                        emit_rows(result,ctx,'within_leaf_nll',weighted(w,nll,mask),
                                  int(mask.sum()),expert=e,quintile=q)
                        if delta is not None:
                            emit_rows(result,ctx,'within_leaf_delta_vs_A0',weighted(w,delta,mask),
                                      int(mask.sum()),expert=e,quintile=q)
    time_comparisons(compare,result)
    write_csv(out/'internal_pathologies_traj.csv',result)


def feature_frequency(out):
    path = out/'e16_dev_frequency.npy'
    if not path.exists():
        count = np.zeros(30000,dtype='int64')
        for file in sorted((TREE/'shards').glob('DEV_*.npz')):
            with np.load(file) as f:
                idx = f['indices'][f['values']>0]
                count += np.bincount(idx,minlength=len(count))
        if not count.sum():
            raise ValueError('Missing frozen DEV SAE events')
        np.save(path,count)
    return np.load(path)


def document_frequency(out):
    path = out/'e16_eval_document_frequency.npy'
    if not path.is_file():
        tokens = np.load(DATA/'EVAL_tokens.npy',mmap_mode='r')[:-1]
        assert tokens.size==1024*SEQ
        assert (tokens==EOS).sum()>20, 'Frozen EVAL document boundary token is missing'
        doc = np.zeros(tokens.size,dtype='int64')
        doc[1:] = np.cumsum(tokens[:-1]==EOS)
        pairs = []
        files = sorted((TREE/'shards').glob('EVAL_*.npz'))
        assert len(files)==32
        for j,file in enumerate(files):
            with np.load(file) as f:
                idx = f['indices']
                valid = f['values']>0
                doc_ids = doc[j*32*SEQ:(j+1)*32*SEQ]
                pack = (doc_ids[:,None]*30000+idx)[valid]
                pairs.append(np.unique(pack))
        feature = np.unique(np.concatenate(pairs))%30000
        np.save(path,np.bincount(feature,minlength=30000))
    return np.load(path)


def membership_counts(fids, valid, routes, experts, feature_count):
    seqs, _, k = routes.shape
    tensor = np.zeros((seqs,feature_count,experts),dtype='float32')
    for s in range(seqs):
        seen = valid[s]
        token = np.nonzero(seen)[0]
        labels = fids[s][seen,None]*experts+routes[s][token]
        tensor[s] = np.bincount(labels.ravel(),minlength=feature_count*experts).reshape(feature_count,experts)/k
    return tensor


def specialization(count, load, w, pairs):
    result = np.empty((len(w),4),np.float64)
    feature_n, expert_n = count.shape[1:]
    for start in range(0,len(w),24):
        sl = slice(start,min(start+24,len(w)))
        cw = (w[sl]@count.reshape(len(count),-1)).reshape(-1,feature_n,expert_n)
        lw = w[sl]@load
        freq = cw.sum(2)
        p = ratio(cw,freq[:,:,None])
        lift = ratio(p,ratio(lw,lw.sum(1,keepdims=True))[:,None,:])
        profile = ratio(cw,lw[:,None,:])
        c = np.nan_to_num(p,nan=-1).max(2)
        l = np.nan_to_num(lift,nan=-1).max(2)
        n_eff = ratio(1,(p**2).sum(2))
        wj = []
        for i,j in pairs:
            j1,j2 = profile[:,:,i],profile[:,:,j]
            wj.append(ratio(np.minimum(j1,j2).sum(1), np.maximum(j1,j2).sum(1)))
        result[sl] = np.stack((np.nanmedian(np.where(c>=0,c,np.nan),1),
            np.nanmedian(np.where(l>=0,l,np.nan),1),np.nanmedian(n_eff,1),
            np.nanmean(np.stack(wj),0)),1)
    return result


def readout(dev_x, dev_y, eval_x, eval_y, w):
    def standard(x):
        return x / np.maximum(np.linalg.norm(x,axis=2,keepdims=True),1e-8)
    x = standard(dev_x).reshape(-1,dev_x.shape[-1])
    v = standard(eval_x)
    mu = x.mean(0)
    x -= mu
    y = np.eye(16,dtype='float32')[dev_y.flatten()]
    prior = y.mean(0)
    reg = 2.
    cov = x.T@x
    cov.flat[::len(cov)+1] += reg
    coef = np.linalg.solve(cov, x.T@(y-prior))
    prediction = ((v-mu)@coef+prior).argmax(2)
    both = prediction==eval_y
    hit = weighted(w,both,np.ones_like(both))
    by_class = []
    for k in np.unique(eval_y):
        by_class.append(weighted(w,both,eval_y==k))
    majority = prior.argmax()
    return hit,np.nanmean(by_class,axis=0),weighted(w,eval_y==majority,np.ones_like(both))


def unbiased_path(out, split, offsets):
    with np.load(out/f'teacher_{split}_probe.npz') as f:
        votes = f['votes'][:,offsets,:15]
    leaf = np.zeros(votes.shape[:2],dtype=np.int32)
    for start in (0,1,3,7):
        delta = np.take_along_axis(votes,(start+leaf)[...,None],axis=2)[...,0]
        leaf = 2*leaf+(delta>0)
    return leaf


def microscope(out, rows, dev_freq, eval_ids, eval_valid):
    seq, offset = chosen('EVAL')
    dev_seq, dev_offset = chosen('DEV')
    eval_docs = document_frequency(out)
    reliable = eval_docs>=20
    quartiles = np.quantile(eval_docs[reliable], (.25,.75))
    e_count = np.bincount(eval_ids[eval_valid],minlength=len(dev_freq))
    eligible = np.flatnonzero(reliable & (dev_freq>0) & (e_count>=20) & (eval_docs<=quartiles[1]))
    ordering = eligible[np.argsort(eval_docs[eligible],kind='stable')]
    rng = np.random.default_rng(SEED)
    splits = np.array_split(ordering,8)
    focus = np.sort(np.concatenate([rng.choice(s,min(24,len(s)),replace=False) for s in splits]))
    remap = np.full(len(dev_freq),-1,dtype=np.int32)
    remap[eligible] = np.arange(len(eligible))
    all_ids = remap[eval_ids]
    all_ok = eval_valid & (all_ids>=0)
    focus_index = np.searchsorted(eligible,focus)
    tail_index = focus_index[eval_docs[focus]<=quartiles[0]]
    assert len(focus)>1
    permutations = np.stack([rng.permutation(SEQ) for _ in seq])
    w = draws(len(seq))
    teacher = out/f'{Q}_500000000_EVAL.npz'
    teacher_dev = out/f'{Q}_500000000_DEV.npz'
    if teacher.is_file() and teacher_dev.is_file():
        with np.load(teacher) as t,np.load(teacher_dev) as td:
            eval_y = t['L7_ids'][:,offset,-1]
            dev_y = td['teacher_leaf'][:,dev_offset]
        eval_fixed = unbiased_path(out,'EVAL',offset)
        dev_fixed = unbiased_path(out,'DEV',dev_offset)
    else:
        eval_y = dev_y = None
    result, per_feature = [], []
    compare = {}
    for row in rows:
        path = out/f'{row["tag"]}_EVAL.npz'
        if not path.is_file():
            continue
        print('microscope',row['tag'],flush=True)
        with np.load(path) as p:
            np.testing.assert_array_equal(p['seq_ids'],seq)
            ctx = dict(model=row['model'],tokens=row['tokens'],step=row['step'],sequences=len(seq))
            for layer in (6,7):
                routes = p[f'L{layer}_ids'].astype(np.int32)
                if row['model'] in (Q,H):
                    routes = routes[...,-1:]
                    experts = 16
                elif row['model']==N:
                    experts = 16
                else:
                    experts = int(routes.max())+1
                shuffled = routes[np.arange(len(seq))[:,None],permutations]
                counts = membership_counts(all_ids,all_ok,routes,experts,len(eligible))
                null = membership_counts(all_ids,all_ok,shuffled,experts,len(eligible))
                loads = np.stack([np.bincount(r.ravel(),minlength=experts)/r.shape[1] for r in routes]).astype(np.float32)
                np.testing.assert_array_equal(loads,
                    np.stack([np.bincount(r.ravel(),minlength=experts)/r.shape[1] for r in shuffled]))
                utilized = loads.sum(0)>0
                epairs = [(i,j) for i in np.flatnonzero(utilized) for j in np.flatnonzero(utilized) if i<j]
                if not epairs:
                    continue
                r = specialization(counts[:,focus_index],loads,w,epairs)
                s = specialization(null[:,focus_index],loads,w,epairs)
                tail_r = specialization(counts[:,tail_index],loads,w,epairs)
                tail_s = specialization(null[:,tail_index],loads,w,epairs)
                for j,name in enumerate(('C_f','L_f','N_eff','weighted_jaccard')):
                    for arm,x in [('native',r),('same_load_shuffle',s),('native_minus_shuffle',r-s)]:
                        joint = dict(**ctx,layer=layer)
                        emit_rows(result,joint,name,x[:,j],len(focus),arm=arm,
                                  centered=True,eligible_features=len(eligible),expert_pool=experts)
                        compare[(row['model'],row['tokens'],layer,name,arm)] = (joint,x[:,j],len(focus))
                    for arm,x in [('reliable_tail_native',tail_r),('reliable_tail_shuffle',tail_s),
                                  ('reliable_tail_minus_shuffle',tail_r-tail_s)]:
                        emit_rows(result,joint,name,x[:,j],len(tail_index),arm=arm,centered=True,
                                  eligible_features=int((eval_docs[eligible]<=quartiles[0]).sum()),expert_pool=experts)
                        compare[(row['model'],row['tokens'],layer,name,arm)] = (joint,x[:,j],len(tail_index))
                for arm, cc in [('native',counts),('same_load_shuffle',null)]:
                    total = cc.sum(0)
                    p_e_given_f = ratio(total,total.sum(1,keepdims=True))
                    p_e = ratio(loads.sum(0), loads.sum())
                    max_p = p_e_given_f.max(1)
                    lift = ratio(p_e_given_f,p_e).copy()
                    lift[~np.isfinite(lift)]=0
                    n_eff = ratio(1,(p_e_given_f**2).sum(1))
                    panel = np.isin(eligible,focus)
                    for j,f in enumerate(eligible):
                        per_feature.append(dict(**ctx,layer=layer,arm=arm,feature=int(f),
                            dev_token_events=int(dev_freq[f]),probe_token_events=int(e_count[f]),
                            eval_document_support=int(eval_docs[f]),reliable_tail=bool(eval_docs[f]<=quartiles[0]),
                            on_monitor_panel=bool(panel[j]),
                            principal_expert=int(p_e_given_f[j].argmax()),C_f=float(max_p[j]),
                            L_f=float(lift[j].max()),N_eff=float(n_eff[j])))
            dev = out/f'{row["tag"]}_DEV.npz'
            if dev.is_file() and dev_y is not None:
                with np.load(dev) as pd:
                    np.testing.assert_array_equal(pd['seq_ids'],dev_seq)
                    a,b = pd['L7_inp'].astype('float32'),p['L7_inp'].astype('float32')
                for target,train_labels,test_labels in [('native',dev_y,eval_y),
                    ('fixed_zero_bias_target',dev_fixed,eval_fixed)]:
                    x = readout(a,train_labels,b,test_labels,w)
                    for label,stat in zip(('path_probe_accuracy','path_probe_balanced_accuracy','path_majority_reference'),x):
                        joint = dict(**ctx,layer=7)
                        emit_rows(result,joint,label,stat,eval_y.size,arm=target)
                        compare[(row['model'],row['tokens'],7,label,target)] = (joint,stat,eval_y.size)
            if row['model']==Q and eval_y is not None:
                equal=p['L7_ids'][:,offset,-1]==eval_y
                emit_rows(result,dict(**ctx,layer=7),'native_path_agreement',weighted(w,equal,np.ones_like(equal)),
                    equal.size,arm='native')
    time_comparisons(compare,result)
    write_csv(out/'sae_microscope_traj.csv',result)
    write_csv(out/'sae_per_feature.csv',per_feature)
    (out/'sae_monitor_feature_panel.json').write_text(json.dumps({
        'frequency_quartiles_for_reliable_features':quartiles.tolist(),
        'eval_reliable':int(reliable.sum()),'eval_eligible':len(eligible),'monitor_feature_ids':focus.tolist(),
        'sequence_ids':seq.tolist(),'reliable_tail_feature_ids':focus[eval_docs[focus]<=quartiles[0]].tolist(),
        'exclusion':'fewer than 20 distinct EOS-separated EVAL documents, top EVAL document frequency quartile, or fewer than 20 monitoring probe token events'
        },indent=2)+'\n')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out',default=OUT,type=Path)
    p.add_argument('--section',choices=('all','lifecycle','internal','sae'),default='all')
    a = p.parse_args()
    rows = json.loads((a.out/'checkpoint_paths.json').read_text())
    y,bins,rare = base_inputs()
    if a.section in ('all','lifecycle'):
        lifecycle(a.out,rows,y,bins,rare)
    if a.section in ('all','internal','sae'):
        f = feature_frequency(a.out)
        if a.section in ('all','internal'):
            seq,offset = chosen('DEV')
            ids,v = e16_split('DEV',seq)
            high_count = (v[:,offset] & (f[ids[:,offset]]>=np.quantile(f[f>0],.70))).sum(2)
            high = high_count >= np.quantile(high_count,.75)
            internal(a.out,rows,rare,high)
        if a.section in ('all','sae'):
            ids,v = e16_split('EVAL',chosen('EVAL')[0])
            microscope(a.out,rows,f,ids,v)


if __name__=='__main__':
    main()
