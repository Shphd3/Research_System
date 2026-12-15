"""Finite head/tail interventions on immutable, independently trained E06 checkpoints."""
import argparse
import fcntl
import hashlib
import importlib.util
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path('/data/250010109/MoE_Router/experiments/1203_attention_encoder_split')
ARMS = ('dense_narrow', 'pre_e4', 'post_e4', 'sharedkv_dense', 'sharedkv_pre_e4', 'sharedkv_post_e4')
SEEDS = (17, 29, 43)
GROUPS = ('head', 'tail')
RADII = (.03, .12)


def read(path):
    return json.loads(path.read_text())


def hash_bytes(data):
    return hashlib.sha256(data).hexdigest()


def file_hash(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for b in iter(lambda: stream.read(1 << 20), b''):
            digest.update(b)
    return digest.hexdigest()


def save(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def stratum_rows(rng, total, n):
    bounds = np.arange(n+1) * total // n
    return rng.integers(bounds[:-1], bounds[1:])


def build_data(root, family):
    long = family == 'long'
    fitted = 4194304 if long else 1048576
    sizes = {'seq': 128, 'vocab': 151936, 'fitted': fitted, 'steps': 2048 if long else 512}
    if long:
        conf = read(root / 'long_local' / 'receipts' / 'preflight.json')
        source = {name: {'resolved':conf[stub+'_source'], 'sha256':conf[stub+'_file_sha256']}
                  for name,stub in [('train','train'),('validation','val')]}
        expected = read(root / 'long_local' / 'dense_wide_97' / 'config.json')['data']
    else:
        source = read(root / 'receipts' / 'paired_data_preflight.json')['rows']
        expected = read(root / 'receipts' / 'formal_eval_preflight.json')
    train = np.memmap(source['train']['resolved'], dtype='<u4', mode='r')
    val = np.memmap(source['validation']['resolved'], dtype='<u4', mode='r')
    seq = sizes['seq']
    nval = (len(val)-1) // seq
    std_val = stratum_rows(np.random.default_rng(20261203), nval, 512 if long else 1024)
    if hash_bytes((std_val*seq).astype('<i8').tobytes()) != expected['val_offsets_sha256']:
        raise ValueError('Standard validation windows disagree with formal checking receipt')
    forbidden = std_val.copy()
    if long:
        short_diag=read(root/'interference'/'samples.json')['splits']['validation']['absolute_rows']
        short_std=stratum_rows(np.random.default_rng(20261203), nval, 1024)
        forbidden=np.concatenate([forbidden,short_diag,short_std])
    excluded = set((forbidden[:,None] + np.arange(-1,2)).flatten().tolist())
    seed = 9733 if long else 9732
    rng = np.random.default_rng(seed)
    # One row per fixed stratum, drawing again inside that stratum on collision with evaluation.
    vd = np.arange(49) * nval // 48
    vr = []
    for a,b in zip(vd,vd[1:]):
        r = int(rng.integers(a,b))
        while r in excluded:
            r = int(rng.integers(a,b))
        vr.append(r)
    tr = np.arange(sizes['fitted'] // seq + 1, sizes['fitted'] // seq + 33)
    counts = np.bincount(train[1:sizes['fitted']+1], minlength=sizes['vocab'])
    if hash_bytes(counts.astype('<i8').tobytes()) != expected['train_count_vector_sha256']:
        raise ValueError('Token bins disagree with fitted-prefix count receipt')
    seen = np.flatnonzero(counts)
    head = seen[np.lexsort((seen,-counts[seen]))[:256]]
    bins = np.full(len(counts),2,dtype=int)
    bins[(counts>0)&(counts<=10)] = 1
    bins[head] = 0
    md = dict(sizes=sizes, fitted_count_sha256=hash_bytes(counts.astype('<i8').tobytes()),
              standard_val_offsets_sha256=hash_bytes((std_val*seq).astype('<i8').tobytes()),
              sources=source, sample_seed=seed, radius_L2=list(RADII), family=family,
              arms=('dense_narrow','pre_e4','post_e4') if long else ARMS, seeds=(97,109) if long else SEEDS,
              absolute_token_offset_convention='zero based in named bin, each y at row*seq+position+1', splits={})
    data = {}
    for key,source_bin,rows,cap in [('gradient',train,tr,128),('validation',val,np.array(vr),256)]:
        windows = np.array(source_bin[rows[:,None]*seq+np.arange(seq+1)],dtype=np.int64)
        targets = windows[:,1:]
        choice = np.full(targets.shape,-1,dtype=np.int64)
        md_rows = {'absolute_rows': rows.tolist(), 'ids_and_positions': {}}
        cap = min(cap, *(int(np.count_nonzero(bins[targets] == code)) for code in (0,1)))
        for code,label in enumerate(GROUPS):
            candidates = np.flatnonzero((bins[targets] == code).ravel())
            if not len(candidates):
                raise ValueError(f'No {label} positions for {key}')
            ix = np.sort(rng.choice(candidates, min(cap,len(candidates)), replace=False))
            r,j = np.unravel_index(ix,targets.shape)
            choice[r,j] = code
            md_rows['ids_and_positions'][label] = dict(eligible=len(candidates), selected=len(ix),
                records=[[int(rows[u]),int(v),int(rows[u]*seq+v+1),int(targets[u,v])] for u,v in zip(r,j)])
        md_rows['packed_windows_le_u32_sha256'] = hash_bytes(windows.astype('<u4').tobytes())
        md['splits'][key] = md_rows
        data[key]=(torch.from_numpy(windows[:,:-1].copy()),torch.from_numpy(targets.copy()),torch.from_numpy(choice))
    return md,data


def load_source(path):
    s = importlib.util.spec_from_file_location('e06_intervention_train', path)
    module = importlib.util.module_from_spec(s)
    s.loader.exec_module(module)
    return module


@torch.no_grad()
def prepare_prefix(model, data, bs=4):
    ids, target, group = data
    chunks=[]
    for off in range(0, len(ids), bs):
        xids=ids[off:off+bs]
        x=model.embed(xids)+model.pos(torch.arange(xids.shape[1],device=xids.device))
        for block in model.blocks[:model.boundary]:
            x=block(x,xids,None,None,None)
        kv=model.mem_kv(model.mem_norm(x)).chunk(2,dim=-1) if model.mem_kv is not None else None
        select = group[off:off+bs]>=0
        chunks.append((x,xids,kv,select,target[off:off+bs][select],group[off:off+bs][select]))
    return chunks


def selected_loss(model,chunk):
    x,ids,kv,selected,y,group=chunk
    for block in model.blocks[model.boundary:]:
        x=block(x,ids,kv,None,None)
    hidden=model.norm(x)[selected]
    logits=F.linear(hidden,model.embed.weight)
    return F.cross_entropy(logits,y,reduction='none'),group


def gradients(model,chunks,params):
    totals = [int(sum((c[-1]==i).sum().item() for c in chunks)) for i in range(2)]
    grads = [[torch.zeros_like(p) for p in params] for _ in GROUPS]
    for chunk in chunks:
        losses,cls = selected_loss(model,chunk)
        for i in range(2):
            ix = cls==i
            if ix.any():
                current = torch.autograd.grad(losses[ix].double().sum()/totals[i], params, retain_graph=(i==0))
                for total,cur in zip(grads[i],current):
                    total.add_(cur)
    return [torch.cat([g.flatten() for g in gs]) for gs in grads]


@torch.no_grad()
def score(model,chunks):
    whole=[[] for _ in GROUPS]
    for chunk in chunks:
        loss,group = selected_loss(model,chunk)
        for g in range(2):
            whole[g].append(loss[group==g].double())
    return [torch.cat(x) for x in whole]


@torch.no_grad()
def restore_shift(params, originals, direction, length):
    for p,orig,part in zip(params, originals, direction.split([p.numel() for p in params])):
        p.copy_(orig + length * part.view_as(p))


def intervene(model,data):
    model.eval().requires_grad_(False)
    names = [f'blocks.{i}.{k}.weight' for i in range(model.boundary,len(model.blocks)) for k in ('q_common','out')]
    params = [dict(model.named_parameters())[n].requires_grad_(True) for n in names]
    orig = [p.detach().clone() for p in params]
    train_c,val_c=[prepare_prefix(model,data[k]) for k in ('gradient','validation')]
    base=score(model,val_c)
    gtrain=gradients(model,train_c,params)
    gval=gradients(model,val_c,params)
    wnorm=sum(float(x.double().square().sum()) for x in orig)**.5
    result={'target_parameters': names, 'target_numel':sum(p.numel() for p in params), 'parameter_norm':wnorm,
            'validation_baseline': {name:float(v.mean()) for name,v in zip(GROUPS,base)},'directions':{}}
    for name,grad in zip(GROUPS,gtrain):
        norm=grad.double().norm(); direction=-grad/norm
        dot=[float(torch.dot(direction.double(),g.double())) for g in gval]
        result['directions'][name]=report={'train_grad_norm':float(norm),'validation_cosine_with_train_gradient':
            dict(zip(GROUPS,[-dp/float(g.double().norm()) for g,dp in zip(gval,dot)])),
            'validation_predicted_derivative_along_descent':dict(zip(GROUPS,dot)), 'radii':{}}
        for radius in RADII:
            changes={}
            for sign,label in [(1,'descent'),(-1,'ascent')]:
                restore_shift(params,orig,direction,radius*sign)
                vals=score(model,val_c)
                deltas=[v-b for v,b in zip(vals,base)]
                changes[label]={n:{'mean_delta_nll':float(d.mean()),'improved':int((d<0).sum()),
                    'n':len(d),'delta_nll_by_selected_position':d.tolist()} for n,d in zip(GROUPS,deltas)}
            changes['central_derivative']={n:(changes['descent'][n]['mean_delta_nll']-
                               changes['ascent'][n]['mean_delta_nll'])/(2*radius) for n in GROUPS}
            report['radii'][str(radius)]=changes
    restore_shift(params,orig,direction,0.)
    if any(not torch.equal(p,o) for p,o in zip(params,orig)):
        raise RuntimeError('Parameter restore check failed')
    return result


def check_full_logits(model,data):
    # Check end-to-end full-vocabulary losses against the original forward on one complete row.
    tiny=tuple(v[:1] for v in data['gradient'])
    x,y,g=tiny
    if not (g>=0).any():
        tiny=(x,y,torch.zeros_like(g))
    with torch.no_grad():
        c=prepare_prefix(model,tiny)[0]
        direct=F.cross_entropy(model(tiny[0])[c[3]],c[4],reduction='none')
        alt,_=selected_loss(model,c)
    err=float((direct-alt).abs().max())
    if err>1e-4:
        raise RuntimeError(f'Full forward parity max absolute NLL error {err}')
    return err


def run_one(final, source, out, metadata, data):
    chk=torch.load(final,map_location='cpu',weights_only=True,mmap=True)
    args=SimpleNamespace(**chk['args'])
    sizes=metadata['sizes']
    if (args.steps,args.batch,args.seq,args.vocab,chk['tokens'],chk['step']) != (sizes['steps'],16,128,151936,sizes['fitted'],sizes['steps']):
        raise ValueError('Expected full real E06 endpoint')
    if chk['data']['train_count_vector_sha256'] != metadata['fitted_count_sha256'] or chk['data']['val_offsets_sha256'] != metadata['standard_val_offsets_sha256']:
        raise ValueError('Training or evaluation data identity mismatch')
    model=source.LM(args)
    model.load_state_dict(chk['model']);del chk
    err=check_full_logits(model,data)
    start=time.perf_counter(); measurement=intervene(model,data)
    result={'arm':args.arm,'seed':args.seed,'step':args.steps,'tokens':sizes['fitted'],'device':'cpu','dtype':'float32',
            'threads':torch.get_num_threads(),'seconds':time.perf_counter()-start,'torch':str(torch.__version__),
            'checkpoint_path':str(final),'checkpoint_sha256':file_hash(final),'subset_full_forward_max_nll_diff':err,
            'model_source_sha256':file_hash(Path(source.__file__)),'interference_source_sha256':file_hash(Path(__file__)),
            'field_definition':'(positive descent delta_nll = intervention worsens group loss)',**measurement}
    save(out,result)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--watch',action='store_true')
    p.add_argument('--family',choices=('short','long'),default='short')
    p.add_argument('--smoke',action='store_true',help='Only test numerical parity on untrained CPU model; no scientific measurements')
    args=p.parse_args();torch.set_num_threads(args.threads);torch.set_num_interop_threads(1)
    root=args.root; long=args.family=='long'
    out=root/('interference_long' if long else 'interference');out.mkdir(exist_ok=True)
    metadata,data=build_data(root,args.family);save(out/'samples.json',metadata)
    if args.smoke:
        src=load_source(Path(__file__).with_name('train.py'))
        mod=src.LM(SimpleNamespace(seed=17,arm='pre_e4',width=128,wide_width=192,layers=4,vocab=151936,head_dim=32,seq=128))
        err=check_full_logits(mod,data)
        small={k:tuple(x[:2] for x in v) for k,v in data.items()}
        for split,(x,y,g) in small.items():
            if not all((g==i).any() for i in (0,1)):
                raise ValueError(f'Smoke needs both strata {split}')
        m=intervene(mod,small)
        save(out/'smoke.json',dict(status='ENGINEERING ONLY synthetic initial parameters',
            max_abs_diff=err,num_params=m['target_numel'],real_prefix_bins_verified=True))
        return
    paths=[(f'{arm}_s{seed}', (root/'long_local'/f'{arm}_{seed}' if long else root/'runs'/f'{arm}_s{seed}')/'final.pt')
           for arm in metadata['arms'] for seed in metadata['seeds']]
    while True:
        for name,final in paths:
            dest=out/(name+'.json')
            if dest.is_file() or not final.is_file():
                continue
            with (root/'interference'/'cpu.lock').open('a+') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                if dest.is_file():
                    continue
                src=load_source((root/'long_local' if long else root)/'source'/'train.py')
                r=run_one(final,src,dest,metadata,data)
                head=r['directions']['head']['radii']['0.03']['descent']
                print(name,{g:head[g]['mean_delta_nll'] for g in GROUPS},flush=True)
        complete=all((out/(name+'.json')).is_file() for name,_ in paths)
        save(out/'progress.json',dict(complete=complete, completed=[name for name,_ in paths if (out/(name+'.json')).is_file()],
             waiting=[name for name,_ in paths if not (out/(name+'.json')).is_file()]))
        if complete or not args.watch:
            return
        time.sleep(30)


if __name__=='__main__':
    main()
