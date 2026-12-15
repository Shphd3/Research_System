"""Train answer-position Q/V adapters on frozen, two-branch L13 attention."""
import argparse
import copy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path('/data/250010109/MoE_Router/experiments/1201_spectral_training')
SAE_FILE = ROOT/'reasoning'/'C0'/'clusters'/'sae.pt'
FAMILIES = np.array([0, 2, 3, 1, 1, 3, 2, 0, 2, 0, 1, 3, 3, 1, 0, 2])
FREQUENCIES = np.array([16, 8, 3, 1, 8, 16, 1, 3, 3, 1, 16, 8, 1, 3, 8, 16])


def dump(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))
    os.replace(tmp, path)


def save_state(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    torch.save(value, tmp)
    os.replace(tmp, path)


def npz(path):
    with np.load(path, allow_pickle=False) as f:
        return dict(f)


def panel_name(split,hint,endpoint=False):
    return split+('_oracle' if endpoint else '')+('_hint' if hint else '')+'.npz'


def open_panel(root, split, hint, endpoint=False):
    return npz(root/panel_name(split,hint,endpoint))


def prefix(panel, ix, device):
    lens = panel['lengths'][ix].astype(np.int64)
    ids = panel['input_ids'][ix, :lens.max()].astype(np.int64)
    return torch.from_numpy(ids).to(device), torch.from_numpy(lens).to(device)


def stable_random_groups(seed):
    rng = np.random.default_rng(seed + 70011)
    while True:
        table = np.zeros(16, dtype=int)
        for freq in (1, 3, 8, 16):
            table[FREQUENCIES == freq] = rng.permutation(4)
        if not np.array_equal(table[:, None] == table[None, :], FAMILIES[:, None] == FAMILIES[None, :]):
            return table


class RankUpdate(nn.Module):
    def __init__(self, output_size, rank):
        super().__init__()
        self.down = nn.Linear(1024, rank, bias=False)
        self.up = nn.Linear(rank, output_size, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return self.up(self.down(x.float())).to(x.dtype)


class Reread(nn.Module):
    def __init__(self, rank):
        super().__init__()
        self.q = RankUpdate(2048, rank)
        self.v = RankUpdate(1024, rank)

    def forward(self, x, target):
        return self.q(x[torch.arange(len(x), device=x.device), target]), self.v(x)


class Bank(nn.Module):
    def __init__(self, group, seed):
        super().__init__()
        torch.manual_seed(seed)
        self.readout = group == 'readout'
        n = 1 if group in ('shared','wide_shared') else 4
        entry = RankUpdate(1024, 10) if self.readout else Reread(16 if group=='wide_shared' else 4)
        self.entries = nn.ModuleList([copy.deepcopy(entry) for _ in range(n)])

    def callback(self, model, routes):
        def delta(x, lengths):
            if self.readout:
                y = model.attn.tail_write_current
                diff = torch.zeros_like(y)
            else:
                q = x.new_zeros(len(x), 2048)
                v = x.new_zeros(len(x), x.shape[1], 1024)
            for e, adapter in enumerate(self.entries):
                idx = torch.nonzero(routes == e, as_tuple=True)[0]
                if not len(idx):
                    continue
                if self.readout:
                    diff = diff.index_copy(0, idx, adapter(y[idx]))
                else:
                    qe, ve = adapter(x[idx], lengths[idx] - 1)
                    q = q.index_copy(0, idx, qe)
                    v = v.index_copy(0, idx, ve)
            if self.readout:
                return diff
            return model.attn.expert_forward(x, lengths, q, v)
        return delta


@torch.no_grad()
def prepare_router(model, panels, args):
    """Fit four centers on frozen TRAIN outputs; emit sample/load controls by split."""
    from sklearn.cluster import KMeans
    from threadpoolctl import threadpool_limits
    sparse = args.group.startswith('sae_')
    if sparse and (args.hint or args.endpoint or args.base_checkpoint is not None):
        raise ValueError('Dictionary is fitted to no-hint C at step zero')
    kind='sae' if sparse else ('hint' if args.hint else 'plain')
    folder=args.out/'routers'/(kind+('_endpoint' if args.endpoint else ''))
    folder.mkdir(parents=True, exist_ok=True)
    checkpoint_key = sha(args.base_checkpoint) if args.base_checkpoint else 'C-at-step-0'
    identity = {
        'checkpoint': checkpoint_key,
        'data': {s: sha(args.data / panel_name(s,args.hint,args.endpoint)) for s in panels},
        'n_centers': 4, 'kmeans_seed': 713, 'feature': 'raw_L13_projected_tail_write_at_last_prefix'
    }
    if sparse:
        identity.update(feature='SAE2048_TopK16_L13_tail_write',dictionary_sha256=sha(SAE_FILE))
    with (folder/'prepare.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        stamp = folder/'identity.json'
        if stamp.exists():
            if json.loads(stamp.read_text()) != identity:
                raise ValueError('Router cache provenance mismatch')
            return npz(folder/'assignments.npz')
        start = time.monotonic()
        results = {}
        dictionary = None
        if sparse:
            from reasoning_clusters import Dictionary
            dictionary = Dictionary(1024).to(args.device)
            dictionary.load_state_dict(torch.load(SAE_FILE,map_location=args.device,weights_only=True))
            dictionary.requires_grad_(False).eval()
        for split, panel in panels.items():
            chunks = []
            for off in range(0, len(panel['labels']), args.eval_batch):
                ix = np.arange(off, min(off+args.eval_batch, len(panel['labels'])))
                ids, lens = prefix(panel, ix, args.device)
                features = model.features(ids, lens)['tail_write'].detach().float()
                if dictionary is not None:
                    features = dictionary.code(features)
                chunks.append(features.cpu().numpy())
            features = np.concatenate(chunks)
            if split == 'train':
                with threadpool_limits(limits=3):
                    estimator = KMeans(n_clusters=4, n_init=5, random_state=713, max_iter=100).fit(features)
                np.save(folder/'centers.npy', estimator.cluster_centers_)
            with threadpool_limits(limits=3):
                routes = estimator.predict(features)
            results[split] = routes
            # Exact per-frequency training and evaluation loads, independently permuted;
            # sides are assigned once at the base-instance level without answer labels.
            random = routes.copy()
            rng = np.random.default_rng(414 + ('train','val','test').index(split))
            for level in np.unique(panel['freq']):
                where = np.flatnonzero(panel['freq'] == level)
                random[where] = rng.permutation(routes[where])
            results[split + '_load_random'] = random
        np.savez_compressed(folder/'assignments.npz', **results)
        dump(folder/'fit_log.json', {'wall_seconds': time.monotonic()-start,
              'fit_examples': len(results['train']), 'training_tokens_preread': int(panels['train']['lengths'].sum()),
              'fit_route_counts': np.bincount(results['train'], minlength=4).tolist()})
        dump(stamp, identity)
    return results


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1<<20), b''):h.update(b)
    return h.hexdigest()


def routes_for(group, panels, args, model):
    if group in ('feature', 'load_random', 'prepare','sae_feature','sae_load_random','sae_prepare'):
        assignments=prepare_router(model, panels, args)
    out={}
    for split, panel in panels.items():
        combos=panel['combo'].astype(int)
        if not np.array_equal(FAMILIES[combos], panel['family']):
            raise ValueError('Metadata and fixed family table disagree')
        if group in ('shared','wide_shared'): route=np.zeros(len(combos),dtype=int)
        elif group in ('oracle','readout'): route=panel['family']
        elif group=='random':route=stable_random_groups(args.seed)[combos]
        else: route=assignments[split+('_load_random' if group.endswith('load_random') else '')]
        out[split]=np.asarray(route,dtype=np.int64)
    return out


def route_report(panel, routes):
    # Ordered distinct pairs avoid counting a singleton as a successful match.
    def summary(mask):
        table=np.zeros((4,4), dtype=np.int64)
        np.add.at(table,(panel['family'][mask].astype(int),routes[mask]),1)
        totals=table.sum(1)
        same=int((totals*(totals-1)).sum())
        n=int(mask.sum())
        different=n*(n-1)-same
        colocated=int((table*(table-1)).sum())
        loads=table.sum(0)
        colocated_other=int((loads*(loads-1)).sum())-colocated
        return dict(family_by_expert=table.tolist(),
            fraction_same_expert_if_same_family=colocated/same if same else None,
            fraction_same_expert_if_different_family=colocated_other/different if different else None,
            expert_loads=loads.tolist())
    out=summary(np.ones(len(routes),bool))
    out['by_frequency']={str(k):summary(panel['freq']==k) for k in np.unique(panel['freq'])}
    out['by_length']={str(k):summary(panel['lengths']==k) for k in np.unique(panel['lengths'])}
    combo_table=np.zeros((16,4),dtype=int)
    np.add.at(combo_table,(panel['combo'].astype(int),routes),1)
    same_co=same_total=0
    for i in range(16):
        for j in range(i):
            if FAMILIES[i]==FAMILIES[j]:
                same_co+=int(combo_table[i]@combo_table[j])
                same_total+=int(combo_table[i].sum()*combo_table[j].sum())
    out['p_same_expert_if_distinct_combo_same_family']=same_co/same_total if same_total else None
    out['combo_by_expert']=combo_table.tolist()
    return out


def logits_at(model, bank, panel, routes, ix, device):
    ids,lens=prefix(panel, ix, device)
    route=torch.as_tensor(routes[ix],dtype=torch.long,device=device)
    logits=model.logits(ids,lens,delta_fn=bank.callback(model,route))
    if logits.ndim!=2:raise ValueError(f'Expected decision logits, got {logits.shape}')
    return logits.float()


def evaluate(model,bank,panel,routes,args,save_predictions=None):
    chunks=[]
    n=len(panel['labels'])
    for off in range(0,n,args.eval_batch):
        ix=np.arange(off,min(off+args.eval_batch,n))
        with torch.no_grad():
            logits=logits_at(model,bank,panel,routes,ix,args.device)
            labels=torch.as_tensor(panel['labels'][ix],dtype=torch.long,device=args.device)
            candidates=torch.as_tensor(panel['choices'],dtype=torch.long,device=args.device)
            c=logits.index_select(1,candidates)
            gold_nll=F.cross_entropy(logits,labels,reduction='none')
            chunks.append(torch.cat([c,gold_nll[:,None],logits.argmax(-1,keepdim=True).float()],-1).cpu().numpy())
    values=np.concatenate(chunks)
    choices=np.array(panel['choices']);result={'by_combo':{}}
    ok=choices[values[:,:4].argmax(1)]==panel['labels']
    for label,mask in [('rare',panel['freq']==1),('common',panel['freq']==16),('all',np.ones(n,bool))]+[(str(c),panel['combo']==c) for c in range(16)]:
        target=result['by_combo'] if label.isdigit() else result
        target[label]={'n':int(mask.sum()),'acc':float(ok[mask].mean()),
            'nll':float(values[mask,4].mean()),'full_acc':float((values[mask,5]==panel['labels'][mask]).mean())}
    if save_predictions:
        np.savez_compressed(save_predictions,base_id=panel['base_id'],combo=panel['combo'],family=panel['family'],
                 freq=panel['freq'],labels=panel['labels'],choices=choices,routes=routes,
                 candidate_logits=values[:,:4],nll=values[:,4],full_top1=values[:,5].astype(np.int32))
    return result


def cli():
    a=argparse.ArgumentParser()
    a.add_argument('--group',required=True,choices=['shared','wide_shared','random','oracle','feature','load_random','readout','prepare','sae_feature','sae_load_random','sae_prepare'])
    a.add_argument('--seed',type=int,default=17);a.add_argument('--hint',action='store_true')
    a.add_argument('--steps',type=int,default=500);a.add_argument('--batch',type=int,default=32)
    a.add_argument('--eval-batch',type=int,default=64);a.add_argument('--interval',type=int,default=50)
    a.add_argument('--lr',type=float,default=3e-4);a.add_argument('--data',type=Path,default=ROOT/'data')
    a.add_argument('--out',type=Path,default=ROOT/'experts');a.add_argument('--device',default='cuda')
    a.add_argument('--endpoint',action='store_true',help='Supply the true lookup endpoint in the prefix')
    a.add_argument('--base-checkpoint',type=Path)
    a.add_argument('--uniform-mapping',action='store_true',help='Use family-zero endpoint-to-answer map across all combinations')
    return a


def model_for(args):
    from split_model import SplitModel
    model=SplitModel(arm='C', seed=args.seed,dtype=torch.bfloat16,device=args.device)
    if args.base_checkpoint:
        weights=torch.load(args.base_checkpoint,map_location=args.device,weights_only=False)
        model.load_adapter(weights.get('adapters', weights.get('adapter', weights)))
    model.requires_grad_(False);model.eval()
    return model


def run(args):
    args.out.mkdir(parents=True,exist_ok=True)
    model=model_for(args)
    panels={s:open_panel(args.data,s,args.hint,args.endpoint) for s in ('train','val','test')}
    if args.uniform_mapping:
        for panel in panels.values():
            panel['labels']=panel['choices'][panel['end']]
    plans=routes_for(args.group,panels,args,model)
    if args.group.endswith('prepare'):return
    out=args.out/f"{args.group}{'_hint' if args.hint else ''}{'_endpoint' if args.endpoint else ''}{'_uniform' if args.uniform_mapping else ''}_s{args.seed}"
    out.mkdir(parents=True,exist_ok=True)
    bank=Bank(args.group,args.seed).to(args.device)
    opt=torch.optim.AdamW(bank.parameters(),lr=args.lr,betas=(.9,.999),weight_decay=0)
    counts=[0]*len(bank.entries); updates=[0]*len(bank.entries)
    tr=panels['train'];order=np.random.default_rng(args.seed).permutation(len(tr['labels']))
    if args.steps*args.batch>len(order):raise ValueError('Need additional unique training examples')
    config={'group':args.group,'hint':args.hint,'seed':args.seed,'batch':args.batch,'peak_lr':args.lr,
            'base':str(args.base_checkpoint or 'C step zero'),'trainable':sum(p.numel() for p in bank.parameters()),
            'active':sum(p.numel() for p in bank.entries[0].parameters()),'gpu':torch.cuda.get_device_name(),
            'cuda_visible_devices':os.environ.get('CUDA_VISIBLE_DEVICES'),'input_order_sha256': hashlib.sha256(order.tobytes()).hexdigest(),
            'train_panel_sha256':sha(args.data/panel_name('train',args.hint,args.endpoint))}
    if args.endpoint:config['endpoint']=True
    if args.uniform_mapping:config['uniform_mapping']=True
    if args.group=='random':config['combo_to_expert']=stable_random_groups(args.seed).tolist()
    config_key={k:v for k,v in config.items() if k not in ('gpu','cuda_visible_devices')}
    done=0;tokens=0;rare=0;training_s=0.;history=[]
    state_path=out/'latest.pt'
    if state_path.exists():
        state=torch.load(state_path,map_location=args.device,weights_only=False)
        if state['config_key']!=config_key:raise ValueError('Resume configuration mismatch')
        bank.load_state_dict(state['bank']);opt.load_state_dict(state['optimizer']);done=state['step']
        counts=state['counts'];updates=state['updates'];tokens=state['tokens'];rare=state['rare'];training_s=state['training_s'];history=state['history']
    if done>args.steps:
        raise ValueError('Requested endpoint precedes existing checkpoint')
    dump(out/'config.json',config)
    dump(out/'routes.json',{s:route_report(panels[s],plans[s]) for s in plans})
    logpath=out/'train.jsonl'
    if logpath.exists() and done<args.steps:
        keep=[]
        for line in logpath.read_text().splitlines():
            try:record=json.loads(line)
            except json.JSONDecodeError:continue
            if record['step']<=done:keep.append(line)
        logpath.write_text(''.join(line+'\n' for line in keep))
    def checkpoint(step):
        save_state(state_path,dict(step=step,bank=bank.state_dict(),optimizer=opt.state_dict(),
                      counts=counts,updates=updates,tokens=tokens,rare=rare,training_s=training_s,history=history,config_key=config_key))
    def validate(step):
        metrics=evaluate(model,bank,panels['val'],plans['val'],args)
        history.append(dict(step=step,tokens=tokens,rare_examples=rare,expert_samples=counts.copy(),
              expert_updates=updates.copy(),train_time_s=training_s,**metrics))
        dump(out/'validation.json',history);checkpoint(step)
    if not history:validate(0)
    if done<args.steps:
        with (out/'train.jsonl').open('a',buffering=1) as log:
            for i in range(done,args.steps):
                ix=order[i*args.batch:(i+1)*args.batch];started=time.monotonic()
                opt.zero_grad(set_to_none=True)
                for pg in opt.param_groups:pg['lr']=args.lr*min(1.,(i+1)/25)
                outputs=logits_at(model,bank,tr,plans['train'],ix,args.device)
                labels=torch.as_tensor(tr['labels'][ix],dtype=torch.long,device=args.device)
                loss=F.cross_entropy(outputs,labels);loss.backward()
                norm=torch.nn.utils.clip_grad_norm_(bank.parameters(),1.,error_if_nonfinite=True)
                opt.step();val=float(loss.detach())
                if not np.isfinite(val):raise ArithmeticError('Non-finite training loss')
                batch_counts=np.bincount(plans['train'][ix],minlength=len(counts))
                counts=[a+int(b) for a,b in zip(counts,batch_counts)];updates=[a+int(b>0) for a,b in zip(updates,batch_counts)]
                tokens+=int(tr['lengths'][ix].sum());rare+=int((tr['freq'][ix]==1).sum());training_s+=time.monotonic()-started
                if i<3 or (i+1)%10==0:
                    log.write(json.dumps(dict(step=i+1,tokens=tokens,loss=val,grad_norm=float(norm),
                                             train_s=training_s,tok_s=tokens/training_s))+'\n')
                if (i+1)%args.interval==0 or i+1==args.steps:validate(i+1)
    test=evaluate(model,bank,panels['test'],plans['test'],args,out/'test_predictions.npz')
    reached=next((r['tokens'] for r,r2 in zip(history,history[1:]) if r['rare']['acc']>=.7 and r2['rare']['acc']>=.7),None)
    dump(out/'result.json',dict(step=args.steps,tokens=tokens,rare_examples=rare,threshold_tokens=reached,
          expert_samples=counts,expert_updates=updates,training_s=training_s,
          peak_gpu_bytes=torch.cuda.max_memory_allocated(),test=test))


if __name__=='__main__':
    run(cli().parse_args())
