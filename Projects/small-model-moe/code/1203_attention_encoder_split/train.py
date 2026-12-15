"""Train one paired E06 architecture on packed real next-token prediction windows."""
import argparse
import hashlib
import json
import math
import os
import platform
import time
from contextlib import nullcontext
from pathlib import Path

# Support the site's legacy TensorBoard wheel with a recent protobuf runtime.
os.environ.setdefault('PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION', 'python')
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.tensorboard import SummaryWriter

ARMS = ('dense_narrow', 'dense_wide', 'post_e4', 'pre_e4', 'pre_e4_fast_common',
        'pre_e2', 'pre_e8', 'pre_random_e4', 'sharedkv_dense', 'sharedkv_pre_e4',
        'sharedkv_post_e4', 'dual_noexpert', 'pre_e4_freq')
GROUPS = ('head', 'tail', 'mid', 'unseen')


def digest(x):
    return hashlib.sha256(x).hexdigest()


def write_json(path, obj):
    tmp = path.with_suffix('.tmp.json')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')
    os.replace(tmp, path)


def add_row(path, obj):
    with path.open('a') as f:
        f.write(json.dumps(obj, allow_nan=False) + '\n')


def sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


class Windows:
    """Each L+1 row supplies L predictions; adjacent rows have no common targets."""
    def __init__(self, args):
        train = np.memmap(args.train_bin, mode='r', dtype='<u4' if args.dtype=='uint32' else '<u2')
        val = np.memmap(args.val_bin, mode='r', dtype=train.dtype)
        if os.path.samefile(args.train_bin, args.val_bin):
            raise ValueError('Train and validation must be physically distinct files')
        rows = args.steps * args.batch
        nval = args.eval_batches * args.batch
        if len(train) < rows * args.seq + 1 or (len(val)-1)//args.seq < nval:
            raise ValueError('Insufficient disjoint packed windows')
        self.train = np.array(train[:rows * args.seq + 1], dtype=np.int64)
        self.order = np.random.default_rng(args.seed).permutation(rows)
        vrows = (len(val)-1)//args.seq
        # Equal-width strata fixed before training, one disjoint window per stratum.
        rng = np.random.default_rng(20261203)
        bounds = np.arange(nval+1, dtype=np.int64) * vrows // nval
        val_row = rng.integers(bounds[:-1], bounds[1:])
        self.val_starts = val_row * args.seq
        self.within = np.arange(args.seq+1)
        self.val = np.array(val[self.val_starts[:, None]+self.within], dtype=np.int64)
        if self.train.max() >= args.vocab or self.val.max() >= args.vocab:
            raise ValueError('Input ID outside configured full vocabulary')
        self.counts = np.bincount(self.train[1:], minlength=args.vocab)
        self.bins = np.full(args.vocab, 3, dtype=np.int64)
        seen = np.flatnonzero(self.counts)
        self.bins[seen] = 2
        self.bins[(self.counts>0)&(self.counts<=10)] = 1
        top = seen[np.lexsort((seen,-self.counts[seen]))[:min(256,len(seen))]]
        self.bins[top] = 0
        self.batch, self.seq = args.batch, args.seq
        self.identity = {'train_prefix_le_u32_sha256':digest(self.train.astype('<u4').tobytes()),
                         'val_selected_le_u32_sha256':digest(self.val.astype('<u4').tobytes()),
                         'val_offsets_sha256':digest(self.val_starts.astype('<i8').tobytes()),
                         'train_order_sha256':digest(self.order.astype('<i8').tobytes()),
                         'train_count_vector_sha256':digest(self.counts.astype('<i8').tobytes()),
                         'train_rows':rows,'eval_rows':nval,'bin_type_counts':np.bincount(self.bins,minlength=4).tolist()}

    def batch_at(self, split, step, device):
        start = step*self.batch
        if split=='train':
            ix = self.order[start:start+self.batch] * self.seq
            values = self.train[ix[:,None]+self.within]
        else:
            values = self.val[start:start+self.batch]
        values = torch.as_tensor(values,device=device)
        return values[:,:-1], values[:,1:]


class Experts(nn.Module):
    def __init__(self, d, experts, rank, fixed_route, layer):
        super().__init__()
        self.router = nn.Linear(d, experts, bias=False)
        self.down = nn.Parameter(torch.empty(experts,rank,d))
        self.up = nn.Parameter(torch.empty(experts,d,rank))
        self.e, self.fixed_route = experts, fixed_route
        self.salt = 2654435761 + layer*7919
        self.register_buffer('ema', torch.full((experts,),1/experts))
        self.last_count = None

    def forward(self, source, control, ids, mute, probe):
        logits = self.router(control).float()
        probs = logits.softmax(-1)
        if self.fixed_route:
            # A fixed random-like integer hash of the *current input* ID.
            hashed = torch.bitwise_xor(ids, self.salt)
            hashed = torch.bitwise_xor(hashed, hashed >> 16) * 2246822519
            index = torch.remainder(torch.bitwise_xor(hashed, hashed >> 13), self.e)
        else:
            index = probs.argmax(-1)
        selected = probs.gather(-1,index.unsqueeze(-1))
        gate = 1.0 + (selected - selected.detach())
        flat = source.reshape(-1,source.shape[-1])
        ii = index.reshape(-1)
        # Gather only the selected small low-rank factors for each position.
        lower = self.down.index_select(0,ii)
        upper = self.up.index_select(0,ii)
        coords = torch.bmm(lower,flat.unsqueeze(2))
        out = torch.bmm(upper,coords).reshape_as(source)
        self.last_count = F.one_hot(ii,self.e).sum(0).detach()
        if probe is not None:
            probe.setdefault('route',[]).append(self.last_count)
        return torch.zeros_like(source) if mute=='adapter' else gate.to(out.dtype)*out


class Block(nn.Module):
    def __init__(self, d, heads, arm, i, consumer):
        super().__init__()
        self.heads, self.d = heads, d
        shared = arm.startswith('sharedkv') and consumer
        self.dual = consumer and arm not in ('dense_narrow','dense_wide','sharedkv_dense')
        self.pre = 'post' not in arm
        self.q_common = nn.Linear(d,d,bias=False)
        self.kv = None if shared else nn.Linear(d,2*d,bias=False)
        self.out = nn.Linear(d,d,bias=False)
        self.q_special = nn.Linear(d,d,bias=False) if self.dual else None
        self.experts = None
        if self.dual and arm!='dual_noexpert':
            count = 2 if arm=='pre_e2' else 8 if arm=='pre_e8' else 4
            self.experts = Experts(d,count,8,arm=='pre_random_e4',i)
        self.norm1 = nn.LayerNorm(d)
        self.norm2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d,4*d,bias=False),nn.GELU(approximate='tanh'),nn.Linear(4*d,d,bias=False))

    def attention(self, q, k, v):
        def heads(x):
            return x.view(x.shape[0],x.shape[1],self.heads,self.d//self.heads).transpose(1,2)
        a = F.scaled_dot_product_attention(heads(q),heads(k),heads(v),is_causal=True,dropout_p=0.0)
        return a.transpose(1,2).contiguous().view_as(q)

    def forward(self, x, ids, memory, mute, probe):
        h = self.norm1(x)
        k,v = self.kv(h).chunk(2,dim=-1) if self.kv is not None else memory
        if probe is not None:
            probe.setdefault('K',[]).append(k.detach())
        common = self.attention(self.q_common(h),k,v)
        if self.dual:
            q = self.q_special(h)
            if self.pre and self.experts is not None:
                q = q + self.experts(h,h,ids,mute,probe)
            special = self.attention(q,k,v)
            if not self.pre and self.experts is not None:
                special = special + self.experts(special,h,ids,mute,probe)
            if mute=='common':
                common = torch.zeros_like(common)
            if mute=='special':
                special = torch.zeros_like(special)
            common = (common+special)*.5
        x = x+self.out(common)
        return x+self.ff(self.norm2(x))


class LM(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.d = args.wide_width if args.arm=='dense_wide' else args.width
        d = self.d
        if d%args.head_dim or args.layers<4:
            raise ValueError('Need an integer head count and at least two consumer blocks')
        self.boundary = args.layers//2
        self.embed = nn.Embedding(args.vocab,d)
        self.pos = nn.Embedding(args.seq,d)
        self.blocks = nn.ModuleList([Block(d,d//args.head_dim,args.arm,i,i>=self.boundary) for i in range(args.layers)])
        self.mem_norm = nn.LayerNorm(d) if args.arm.startswith('sharedkv') else None
        self.mem_kv = nn.Linear(d,2*d,bias=False) if self.mem_norm is not None else None
        self.norm = nn.LayerNorm(d)
        # Hash by semantic parameter name so matched components have identical initialization across arms.
        with torch.no_grad():
            for name,p in self.named_parameters():
                seed = int.from_bytes(hashlib.sha256(f'{args.seed}/{name}'.encode()).digest()[:8],'little') % (2**63-1)
                gen = torch.Generator().manual_seed(seed)
                if name.endswith('.bias') or name.endswith('.up'):
                    p.zero_()
                elif p.ndim==1:
                    p.fill_(1.)
                else:
                    std = d**-.5 if name.endswith('.down') else .02
                    p.normal_(0.,std,generator=gen)

    def forward(self, ids, mute=None, probe=None):
        x = self.embed(ids)+self.pos(torch.arange(ids.shape[1],device=ids.device))
        memory = None
        for i,block in enumerate(self.blocks):
            if i==self.boundary and self.mem_kv is not None:
                memory = self.mem_kv(self.mem_norm(x)).chunk(2,dim=-1)
            x = block(x,ids,memory,mute,probe)
        return F.linear(self.norm(x),self.embed.weight)


def autocast(device):
    return torch.autocast('cuda',dtype=torch.bfloat16) if device.type=='cuda' else nullcontext()


def rate_at(args, step):
    warm = min(32,max(1,args.steps//8))
    progress = max(0.,(step-warm)/max(1,args.steps-warm))
    return args.lr * min(1.,step/warm) * (.25+.75*(.5+.5*math.cos(math.pi*progress)))


def evaluate(model, data, args, device, batches, mute=None, spectrum=False):
    model.eval()
    bins = torch.as_tensor(data.bins,device=device)
    sums = torch.zeros(4,device=device,dtype=torch.float64)
    counts = torch.zeros(4,device=device,dtype=torch.int64)
    spec, loads = {}, {}
    with torch.inference_mode(),autocast(device):
        for step in range(batches):
            x,y = data.batch_at('val',step,device)
            probe = {} if spectrum and step<min(4,batches) else None
            logits = model(x,mute=mute,probe=probe)
            loss = F.cross_entropy(logits.flatten(0,1).float(),y.reshape(-1),reduction='none')
            group = bins[y.reshape(-1)]
            for g in range(4):
                mask = group==g
                counts[g] += mask.sum()
                sums[g] += (loss*mask).sum(dtype=torch.float64)
            if probe is not None:
                for i,k in enumerate(probe['K']):
                    a = k.flatten(0,1).double()
                    if i not in spec:
                        spec[i] = [a.sum(0),a.T@a,len(a)]
                    else:
                        spec[i][0] += a.sum(0); spec[i][1] += a.T@a; spec[i][2]+=len(a)
                for i,ct in enumerate(probe.get('route',[])):
                    loads[i] = loads.get(i,0)+ct
    out = {}
    for label,s,c in zip(GROUPS,sums.tolist(),counts.tolist()):
        out[label]={'count':c,'nll':s/c if c else None}
    out['all']={'count':int(counts.sum()),'nll':float(sums.sum()/counts.sum())}
    audit={}
    if spectrum:
        audit['route_counts']={i:ct.tolist() for i,ct in loads.items()}
        audit['k_spectrum']={}
        for i,(mean,second,n) in spec.items():
            mean,second=mean.cpu()/n,second.cpu()/n
            row={'positions':n}
            for name,mat in [('raw',second),('centered',second-torch.outer(mean,mean))]:
                eig = torch.linalg.eigvalsh(mat).clamp_min(0)
                row[name]={'pc1_energy':float(eig[-1]/eig.sum().clamp_min(1e-20)),
                           'effective_dim':float(eig.sum().square()/eig.square().sum().clamp_min(1e-20))}
            audit['k_spectrum'][i]=row
    return out,audit


def optimizer_for(model,args):
    groups={}
    for name,p in model.named_parameters():
        fast = args.arm=='pre_e4_fast_common' and any(name==f'blocks.{i}.q_common.weight' for i in range(model.boundary,len(model.blocks)))
        decay = .05 if p.ndim>1 else 0.
        groups.setdefault((fast,decay),[]).append(p)
    param_groups=[dict(params=params,weight_decay=decay,common_fast=fast) for (fast,decay),params in groups.items()]
    return torch.optim.AdamW(param_groups,lr=args.lr,betas=(.9,.95),eps=1e-8,fused=True if args.device.startswith('cuda') else False)


@torch.no_grad()
def before_frequency_step(model):
    entries=[]
    for block in model.blocks:
        e=block.experts
        if e is None:
            continue
        multiplier = ((1/e.e)/e.ema.clamp_min(.01)).sqrt().clamp(.5,2.)
        entries.append((e,multiplier,e.up.clone(),e.down.clone()))
    return entries


@torch.no_grad()
def after_frequency_step(entries):
    for e,mult,old_up,old_down in entries:
        for p,old in [(e.up,old_up),(e.down,old_down)]:
            p.copy_(old+(p-old)*mult[:,None,None])
        e.ema.mul_(.95).add_(e.last_count / e.last_count.sum(),alpha=.05)


def gradient_audit(model,data,args,device):
    """Shared parameter coordinates, two separately normalized heldout target sets."""
    params, grouping = [], []
    for i,block in enumerate(model.blocks):
        if i<model.boundary:
            continue
        params.append(block.q_common.weight); grouping.append('common_q')
        if block.q_special is not None:
            params.append(block.q_special.weight); grouping.append('special_q')
        if block.experts is not None:
            params.extend((block.experts.up,block.experts.down)); grouping.extend(('experts','experts'))
    by_category = [[torch.zeros_like(p) for p in params] for _ in range(2)]
    counts = [0,0]
    bins = torch.as_tensor(data.bins,device=device)
    model.eval()
    for step in range(min(args.eval_batches,2)):
        x,y=data.batch_at('val',step,device)
        with autocast(device):
            logits=model(x)
            loss=F.cross_entropy(logits.flatten(0,1).float(),y.reshape(-1),reduction='none')
            group=bins[y.reshape(-1)]
            for g in range(2):
                mask=(group==g)
                grads=torch.autograd.grad((loss*mask).sum(),params,retain_graph=g==0,allow_unused=True)
                for acc,grad in zip(by_category[g],grads):
                    if grad is not None:
                        acc.add_(grad.detach())
                counts[g]+=int(mask.sum())
        del logits,loss
    result={'target_counts':counts,'groups':{}}
    for label in sorted(set(grouping)):
        vectors=[torch.cat([buf.flatten() for buf,gr in zip(buffers,grouping) if gr==label])/max(1,n)
                 for buffers,n in zip(by_category,counts)]
        n0,n1=[float(v.norm()) for v in vectors]
        result['groups'][label]=dict(head_grad_norm=n0,tail_grad_norm=n1,
                                     cos=float(vectors[0]@vectors[1])/(n0*n1) if n0*n1>0 else None)
    return result


def checkpoint(path,model,opt,args,step,tokens,train_seconds,eval_seconds,validation,data):
    payload={'model':model.state_dict(),'optimizer':opt.state_dict(),'args':vars(args),'step':step,
             'tokens':tokens,'train_seconds':train_seconds,'eval_seconds':eval_seconds,
             'validation':validation,'data':data.identity,'torch_rng':torch.random.get_rng_state(),
             'cuda_rng':torch.cuda.get_rng_state() if args.device.startswith('cuda') else None}
    tmp=path.with_suffix('.tmp.pt')
    torch.save(payload,tmp)
    os.replace(tmp,path)


def log_train(writer,row):
    step,tokens=row['step'],row['tokens']
    for key in ('train_lm_loss','train_total_loss'):
        writer.add_scalar('tokens/'+key,row['loss'],tokens)
    writer.add_scalar('updates/train_lm_loss',row['loss'],step)
    writer.add_scalar('updates/learning_rate',row['lr'],step)
    writer.add_scalar('progress/tokens_seen',tokens,step)
    writer.add_scalar('progress/optimizer_step',step,tokens)
    writer.add_scalar('progress/effective_tokens_per_update',row['batch_tokens'],step)


def get_args():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--arm',choices=ARMS,required=True)
    for key,default in [('seed',17),('steps',512),('batch',16),('seq',128),('vocab',151936),('width',128),
                        ('wide-width',192),('head-dim',32),('layers',4),('eval-every',64),('eval-batches',64)]:
        p.add_argument('--'+key,type=int,default=default)
    p.add_argument('--lr',type=float,default=.001)
    p.add_argument('--dtype',choices=['uint32','uint16'],default='uint32')
    for arg in ['train-bin','val-bin','out']:
        p.add_argument('--'+arg,required=True)
    p.add_argument('--device',default='cuda')
    p.add_argument('--threads',type=int,default=1)
    return p.parse_args()


def main():
    from datetime import datetime,timezone
    args=get_args()
    if min(args.steps,args.seq,args.batch,args.eval_every,args.eval_batches,args.threads)<=0:
        raise ValueError('Steps, batch, sequence, eval interval and threads must be positive')
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    device=torch.device(args.device)
    if device.type=='cuda':
        torch.cuda.set_device(device.index if device.index is not None else 0)
        if not torch.cuda.is_bf16_supported():
            raise ValueError('A BF16-capable GPU is required')
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    if (out/'result.json').is_file() and (out/'final.pt').is_file():
        done=json.loads((out/'result.json').read_text())
        if done['args']!=vars(args) or done['code_sha256']!=digest(Path(__file__).read_bytes()):
            raise RuntimeError('Existing completed run belongs to a different configuration or source')
        print('Already complete:',out,flush=True)
        return
    data=Windows(args)
    model=LM(args).to(device)
    opt=optimizer_for(model,args)
    code_hash=digest(Path(__file__).read_bytes())
    cfg={'args':vars(args),'data':data.identity,'code_sha256':code_hash,
         'parameters':sum(p.numel() for p in model.parameters()),'tied_head':True,'width':model.d,
         'sdpa_calls_per_block':[2 if b.dual else 1 for b in model.blocks],
         'active_experts_per_modified_position':1 if any(b.experts is not None for b in model.blocks) else 0,
         'loss_registry':{'lm':'full-vocab natural-log next-token CE; denominator all packed prediction tokens'},
         'frequency_bins':'head top 256 observed IDs in training targets; tail other IDs seen 1..10; mid other seen; unseen zero',
         'cuda':torch.version.cuda,'torch':torch.__version__,'host':platform.node(),
         'device_name':torch.cuda.get_device_name(device) if device.type=='cuda' else 'cpu',
         'compute_dtype':'BF16 autocast; FP32 master parameters and logits CE' if device.type=='cuda' else 'FP32',
         'run_start_utc':datetime.now(timezone.utc).isoformat()}
    current=0; train_seconds=eval_seconds=0.; validation=[]
    latest=out/'latest.pt'
    if (out/'config.json').exists():
        prior=json.loads((out/'config.json').read_text())
        if any(prior[key]!=cfg[key] for key in ('args','data','code_sha256')):
            raise RuntimeError('Resume configuration, source or data hash differs')
    else:
        write_json(out/'config.json',cfg)
        np.savez(out/'data_view.npz',train_counts=data.counts,val_starts=data.val_starts,train_order=data.order)
    # A final checkpoint may exist if a process was interrupted during terminal diagnostics.
    resume = out/'final.pt' if (out/'final.pt').exists() else latest
    if resume.exists():
        state=torch.load(resume,map_location='cpu',weights_only=False)
        if state['args']!=vars(args) or state['data']!=data.identity:
            raise RuntimeError('Checkpoint data/config mismatch')
        model.load_state_dict(state['model']);opt.load_state_dict(state['optimizer'])
        torch.random.set_rng_state(state['torch_rng'])
        if device.type=='cuda' and state['cuda_rng'] is not None:
            torch.cuda.set_rng_state(state['cuda_rng'],device)
        current=state['step']; train_seconds=state['train_seconds'];eval_seconds=state['eval_seconds'];validation=state['validation']
        del state
    metrics_path=out/'metrics.jsonl'
    if metrics_path.exists():
        # Remove speculative metrics after an interrupted checkpoint. Event logs for a completed step stay intact.
        keep=[]
        for line in metrics_path.read_text().splitlines():
            try:
                row=json.loads(line)
            except json.JSONDecodeError:
                break
            if resume.exists() and row['step']<=current:
                keep.append(line)
        tmp=metrics_path.with_suffix('.repair.tmp');tmp.write_text(''.join(s+'\n' for s in keep));os.replace(tmp,metrics_path)
    writer=SummaryWriter(str(out/'tensorboard'))
    def ev(step):
        nonlocal eval_seconds
        sync(device); t=time.perf_counter()
        metrics,audit=evaluate(model,data,args,device,args.eval_batches,
                               spectrum=step in (0,args.eval_every,args.steps))
        sync(device);eval_seconds+=time.perf_counter()-t
        row=dict(event='eval',step=step,tokens=step*args.batch*args.seq,metrics=metrics,audit=audit,
                 train_seconds=train_seconds,eval_seconds=eval_seconds)
        add_row(metrics_path,row);validation.append(row)
        for g,d in metrics.items():
            if d['nll'] is not None:
                writer.add_scalar('validation/'+g+'_nll',d['nll'],row['tokens'])
        print(json.dumps({'arm':args.arm,'step':step,'tokens':row['tokens'],'eval_nll':metrics['all']['nll'],
                          'tail_nll':metrics['tail']['nll'],'train_seconds':train_seconds},allow_nan=False),flush=True)
    if current==0 and not validation:
        ev(0)
    last_loss=None
    for step in range(current+1,args.steps+1):
        sync(device);t=time.perf_counter(); model.train();opt.zero_grad(set_to_none=True)
        x,y=data.batch_at('train',step-1,device)
        lr=rate_at(args,step)
        for group in opt.param_groups:
            group['lr']=lr*(2.0 if group['common_fast'] and step<=args.steps//2 else 1.0)
        with autocast(device):
            logits=model(x)
            loss=F.cross_entropy(logits.flatten(0,1).float(),y.reshape(-1))
        loss.backward(); del logits
        grad_norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True)
        entries=before_frequency_step(model) if args.arm=='pre_e4_freq' else []
        opt.step();after_frequency_step(entries)
        last_loss=float(loss.detach()); norm=float(grad_norm.detach());del loss
        if not math.isfinite(last_loss):
            raise FloatingPointError(f'Invalid loss at step {step}')
        sync(device); train_seconds+=time.perf_counter()-t
        tokens=step*args.seq*args.batch
        row=dict(event='train',step=step,tokens=tokens,loss=last_loss,lr=lr,grad_norm=norm,
                 train_seconds=train_seconds,batch_tokens=args.seq*args.batch)
        log_train(writer,row);add_row(metrics_path,row)
        if step%args.eval_every==0 or step==args.steps:
            ev(step);writer.flush()
            checkpoint(out/'final.pt' if step==args.steps else latest,model,opt,args,step,tokens,train_seconds,eval_seconds,validation,data)
    sync(device); audit_start=time.perf_counter(); diagnostics={}
    batches=min(args.eval_batches,4)
    for mute in ([None,'common','special','adapter'] if any(b.experts is not None for b in model.blocks) else
                 [None,'common','special'] if any(b.dual for b in model.blocks) else [None]):
        diagnostics['full' if mute is None else mute]=evaluate(model,data,args,device,batches,mute=mute)[0]
    diagnostics['head_tail_gradient']=gradient_audit(model,data,args,device)
    sync(device);diagnostic_seconds=time.perf_counter()-audit_start
    tokens=args.steps*args.seq*args.batch
    if last_loss is None:
        last_loss=next((r['loss'] for r in reversed([json.loads(l) for l in metrics_path.read_text().splitlines()]) if r['event']=='train'),None)
    result=dict(args=vars(args),code_sha256=code_hash,parameters=cfg['parameters'],data=data.identity,tokens=tokens,
                updates=args.steps,last_train_loss=last_loss,train_seconds=train_seconds,eval_seconds=eval_seconds,
                diagnostics_seconds=diagnostic_seconds,tokens_per_train_second=tokens/train_seconds,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.type=='cuda' else None,
                validation=validation,diagnostics=diagnostics,checkpoint='final.pt',device_name=cfg['device_name'])
    write_json(out/'result.json',result)
    # Keep only the final full-state checkpoint once terminal results have been written durably.
    latest.unlink(missing_ok=True);writer.close()


if __name__=='__main__':
    main()
