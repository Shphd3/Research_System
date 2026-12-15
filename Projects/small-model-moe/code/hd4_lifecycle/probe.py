"""Capture native MoE contributions and a local L7 CE-gradient probe on fixed sequences."""
import argparse,functools,json,sys
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from inputs import (BASE, BINS, COS, DATA, EXP, GRAD_N, GRAD_WIDTH, HD, NARROW,
                    ORACLE, SAMPLE, SEED, SEQ, chosen, rare_flags, write_npz)
from inventory import Q,H,N,C

def load(row):
    model=row['model']
    sys.path[:0]=[str(x) for x in ((HD if model==H else ORACLE),NARROW/'release',COS/'release',BASE,BASE/'vendor')]
    from moe_baseline.model import DenseAlignedMoE,MoeConfig
    p=Path(row['checkpoint'])
    try: state=torch.load(p,map_location='cpu',weights_only=False,mmap=True)
    except (RuntimeError,OSError): state=torch.load(p,map_location='cpu',weights_only=False)
    cfg=state.get('extra_training_state',{}).get('model_config')
    if not cfg:cfg=json.loads((EXP/'1125_sd_moe/standard_5090/config.json').read_text())['model']
    assert state.get('tokens_seen',state.get('tokens',row['tokens']))==row['tokens'],(p,state.keys())
    assert state.get('optimizer_step',state.get('step',row['step']))==row['step']
    if model in (Q,H):
        from hd4_model import HD4LM
        cls=HD4LM
    elif model==N:
        from narrow_moe import NarrowResidualMoE
        cls=NarrowResidualMoE
    elif model==C:
        from model import Student
        cls=Student
        cfg=MoeConfig.from_dict(cfg)
    else:cls=DenseAlignedMoE
    # The native constructors have stateless nonpersistent router counters.
    net=cls(cfg)
    net.load_state_dict(state['model'],strict=True)
    del state
    return net.cuda().eval().requires_grad_(False)

def run_model(net,model,x,route=None):
    if model==Q:
        return net.forward_features(x,teacher_deltas=route.reshape(-1,15))[0]
    if model==H:
        pos=torch.arange(x.shape[1],device=x.device)[None].expand_as(x)
        valid=torch.ones_like(x,dtype=torch.bool)
        h=net.embed(x)
        for i,block in enumerate(net.blocks):
            if i<4:h=block(h,pos,None,valid)
            else:h=block(h,pos,valid.flatten(),i-4,route[i-4].reshape(-1,4),None,None,None,None,False,0.,None)[0]
        return net.norm(h)
    return net.forward_features(x)[1]

def logits(net,x):
    return F.linear(x,net.output_weight).float()

class Capture:
    def __init__(self,net,model):
        self.store={}
        self.sample=None
        self.active_grad=False
        self.handles=[]
        self.net=net
        self.learned=model not in (Q,H)
        for i in range(4,8):
            moe=net.blocks[i].moe
            self.handles.extend([moe.register_forward_pre_hook(functools.partial(self.before,i)),
                                 moe.register_forward_hook(functools.partial(self.after,i))])
            if self.learned:
                old=moe.route
                def route(flat,i=i,old=old):
                    pp,idx,w=old(flat)
                    self.store[i]['ids'],self.store[i]['weights']=idx,w
                    return pp,idx,w
                moe.route=route
            modules=list(moe.experts)
            if hasattr(moe,'root') or hasattr(moe,'shared'):
                modules.append(getattr(moe,'root',getattr(moe,'shared',None)))
            for j,e in enumerate(modules):
                self.handles.append(e.register_forward_hook(functools.partial(self.expert_out,i,j)))
                if i==7:self.handles.append(e.down.register_forward_pre_hook(functools.partial(self.activation,j)))
        self.handles.append(net.norm.register_forward_pre_hook(self.final))

    def before(self,i,m,args):
        h=args[0].reshape(-1,args[0].shape[-1])
        self.store[i]=dict(inp=h[self.sample].float(),expert={},activation={},
                           ids=None,weights=None,d=h.shape[1],n=len(h))
        if not self.learned:self.store[i]['ids']=args[1]

    def after(self,i,m,args,out):
        self.store[i]['out']=out.reshape(-1,out.shape[-1])[self.sample].float()

    def membership(self,i,j,m):
        state=self.store[i]
        data=state['ids']
        # Called from expert hooks, whose parent layer holds the router.
        slots=len(self.net.blocks[i].moe.experts)
        if j==slots:
            positions=torch.arange(state['n'],device='cuda')
            return positions, None
        if self.learned:
            t,s=torch.where(data==j)
            return t,state['weights'][t,s]
        edges=(0,2,6,14,30)
        level=next(c for c in range(4) if edges[c]<=j<edges[c+1])
        return torch.where(data[:,level]==j-edges[level])[0],None

    def expert_out(self,i,j,m,args,value):
        pos,w=self.membership(i,j,m)
        value=value.reshape(-1,value.shape[-1])
        if len(pos)!=len(value):raise ValueError('Expert membership disagrees with native dispatch')
        what=torch.searchsorted(pos,self.sample)
        valid=(what<len(pos))&(pos[what.clamp(max=max(0,len(pos)-1))]==self.sample) if len(pos) else (what<0)
        rr=torch.nonzero(valid).flatten()
        local=what[rr]
        y=value.reshape(len(pos),self.store[i]['d'])[local]
        if w is not None:y=y*w[local,None].to(y.dtype)
        self.store[i]['expert'][j]=(rr,y.float())

    def activation(self,j,m,args):
        if not self.active_grad:return
        a=args[0].reshape(-1,args[0].shape[-1])
        width=min(a.shape[1],GRAD_WIDTH)
        cols=torch.linspace(0,a.shape[1]-1,width,device=a.device).round().long()
        self.store[7]['activation'][j]=a[:,cols].float()

    def final(self,m,args):
        self.raw=args[0].detach()

    def stats(self,i):
        st=self.store[i]
        combined=torch.zeros_like(st['out'])
        energy=torch.zeros(len(combined),device='cuda')
        root=torch.zeros_like(energy)
        root_id=len(self.net.blocks[i].moe.experts)
        y_all=[]
        for j,(rr,y) in st['expert'].items():
            combined[rr]+=y
            e=y.square().sum(1)
            energy[rr]+=e
            if j==root_id:root[rr]=e
        rel=(combined-st['out']).norm()/st['out'].norm().clamp_min(1e-8)
        if rel>.035:raise ValueError(f'Replayed native sum disagrees: L{i} {float(rel)}')
        for j in sorted(st['expert']):
            rr,y=st['expert'][j]
            if len(rr):y_all.append((j,rr.cpu().numpy(),y.half().cpu().numpy()))
        return dict(energy=energy.cpu().numpy(),root=root.cpu().numpy(),
                    merged=st['out'].square().sum(1).cpu().numpy(),out=st['out'].half().cpu().numpy(),
                    inp=st['inp'].half().cpu().numpy(),error=float(rel),contrib=y_all,
                    ids=st['ids'].cpu().numpy().astype('int8'))

def final_probe(net,raw,targets,need_grad):
    losses,entropy,grads=[],[],[]
    for h,y in zip(raw.reshape(-1,raw.shape[-1]).split(256),targets.flatten().split(256)):
        with torch.set_grad_enabled(need_grad),torch.autocast('cuda',torch.bfloat16):
            hh=h.detach().requires_grad_(need_grad)
            logit=logits(net,net.norm(hh))
            nll=F.cross_entropy(logit,y,reduction='none')
            if need_grad:
                g,=torch.autograd.grad(nll.sum(),hh)
                grads.append(g.detach().float())
        logit=logit.detach()
        p=logit.softmax(dim=-1)
        entropy.append((logit.logsumexp(-1)-(p*logit).sum(-1)).cpu().numpy())
        losses.append(nll.detach().cpu().numpy())
    return np.concatenate(losses),np.concatenate(entropy),torch.cat(grads) if need_grad else None

def grad_rows(cap,g,masks):
    parts={}
    for j,a in cap.store[7]['activation'].items():
        pos,w=cap.membership(7,j,None)
        v=g[pos]
        if w is not None:v=v*w[:,None]
        parts[j]=np.stack([((v*mask[pos,None]).T@a).half().cpu().numpy() for mask in masks])
    return parts

def run(row,out):
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    net=load(row);model=row['model']
    cap=Capture(net,model)
    print(row['tag'],'loaded',flush=True)
    if model==H and not row['loss']:raise ValueError('HD4-T requires its saved native per-layer paths')
    before={name:b.clone() for name,b in net.named_buffers() if 'load_bias' in name or name.endswith('center')}
    rare=rare_flags()
    freq=np.load(BINS,mmap_mode='r').reshape(1024,SEQ,10)
    gseqs=set(np.random.default_rng(SEED).choice(chosen('EVAL')[0],GRAD_N,replace=False))
    for split in ('EVAL','DEV'):
        if split=='DEV' and model==H:continue
        seqs,offset=chosen(split)
        tokens=np.load(DATA/f'{split}_tokens.npy',mmap_mode='r')
        votes=None
        if model==Q:
            with np.load(out/f'teacher_{split}_probe.npz') as c:
                np.testing.assert_array_equal(c['seq_ids'],seqs)
                votes=c['votes'][...,:15]
        if model==H:
            with np.load(row['loss']) as c:
                votes=c['paths'][:,seqs]
        result={'seq_ids':seqs,'offset':offset}
        accum={}
        grad={}
        def save(key,val):
            accum.setdefault(key,[]).append(val)
        for seq_i,s in enumerate(seqs):
            rr=s*SEQ+np.arange(SEQ)
            x=torch.as_tensor(tokens[rr][None],device='cuda',dtype=torch.long)
            y=torch.as_tensor(tokens[rr+1],device='cuda',dtype=torch.long)
            route=None if votes is None else torch.as_tensor(votes[:,seq_i] if model==H else votes[seq_i],
                dtype=torch.long if model==H else torch.float32,device='cuda')
            cap.sample=torch.as_tensor(offset,device='cuda')
            cap.active_grad=split=='EVAL' and s in gseqs
            with torch.no_grad(),torch.autocast('cuda',torch.bfloat16):
                run_model(net,model,x,route)
            if split=='DEV':
                for l in (4,5,6,7):save(f'L{l}_inp',cap.store[l]['inp'].half().cpu().numpy())
                if model==Q:save('teacher_leaf',cap.store[7]['ids'][:,-1].cpu().numpy().astype('int8'))
                continue
            raw=cap.raw
            nll,entropy,g=final_probe(net,raw,y,cap.active_grad)
            save('loss',nll);save('entropy',entropy)
            if cap.active_grad:
                u=torch.as_tensor(rare[tokens[rr+1]]>=.8,device='cuda')
                bands=torch.as_tensor(freq[s].astype('float32'),device='cuda')
                values=grad_rows(cap,g,[u.float(),(~u).float(),bands[:,:3].sum(1),bands[:,7:].sum(1)])
                for j,w in values.items():
                    grad.setdefault(j,[]).append((int(s),w))
            for l in (4,5,6,7):
                one=cap.stats(l)
                for k in ('energy','root','merged','inp','out','ids','error'):save(f'L{l}_{k}',one[k])
                for j,ix,vec in one['contrib']:
                    save(f'L{l}_e{j}_local',seq_i*SAMPLE+ix)
                    save(f'L{l}_e{j}_vec',vec)
            if seq_i%32==0: print(row['tag'],split,seq_i+1,'/',len(seqs),flush=True)
        for key,vals in accum.items():
            result[key]=np.concatenate(vals) if key.endswith(('_local','_vec')) else np.asarray(vals)
        if split=='EVAL':
            if row['loss']:
                with np.load(row['loss']) as old:
                    oldloss=old['loss'].reshape(1024,SEQ)[seqs].astype('float32')
                mean_gap=float(np.abs(oldloss.mean()-result['loss'].mean()))
                if mean_gap>.025:raise ValueError(f'Native NLL mismatch {row["tag"]}: {mean_gap}')
                result['native_NLL_mean_gap']=mean_gap
                print('Native NLL mean gap',row['tag'],mean_gap,flush=True)
            order=np.asarray(sorted(gseqs))
            gram=np.zeros((4,4,len(order),len(order)),dtype='float64')
            for j,v in grad.items():
                ids=np.searchsorted(order,[s for s,a in v])
                material=np.stack([a for s,a in v]).astype('float32')
                material=material.transpose(1,0,2,3).reshape(4,len(ids),-1)
                ta=torch.as_tensor(material,device='cuda')
                sub=(ta.reshape(4*len(ids),-1)@ta.reshape(4*len(ids),-1).T).reshape(4,len(ids),4,len(ids))
                sub=sub.permute(0,2,1,3).cpu().numpy()
                gram[:,:,ids[:,None],ids[None,:]]+=sub
            result.update(grad_ids=order,grad_gram=gram)
        write_npz(out/f'{row["tag"]}_{split}.npz',**result)
    seen=dict(net.named_buffers())
    assert all(torch.equal(b,seen[k]) for k,b in before.items())

def cli():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--tag',required=True)
    a=p.parse_args()
    row=next(r for r in json.loads((a.out/'checkpoint_paths.json').read_text()) if r['tag']==a.tag)
    run(row,a.out)
if __name__=='__main__':cli()
