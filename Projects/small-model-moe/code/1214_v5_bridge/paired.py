"""Batched exact counterfactual displacements of one layer. Lower layers are immutable."""
import os,sys,json,time,math,hashlib,gc
from pathlib import Path
import numpy as np
from contextlib import ExitStack
import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from natural_stream import BASE,WORK,dump,sha,fcsv,arrays,data
from statistics_bridge import CONFIG,REL,OLD,read,partition,P
from panel import records
from runtime import FrozenLM,make_batch
from collect import note,PAD,parts
SEEDS=[14101,14102,14103]
BLOCKS=['Q','K','V','QK','QKV']
POINTS=[0,1,4,16,64]
def npar(m):return m.weight.numel()
def seed(n=1214):
    torch.manual_seed(n)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_num_threads(4)
def gsplit(x,ms):
    return {b:a for b,a in zip('QKV',x.split([npar(m) for m in ms],dim=-1))}
def flowset(name,extra=True):
    bank,test,desc=records(name)
    tab={(x['kind'],x['line'],x['changed']):x for x in bank+test}
    rows=bank[:576]+bank[576:704]
    # Canonical order: 128 QA, 160 tail fit, 160 tail eval, 128 hot held-out, 128 copies.
    for j,x in enumerate(rows):assert x['gid']==j
    ids={'qa':np.arange(128),'copy':np.arange(576,704),'qa_test':np.arange(448,576),
       'train':np.arange(128,288),'test':np.arange(288,448)}
    for split in ['train','test']:
        for key in REL:ids[split+'_'+key]=np.array([j for j in ids[split] if rows[j]['stratum']==key])
    ids['copy_test']=np.arange(len(rows),len(rows)+128)
    rows.extend([tab['copy',rows[i]['line'],False] for i in ids['qa_test']])
    if extra:
        for mode,which,field,n in [('text','train','end_windows',1536),('fn','train','end_fn',512),('text_test','hold','end_windows',128)]:
            z=arrays(which);x=data(which);indices=z[field][:n]
            ids[mode]=np.arange(len(rows),len(rows)+n)
            for e in indices:
                rows.append(dict(ids=x[e-128:e].tolist(),query=127,target_id=int(x[e]),distractor_id=0,evidence=[0],distractor=[0],group=str(e),source=which,kind=mode))
    return rows,ids,tab

class Native:
    def __init__(self,name,k,rows,model=None):
        self.name,self.k,self.rows=name,k,rows
        self.ref=model if model is not None else FrozenLM(CONFIG,CONFIG['checkpoints'][name])
        self.q=name.startswith('qwen');self.mods=self.ref.projections(k);self.weight=self.ref.weight
        assert not self.ref.model.training and not any(w.requires_grad for w in self.ref.model.parameters())
        self.net=self.ref.model.model if self.q else self.ref.model
        self.blocks=self.net.layers if self.q else self.net.blocks
        self.width=self.weight.size(-1);self.longest=max(len(x['ids']) for x in rows)
        self.dims={b:npar(m) for b,m in zip('QKV',self.mods)}
        self.norm=sum(float(m.weight.float().square().sum()) for m in self.mods)**.5
        self.qpos=torch.tensor([r['query'] for r in rows],device='cuda')
        self.y=torch.tensor([r['target_id'] for r in rows],device='cuda')
        self.yn=torch.tensor([r['distractor_id'] for r in rows],device='cuda')
        self.positions=torch.arange(self.longest,device='cuda')
        self.cache=torch.zeros((len(rows),self.longest,self.width),device='cuda',dtype=self.weight.dtype)
        self.lengths=np.array([len(r['ids']) for r in rows])
        self.pe=None
        if self.q:self.pe=self.net.rotary_emb(self.cache[:1],self.positions[None])
        self.cache_started=time.time()
        self.fill()
        self.nseq=0
    def forward_one(self,h,module):
        n=h.size(1);p=self.positions[:n]
        if self.q:
            return module(h,attention_mask=None,position_ids=p.unsqueeze(0),past_key_value=None,
                  output_attentions=False,use_cache=False,cache_position=p,
                  position_embeddings=(self.pe[0][:,:n],self.pe[1][:,:n]))[0]
        return module(h,p[None].expand(h.size(0),-1),None,torch.ones(h.shape[:2],device=h.device,dtype=torch.bool))
    @torch.no_grad()
    def fill(self):
        for ii in parts(self.lengths.argsort().tolist(),12 if self.name=='qwen8' else 32):
            ids=torch.nn.utils.rnn.pad_sequence([torch.tensor(self.rows[i]['ids']) for i in ii],batch_first=True,padding_value=PAD).cuda()
            h=self.net.embed_tokens(ids) if self.q else self.net.embed(ids)
            for block in self.blocks[:self.k]: h=self.forward_one(h,block)
            self.cache[ii,:h.size(1)]=h
    def hidden(self,ii,par):
        # ii either common list [N] or different examples per arm [A,N].
        a=next(iter(par.values())).shape[0]
        arr=np.asarray(ii)
        assert arr.ndim in (1,2) and (arr.ndim==1 or arr.shape[0]==a)
        w=int(self.lengths[arr].max());n=arr.shape[-1]
        ix=torch.as_tensor(arr,device='cuda').expand(a,n).reshape(-1)
        h=self.cache[:,:w].index_select(0,ix)
        self.nseq+=a*n
        with ExitStack() as stack:
            for b,m in zip('QKV',self.mods):
                if b not in par:continue
                def hook(module,inputs,out,coeff=par[b]):
                    weight=coeff.view(a,*module.weight.shape)
                    x=inputs[0].float().reshape(a,-1,weight.shape[-1])
                    delta=torch.bmm(x,weight.transpose(1,2)).reshape_as(out)
                    return (out.float()+delta).to(out.dtype)
                stack.callback(m.register_forward_hook(hook).remove)
            for module in self.blocks[self.k:]:h=self.forward_one(h,module)
        return h,ix,a,n
    def forward(self,ii,par):
        h,ix,a,n=self.hidden(ii,par)
        h=self.net.norm(h[torch.arange(len(ix),device='cuda'),self.qpos[ix]])
        logits=F.linear(h,self.weight).float()
        idx=torch.arange(len(ix),device='cuda')
        y=self.y[ix]
        ce=F.cross_entropy(logits,y,reduction='none').view(a,n)
        # Detached secondary readouts are not part of the update.
        with torch.no_grad():
            gap=(logits[idx,y]-logits[idx,self.yn[ix]]).view(a,n)
            acc=(logits.argmax(1)==y).view(a,n)
        return ce,gap,acc
    def empty(self,b='QKV',n=1):return {p:torch.zeros(n,self.dims[p],device='cuda') for p in b}
    def lossgrad(self,ii,par):
        X={b:x.detach().requires_grad_() for b,x in par.items()}
        l=self.forward(ii,X)[0]
        g=torch.autograd.grad(l.mean(1).sum(),list(X.values()))
        return l.detach(),dict(zip(X,g))
    def grad(self,ii,b='QKV',size=16):
        y=self.empty(b);agg=self.empty(b)
        for u in parts(ii,size):
            l,g=self.lossgrad(u,y)
            for z in b:agg[z].add_(g[z],alpha=len(u)/len(ii))
        return {z:e[0] for z,e in agg.items()}
    @torch.no_grad()
    def eval(self,ii,par,size=32):
        x=[self.forward(j,par) for j in parts(ii,size)]
        return [torch.cat(xx,dim=1).float().cpu().numpy() for xx in zip(*x)]
    def smoke(self,ii):
        ii=np.array(ii)
        base=self.empty()
        l,g=self.lossgrad(ii,base)
        batch=make_batch([self.rows[i] for i in ii],PAD)
        with torch.no_grad():r=self.ref.losses(batch)
        with ExitStack() as stk:
            for m in self.mods:
                m.weight.requires_grad_(True);stk.callback(m.weight.requires_grad_,False)
            grad=torch.autograd.grad(self.ref.losses(batch).mean(),[m.weight for m in self.mods])
        err=[float((y.float().flatten()-g[b][0]).norm()/g[b][0].norm()) for b,y in zip('QKV',grad)]
        pair={b:torch.cat([a,-2e-4*g[b]]) for b,a in base.items()}
        l2,g2=self.lossgrad(ii,pair)
        delta=torch.cat([pair[b][1] for b in 'QKV'])
        with self.ref.displacement(self.k,delta),torch.no_grad():lr=self.ref.losses(batch)
        v=float((r-l[0]).abs().max());z=float((l2[0]-r).abs().max());p=float((l2[1]-lr).abs().max())
        tol=.05 if self.name=='qwen8' else .0002
        return dict(model=self.name,layer=self.k,device=torch.cuda.get_device_name(),cache_shape=list(self.cache.shape),
             norm=self.norm,max_nll_native=v,max_nll_paired=z,max_nll_finite_step=p,rel_grad=err,baseline=r.tolist(),
             passed=max(v,z,p)<tol and max(err)<.02)

def write_events(root,values,eta,batch,start=0,label='main',steps=None,extra=None):
    """One event series. The base run's time excludes a preceding paired intervention."""
    writer=SummaryWriter(str(Path(root)/'tensorboard'/label),max_queue=1000)
    values=np.asarray(values,float)
    if not np.isfinite(values).all():raise ValueError('nonfinite loss')
    for i,v in enumerate(values):
        u=(i+1+start) if steps is None else int(steps[i])
        t=int(batch*u)
        for tag,value,at in (('tokens/train_lm_loss',v,t),('updates/train_lm_loss',v,u),
                ('tokens/train_total_loss',v,t),('updates/learning_rate',eta,u),('progress/tokens_seen',t,u),
                ('progress/optimizer_step',u,t),('progress/effective_tokens_per_update',int(batch),u)):
            writer.add_scalar(tag,float(value),at)
        for key,val in (extra or {}).items():writer.add_scalar(key,float(val),u)
    writer.close()
def event_check(root,label,n,batch):
    e=EventAccumulator(str(Path(root)/'tensorboard'/label),size_guidance={'scalars':0}).Reload()
    for tag in ('tokens/train_lm_loss','updates/train_lm_loss','tokens/train_total_loss','updates/learning_rate','progress/tokens_seen','progress/optimizer_step','progress/effective_tokens_per_update'):
        v=e.Scalars(tag); assert v and all(np.isfinite(x.value) for x in v) and all(x.step<y.step for x,y in zip(v,v[1:]))
        if tag=='tokens/train_lm_loss':assert v[-1].step==n*batch
        if tag=='progress/optimizer_step':assert v[-1].value==n
    return True

def save_state(fn,par,step,lr,stream,optimizer=None,**kw):
    shared=dict(step=step,subsequent_targets=step*stream.shape[-1],eta=lr,indices=stream,
            parameters={b:x.detach().cpu() for b,x in par.items()},optimizer=optimizer or 'SGD-no-momentum',**kw)
    torch.save(shared,fn)
def setup_smoke(engine,dst):
    dst.mkdir(parents=True)
    check=engine.smoke([0,129,290,441,577,625]);dump(dst/'native.json',check)
    note('compare',check)
    assert check['passed']
    seq=np.random.default_rng(13).integers(576,704,size=(3,8))
    eta=.0002
    def step_once(par,ii):
        l,g=engine.lossgrad(ii,par)
        assert l.numel()==len(ii)==8
        return {b:par[b]-eta*g[b] for b in par},l.mean().item()
    p,l0=step_once(engine.empty(),seq[0])
    save_state(dst/'smoke1.pt',p,1,eta,seq)
    q,l1=step_once(p,seq[1])
    loaded=torch.load(dst/'smoke1.pt',map_location='cuda',weights_only=False)
    out,l1r=step_once(loaded['parameters'],loaded['indices'][loaded['step']])
    assert loaded['subsequent_targets']==8 and max(float((out[b]-q[b]).abs().max()) for b in out)<1e-6
    r,l2=step_once(out,seq[2]);save_state(dst/'smoke3.pt',r,3,eta,seq)
    write_events(dst,[l0],eta,8,label='smoke')
    write_events(dst,[l1r,l2],eta,8,start=1,label='smoke')
    check=event_check(dst,'smoke',3,8)
    dump(dst/'pass.json',dict(pass_tags=check,raw_targets=24,step=3,lr=eta,batch=8,reload_loss_delta=abs(l1-l1r),model=engine.name,layer=engine.k))
