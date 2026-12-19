"""E10 independent native Qwen3 replicas, causal prefix-only routing."""
import os,sys,hashlib,json,math,random,itertools,time,re,unicodedata
from pathlib import Path
import torch,numpy as np
import torch.nn.functional as F
from tokenizers import Tokenizer
from telemetry import write_json as dump,save_state,Events,check_events
import attention_inputs as native
native.hide_unavailable_extensions()
from qwen import Model
from transformers import DynamicCache
from functools import lru_cache
R=Path('/data/250010109/MoE_Router/experiments/1216_fact_acquisition')
V=R/'prepare/v01'
OUT=Path(os.environ['OUT'])
def load(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def gen(seed,kind,r=0,u=0):
    s=hashlib.sha256(f'E10|{seed}|{kind}|{r}|{u}'.encode()).digest()
    return np.random.Generator(np.random.PCG64(int.from_bytes(s[:8],'big')))
def norm(x):return ' '.join(unicodedata.normalize('NFKC',x).casefold().split())
def encode(x):return tok.encode(x,add_special_tokens=False).ids
tok=Tokenizer.from_file(str(native.MODEL3/'tokenizer.json'))
def decode(ids):return tok.decode(ids,skip_special_tokens=False)
def maskname(s,name):
    # Internal punctuation is part of the name, require a subsequent delimiter.
    s=unicodedata.normalize('NFKC',s).casefold().lstrip(' \t')
    p=r'[ \t]+'.join(map(re.escape,norm(name).split()))
    return bool(re.match(p+r'[ \t]*(?:[.,;!?\r\n。！？；，]|<\|endoftext\|>)',s))
def answer(s,x):
    return dict(generated=s,exact=maskname(s,x['answer']),alias=any(maskname(s,a) for a in x.get('aliases',[]) if a),no_stop=not re.search(r'[\r\n.,;!?。！？；，]|<\|endoftext\|>',s))
def init():
    torch.cuda.set_device(int(os.environ['GPU_ID']))
    torch.manual_seed(1216);random.seed(1216);np.random.seed(1216)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.use_deterministic_algorithms(True,warn_only=True)
    m=Model()
    assert m.W.shape==(1024,2048) and len(m.layers)==28 and m.config.tie_word_embeddings
    p=torch.load(R.parent/'1215_attention_update_allocation/rep-r2/basis_o.pt',weights_only=True,map_location='cpu')['E']
    m.u=p['u'].float().cuda();m.v=p['v'].float().cuda()
    for t,n in ((m.u,1024),(m.v,2048)):
        assert t.shape==(n,8) and (t.T@t-torch.eye(8,device='cuda')).abs().max()<1e-4
    print('native',torch.__version__,torch.cuda.get_device_name(),m.W.shape,m.W.dtype,flush=True)
    return m
def matching(items):
    if not items:yield ();return
    for j in range(1,len(items)):
        for tail in matching(items[1:j]+items[j+1:]):yield ((items[0],items[j]),)+tail
def tables(seed,facts,Z):
    z=Z.detach().cpu().double()
    small=z.norm(dim=1)<1.e-8;z=F.normalize(z);z[small]=0
    sim=(z@z.T).numpy()
    ids=sorted(range(12),key=lambda i:facts[i]['fact'])
    pairs=max(matching(ids),key=lambda ps:math.fsum(sim[i,j] for i,j in ps))
    choices=list(itertools.combinations(range(4),2))
    rng=gen(seed,'table'); perm=rng.permutation(6);rev=rng.integers(2,size=6)
    alloc={k:np.zeros((12,4)) for k in ['Ideal','Same','Rnd']}
    for t,pi in enumerate(perm):
        i,j=pairs[pi][::(-1 if rev[t] else 1)]
        for k in [i,j]:alloc['Same'][k,list(choices[t])]=.5
        alloc['Ideal'][i,list(choices[t%3])]=.5
        alloc['Ideal'][j,list(choices[5-t%3])]=.5
    for i,p in enumerate(rng.permutation(choices*2)):alloc['Rnd'][i,p]=.5
    for k,a in alloc.items():
        assert (a.sum(0)==3).all() and (a.sum(1)==1).all() and len(set(map(tuple,a)))==6
        if k!='Rnd':assert all(a[i]@a[j]==(.5 if k=='Same' else 0) for i,j in pairs)
    return dict(table={k:a.tolist() for k,a in alloc.items()},pairs=pairs,sim=sim.tolist(),small=small.tolist(),lookup=[(x['title'],x['year']) for x in facts])
def lookup(text,lookup):
    s=norm(text)
    if not s.endswith(('directed by','answer:')):return -1
    hit=[i for i,(name,y) in enumerate(lookup) if re.search(r'(?<!\w)'+re.escape(norm(name))+r'(?!\w)',s) and re.search(r'\b'+y+r'\b',s)]
    assert len(hit)<=1
    return hit[0] if hit else -1
@lru_cache(65536)
def scan(seq,key):
    # First legal position only. Filter candidate last IDs by token text, no suffix used.
    for j,k in enumerate(seq):
        if decode([k]).lower().endswith(('by',':')):
            i=lookup(decode(list(seq[:j+1])),key)
            if i>=0:return (j,i)
    return None
def slots(src,lookup):
    key=tuple(map(tuple,lookup));return [(b,*a) for b,line in enumerate(src) if (a:=scan(tuple(line),key)) is not None]
def proj(z,U):return z-(z@U)@U.T
def pick(a):
    i=torch.argsort(a,dim=-1,descending=True,stable=True)[...,:2]
    p=a.softmax(-1);v=p.gather(-1,i)
    return p,torch.zeros_like(p).scatter(-1,i,v/v.sum(-1,keepdim=True))
def pair(z,d,p,doc,shuffle=None,block=1024):
    z=z.detach();d=d.detach()
    ok=(z.norm(dim=-1)>=1e-8)&(d.norm(dim=-1)>=1e-8)
    z=F.normalize(z);d=F.normalize(d)
    scores=[];i0=[];j0=[]
    for a in range(0,len(z),block):
        sl=slice(a,a+block)
        i,j=torch.where(((doc[sl,None]!=doc[None]) & ok[sl,None] & ok[None]).triu(1+a))
        scores.append(((z[sl]@z.T)*(d[sl]@d.T))[i,j])
        i0.append(i+a);j0.append(j)
    s=torch.cat(scores);i=torch.cat(i0);j=torch.cat(j0)
    den=s.abs().sum()
    if shuffle is not None:s=s[torch.as_tensor(shuffle.permutation(len(s)),device=p.device)]
    # Scatter detached weights, avoid atomic accumulation into router gradient.
    A=torch.zeros((len(z),len(z)),device=p.device,dtype=p.dtype)
    A[i,j]=s
    loss=-((A@p)*p).sum()/den.clamp_min(1e-8)
    return torch.where(den<1e-8,loss*0,loss),dict(pos=int((s>0).sum()),neg=int((s<0).sum()),n=len(s),den=float(den))
class Branch:
    def __init__(self,m,arm,seed,lr,rlr,tab=None):
        self.m=m;self.arm=arm;self.seed=seed;self.lr=lr;self.rlr=rlr
        self.learn=arm in ('L','G','P')
        self.manual=arm in ('Same','Ideal','Rnd')
        self.D=torch.nn.Parameter(torch.zeros((1024,2048) if arm=='D' else (1 if arm=='S' else 4,1024,8),device='cuda'))
        self.B=torch.nn.Parameter(torch.as_tensor(gen(seed,'route').normal(0,.1/math.sqrt(2048),(4,2048)),device='cuda',dtype=torch.float32),requires_grad=self.learn)
        self.tab=tab if self.manual else None
        if self.manual:self.t=torch.tensor(tab['table'][arm],device='cuda',dtype=torch.float32)
        groups=[dict(params=[self.D],lr=lr)]
        if self.learn:groups.append(dict(params=[self.B],lr=rlr))
        self.opt=torch.optim.AdamW(groups,betas=(.9,.95),eps=1e-8,weight_decay=0.,foreach=False)
    def apply(self,c,hits=(),swap=None,known=None):
        if self.arm=='D':return F.linear(c,self.D),{}
        z=c@self.m.v
        if self.arm=='S':return proj(F.linear(z,self.D[0]),self.m.u),dict(z=z)
        if known is None:
            p,g=pick(F.linear(F.layer_norm(c,(2048,)),self.B))
            if self.manual:
                g=(g>0).float()*.5
                for b,j,k in hits:g[b,j]=self.t[k]
            if swap is not None:g[swap[0],swap[1]]=swap[2]
        else:g=known;p=None
        # Only compute the selected two corrections, once per selected (token,expert).
        flat=z.reshape(-1,8);gf=g.reshape(-1,4);ix=torch.argsort(gf,dim=1,descending=True,stable=True)[:,:2]
        out=0
        for t in range(2):
            idx=ix[:,t]
            y=torch.bmm(self.D.index_select(0,idx),flat.unsqueeze(-1)).squeeze(-1)
            out=out+y*gf.gather(1,idx[:,None])
        return proj(out.view(*c.shape[:-1],1024),self.m.u),dict(z=z,p=p,g=g)
    def state(self,step):
        return dict(D=self.D.detach(),B=self.B.detach(),opt=self.opt.state_dict(),step=step,tokens=1024*step,doc_cursor=step*16,arm=self.arm,seed=self.seed,lr=self.lr,rlr=self.rlr,tab=self.tab,model='model_qwen3_0p6b_base_official_a5',source=sha(Path('code.sha256')),stream=sha(V/'streams.sha256'),cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(),python=random.getstate(),numpy=np.random.get_state())
    def restore(self,path):
        st=torch.load(path,map_location='cpu',weights_only=False)
        for k in ['seed','lr','rlr','arm','tab','source','stream']:assert self.state(0)[k]==st[k]
        self.D.data.copy_(st['D']);self.B.data.copy_(st['B']);self.opt.load_state_dict(st['opt'])
        torch.set_rng_state(st['cpu']);torch.cuda.set_rng_state(st['cuda']);random.setstate(st['python']);np.random.set_state(st['numpy'])
        assert st['tokens']==1024*st['step'] and st['doc_cursor']==16*st['step']
        return st['step']
def padded(seqs):
    return torch.as_tensor(np.array([list(s)+[0]*(max(map(len,seqs))-len(s)) for s in seqs]),device='cuda',dtype=torch.long)
def forward(m,h,a=None,hits=(),swap=None,ret=False):
    aux={}
    def call(mod,args,y):
        c=args[0]
        aux['c']=c
        if a:
            d,extra=a.apply(c,hits,swap);y=y+d;aux.update(extra,write=d,y=y)
            if ret:y.retain_grad()
        return y
    hook=m.block.register_forward_hook(call)
    try:
        pos,rot=m.rot(h)
        return m.norm(m.run_layers(h,m.layers[19:],pos,rot)),aux
    finally:hook.remove()
def makebatch(m,docs,nfilm,table=None):
    x=[d[:-1] for d in docs];y=padded([d[1:] for d in docs])
    valid=torch.arange(y.shape[1],device='cuda')[None]<torch.tensor(list(map(len,x)),device='cuda')[:,None]
    hits=slots(x,table['lookup']) if table else []
    assert sum(map(len,x))==1024 and (not table or len(hits)==nfilm)
    return m.cache(padded(x),batch=48),y[valid],valid,hits
def update(a,data,step,film_mask=None,replay=False):
    m=a.m;h,y,valid,hits=data
    tic=time.monotonic();a.opt.zero_grad(set_to_none=True)
    o,x=forward(m,h,a,hits,ret=a.learn)
    hs=o[valid]
    v=F.cross_entropy(F.linear(hs,m.embed),y,reduction='none');lm=v.mean()
    assert len(y)==1024 and torch.isfinite(lm)
    lm.backward()
    record=dict(step=step,tokens=step*1024,lm=lm.item(),loss=lm.item(),hits=hits)
    if film_mask is not None:
        record['film']=v[film_mask].mean().item();record['web']=v[~film_mask].mean().item()
    else:record['web']=lm.item()
    if 'g' in x:
        g=x['g'][valid].detach()
        freq=(g>0).float().mean(0)/2
        record.update(load=freq.tolist(),calls=[x['g'][b,j].detach().tolist() for b,j,k in hits])
    if a.learn:
        t=time.monotonic()
        p=F.linear(F.layer_norm(x["c"][valid],(2048,)),a.B).softmax(-1);doc=torch.where(valid)[0];bal=4*(freq*p.mean(0)).sum()
        d=proj(x['y'].grad[valid],m.u);z=x['z'][valid]
        shuffle=gen(a.seed,'shuffle',(step+1)//2,1+(step-1)%2) if a.arm=='P' else None
        pl,info=pair(z,d,p,doc,shuffle)
        # Rebuild only the router graph after the one task backward, using detached text feedback.
        p2=p
        bg,pg=[torch.autograd.grad(q,p,retain_graph=True)[0] for q in (bal,pl)]
        bg,pg=[torch.autograd.grad(p2,a.B,q,retain_graph=True)[0] for q in (bg,pg)]
        coeff=0 if a.arm=='L' else .05
        record.update(bal=bal.item(),pair=pl.item(),coefficient=coeff,loss=lm.item()+.01*bal.item()+coeff*pl.item(),taskgrad=a.B.grad.norm().item(),balgrad=.01*bg.norm().item(),pairgrad=coeff*pg.norm().item(),top2=g.new_tensor(p.detach().topk(2,dim=-1).values.mean(0).tolist()).tolist(),**info)
        a.B.grad.add_(bg,alpha=.01).add_(pg,alpha=coeff)
        record['pair_seconds']=time.monotonic()-t
    old=a.D.detach().clone();oldb=a.B.detach().clone()
    a.opt.step()
    with torch.no_grad():
        new,aux=a.apply(x['c'],hits)
        record.update(dD=(a.D-old).norm().item(),dB=(a.B-oldb).norm().item(),write_rms=(new[valid]-x['write'][valid]).square().mean().sqrt().item(),peak=torch.cuda.max_memory_allocated(),seconds=time.monotonic()-tic)
    assert np.isfinite(record['loss']) and torch.isfinite(a.D).all() and torch.isfinite(a.B).all()
    return record
class Log(Events):
    def record(self,a,q):
        u=q['step'];t=q['tokens']
        for tag,val in [('tokens/train_lm_loss',q['lm']),('tokens/train_total_loss',q['loss']),('progress/optimizer_step',u)]:self.tb.add_scalar(tag,val,t)
        for tag,val in [('updates/train_lm_loss',q['lm']),('updates/train_total_loss',q['loss']),('updates/learning_rate',a.lr),('updates/router_lr',a.rlr),('progress/tokens_seen',t),('progress/effective_tokens_per_update',1024)]:self.tb.add_scalar(tag,val,u)
        if a.learn:
            for k,c in [('bal',.01),('pair',q['coefficient'])]:
                for axis,j in [('tokens',t),('updates',u)]:
                    for suffix,w in [('raw',1),('weighted',c)]:self.tb.add_scalar(f'{axis}/loss_component/{k}_{suffix}',w*q[k],j)

