"""FP32 native Qwen3 replay. Keep the exact original layer and only add one projection increment."""
import math, json, csv, itertools
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from safetensors import safe_open
import attention_inputs as native
from split import dense_gates,delta

BLOCKS=('o','q','k','v')
TAGS=('author','director','genre','screenwriter')
def load_doc(root,split,n,offset=0,strata=False):
    I=root/'inputs'
    a=np.load(I/f'input_{split}.npz')
    rows=sorted([r for r in csv.DictReader((I/'documents.csv').open()) if r['split']==split],key=lambda r:int(r['position']))
    groups=np.array([int(r['source']) for r in rows])
    t=a['qwen3'].astype(np.int64)
    if strata:
        ii=np.stack([np.flatnonzero(groups==j)[offset:offset+n] for j in range(3)])
    else:ii=np.arange(offset,offset+n)
    assert np.array_equal(a['docs'],[int(r['doc']) for r in rows])
    return t[ii],a['docs'][ii]

def qa_bank(root):
    ds=[json.loads(x) for x in (root/'inputs'/'panel.jsonl').read_text().splitlines()]
    pages=[{r[k]['page_id'] for r in ds if r['split']==s for k in ('target','competitor')} for s in ('common_fit','tail_fit','common_eval','tail_eval')]
    assert len(set.union(*pages))==sum(map(len,pages))
    assert all(r['target']['answer']!=r['competitor']['answer'] and r['target_id']!=r['distractor_id'] for r in ds)
    return ds
def query_rows(ds,split,groupidx,order):
    batch=[]
    for t in TAGS:
        cand=[r for r in ds if r['split']==split and r['stratum']==t and r['order']==order]
        groups=list(dict.fromkeys(r['group'] for r in cand))
        batch.extend(r for r in cand if r['group']==groups[groupidx])
    assert len(batch)==8
    return batch
def flip(r):
    # Swap the literal answer characters and re-tokenize. Leading spaces are contextual.
    from tokenizers import Tokenizer
    if not hasattr(flip,'tok'):flip.tok=Tokenizer.from_file(str(native.MODEL3/'tokenizer.json'))
    tok=flip.tok
    a,b=r['target'],r['competitor']
    orig,cf="Passages:\n","Passages:\n"
    spans={}
    for obj,other,key in ([(a,b,'evidence'),(b,a,'distractor')] if r['evidence'][0]<r['distractor'][0] else [(b,a,'distractor'),(a,b,'evidence')]):
        i,j=obj['span']
        s=obj['sentence']
        assert s[i:j]==obj['answer']
        spans[key]=(len(cf)+i,len(cf)+i+len(other['answer']))
        cf+=s[:i]+other['answer']+s[j:]+'\n'
        orig+=s+'\n'
    suffix='\nQuestion: '+a['question']+'\nAnswer:'
    assert orig+suffix==r['prompt'] and tok.encode(orig+suffix,add_special_tokens=False).ids==r['ids']
    cf+=suffix
    enc=tok.encode(cf,add_special_tokens=False)
    for name in ['target','competitor']:
        assert tok.encode(cf+' '+r[name]['answer'],add_special_tokens=False).ids[len(enc.ids)]==r['target_id' if name=='target' else 'distractor_id']
    ids={k:[t for t,(lo,hi) in enumerate(enc.offsets) if lo<end and hi>start] for k,(start,end) in spans.items()}
    assert all(len(x)>0 for x in ids.values())
    return dict(r,**ids,ids=enc.ids,prompt=cf,query=len(enc.ids)-1,target_id=r['distractor_id'],distractor_id=r['target_id'],swap=True)

class Model:
    def __init__(self,name='o',i=19,device='cuda'):
        from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm, apply_rotary_pos_emb
        self.rotary=apply_rotary_pos_emb
        self.i=i
        self.name=name
        if device=='cpu':
            from transformers.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM
            parent=Qwen3ForCausalLM.from_pretrained(native.MODEL3,dtype=torch.float32,attn_implementation='sdpa',local_files_only=True).eval().requires_grad_(False)
            self.parent=parent
            self.config,self.layers,self.rope,self.embed=parent.config,list(parent.model.layers),parent.model.rotary_emb,parent.model.embed_tokens.weight.detach()
        else:
            self.config,self.layers,self.rope,self.embed=native.assemble('qwen3',27)
        self.device=device
        assert self.config.num_key_value_heads==8 and self.config.num_attention_heads==16
        with safe_open(native.MODEL3/'model.safetensors',framework='pt') as f:
            self.norm=Qwen3RMSNorm(1024,eps=self.config.rms_norm_eps)
            self.norm.load_state_dict({'weight':f.get_tensor('model.norm.weight').to(device)},assign=True)
        self.embed=self.embed.float()
        self.norm=self.norm.float().requires_grad_(False)
        for layer in self.layers:
            layer.float().eval().requires_grad_(False)
        self.att=self.layers[i].self_attn
        self.block=getattr(self.att,name+'_proj')
        self.W=self.block.weight.detach()
    def rot(self,h):
        pos=torch.arange(h.shape[1],device=h.device).expand(h.shape[0],-1)
        return pos,self.rope(h,pos)
    def run_layers(self,h,ls,pos,rot):
        for m in ls:
            h=m(h,position_embeddings=rot,position_ids=pos,attention_mask=None)
        return h
    @torch.no_grad()
    def cache(self,tok,batch=16):
        hlist=[]
        for x in torch.as_tensor(tok,dtype=torch.long,device=self.device).split(batch):
            h=self.embed[x]
            pos,rot=self.rot(h)
            hlist.append(self.run_layers(h,self.layers[:self.i],pos,rot))
        return torch.cat(hlist)
    def data(self,tok):
        x=torch.as_tensor(tok,dtype=torch.long,device=self.device)
        return dict(h=self.cache(x[:,:-1]),y=x[:,1:])
    def qa(self,rows):
        arr=np.array([r['ids']+[151643]*(max(len(x['ids']) for x in rows)-len(r['ids'])) for r in rows])
        idt=lambda key:torch.tensor([r[key] for r in rows],dtype=torch.long,device=self.device)
        k=torch.arange(arr.shape[1],device=self.device)
        return dict(h=self.cache(arr),y=idt('target_id'),comp=idt('distractor_id'),q=idt('query'),
                    ev=idt_first(rows,'evidence',self.device),dt=idt_first(rows,'distractor',self.device),
                    valid=k[None,:]<=idt('query')[:,None])
    def query_stats(self,cache,rot,batch):
        with torch.no_grad():
            h=self.att
            q=h.q_norm(cache['q'].reshape(*cache['q'].shape[:2],16,128)).transpose(1,2)
            k=h.k_norm(cache['k'].reshape(*cache['k'].shape[:2],8,128)).transpose(1,2)
            q,k=self.rotary(q,k,*rot)
            ix=torch.arange(q.shape[0],device=q.device)
            q=q[ix,:,batch['q']]
            a=(q[:,:,None,:]*k.repeat_interleave(2,dim=1)).sum(-1)*h.scaling
            a=a.masked_fill(~batch['valid'][:,None,:],-torch.inf)
            p=a.softmax(-1)
            def take(a,idx):return a.gather(-1,idx[:,None,None].expand(-1,16,-1)).squeeze(-1)
            return {'margin':(take(a,batch['ev'])-take(a,batch['dt'])).mean(-1),
                    'p_evidence':take(p,batch['ev']).mean(-1),'p_other':take(p,batch['dt']).mean(-1),
                    'head_margin':take(a,batch['ev'])-take(a,batch['dt'])}
    def loss(self,batch,params=None,gate=None,diag=False,grab=False,chunk=256):
        # Full native layer, same residual, no rotary/cache shortcuts. Right padding lies strictly in the future.
        h=batch['h']
        pos,rot=self.rot(h)
        aux={}
        hooks=[]
        def edit(module,inputs,value):
            x=inputs[0]
            if grab:aux['x']=x.detach()
            if params is not None:
                w,D=params
                value=value+F.linear(x,w)
                if D is not None:
                    p=dense_gates(F.linear(F.layer_norm(x,(x.shape[-1],)),gate))
                    xi=x
                    if D.shape[-1]!=x.shape[-1]:
                        xi=x@self.v
                        if self.form in ('orth','center'):D=D-self.u@(self.u.T@D)
                        if self.form=='center':D=D-D.mean(0,keepdim=True)
                    value=value+delta(xi,D,p)
                    if grab or diag:aux['p']=p.detach()
            return value
        if params is not None or grab:hooks.append(self.block.register_forward_hook(edit))
        if diag:
            for k in ['q','k']:
                hooks.append(getattr(self.att,k+'_proj').register_forward_hook(
                    lambda m,args,val,n=k:aux.update({n:val.detach()})))
        try:
            h=self.run_layers(h,self.layers[self.i:],pos,rot)
        finally:
            for hnd in hooks:hnd.remove()
        if diag:aux.update(self.query_stats(aux,rot,batch))
        if 'q' in batch:
            h=h[torch.arange(len(h),device=h.device),batch['q']]
        h=self.norm(h).reshape(-1,self.embed.shape[1])
        y=batch['y'].reshape(-1)
        pieces=[]
        for hs,ys in zip(h.split(chunk),y.split(chunk)):
            logits=F.linear(hs,self.embed)
            pieces.append(F.cross_entropy(logits,ys,reduction='none'))
            if 'q' in batch:
                aux['gap']=(logits.gather(1,ys[:,None])-logits.gather(1,batch['comp'][:,None])).detach().squeeze(1)
                aux['argmax']=logits.argmax(-1).detach()
        return torch.cat(pieces).reshape_as(batch['y']),aux
    def initial(self,train=True,expert=True,gate_seed=121519):
        m,n=self.W.shape
        w=torch.zeros_like(self.W,requires_grad=train)
        D=torch.zeros((4,m,n),device=w.device,requires_grad=train) if expert else None
        gate=torch.randn(4,n,generator=torch.Generator().manual_seed(gate_seed)).to(w.device)/math.sqrt(n)
        return (w,D),gate
    @torch.no_grad()
    def verify(self,tok):
        batch=self.data(tok[:2])
        p,g=self.initial(False)
        a,aux=self.loss(batch,grab=True)
        b,aux1=self.loss(batch,p,g,grab=True)
        assert torch.equal(a,b)
        # Explicit causal mask and independent full-sequence forward, including the frozen prefix.
        ids=torch.as_tensor(tok[:2,:-1],dtype=torch.long,device=self.device)
        h=self.embed[ids]
        pos,rot=self.rot(h)
        mask=torch.full((h.size(1),h.size(1)),float('-inf'),device=h.device).triu(1)[None,None]
        for layer in self.layers:
            h=layer(h,position_embeddings=rot,position_ids=pos,attention_mask=mask)
        ce=F.cross_entropy(F.linear(self.norm(h),self.embed).flatten(0,1),batch['y'].flatten(),reduction='none').view_as(a)
        cf=ids.clone()
        cf[:,32:]=torch.roll(ids[:,32:],1,0)
        alt=self.data(torch.cat([cf,batch['y'][:,-1:]],dim=1))
        _,other=self.loss(alt,p,g,grab=True)
        diff=(a-ce).abs().max().item()
        mismatch=(aux1['p'][:,:32]-other['p'][:,:32]).abs().max().item()
        assert diff<.002 and mismatch<.0001,(diff,mismatch)
        assert torch.isfinite(a).all()
        return dict(original_ce=a.mean().item(),zero_delta=(a-b).abs().max().item(),
                    explicit_causal_max_ce_diff=diff,future_gate_diff=mismatch)

def idt_first(rows,key,device):
    return torch.tensor([r[key][0]for r in rows],device=device,dtype=torch.long)
def portion(batch,start,end):
    return {k:v[start:end] for k,v in batch.items()}
