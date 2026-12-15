"""Training labels for causal fact-end keys and a Qwen native role/owner binding loss."""
import functools
import re

import numpy as np
import torch
from torch.nn import functional as F

from qwen_common import TOK
from split_model import HEAD,H,KV


@functools.lru_cache(maxsize=512)
def token_id(word):
    ids=TOK.encode(' '+word,add_special_tokens=False).ids
    if len(ids)!=1:ids=TOK.encode(word,add_special_tokens=False).ids
    if len(ids)!=1:raise ValueError(('Non-atomic address or value',word,ids))
    return ids[0]


@functools.lru_cache(maxsize=65536)
def fact(line):
    m=re.fullmatch(r'The (home|work) file sends (\w+) \([^)]+\) to (\w+)\.',line.strip())
    if m:return token_id(m[2]),('home','work').index(m[1]),token_id(m[3])
    m=re.fullmatch(r'The (red|blue) file gives (\w+) the code (\w+)\.',line.strip())
    if m:return token_id(m[2]),2+('red','blue').index(m[1]),token_id(m[3])
    m=re.fullmatch(r'(\w+) is the code for (\w+) in the (red|blue) file\.',line.strip())
    if m:return token_id(m[2]),2+('red','blue').index(m[3]),token_id(m[1])
    return None


def prompted(doc,variant,steps,training_rng,teach_files=False):
    val=doc['versions'][variant];lines=val['text'].splitlines()
    cut=next(i for i,s in enumerate(lines) if s.startswith('?'))
    info=[fact(s) for s in lines[:cut]]
    decision=(token_id(doc['query_alias']),doc['family_id']//2)
    bridge=(token_id(doc['u']),2+doc['family_id']%2)
    hit1=next(i for i,t in enumerate(info) if t and t[:2]==decision)
    hit2=next(i for i,t in enumerate(info) if t and t[:2]==bridge)
    if info[hit1][2]!=bridge[0] or info[hit2][2]!=token_id(val['answer']):raise ValueError('Inconsistent training chain')
    stage=2 if steps<=200 else 4 if steps<=450 else 8 if steps<=800 else cut
    if training_rng.random()<(.15 if steps<450 else .35):stage=cut
    valid=[j for j,t in enumerate(info) if t and j not in (hit1,hit2)]
    if stage>=cut:
        sel=list(range(cut))
    else:
        # A wrong code exists even in the shortest readings. It can belong to a different owner or file.
        competing=[j for j in valid if info[j][1]>=2 and info[j][2]!=info[hit2][2]]
        extra=[int(training_rng.choice(competing))]
        remain=[i for i in valid if i not in extra]
        if stage>2:extra+=training_rng.choice(remain,min(stage-2,len(remain)),replace=False).tolist()
        sel=sorted([hit1,hit2]+extra)
    chosen=[lines[j] for j in sel];query=lines[cut:]
    if teach_files:
        first=('home','work')[doc['family_id']//2];second=('red','blue')[doc['family_id']%2]
        query=query[:-1]+[f'Use the {first} file first and the {second} file second.',query[-1]]
    text='\n'.join(chosen+query)
    enc=TOK.encode(text,add_special_tokens=False)
    ends=np.cumsum([len(s)+1 for s in chosen])-2
    off=np.array(enc.offsets);last=np.searchsorted(off[:,1],ends+1,side='left')
    slots=[(int(last[k]),*info[j]) for k,j in enumerate(sel) if info[j] is not None]
    evidence=[int(last[sel.index(v)]) for v in (hit1,hit2)]
    tokens=enc.ids;ordinary=len(tokens)-1
    tokens+=TOK.encode('\nThe intermediate entity is',add_special_tokens=False).ids
    return tokens,[ordinary,len(tokens)-1],slots,evidence,[*decision,*bridge],info[hit2][2]


def packed(docs,rows,variants,step,rng,teaching_rate=0):
    if teaching_rate:
        # Original and edited forms of the same training row receive the same answer-independent teaching tag.
        tags={int(i):bool(rng.random()<teaching_rate) for i in np.unique(rows)}
    else:tags={}
    examples=[prompted(docs[int(i)],v,step,rng,tags.get(int(i),False)) for i,v in zip(rows,variants)]
    length=max(len(t[0]) for t in examples);matrix=np.zeros((len(examples),length),np.int64)
    parents=[];slots=[]
    for j,(tok,pos,ss,ee,qq,y) in enumerate(examples):
        matrix[j,:len(tok)]=tok;parents.extend([j]*len(ss));slots.extend(ss)
    return [torch.as_tensor(x,device='cuda',dtype=torch.long) for x in 
        (matrix,[e[1] for e in examples],parents,slots,[e[3] for e in examples],
         [e[4] for e in examples],[e[5] for e in examples])],sum(len(e[0]) for e in examples)


class NativeBinding:
    def __init__(self,model,words):
        self.model=model;dev=model.fp32_head.device
        self.vocab=torch.as_tensor(sorted(set(words)),device=dev)
        self.index=torch.full((model.fp32_head.shape[0],),-1,dtype=torch.long,device=dev)
        self.index[self.vocab]=torch.arange(len(self.vocab),device=dev)
        bank=model.fp32_head[self.vocab].detach().float()
        rng=torch.Generator(device='cpu').manual_seed(121203)
        projection=torch.randn(bank.shape[-1],48,generator=rng).to(dev)
        self.owner=F.normalize(bank@projection,dim=-1)
        had=torch.ones(1,1,device=dev)
        for _ in range(4):had=torch.cat([torch.cat([had,had],1),torch.cat([had,-had],1)],0)
        self.role=F.normalize(had[:4],dim=-1)
        self.word_dims=torch.tensor(list(range(32,56))+list(range(96,120)),device=dev)
        self.role_dims=torch.tensor(list(range(56,64))+list(range(120,128)),device=dev)
        self.word_read=F.normalize(bank,dim=-1)

    def typed(self,vec,who,role):
        z=vec.float();own=F.normalize(z[:,self.word_dims],dim=-1)@self.owner.T
        rel=F.normalize(z[:,self.role_dims],dim=-1)@self.role.T
        return F.cross_entropy(20*own,self.index[who])+F.cross_entropy(12*rel,role)

    def loss(self,trace,pos,parents,slots,evidence,queries):
        ar=torch.arange(len(pos),device=pos.device);target_sum=0.;out={}
        # Each hop uses one fixed ordinary model head. Its native Q/K after RoPE prefer
        # the slowly rotating channels for lexical and table-identity alignment.
        for hop,(layer,head) in enumerate(((13,3),(16,7))):
            filt=slots[:,2]<2 if hop==0 else slots[:,2]>=2
            row=parents[filt];where,own,kind,what=slots[filt].T
            q=trace[layer]['q'][:,head];k=trace[layer]['k'][:,head//(H//KV)];v=trace[layer]['v'][:,head//(H//KV)]
            qr=q[ar,pos[:,0]];at=k[row,where];val=v[row,where]
            ql=self.typed(qr,queries[:,hop*2],queries[:,hop*2+1]);kl=self.typed(at,own,kind)
            score=(qr[:,None,:].float()@k.float().transpose(-1,-2))[:,0]/HEAD**.5
            score.masked_fill_(torch.arange(k.size(1),device=k.device)[None]>pos[:,:1],-1e8)
            pointer=F.cross_entropy(score,evidence[:,hop])
            w=self.model.layers[layer].attn.o_proj.weight[:,head*HEAD:(head+1)*HEAD].detach().float()
            write=F.normalize(F.linear(val.float(),w),dim=-1)
            predict=45*write@self.word_read.T
            vl=F.cross_entropy(predict,self.index[what])
            target_sum=target_sum+.45*ql+.35*kl+.65*pointer+.85*vl
            out.update({f'q_{hop}':float(ql.detach()),f'k_{hop}':float(kl.detach()),
                        f'v_{hop}':float(vl.detach()),f'pointer_{hop}':float(pointer.detach()),
                        f'ptr_acc_{hop}':float((score.argmax(-1)==evidence[:,hop]).float().mean())})
        return target_sum/2,out
