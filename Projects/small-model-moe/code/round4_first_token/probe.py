"""Frozen, position-balanced input-ID interventions with two archived PC1 axes."""
from prepare import *
from collections import defaultdict
import torch
from tokenizers import Tokenizer
from run_frozen_panel import open_model,BASE
import pandas as pd

WORDS={
 'name':'Alice Bob Mary Tom Anna John James Jack Jane David',
 'noun':'book dog cat tree house car bird flower moon stone',
 'property':'blue green red warm dark soft happy tall quiet cold',
 'verb':'read run walk go write eat look see say play',
 'function':'the and if of to in or with for when',
 'punctuation':['.',',','!','?',':',';'],
 'space_control':[' Alice',' Bob',' green',' dog',' and',' of'],
 'archive':['F','Problem']}
def fst(o):return o[0] if isinstance(o,tuple) else o
class Reader:
    def __init__(self,name):
        self.name=name;self.L=MODELS[name]
        self.tok=Tokenizer.from_file(str(BASE[name]/'tokenizer.json'))
        self.model,self.decoder,_=open_model(name)
        self.basis={}
        for s in SOURCES:
            z=np.load(OUT/f'{name}_{s}_basis.npz')
            self.basis[s]=[torch.tensor(z[k],device='cuda') for k in ('mean','pc')]
        self.vocab={}
        for g,ws in WORDS.items():
            valid=[]
            for w in ws.split() if isinstance(ws,str) else ws:
                ids=self.ids(w)
                if len(ids)==1 and self.tok.decode(ids,skip_special_tokens=False)==w:valid.append((w,ids[0]))
            if len(valid)<(2 if g=='archive' else 6):raise ValueError((g,valid))
            self.vocab.update({i:(w,g) for w,i in valid[:6]})
        self.special=self.tok.token_to_id('<|endoftext|>')
        self.vocab[self.special]=('<|endoftext|>','special_control')
        self.tail=self.ids('\nThe bear is blue. Which fact follows?')
    def ids(self,s):return self.tok.encode(s,add_special_tokens=False).ids
    def label(self,i):return self.tok.decode([i],skip_special_tokens=False)
    def forward(self,rows,condition='ordinary',trace=False,remove=None):
        ids=torch.tensor(rows,device='cuda')
        L=self.L;hooks=[];h={};parts={}
        def collect(mod,a,o):h['x']=fst(o)[:,:2].detach()
        hooks.append(self.decoder.layers[L].register_forward_hook(collect))
        if remove:
            l,k=remove
            mod=self.decoder.layers[l].mlp if k=='mlp' else self.decoder.layers[l].self_attn
            def mute(mod,a,o):
                x=fst(o).clone();x[:,0]=0
                return (x,*o[1:]) if isinstance(o,tuple) else x
            hooks.append(mod.register_forward_hook(mute))
        if trace:
            for l,layer in enumerate(self.decoder.layers[:L+1]):
                def cap(k,l):
                    def collect(m,a,o):parts[l,k]=fst(o)[:,:2].float()
                    return collect
                mixer=layer.self_attn if hasattr(layer,'self_attn') else layer.linear_attn
                for k,m in [('attn',mixer),('mlp',layer.mlp),('post',layer)]:hooks.append(m.register_forward_hook(cap(k,l)))
        kw={}
        if condition=='shift':kw['position_ids']=torch.arange(11,11+ids.shape[1],device='cuda')[None,:].expand(len(rows),-1)
        if condition in ('mask_native','self_only'):
            t=ids.shape[1];mask=torch.zeros((t,t),device='cuda',dtype=torch.bfloat16)
            mask.masked_fill_(torch.ones_like(mask,dtype=torch.bool).triu(1),torch.finfo(mask.dtype).min)
            if condition=='self_only':mask[1,0]=torch.finfo(mask.dtype).min
            kw['attention_mask']=mask[None,None].expand(len(rows),1,t,t)
        try:self.decoder(input_ids=ids,use_cache=False,**kw)
        finally:
            for hook in hooks:hook.remove()
        x=h['x'].float()
        out={}
        for s,(mu,v) in self.basis.items():
            d=x-mu;score=d@v;total=d.square().sum(-1)
            out[s]=torch.stack([score,score.square(),total,score.square()/total.clamp_min(1e-25)],dim=-1).cpu().numpy()
        traceout={}
        if trace:
            mu,v=self.basis['proofwriter']
            for key,block in parts.items():
                traceout[key]=((block-mu if key[1]=='post' else block)@v).cpu().numpy()
        return out,traceout
    def run(self):
        name=self.name
        lex=list(self.vocab)
        groups={j:g for j,(_,g) in self.vocab.items()}
        records=[];traces=[];natural=[]
        def measure(pairs,cond,trace=False,remove=None,tag=None):
            for start in range(0,len(pairs),16):
                sub=pairs[start:start+16];inp=[[a,b]+self.tail for a,b in sub]
                out,mid=self.forward(inp,cond,trace,remove)
                for j,(a,b) in enumerate(sub):
                    for pos,(i,other) in enumerate(((a,b),(b,a))):
                        base=dict(model=name,condition=tag or cond,token=self.label(i),token_id=i,category=groups[i],partner=self.label(other),partner_id=other,position=pos)
                        for s,vals in out.items():
                            z,energy,total,frac=map(float,vals[j,pos])
                            records.append(dict(**base,basis=s,projection=z,energy=energy,total_energy=total,fraction=frac))
                        for (l,k),vals in mid.items():traces.append(dict(**base,layer=l,module=k,projection=float(vals[j,pos])))
        measure([(a,b) for a in lex for b in lex],'ordinary')
        core=[i for i in lex if groups[i] in ('name','noun','property','verb','function')]
        # Every target once before and once after a different ordinary token.
        pairs=[(i,core[(j+7)%len(core)]) for j,i in enumerate(core)]
        measure(pairs,'trace',True)
        if name=='qwen06':
            for cond in ('shift','mask_native','self_only'):measure(pairs,cond)
            # Select block on disjoint first-token identities, evaluate zeroing on the others.
            fit=set(core[::2]);test=[(a,b) for a,b in pairs if a not in fit]
            t=pd.DataFrame(traces)
            a=t[(t.position==0)&t.token_id.isin(fit)&(t.module!='post')]
            selected=a.groupby(['layer','module']).projection.mean().abs().idxmax()
            l,k=int(selected[0]),selected[1]
            (OUT/'block_selection.json').write_text(json.dumps(dict(layer=l,module=k,fit_tokens=sorted(fit),test_tokens=[x for x,y in test])))
            for ll,kk in ((l,k),(l,'attn' if k=='mlp' else 'mlp'),(max(0,l-1),k)):
                measure(test,'ordinary',remove=(ll,kk),tag=f'zero_L{ll}_{kk}')
        for s,path in SOURCES.items():
            al={r['id']:r for r in lines(ROOT/'round1_runs'/s/name/'token_alignment.jsonl')}
            bucket=defaultdict(list)
            for doc in lines(path):
                if doc['split']!='holdout':continue
                text=doc['text'];a=al[doc['id']]['token_ids'];assert a==self.ids(text)
                assert a[0]!=self.special
                body=text.split('\n',1)[1].lstrip()
                for cond,ids in [('original',a),('drop_first_id',a[1:]),('drop_header',self.ids(body))]:
                    inp=ids[:32];bucket[len(inp)].append((doc['id'],cond,inp))
            for items in bucket.values():
                for off in range(0,len(items),12):
                    sub=items[off:off+12];out,_=self.forward([v for _,_,v in sub])
                    for ix,(doc,cond,ids) in enumerate(sub):
                        for pos in (0,1):
                            z,e,tot,f=map(float,out[s][ix,pos])
                            natural.append(dict(model=name,basis=s,id=doc,condition=cond,position=pos,token=self.label(ids[pos]),token_id=ids[pos],excerpt=self.tok.decode(ids,skip_special_tokens=False),energy=e,total_energy=tot,fraction=f))
        for tag,rows in [('swap',records),('depth',traces),('natural',natural)]:pd.DataFrame(rows).to_csv(OUT/f'{name}_{tag}.csv',index=False)
        (OUT/f'{name}_vocab.json').write_text(json.dumps(self.vocab,ensure_ascii=False,indent=2))
if __name__=='__main__':
    with torch.inference_mode():Reader(sys.argv[1]).run()
