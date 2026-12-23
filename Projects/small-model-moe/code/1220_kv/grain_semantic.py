"""Counterbalanced prompts: context only changes before the identical color cues."""
import os, itertools, time
from pathlib import Path
import numpy as np
import torch
from tokenizers import Tokenizer
from binding import groups
from grain import capture, READERS, _forward
from grain_driver import load, Prefill, out

WORDS=['guitar piano song band singer concert drums jazz artist radio sound songs',
       'football baseball tennis team game coach ball league match player goal score',
       'kitchen bread cheese cook meat salt cake rice sugar soup dinner lunch',
       'judge court trial justice crime police lawyer prison legal jury case rights']
LABELS='music sports food law'.split()
KEYS=[s+str(w) for w in READERS for s in ('K','V')]
def make(task):
    tok=Tokenizer.from_file(os.environ['B']+'/hrj/gpt2-tokenizer.json')
    def ids(x):return tok.encode(x,add_special_tokens=False).ids
    def one(word):
        (x,)=ids(' '+word)
        return x
    names,colors=groups()
    allrows=[]; lengths=set()
    for g,(persons,pair) in enumerate(zip(names[:24],colors[:24])):
        for topic,j,r,ask in itertools.product(range(4),range(4),range(2),range(2)):
            a,b,c=WORDS[topic].split()[3*j:3*j+3]
            start=f'The article discusses {a}, {b} and {c}.\nA list of colors.\nThe color for {persons[r]} is'
            mid=start+f' {pair[0]}.\nThe color for {persons[1-r]} is'
            context=mid+f' {pair[1]}.\n'
            q=f'The color for {persons[ask]} is' if task=='bind' else 'The main topic of the article is'
            seq=ids(context+q)
            i,k=len(ids(start)),len(ids(mid))
            end=len(ids(context))
            lengths.add((len(seq),i,k,end))
            assert seq[i]==one(pair[0]) and seq[k]==one(pair[1]) and seq[:end]==ids(context)
            labels=[one(z) for z in (pair if task=='bind' else LABELS)]
            ans=r^ask if task=='bind' else topic
            other=1-ans if task=='bind' else (ans+1)%4
            allrows.append((seq,labels,ans,other,context+q))
    (layout,)=lengths
    x,labels,ans,other,text=map(np.array,zip(*allrows))
    assert len(x)==1536
    return dict(x=x,labels=labels,ans=ans,other=other,text=text,layout=np.array(layout))

def patch(net,ids,end,locations,index,key):
    w=int(key[1])
    def hook(l,q,k,v,mask,window,native):
        if l not in READERS[w] and key!='V0':return native(q,k,v,mask)
        orig=native(q,k,v,mask)
        if key[0]=='K':
            k=k.clone()
            k[:,:,locations]=k[index][:,:,locations]
        else:
            v=v.clone()
            sl=slice(0,net.dh) if w==0 else slice(net.dh,None)
            v[:,:,locations,sl]=v[index][:,:,locations,sl]
        return torch.cat((orig[:,:,:end],native(q,k,v,mask)[:,:,end:]),dim=2)
    return _forward(net,ids,hook)

@torch.inference_mode()
def run(net,arm,task,panel):
    _,i,j,end=map(int,panel['layout'])
    curves=[]; vecs=[]
    for pos in range(0,1536,128):
        p=slice(pos,pos+128)
        ids=torch.as_tensor(panel['x'][p],device='cuda')
        labels=torch.as_tensor(panel['labels'][p],device='cuda')
        idx=torch.arange(len(ids),device='cuda').reshape(-1,4,4,2,2)
        idx=(idx.flip(3) if task=='bind' else idx.roll(-1,1)).flatten()
        loc=[i,j]
        assert (ids[:,loc]==ids[idx][:,loc]).all() and (ids[:,end:]==ids[idx][:,end:]).all()
        assert (ids[:,:end]!=ids[idx,:end]).sum(1).eq(2 if task=='bind' else 3).all()
        past=Prefill(net,end)
        logits,records=capture(net,ids)
        y=[logits[:,0].gather(1,labels)]
        if task=='bind':
            z=torch.stack([records[key][:,:,loc] for key in KEYS],1)
            vecs.append(z.cpu().numpy())
        del records
        for key in KEYS:
            alt=patch(net,ids,end,loc,idx,key)[:,0].gather(1,labels)
            if key in ('K0','V0'):torch.testing.assert_close(y[0],alt,rtol=0,atol=0)
            y.append(alt)
        past.close()
        curves.append(torch.stack(y,1).cpu().numpy())
    logits=np.concatenate(curves)
    assert np.isfinite(logits).all()
    np.savez(out/f'{arm}_{task}.npz',names=['native']+KEYS,logits=logits,**panel)
    if vecs:np.save(out/f'{arm}_vec.npy',np.concatenate(vecs))

if __name__=='__main__':
    t=time.time()
    panels={task:make(task) for task in ('bind','topic')}
    for task,p in panels.items(): print(task,p['layout'],p['text'][0],flush=True)
    for arm in ('full','latest'):
        net=load(arm)
        net.head.register_forward_pre_hook(lambda module,args:(args[0][:,-1:],))
        for task,panel in panels.items():
            run(net,arm,task,panel)
            print(arm,task,time.time()-t,flush=True)
        del net
