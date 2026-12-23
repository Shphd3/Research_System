"""R1..R6. Frozen history, suffix-only replay. No lookup of suffix targets for scoring policies."""
import math, time, os
from pathlib import Path
import torch
import numpy as np
import torch.nn.functional as F
from replay import AuthorLoop, archive_samples, finish_block
root = Path(os.environ['B'])
out = Path(os.environ['OUT'])
P,T=128,16
def mean(x):
    return x.unflatten(2,(4,32)).mean(3)
def flat(x):
    return x.repeat_interleave(32,2)
def prev(x):
    return x.unflatten(0,(-1,2)).flip(1).flatten(0,1)
def fit(x,y):
    def pack(a):return a.transpose(0,1).flatten(1,2).double()
    x,y=pack(x),pack(y)
    u=x.mean(1,keepdim=True);v=y.mean(1,keepdim=True)
    x-=u;y-=v
    gram=x.mT@x
    gram.diagonal(dim1=-1,dim2=-2).add_(gram.diagonal(dim1=-1,dim2=-2).mean(-1,keepdim=True)*1e-3)
    w=torch.linalg.solve(gram,x.mT@y)
    return w.float(),(v-u@w).float()
def apply(x,wb):
    w,b=wb
    return x@w+b
def sources(hist,d):
    for s,x in enumerate(hist[:d]):yield str(s+1),x
    if d>1:yield 'all',torch.stack(hist[:d]).mean(0)
def build(net, prefix):
    x=net.emb(prefix);hist=[]
    for i in range(6):
        q,k,v=net.project(x,0,i)
        hist.append(torch.cat((k,v),-1))
        x=finish_block(net.blocks[0],x,F.scaled_dot_product_attention(q,k,v,is_causal=True))
    return hist
def score(q,k):return q@k.mT/8
def split(x):return x.chunk(2,-1)
def read(q,kv,tail,offset=0.):
    k,v=split(kv); t,w=tail
    return torch.cat([score(q,k)+offset,t],-1).softmax(-1)@torch.cat([v,w],2)
def tail_logits(q,k,v):
    return (score(q,k).masked_fill(torch.ones(T,T,device=q.device,dtype=torch.bool).triu(1),-torch.inf),v)
def block(net,i,x,kv):
    q,k,v=net.project(x,P,i)
    return finish_block(net.blocks[0],x,read(q,kv,tail_logits(q,k,v)))
def route(q,sh,cd,tail,rand):
    k,v=split(sh)
    s=score(q,k)
    z=score(q,split(cd)[0])
    own=score(q,mean(k))
    t,w=tail
    def allread(sc):
        return torch.cat((sc,t),-1).softmax(-1)@torch.cat((v,w),2)
    def soft(zz,fix=True):
        a=s+zz.repeat_interleave(32,dim=-1)
        if fix:a=a+(s.logsumexp(-1,True)-a.logsumexp(-1,True))
        return allread(a)
    def hard(j):
        allow=torch.arange(4,device=s.device)==j.unsqueeze(-1)
        a=s.masked_fill(~allow.repeat_interleave(32,dim=-1),-torch.inf)
        return allread(a+math.log(4))
    j=z.argmax(-1)
    return dict(soft=soft(z),joint=soft(z,False),mis=soft(z.roll(1,-1)),other_z=soft(prev(z)),
                rand=soft(z.gather(-1,rand[:,None,None].expand_as(z))),own=soft(own),
                top=hard(j),miss=hard((j+1)%4),recent=hard(torch.full_like(j,3)),selftop=hard(own.argmax(-1))),j
def variants(d,q,tail,hist,maps,rand,smoke):
    raw=hist[d]
    def get(kv):return read(q,kv,tail)
    cd=mean(raw);c=flat(cd)
    y={'native':get(raw),'coarse':read(q,cd,tail,math.log(32))}
    if smoke:
        torch.testing.assert_close(y['coarse'],get(c),rtol=1e-4,atol=1e-4)
        torch.testing.assert_close(raw,c+(raw-c),rtol=1e-5,atol=1e-5)
    if d==5:y['res']=get(raw-c)
    edges={}
    for name,x in sources(hist,d):
        a=lambda n:name+'_'+n
        sh=apply(x,maps[d,name]); m=flat(mean(sh));r=sh-m
        y[a('S')]=get(sh)
        y[a('CS')]=get(c+r)
        y[a('wrong')]=get(c+prev(r))
        if d==5 and name in ('1','5','all'):
            y[a('shift')]=get(c.roll(32,2)+r)
            y[a('RC')]=get(raw-c+m)
            y[a('CK')]=get(torch.cat([split(c+r)[0],split(sh)[1]],-1))
            y[a('CV')]=get(torch.cat([split(sh)[0],split(c+r)[1]],-1))
            extra,j=route(q,sh,cd,tail,rand)
            y.update({a(key):value for key,value in extra.items()})
            edges[name]=j
            if name!='all':
                y[a('rawS')]=get(x)
                y[a('rawSoft')]=route(q,x,cd,tail,rand)[0]['soft']
    return y,edges
def evaluate(net,hist,rows,maps,rand,smoke):
    # rows B,2,145. Consecutive batch examples in same task are different articles.
    b=len(rows); both=rows.transpose(0,1).reshape(b*2,-1)
    hist=[h.repeat(2,1,1,1) for h in hist]
    x=net.emb(both[:,P:-1]); gold=both[:,P+1:]
    assert gold.size(1)==T
    arr={};chosen=None
    for d in range(6):
        q,k,v=net.project(x,P,d)
        tail=tail_logits(q,k,v)
        if d==0:
            x=finish_block(net.blocks[0],x,read(q,hist[d],tail));continue
        variants_out,edges=variants(d,q,tail,hist,maps,rand.repeat(2,1),smoke)
        if edges:chosen=edges['1'].reshape(2,b,8,T).transpose(0,1)
        keys=list(variants_out)
        for start in range(0,len(keys),10):
            names=keys[start:start+10];n=len(names)
            ys=torch.cat([variants_out[key] for key in names],0)
            end=finish_block(net.blocks[0],x.repeat(n,1,1),ys)
            for p in range(d+1,6):end=block(net,p,end,hist[p].repeat(n,1,1,1))
            logits=net.lm(end)
            nll=F.cross_entropy(logits.flatten(0,1),gold.repeat(n,1).flatten(),reduction='none').view(n,2,b,T)
            for key,val in zip(names,nll):arr[f'R{d+1}_'+key]=val.transpose(0,1)
        x=finish_block(net.blocks[0],x,variants_out['native'])
    native=net.lm(x)
    if smoke:
        ref=net(both[:,:-1])[:,P:]
        error=(ref-native).abs().max().item()
        assert error<0.001,error
        print('native reference max error',error,flush=True)
        perturb=both[:,:-1].clone();perturb[:,P+8:]=123
        torch.testing.assert_close(net(perturb)[:,P:P+8],ref[:,:8],rtol=1e-5,atol=1e-5)
        assert (chosen[:,0,:,0]==chosen[:,1,:,0]).all()
    for r in range(2,6):
        assert (arr[f'R{r}_native']-arr['R6_native']).abs().max().item()<0.0002
    return list(arr),torch.stack(list(arr.values()),dim=1).cpu().numpy(),chosen.cpu().numpy()
@torch.inference_mode()
def main():
    torch.manual_seed(122121)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.use_deterministic_algorithms(True)
    train,meta=archive_samples(root/'hrj/tune_loop_1213.npz')
    test,hold=archive_samples(root/'boundary/samples.npz')
    assert not set(meta['doc_ids']) & set(hold['doc_ids'])
    fitids=torch.tensor(train[:,0,128:256].astype('int64'),device='cuda')
    testids=torch.tensor(test[:,:,128:].astype('int64'),device='cuda')
    assert not set(map(tuple,train[:,0,128:256])) & set(map(tuple,test[:,0,128:256]))
    rand=torch.tensor(np.random.default_rng(122121).random((256,4)).argsort(1),device='cuda')
    for seed in [1213,1214,1215]:
        t=time.time()
        state=torch.load(root/f'hrj/loop13_loop_{seed}.pt',map_location='cpu',weights_only=True)
        assert state['config']['kind']=='loop' and state['config']['seed']==seed and state['step']==3000
        net=AuthorLoop();net.load_state_dict(state['model'],strict=True);net=net.cuda().eval()
        train_h=build(net,fitids)
        maps={(d,name):fit(sh,train_h[d]) for d in range(1,6) for name,sh in sources(train_h,d)}
        del train_h
        arrays=[];idxs=[]
        for start in range(0,len(testids),32):
            rows=testids[start:start+32]
            names,data,wins=evaluate(net,build(net,rows[:,0,:P]),rows,maps,rand[start:start+32],start==0)
            assert np.isfinite(data).all()
            arrays.append(data);idxs.append(wins)
        bundle=np.concatenate(arrays)
        np.savez(out/f'hrj{seed}.npz',nll=bundle,names=names,wins=np.concatenate(idxs),ids=hold['doc_ids'],rand=rand.cpu().numpy())
        print(seed,bundle.shape,round(time.time()-t,2),flush=True)
if __name__=='__main__':main()
