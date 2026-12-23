"""Disjoint DCLM contextual check of the matrix after observing XSum."""
from pathlib import Path
import os,sys,math,itertools,time,json
import numpy as np, torch
from tokenizers import Tokenizer
import route as r
from route import mean,flat,prev,split,apply,read,score,route
from analyze_a import table
original=r.variants
def variants(d,q,tail,hist,maps,rand,smoke):
    y,edges=original(d,q,tail,hist,maps,rand,smoke)
    if d<3:return y,edges
    raw=hist[d];cd=mean(raw);c=flat(cd)
    get=lambda kv:read(q,kv,tail)
    y['res']=get(raw-c)
    for s in (0,d-1):
        data=hist[s];a=lambda name:str(s+1)+'_'+name
        sh=apply(data,maps[d,str(s+1)])
        m=flat(mean(sh));residual=sh-m
        y[a('direct')]=get(data)
        y[a('directCS')]=get(c+data-flat(mean(data)))
        y[a('rawS')]=get(data)
        y[a('rawSoft')]=route(q,data,cd,tail,rand)[0]['soft']
        if d<5:
            y[a('shift')]=get(c.roll(32,2)+residual)
            y[a('RC')]=get(raw-c+m)
            y[a('CK')]=get(torch.cat([split(c+residual)[0],split(sh)[1]],-1))
            y[a('CV')]=get(torch.cat([split(sh)[0],split(c+residual)[1]],-1))
            extra,j=route(q,sh,cd,tail,rand)
            y.update({a(key):value for key,value in extra.items()})
            edges[str(s+1)]=j
        # Keep all shallow keys / values in place; permute only the coarse logits.
        k,v=split(sh)
        fine=score(q,k)
        z=score(q,split(cd)[0])
        t,w=tail
        def att(guide):
            f=fine+guide.repeat_interleave(32,-1)
            f=f+(fine.logsumexp(-1,True)-f.logsumexp(-1,True))
            return torch.cat((f,t),-1).softmax(-1)@torch.cat((v,w),2)
        for key,perm in zip(['nearword','farword'],mappings):
            y[a(key)]=att(z.gather(-1,perm[:,None,None].expand_as(z)))
        y[a('otherK')]=att(score(q,prev(split(cd)[0])))
        if smoke:torch.testing.assert_close(y[a('soft')],att(z),atol=1e-5,rtol=1e-4)
    return y,edges
def maps_of_words(tokens):
    opts=np.array([p for p in itertools.permutations(range(4)) if all(x!=i for i,x in enumerate(p))])
    a=[]
    for x in tokens:
        mat=np.stack([np.bincount(t,minlength=8192) for t in x[:128].reshape(4,32)]).astype(float)
        mat/=np.linalg.norm(mat,axis=1,keepdims=True)
        vals=(mat@mat.T)[np.arange(4),opts].sum(1)
        a.append(opts[[vals.argmax(),vals.argmin()]])
    return np.stack(a).transpose(1,0,2)
@torch.inference_mode()
def main():
    global mappings
    torch.backends.cuda.matmul.allow_tf32=False;torch.use_deterministic_algorithms(True);torch.manual_seed(122121)
    r.variants=variants
    path=Path(os.environ['TD'])
    tok=Tokenizer.from_file(str(r.root/'hrj/loop13_tok.json'))
    def load(name,off):
        records=[json.loads(x) for x in (path/(name+'.jsonl')).open()][off:off+256]
        ids=np.array([tok.encode(x['text']).ids[:145] for x in records],dtype=np.int64)
        assert ids.shape==(256,145) and ids.max()<8192
        return ids,np.array([x['sha256'] for x in records])
    fit,fhash=load('fit',0);test,thash=load('test',256)
    assert len(set(fhash)|set(thash))==512
    assert len({tuple(row[:128]) for row in np.concatenate([fit,test])})==512
    opts=maps_of_words(test)
    np.savez(r.out/'c_input.npz',fit=fit,test=test,fhash=fhash,thash=thash,opts=opts)
    rand=torch.tensor(np.random.default_rng(122121).random((256,4)).argsort(1),device='cuda')
    print('Lexical distinct',int((opts[0]!=opts[1]).any(1).sum()),flush=True)
    for seed in [1213,1214,1215]:
        ts=time.time()
        state=torch.load(r.root/f'hrj/loop13_loop_{seed}.pt',map_location='cpu',weights_only=True)
        net=r.AuthorLoop();net.load_state_dict(state['model'],strict=True);net=net.cuda().eval()
        h=r.build(net,torch.tensor(fit[:,:128],device='cuda'))
        weights={(d,n):r.fit(sh,h[d]) for d in range(1,6) for n,sh in r.sources(h,d)}
        arrays=[];idxs=[]
        for j in range(0,256,32):
            # Same continuation duplicated for the two-task replay interface. Save only one.
            rows=torch.tensor(test[j:j+32],device='cuda')[:,None].repeat(1,2,1)
            mappings=torch.tensor(opts[:,j:j+32],device='cuda').repeat(1,2,1)
            names,v,wins=r.evaluate(net,r.build(net,rows[:,0,:128]),rows,weights,rand[j:j+32],j==0)
            assert np.isfinite(v).all() and np.max(abs(v[:,:,0]-v[:,:,1]))<0.0003
            arrays.append(v[:,:,0]);idxs.append(wins[:,0])
        np.savez(r.out/f'dclm{seed}.npz',names=names,nll=np.concatenate(arrays),ids=thash,wins=np.concatenate(idxs))
        print('DCLM',seed,len(names),round(time.time()-ts,2),flush=True)
if __name__=='__main__':main()
