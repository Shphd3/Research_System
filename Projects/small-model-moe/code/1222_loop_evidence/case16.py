"""P7 microchecks. Only a prefix, the physical cache, and a single token are visible to the replay.
The history location and two words are chosen retrospectively. Never a prediction scheme.
"""
from stream16 import *
from replay import tok
def single(n,ids,cache,t,mode,bases,variant,pos):
    global_f=step.__globals__
    raw=global_f['native_sdpa']
    a=[];O=[];records={}
    def attend(q,k,v,mask):
        original=raw(q,k,v,mask)
        a.append(original);layer=len(a)  # L0 uses the distinct softcap routine
        if layer in (7,8):
            vec=(q@k.repeat_interleave(2,1).transpose(-1,-2)/math.sqrt(128)).softmax(-1)
            assert mask.all() and vec.shape[-1]==t+1
            V=v.repeat_interleave(2,1)
            assert abs(vec@V-original).mean()<.00001
            records[layer]=vec
            if layer==8 and variant in ['B','D']:return a[6]
            if layer==8 and variant in ('use7mass','add8mass','swap','swapF','swapv0'):
                if variant in ['use7mass','add8mass']:
                    keep,donor=(8,7) if variant=='use7mass' else (7,8)
                    w=records[keep].clone()
                    value=records[donor][...,pos:pos+1]
                    w[...,pos]=0
                    w=w/w.sum(-1,True)*(1-value)
                    w[...,pos:pos+1]=value
                    assert abs(w.sum(-1)-1).max()<.00001
                    return w@V
                v=V.clone()
                s={'swap':slice(None),'swapF':slice(128,None),'swapv0':slice(0,128)}[variant]
                v[:,:,[pos,pos^16],s]=V[:,:,[pos^16,pos],s]
                return vec@v
        return original
    def Wo(layer,args,z):
        O.append(z)
        if len(O)==2 and variant=='E':return torch.zeros_like(z)
    def noff(layer,args,z):
        if args[1]==8 and variant in ['C','D','E']:return torch.zeros_like(z)
    holds=[n.body_wo[2].register_forward_hook(Wo),n.ffn.register_forward_hook(noff)]
    try:
        global_f['native_sdpa']=attend
        logits,new=step(n,ids,cache,t,mode,bases,None)
        assert len(a)==9 and len(O)==3
        bytes_used(new,mode,1,t+1)
    finally:
        global_f['native_sdpa']=raw
        for handle in holds:handle.remove()
    return logits[0],records
def real(case,split,index):
    w=np.load(out/f'{split}.npz')
    z=np.load(out/f'{case}_repeat_{split}.npz')
    row,q,pos,y,riv=[int(z[k][index]) for k in ['row','j','slot','target','rival']]
    t=128+q
    x=w['ids'][row,:t+1].tolist()
    assert x[pos]==w['ids'][row,t+1]==y
    expected={k:(-z['ce_'+k][index],z['margin_'+k][index],z['top_'+k][index]) for k in ['A','B','C','D','E','use7mass','add8mass','swap','swapF','swapv0']}
    return x,y,riv,pos,dict(tag=split,index=index,row=row,source=int(w['row'][row]),query=t,slot=pos),expected
def semantic(case,j):
    task=json.loads((out/'action_0.json').read_text())[j];t=task['t']
    z=np.load(out/f'{case}_sem_action_0.npz')
    x=task['ids'];y=task['labels'][t];riv=task['labels'][t^1]
    expected={k:(z[k][j,4+t],z[k][j,t]-z[k][j,t^1],z[k][j,-1]) for k in 'ABCDE'}
    return x,y,riv,None,dict(tag='action_0',index=j,row=j,source=j,query=136,slot=None),expected
def run(case):
    n,f=boot(case)
    bases={t:decode_init(n,t) for t in [4,7]}
    rec=[];heads=[];meta=[]
    for data in [real(case,*a) for a in [('web',47),('web',693),('hold',162),('hold',611)]]+[semantic(case,254),semantic(case,420)]:
        x,y,riv,pos,m,v=data;seq=gpu([x]);prefill_all=prefill(n,f,seq[:,:-1])
        decode=lambda a:tok.decode([int(a)])
        m.update(answer=decode(y).strip(),rival=decode(riv).strip())
        print(m,flush=True)
        ctx=tok.decode(x[-17:])
        excerpt=tok.decode(x[pos-3:pos+2]) if pos is not None else tok.decode(x[106:])
        meta.append(dict(**m,excerpt=excerpt.replace('\n',' '),context=ctx.replace('\n',' ')))
        for mode in ['native','solve','writer']:
            cache=prune(prefill_all,mode);bytes_used(cache,mode,1,len(x)-1)
            for k in v:
                logits,probs=single(n,seq[:,-1:],cache,len(x)-1,mode,bases,k,pos)
                w=logits.log_softmax(-1);p=w[y].item();gap=(w[y]-w[riv]).item()
                winner=int(w.argmax())
                rank=1+int((w>w[y]).sum())
                a,b,c=v[k]
                err=max(abs(p-a),abs(gap-b))
                if mode=='native':
                    assert err<.001 and c==winner,(k,err,c,winner)
                rec.append(dict(**m,cache=mode,intervention=k,word_p=np.exp(p),logp=p,margin=gap,top_id=winner,top_text=repr(decode(winner)),rank=rank,maxerr_native=err))
                if k=='A' and pos is not None:
                    for j in range(8):
                        heads.append(dict(**m,cache=mode,head=j,mass7=probs[7][0,j,0,pos].item(),mass8=probs[8][0,j,0,pos].item()))
    dump(case+'_case.csv',rec);dump(case+'_case_heads.csv',heads);dump(case+'_case_meta.csv',meta)
    print('completed',len(rec),max(r['maxerr_native'] for r in rec if r['cache']=='native'),peak(),flush=True)
if __name__=='__main__':
    with torch.no_grad():run('base-15259')

