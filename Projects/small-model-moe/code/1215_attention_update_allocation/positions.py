"""Which source value needs its own gate? Post hoc, frozen S2 and independent S3. No training."""
import math,sys,json,os,hashlib
import torch,numpy as np,pandas as pd
from pathlib import Path
from s2 import makeworld,read
from world import TARGETS,ANSWER,IDX,TOOLS,JOBS,TOWNS
from tiny import LM,WIDTH,HEADS,Expert,gain
from split import dense_gates
from read_s2 import boot,ROOT
import torch.nn.functional as F
T=ANSWER+1
W=WIDTH
N=12*16*4
D=W//HEADS
def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a,dtype='<i8').tobytes()).hexdigest()
def load(loc,block):
    obj=torch.load(loc/'final.pt',weights_only=True,map_location='cpu')
    state=dict(obj['model'])
    state.pop('adapter.pi',None)
    m=LM()
    m.adapter=Expert(block,state['adapter.router'],'full')
    m.load_state_dict(state,strict=True)
    m.eval()
    return m
@torch.no_grad()
def check(w,loc,block,meta,save_examples=False):
    m=load(loc,block)
    ids=w.bank
    assert ids.shape==(N,TARGETS+1)
    res=read(loc/'result.json')['hist'][-1]
    zfull=m(ids[:,:-1])[:,ANSWER]
    Gates=m.adapter.gates[:,:T].clone()
    layers=m.layers
    first=m.em(ids[:,:T])+m.pos.weight[:T]
    x,_=layers[0](first)
    layer=layers[1]
    h=layer.n1(x)
    q=layer.q(h[:,-1]).reshape(N,HEADS,D)
    k=layer.k(h).reshape(N,T,HEADS,D)
    a=(torch.einsum('bhd,bthd->bth',q,k)/math.sqrt(D)).softmax(1)
    def combine(v):
        return (a[...,None]*v.reshape(N,T,HEADS,D)).sum(1).view(N,W)
    c=combine(layer.v(h))
    y0=x[:,-1]+layer.o(c)
    if block=='v':
        values=F.linear(h,m.adapter.D.flatten(0,1)).view(N,T,4,HEADS,D)
        expert=layer.o((values*a[:,:,None,:,None]).reshape(N,T,4,W))
    else:
        expert=y0.new_zeros(N,T,4,W)
        expert[:,-1]=F.linear(c,m.adapter.D.flatten(0,1)).view(N,4,W)
    coef=Gates.unsqueeze(-1)
    add=(expert*coef).sum(2)
    y=y0+add.sum(1)
    def dec(b):
        return m.head(m.norm(b+layer.mid(layer.n2(b))))
    z=dec(y)
    orig=(z-zfull).abs().amax().item()
    assert orig<.001,(meta,orig)
    truth=ids[:,T]
    rows=torch.arange(N)
    default=torch.tensor([IDX[TOOLS[(i//4)%16]]for i in range(N)])
    exc=(w.rare_t[:,None]*4+torch.arange(3)).flatten()
    standard=(w.reg_t[:,None]*4+torch.arange(3)).flatten()
    def met(logit):
        ll=-logit.log_softmax(-1)[...,rows,truth]
        hit=(logit.argmax(-1)==truth).float()
        gap=logit[...,rows,truth]-logit[...,rows,default]
        return torch.stack([ll[...,exc].mean(-1),ll[...,standard].mean(-1),gap[...,exc].mean(-1),
                  hit[...,exc].mean(-1),hit[...,standard].mean(-1),ll[...,w.rare_t*4+3].mean(-1)],-1)
    ref=met(z)
    orig_err=float(abs(ref[0]-res['tail']))
    assert orig_err<.001,(meta,ref[0],res['tail'])
    out=[];examples=[]
    groups=Gates.view(12,16,4,T,4)
    def push(tag,which,stats,k=1):
        for i,b in enumerate(stats.reshape(-1,6)):
            row=dict(**meta,action=tag,slot=which[i],nshift=k,base=float(ref[0]),base_old=float(ref[1]),
                     agreement=orig_err,logit_precision=orig)
            for j,key in enumerate(('tail','old','gap','acc','old_acc','unseen')):
                row[key]=float(b[j]-ref[j])
            if row['slot']!=-1:
                t=row['slot']
                row['mass']=float(a[exc,t].mean())
                row['rms']=float(add[exc,t].square().mean().sqrt())
                row['word']=('town'if t==(4 if w.order=='reversed'else 2)else
                             'job'if t==(2 if w.order=='reversed'else 5)else
                             'target'if t==T-1 else 'other')
            out.append(row)
    def edits(alt):
        slotwise=(expert*(alt-Gates).unsqueeze(-1)).sum(2).transpose(0,1)
        return torch.cat([slotwise,slotwise.sum(0,keepdim=True)],0)
    for tag,rolled in [('town',[groups.roll(j,0)for j in range(1,12)]),
                       ('job',[groups.roll(j,1)for j in range(1,16)]),
                       ('wording',[groups[:,:,[1,2,0,3]],groups[:,:,[2,0,1,3]]]),
                       ('off',[torch.zeros_like(groups)]),
                       ('mean',[groups[:,:,:3].mean((0,1,2),keepdim=True).expand_as(groups)]),
                       ('target',[groups[:,:,:,-1:,:].expand_as(groups)])]:
        scores=[]
        for r,other in enumerate(rolled):
            d=edits(other.reshape_as(Gates))
            if tag in ['mean','target','wording','job']:d=d[-1:]
            pred=dec(y+d)
            scores.append(met(pred))
            if tag=='town' and r==0 and save_examples:
                for cell in w.rare:
                    n=int(cell)*4
                    prob=z[n].softmax(-1)
                    row=dict(**meta,id=int(cell),town=TOWNS[cell//16],other=TOWNS[(cell//16-1)%12],job=JOBS[cell%16],
                         word=TOOLS[w.answers[cell]],regular=TOOLS[cell%16],seen=int(w.exposures[cell]),
                         p_true=float(prob[truth[n]]),p_regular=float(prob[default[n]]))
                    for i in range(T+1):
                        row['p_'+str(i)]=float(pred[i,n].softmax(-1)[truth[n]])
                        if i<T:row['a_'+str(i)]=float(a[n,i].mean())
                    examples.append(row)
        result=torch.stack(scores).mean(0)
        if block=='o'and len(result)>1:assert (result[:T-1]-ref).abs().amax()<1e-5
        push(tag,list(range(T))+[-1]if len(result)>1 else [-1],result,len(rolled))
    return out,examples

def scan(tag):
    rows=[];cases=[]
    is3=tag=='s3'
    if is3:plans=[('normal','modtest-r6',14101,16)]
    else:plans=[('normal','newtest-r4',13101,16),('reversed','newcheck-r4',13101,8),('high','newcheck-r4',13101,8)]
    for cond,root,first,n in plans:
        assert (ROOT/root/'DONE').exists()
        for seed in range(first,first+n):
            p=ROOT/root/(''if cond=='normal'else cond)/f'seed{seed}'
            w=makeworld(seed,'cpu',cond)
            manifest=read(p/'setting.json')
            assert manifest['stream']==digest(w.stream.numpy())and digest(w.text)==manifest['bank']
            count=0
            for k,r in read(p/'order.json'):
                if k not in ['read','value']:continue
                loc=p/(k+('_%g_%g'%tuple(r)if is3 else f'_x{r}'))
                best=bool(read(loc/'qual.json')['primary'])if is3 else r=={'value':8,'read':1}[k]
                if not best and is3:continue
                meta=dict(generator=tag,condition=cond,seed=seed,arm=k,config=loc.name,tuned=best)
                res,ex=check(w,loc,'v'if k=='value'else'o',meta,save_examples=best and cond=='normal')
                rows+=res;cases+=ex
                count+=1
            assert count==(4 if not is3 and cond=='normal'else 2)
            print(seed,cond,count,len(rows),flush=True)
    df=pd.DataFrame(rows)
    assert np.isfinite(df['tail']).all()
    base=ROOT/'reviews'
    def save(df,n):df.to_csv(base/('positions_'+tag+'_'+n+'.csv'),index=False,encoding='utf-8-sig')
    save(df,'worlds');save(pd.DataFrame(cases),'items')
    report=[]
    for k,g in df.groupby(['condition','arm','tuned','action','slot']):
        z=boot(g['tail'])
        report.append(dict(zip(['condition','arm','tuned','action','slot'],k))|z|dict(
             hurt=int((g['tail']>0).sum()),reg=g.old.mean(),gap=g.gap.mean(),acc=g.acc.mean(),old_hit=g.old_acc.mean(),
             mass=g.mass.mean(),rms=g.rms.mean(),unseen=g.unseen.mean()))
    summary=pd.DataFrame(report)
    save(summary,'mean')
    print('worst error',df.agreement.max(),df.logit_precision.max())
    print(summary.query("tuned and slot==-1 and action in ('town','wording','job','off','target','mean')")[['condition','arm','action','delta','lo','hi','hurt','gap','reg']].round(4).to_string(index=False))
    print(summary.query("tuned and arm=='value' and action=='town' and slot>=0").groupby('condition').apply(lambda x:x.nlargest(3,'delta'))[['slot','delta','mass','reg']].round(4).to_string())
if __name__=='__main__':scan(sys.argv[1])
