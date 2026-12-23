"""H17. Intervene after softmax only at the query at position 136. Frozen FP32."""
import os,sys,json,time,hashlib,csv
from pathlib import Path
import numpy as np
import torch
from replay import Matrix,boot,att,read,gpu,unit_rms,merge,out
from qualify import select
root=Path(os.environ['H17_OUT'])
log=Path(os.environ['H17_LOG'])
def total(x):return x.sum(-1,keepdim=True)
def rel(x):return x/total(x)
def tv(x,y):return .5*total((x-y).abs())
def entropy(x):return -total(torch.special.xlogy(x,x))
def g(x,idx):return x.gather(-1,idx)
def put(x,idx,y):return x.scatter(-1,idx,y)
def heat(receiver,donor):
    # Adjust temperature alone, conserving the recipient's token order.
    logits=receiver.double().log()
    wanted=entropy(donor.double())
    lo,hi=torch.zeros_like(wanted),torch.full_like(wanted,1024.)
    for _ in range(38):
        mid=(lo+hi)*.5
        hot=entropy((logits*mid).softmax(-1))>wanted
        lo,hi=torch.where(hot,mid,lo),torch.where(hot,hi,mid)
    return (logits*mid).softmax(-1).float()
def mismatch(receiver,donor):
    # Use a wrong placement of the donor shares. Match TV distance head by head.
    target=tv(receiver,donor)
    choices=torch.stack([donor.roll(j,-1) for j in range(1,8)],-2)
    dist=tv(receiver.unsqueeze(-2),choices)
    far=choices.gather(-2,dist.argmax(-2,keepdim=True).expand_as(choices[...,:1,:])).squeeze(-2)
    fallback=tv(far,receiver)<target
    vertex=torch.zeros_like(receiver).scatter_(-1,receiver.argmin(-1,keepdim=True),1.)
    far=torch.where(fallback,vertex,far)
    w=(target/tv(receiver,far).clamp_min(1.e-30)).clamp(0,1)
    return receiver*(1-w)+far*w,fallback
def run_batch(p,labels,order,start):
    I=torch.arange(len(order),device=order.device)
    def span(offset,n):
        return (offset[:,None,None,None]+torch.arange(n,device=order.device)).expand(-1,8,1,-1)
    P=span(start+11*order,11)
    N=span(start+11*(1-order),11)
    T=P[...,2:10]
    a=p.att[8]
    def share(a):
        job,animal=total(g(a,P)),total(g(a,N))
        return job/(job+animal)
    # L8. Read the alternative question only to obtain ONE share per head.
    s=total(g(a,P))+total(g(a,N))
    def coarse(query):
        fraction=share(att(query,p.k,p.m8))
        z=put(a,P,s*fraction*rel(g(a,P)))
        z=put(z,N,s*(1-fraction)*rel(g(a,N)))
        return z,fraction
    b,fb=coarse(p.q[8][I^1])
    syn,_=coarse(p.q[8][I^2])
    # Independently recompute the gate, output projection and MoE of L8.
    def trajectory(prob):
        h=p.after_read(read(prob,p.v))
        sources=p.s+[unit_rms(h)]
        xn=p.an(9,h,sources)
        q=p.project_q(9,xn)
        c=att(q,p.k,p.m9)
        return h,sources,xn,c,rel(g(c,T))
    A,B,S=trajectory(a),trajectory(b),trajectory(syn)
    da,db,ds=A[3],B[3],S[3]
    wa,wb,ws=A[4],B[4],S[4]
    # L9. Keep the recipient's aggregate mass on T, overwriting only its proportions.
    def transplant(recipient,w):
        c=recipient[3]
        return put(c,T,total(g(c,T))*w)
    c,d=transplant(B,wa),transplant(A,wb)
    cm,cb=mismatch(wb,wa)
    dm,dbk=mismatch(wa,wb)
    ct,dt=heat(wb,wa),heat(wa,wb)
    def finish(rec,prob):
        h,sources,xn=rec[:3]
        r=read(prob,p.v)  # same map on both [V0, F7]
        y=h+p.project(9,xn,r)
        return y+p.ffn(9,y,sources)
    # Single-cell scoring avoids batched downstream routing differences.
    cells={'A':(A,da),'B':(B,db),'C':(B,c),'D':(A,d),'S':(S,ds),
           'Cwrong':(B,transplant(B,cm)),'Dwrong':(A,transplant(A,dm)),
           'Cheat':(B,transplant(B,ct)),'Dheat':(A,transplant(A,dt)),
           'Aself':(A,transplant(A,wa)),'Bself':(B,transplant(B,wb))}
    z={k:select(p,finish(*v),labels) for k,v in cells.items()}
    z.update(native=select(p,p.h9,labels),Bref=select(p,p.finish(B[0]),labels))
    # Invariants and raw weights kept for every row, including the animal controls.
    outside8=put(put(torch.ones_like(a),P,torch.zeros_like(g(a,P))),N,torch.zeros_like(g(a,N)))
    outside9=put(torch.ones_like(a),T,torch.zeros_like(wa))
    errors=[(a-b)*outside8,share(b)-fb,total(g(b,P))+total(g(b,N))-s,
            rel(g(a,P))-rel(g(b,P)),rel(g(a,N))-rel(g(b,N)),
            tv(wb,cm)-tv(wb,wa),tv(wa,dm)-tv(wa,wb)]
    for k,(rec,v) in cells.items():
        errors.extend([total(v)-1,v.clamp_max(0),(rec[3]-v)*outside9,total(g(rec[3],T))-total(g(v,T))])
    errors.extend([total(b)-1,b.clamp_max(0),rel(g(c,T))-wa,rel(g(d,T))-wb])
    z['conservation']=torch.stack([e.flatten(1).abs().amax(1) for e in errors],1).amax(1)
    z['heat_error']=torch.maximum((entropy(ct)-entropy(wa)).abs(),(entropy(dt)-entropy(wb)).abs()).flatten(1).amax(1)
    z['fallback']=(cb.int()+dbk.int()).flatten(1).sum(1)
    assert z['conservation'].max()<1e-5 and z['heat_error'].max()<1e-4
    for k,v in dict(a8=a,b8=b,a9=da,b9=db,c9=c,d9=d,s9=ds,wa=wa,wb=wb,ws=ws,
                    wcwrong=cm,wdwrong=dm,wcheat=ct,wdheat=dt,fa=share(a),fb=fb,fs=share(syn),s8=s,
                    massA=total(g(da,T)),massB=total(g(db,T))).items():
        z[k]=v.squeeze(2)
    return {k:v.cpu().numpy() for k,v in z.items()}
def run(net,f,case,tag):
    st=time.time()
    dst=root/f'{case}_{tag}.npz'
    if dst.exists():
        print('already saved',dst);return
    path=(root if tag=='fresh_0' else out)/(tag+'.json')
    sha={row['asset']:row['sha256'] for row in csv.DictReader((log/'inputs.csv').open())}
    assert hashlib.sha256(path.read_bytes()).hexdigest()==sha[tag]
    cards=json.loads(path.read_text())
    arr=[]
    for base in range(0,len(cards),48):
        free,capacity=torch.cuda.mem_get_info()
        if capacity-free-torch.cuda.memory_reserved()>2.5*1024**3:raise RuntimeError('GPU busy')
        rows=cards[base:base+48]
        x=gpu([r['ids'] for r in rows])
        labels=gpu([r['labels'] for r in rows])
        order=gpu([r['order'] for r in rows])
        p=Matrix(net,f,x,gpu([[136]]*len(rows)),base==0)
        arr.append(run_batch(p,labels,order,97 if 'shift' in tag else 106))
        del p
    for left,right in [('A','native'),('B','Bref'),('A','Aself'),('B','Bself')]:
        for block in arr:assert np.abs(block[left][:,:8]-block[right][:,:8]).mean()<.001
    z=merge(dst,arr)
    print('ok',dst.name,'seconds',round(time.time()-st,2),'peak_GiB',round(torch.cuda.max_memory_reserved()/2**30,2),flush=True)
if __name__=='__main__':
    with torch.no_grad():
        case=sys.argv[1]
        net,f=boot(case)
        for tag in sys.argv[2:]:run(net,f,case,tag)
