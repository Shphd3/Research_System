"""Intervene on the last expert mixture while preserving its total and copy probability."""
from pathlib import Path
import argparse,json,torch
from next_token import read

@torch.inference_mode()
def compare(m,tok,text,n=6,word=None):
    ids=tok.encode(text,add_special_tokens=False).ids[-m.span:]
    if not ids:raise ValueError("Please provide an English prefix.")
    if not 1<=n<=m.vocab:raise ValueError("Out of range candidate count.")
    target=None
    if word is not None:
        ix=tok.encode(word,add_special_tokens=False).ids
        if len(ix)!=1:raise ValueError("Supply one token, including leading space where needed.")
        target=ix[0]
    x=torch.tensor([ids],device=m.tok_emb.weight.device,dtype=torch.long)
    pub,pred,d=m.traces(x)
    pos=torch.full((1,),len(ids)-1,device=x.device,dtype=torch.long)
    g=d['r'][:,-1];u=d['u'][:,-1]
    mass=g[:,1:].sum(1,keepdim=True)
    normal=m.distribution(pred,x,pos)[0,0]
    pi=pred[1][0,-1,0] if pred[1] is not None else 1.
    address=torch.zeros_like(normal)
    if pred[1] is not None:
        a=(pred[1][0,-1,1:,None]*pred[2][0,:,-1]).sum(0)
        address.scatter_add_(0,x[0],a)
    modes=dict(actual=g,average=torch.cat([g[:,:1],(mass/(g.size(1)-1)).expand_as(g[:,1:])],1))
    for j in range(1,g.size(1)):
        take=torch.zeros_like(g);take[:,0]=g[:,0];take[:,j]=mass[:,0]
        modes['only_'+str(j)]=take
    scores={}
    for label,r in modes.items():
        z=m.revise(pub[0][:,-1],u,r).softmax(-1)[0]
        prob=pi*z+address
        if label=='actual':torch.testing.assert_close(prob,normal,rtol=3.e-5,atol=2.e-6)
        pp,ii=prob.topk(n)
        row=dict(gate=r[0].tolist(),top=[dict(id=k,token=tok.decode([k]),p=v) for k,v in zip(ii.tolist(),pp.tolist())])
        if target is not None:row['requested']=float(prob[target])
        scores[label]=row
    return dict(prefix=tok.decode(ids),copy_mass=1.-float(pi),transform_mass=float(mass.item()),results=scores)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('prefix')
    p.add_argument('--top',type=int,default=6)
    p.add_argument('--target')
    p.add_argument('--model',type=Path,default=Path(__file__).resolve().parent)
    args=p.parse_args()
    torch.set_num_threads(1)
    m,tok,_=read(args.model,'cpu')
    print(json.dumps(compare(m,tok,args.prefix,args.top,args.target),ensure_ascii=False,indent=2,allow_nan=False))

