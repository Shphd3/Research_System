"""Borrow the last layer's routing weights from another prefix. No token or hidden state is copied."""
import argparse,json,torch
from pathlib import Path
from next_token import read

@torch.inference_mode()
def probe(m,tok,text,donor,n=5,word=None,only=None):
    if not 1<=n<=m.vocab:raise ValueError("Bad number of words")
    if m.training or not hasattr(m,'intra_layers'):raise ValueError("An evaluation MoE is required")
    def ids(v):
        a=tok.encode(v,add_special_tokens=False).ids[-m.span:]
        if not a:raise ValueError("Give two nonempty prefixes")
        return torch.tensor([a],device=m.tok_emb.weight.device)
    def describe(x,gate=None):
        calls=[]
        def override(i,h,l,q):
            if i!=len(m.intra_layers)-1:return q
            calls.append(q[0,-1].clone())
            if gate is None:return q
            w=q.clone()
            if only is None:w[0,-1]=gate
            else:w[0,-1,only]=gate[only]
            return w
        m.fair_override=override
        try:
            y=m.predict(x)
            p=m.distribution(y,x,x.new_full((1,),x.size(1)-1))[0,0]
            assert abs(float(p.sum())-1)<1.e-5 and len(calls)==1
            return p,calls[0]
        finally:m.fair_override=None
    x=ids(text);d=ids(donor)
    a,r=describe(x);_,g=describe(d)
    if only is not None and (r.ndim!=2 or not 0<=only<len(r)):
        raise ValueError("Set --group to an existing group, starting at zero")
    b,s=describe(x,g)
    assert torch.equal(s,r)
    r=r.reshape(-1,4);g=g.reshape(-1,4)
    roles=[]
    for j,(u,v) in enumerate(zip(r,g)):
        roles.append(dict(group=j,applied=only is None or only==j,receiver=u.tolist(),donor=v.tolist(),
                          same_pair=bool(torch.equal(u>0,v>0))))
    sel=[]
    if word is not None:
        q=tok.encode(word,add_special_tokens=False).ids
        if len(q)!=1:raise ValueError('Supply exactly one token, possibly including a leading space')
        sel=q
    sel=list(dict.fromkeys(sel+a.topk(n).indices.tolist()+b.topk(n).indices.tolist()))
    return dict(layer=m.intra_layers[-1]+1,receiver=text,donor=donor,context_lengths=[x.size(1),d.size(1)],
        last_ids=[int(x[0,-1]),int(d[0,-1])],total_variation=float((a-b).abs().sum()/2),
        candidates=[dict(text=tok.decode([i]),id=i,actual=float(a[i]),borrowed=float(b[i])) for i in sel],
        changed_pairs=sum(not v['same_pair'] and v['applied'] for v in roles),routes=roles)

if __name__=='__main__':
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('text');args.add_argument('donor')
    args.add_argument('--top',type=int,default=5);args.add_argument('--target');args.add_argument('--group',type=int)
    v=args.parse_args()
    torch.set_num_threads(1)
    m,tok,_=read(Path(__file__).parent,'cpu')
    print(json.dumps(probe(m,tok,v.text,v.donor,v.top,v.target,v.group),ensure_ascii=False,indent=2))
