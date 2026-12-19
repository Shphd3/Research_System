"""Counterfactual readout on English prefixes with a frozen trained associative model."""
from pathlib import Path
import argparse,json,torch
from next_token import read


@torch.inference_mode()
def compare(m,tok,receiver,donor,limit=5,target=None):
    if not 1<=limit<=m.vocab:raise ValueError('Bad limit')
    if m.training or not hasattr(m,'assoc_beta'):raise ValueError('Use an associative model in eval mode')
    def ids(text):
        s=tok.encode(text,add_special_tokens=False).ids
        if not s or len(s)>m.span:raise ValueError(f'Need 1 to {m.span} tokens per input')
        return torch.tensor([s],device=m.tok_emb.weight.device)
    x=ids(receiver);d=ids(donor)
    common,full,tr=m.traces(x)
    other=m.traces(d)[2]
    q=tr['queries'][:,-1]
    source=other['queries'][:,-1]
    strength=tr['r'][:,-1]
    g=common[1][:,-1] if common[1] is not None else None
    def distribution(newq,branch=True):
        u=tr['u'][:,-1]
        values=tr['values'][:,-1]
        v=m.revise(u,strength,newq,values) if branch else strength*u
        # The common log-probabilities differ from the original logits by a row constant.
        z=common[0][:,-1]+v @ m.study_u.float().T
        vocab=z.softmax(-1)
        if g is None:return vocab[0]
        copy=(common[2][:,:,-1]*g[:,1:,None]).sum(1)
        return (vocab*g[:,:1]).scatter_add(1,x,copy)[0]
    actual=distribution(q)
    ref=m.distribution(full,x,x.new_full((1,),x.size(1)-1))[0,0]
    torch.testing.assert_close(actual,ref,rtol=3.e-5,atol=2.e-6)
    borrowed=distribution(source)
    uniform=distribution(torch.full_like(q,1/q.numel()))
    parent=distribution(q,False)
    paths={'actual':actual,'borrowed':borrowed,'uniform':uniform,'parent_only':parent}
    options=[]
    if target is not None:
        s=tok.encode(target,add_special_tokens=False).ids
        if len(s)!=1:raise ValueError('Use a single token including its leading space, if applicable')
        options=s
    for p in paths.values():
        assert abs(float(p.sum())-1)<1.e-5
        options+=p.topk(limit).indices.tolist()
    def info(i):
        return dict(id=i,text=tok.decode([i]),seen=i in x[0].tolist(),**{k:float(p[i]) for k,p in paths.items()})
    return dict(receiver=receiver,donor=donor,context_lengths=[x.size(1),d.size(1)],last_ids=[int(x[0,-1]),int(d[0,-1])],
                read=q[0].tolist(),borrowed_read=source[0].tolist(),strength=float(strength[0,0]),
                copy_mass=float(1-g[0,0]) if g is not None else 0.,
                total_variation=float((actual-borrowed).abs().sum()/2),
                candidates=[info(i) for i in dict.fromkeys(options)])

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('receiver');parser.add_argument('donor')
    parser.add_argument('--target');parser.add_argument('--top',type=int,default=5)
    args=parser.parse_args()
    torch.set_num_threads(1)
    m,tok,_=read(Path(__file__).parent,'cpu')
    print(json.dumps(compare(m,tok,args.receiver,args.donor,args.top,args.target),ensure_ascii=False,indent=2))

