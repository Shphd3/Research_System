"""Controlled high-dimensional readout interventions on two arbitrary English prefixes."""
import argparse,json,torch
from pathlib import Path
from next_token import read
from feature_margin import payload,strength

@torch.inference_mode()
def compare(m,tok,text,donor,target=None,n=6,k=4):
    def prompt(sentence):
        ids=tok.encode(sentence,add_special_tokens=False).ids[-m.span:]
        if not ids:raise ValueError("Provide a non-empty prefix.")
        return torch.tensor([ids],device=m.tok_emb.weight.device,dtype=torch.long)
    x=prompt(text)
    z=prompt(donor)
    common,actual,a=m.traces(x)
    _,_,b=m.traces(z)
    u=a['u'][:,-1];r=a['r'][:,-1];g=a['gain'][:,-1]
    other=b['gain'][:,-1]
    if not 0<=k<=m.feature_width or not 1<=n<=m.vocab:raise ValueError("Check --count or --top")
    v,w,base,feat,z0,z1,dz=payload(m,u,r,g,b['r'][:,-1],other)
    pri=common[0][:,-1]
    pi=common[1][:,-1,0]
    address=torch.zeros_like(pri)
    address.scatter_add_(1,x,(common[2][:,:,-1]*common[1][:,-1,1:,None]).sum(1))
    def swap(val):
        return (pi[:,None]*(pri+val@m.study_u.T).softmax(-1)+address)[0]
    ranks=strength(m,dz)
    highest=ranks[0].topk(k).indices
    piece=dz[:,highest]@m.feature_out.weight[:,highest].T
    variants={'actual':swap(v),'no_features':swap(m.correction(u,r,g,['feature'])[0]),
              'gain_only':swap(v+feat),'block_only':swap(v+base),
              'leading_gains':swap(v+piece),'both':swap(w)}
    p=m.distribution(actual,x,x.new_full((1,),x.size(1)-1))[0,0]
    torch.testing.assert_close(p,variants['actual'],atol=1.e-5,rtol=1.e-5)
    show=[]
    if target is not None:
        tokens=tok.encode(target,add_special_tokens=False).ids
        if len(tokens)!=1:raise ValueError("The target must be one token. A leading space may help.")
        show=tokens
    for t in variants.values():
        assert abs(t.sum().item()-1.)<2.e-5
        show.extend(t.topk(n).indices.tolist())
    def num(i):return float(i.item())
    return dict(receiver=tok.decode(x[0].tolist()),donor=tok.decode(z[0].tolist()),
        prefix_lengths=[x.size(1),z.size(1)],active=int((z0>0).sum()),readout_weight=num(pi[0]),
        changes=[dict(id=i,original_gain=num(g[0,i]),new_gain=num(other[0,i]),original_feature=num(z0[0,i]),
                     strength=num(ranks[0,i])) for i in highest.tolist() if ranks[0,i]>0],
        tv={key:num((a-variants['actual']).abs().sum()/2) for key,a in variants.items()},
        candidates=[dict(id=i,text=tok.decode([i]),address=num(address[0,i]),**{k:num(q[i])for k,q in variants.items()})
                    for i in dict.fromkeys(show)])

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('text');p.add_argument('donor');p.add_argument('--target')
    p.add_argument('--count',type=int,default=4);p.add_argument('--top',type=int,default=5)
    a=p.parse_args()
    torch.set_num_threads(1)
    m,tok,_=read(Path(__file__).resolve().parent,'cpu')
    print(json.dumps(compare(m,tok,a.text,a.donor,a.target,a.top,a.count),ensure_ascii=False,indent=2,allow_nan=False))
